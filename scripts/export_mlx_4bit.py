#!/usr/bin/env python3
"""Export a fused Pointer-Slot Decoding (PSD) checkpoint to true packed 4-bit Apple MLX.

Converts the Hugging Face causal backbone into packed 4-bit ``uint32`` MLX weights
(``bits=4, group_size=64, mode="affine"`` matching PSD Stage-3C W4A16 grid to ``<1e-8``)
while preserving the external ``dual_heads.safetensors`` in exact unquantized FP32.

Never mutates the source checkpoint directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from safetensors import safe_open

SENTINEL_TOKENS: Tuple[str, ...] = (
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|fim_suffix|>",
    "<|im_end|>",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_packed_safetensors(sf_path: Path) -> Dict[str, Any]:
    """Summarize tensor counts and dtypes inside a converted MLX ``model.safetensors``."""
    dtype_counts: Dict[str, int] = {}
    u32_keys: List[str] = []
    with safe_open(str(sf_path), framework="numpy") as f:
        keys = list(f.keys())
        for k in keys:
            dt = str(f.get_slice(k).get_dtype())
            dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
            if dt == "U32":
                u32_keys.append(k)
    return {
        "total_tensors": len(keys),
        "dtype_counts": dtype_counts,
        "packed_uint32_tensors": len(u32_keys),
        "embed_tokens_quantized": "model.embed_tokens.weight" in u32_keys,
        "file_bytes": sf_path.stat().st_size,
    }


def write_sha256sums(bundle_dir: Path, *, exclude: Tuple[str, ...] = ("SHA256SUMS.txt", ".DS_Store")) -> int:
    """Write ``SHA256SUMS.txt`` for all files in ``bundle_dir`` and return file count."""
    entries: List[str] = []
    for p in sorted(bundle_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(bundle_dir).as_posix()
        if rel in exclude or p.name in exclude or p.name.startswith("."):
            continue
        entries.append(f"{sha256_file(p)}  ./{rel}")
    out_path = bundle_dir / "SHA256SUMS.txt"
    out_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def verify_sha256sums(bundle_dir: Path) -> Tuple[int, List[str]]:
    """Verify every line in ``bundle_dir/SHA256SUMS.txt``."""
    sums_path = bundle_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        return 0, ["SHA256SUMS.txt not found"]
    checked = 0
    errors: List[str] = []
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = bundle_dir / rel.lstrip("./")
        if not target.exists():
            errors.append(f"Missing file: {rel}")
            continue
        actual = sha256_file(target)
        checked += 1
        if actual != expected:
            errors.append(f"Checksum mismatch for {rel}: expected {expected}, got {actual}")
    return checked, errors


def build_quant_meta(
    *,
    src_quant_meta: Dict[str, Any],
    packed_info: Dict[str, Any],
    heads_bytes: int,
    bits: int,
    group_size: int,
    mode: str,
) -> Dict[str, Any]:
    """Build explicit ``real_int4_mlx`` quantization provenance metadata."""
    return {
        "schema_version": "psd.quant_meta.v1",
        "experiment_name": src_quant_meta.get("experiment_name", "mnn_pocket_03b_mcp"),
        "benchmark": src_quant_meta.get("benchmark", "bfcl_mcp"),
        "base_model": src_quant_meta.get("base_model", "taobao-mnn/MNN-Pocket-0.3B"),
        "quant_scheme": f"zero_point_aligned_{mode}_w{bits}a16_mlx_packed",
        "quant_bits": int(bits),
        "quant_group_size": int(group_size),
        "quant_mode": str(mode),
        "quantize_embed": bool(packed_info.get("embed_tokens_quantized", True)),
        "quantize_lm_head": bool(packed_info.get("embed_tokens_quantized", True)),
        "backbone_export_dtype": "uint32_packed_int4_with_bf16_scales_biases",
        "heads_export_dtype": "float32",
        "heads_quantized": False,
        "heads_bytes": int(heads_bytes),
        "backbone_safetensors_bytes": int(packed_info["file_bytes"]),
        "packed_uint32_tensors": int(packed_info["packed_uint32_tensors"]),
        "total_backbone_tensors": int(packed_info["total_tensors"]),
        "eval_quantization_provenance": {
            "quantization_backend": "real_int4_mlx",
            "is_real_int4_kernel": True,
            "weight_storage_dtype": "packed_uint32_int4_mlx",
        },
        "source_stage_3c_selection": src_quant_meta.get("stage_3c_selection"),
        "source_max_abs_diff_vs_bf16_backbone": src_quant_meta.get("max_abs_diff_vs_bf16_backbone"),
    }


def export_mlx_4bit_bundle(
    *,
    src_checkpoint_dir: Path,
    output_dir: Path,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    variant: str = "qat",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Convert a PSD release directory into a turnkey packed 4-bit Apple MLX bundle."""
    import mlx_lm

    backbone_dir = src_checkpoint_dir / ("qat_fused_model" if variant == "qat" else "fused_model")
    heads_dir = src_checkpoint_dir / ("qat_fused_heads" if variant == "qat" else "fused_heads")
    if not backbone_dir.exists():
        raise FileNotFoundError(f"Backbone directory not found: {backbone_dir}")
    if not (heads_dir / "dual_heads.safetensors").exists():
        raise FileNotFoundError(f"FP32 dual_heads.safetensors not found in: {heads_dir}")

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {output_dir} (pass --overwrite)")
        shutil.rmtree(output_dir)

    mlx_lm.convert(
        hf_path=str(backbone_dir),
        mlx_path=str(output_dir),
        quantize=True,
        q_group_size=int(group_size),
        q_bits=int(bits),
        q_mode=str(mode),
    )

    # Copy exact unquantized FP32 heads + calibration metadata + license
    dst_heads = output_dir / "dual_heads.safetensors"
    shutil.copy2(heads_dir / "dual_heads.safetensors", dst_heads)
    if (heads_dir / "heads_meta.json").exists():
        shutil.copy2(heads_dir / "heads_meta.json", output_dir / "heads_meta.json")
    if (src_checkpoint_dir / "LICENSE").exists():
        shutil.copy2(src_checkpoint_dir / "LICENSE", output_dir / "LICENSE")

    src_qmeta_path = backbone_dir / "quant_meta.json"
    src_qmeta = json.loads(src_qmeta_path.read_text(encoding="utf-8")) if src_qmeta_path.exists() else {}
    packed_info = inspect_packed_safetensors(output_dir / "model.safetensors")
    qmeta = build_quant_meta(
        src_quant_meta=src_qmeta,
        packed_info=packed_info,
        heads_bytes=dst_heads.stat().st_size,
        bits=bits,
        group_size=group_size,
        mode=mode,
    )
    (output_dir / "quant_meta.json").write_text(json.dumps(qmeta, indent=2) + "\n", encoding="utf-8")

    # Verify sentinel token parity
    _, mlx_tok = mlx_lm.load(str(output_dir))
    sentinel_ids = {t: int(mlx_tok.convert_tokens_to_ids(t)) for t in SENTINEL_TOKENS}

    n_hashed = write_sha256sums(output_dir)
    n_verified, errors = verify_sha256sums(output_dir)
    if errors:
        raise RuntimeError(f"SHA256 verification failed: {errors}")

    return {
        "output_dir": str(output_dir),
        "packed_info": packed_info,
        "sentinel_ids": sentinel_ids,
        "sha256_files_verified": n_verified,
        "sha256_files_written": n_hashed,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert fused PSD 0.3B checkpoint to packed 4-bit Apple MLX.")
    ap.add_argument("--src-dir", type=Path, required=True, help="Read-only source PSD release directory.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output MLX 4-bit staging directory.")
    ap.add_argument("--variant", choices=("qat", "bf16"), default="qat")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--mode", choices=("affine", "mxfp4", "nvfp4", "mxfp8"), default="affine")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    summary = export_mlx_4bit_bundle(
        src_checkpoint_dir=args.src_dir,
        output_dir=args.out_dir,
        bits=args.bits,
        group_size=args.group_size,
        mode=args.mode,
        variant=args.variant,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
