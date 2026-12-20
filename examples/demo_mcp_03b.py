#!/usr/bin/env python3
"""Minimal local K=32 MCP inference demo for Pointer-Slot Decoding (0.3B).

Loads the exported BF16 fused backbone (or W4A16 affine fake-quantized backbone)
and FP32 dual external pointer + cascade heads, applies the validation-fitted
calibration temperatures and selection policy from `heads_meta.json`, and runs
an execution sample plus a counterfactual abstention sample on a K=32 catalog.

Requirements:
  pip install -e /path/to/pointer-slot-decoding
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ptrslot.benchmarks.baselines import PSDPredictor, prepare_w4a16_eval_model
from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset
from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.policy import PointerSelectionPolicy
from ptrslot.core.schema import CausalPromptEncoder


def select_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_psd_predictor(
    model_dir: Path,
    *,
    variant: str,
    device: torch.device,
) -> PSDPredictor:
    if variant == "bf16":
        backbone_dir = model_dir / "fused_model"
        heads_dir = model_dir / "fused_heads"
        precision = "bf16"
    elif variant == "w4a16":
        backbone_dir = model_dir / "qat_fused_model"
        heads_dir = model_dir / "qat_fused_heads"
        precision = "qat_w4a16"
    else:
        raise ValueError(f"Unsupported variant={variant!r}; expected 'bf16' or 'w4a16'")

    tokenizer = AutoTokenizer.from_pretrained(str(backbone_dir))
    load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(str(backbone_dir), dtype=load_dtype)

    if variant == "w4a16":
        qmeta = json.loads((backbone_dir / "quant_meta.json").read_text(encoding="utf-8"))
        model = prepare_w4a16_eval_model(
            model,
            bits=int(qmeta.get("quant_bits", 4)),
            group_size=int(qmeta.get("quant_group_size", 64)),
            quantize_embed=bool(qmeta.get("quantize_embed", True)),
            device=device,
            eval_dtype=load_dtype,
        )
    else:
        model = model.to(device)
        model.eval()

    heads = DualExternalHeads.load_safetensors(
        heads_dir / "dual_heads.safetensors",
        dropout=0.0,
        device=device,
    )
    meta: Dict[str, Any] = json.loads((heads_dir / "heads_meta.json").read_text(encoding="utf-8"))
    arch = meta.get("architecture", {})

    encoder = CausalPromptEncoder(
        tokenizer,
        causal_order=str(arch.get("causal_order", "entity_first")),
        labeled_sentinels=bool(arch.get("labeled_sentinels", True)),
    )
    predictor = PSDPredictor(
        model,
        heads,
        encoder,
        tokenizer,
        benchmark="bfcl_mcp",
        precision=precision,  # type: ignore[arg-type]
        max_stage2_steps=64,
        device=device,
    )

    cal = meta.get("calibration_policy") or {}
    if cal:
        predictor.calibration.t_ptr = float(cal.get("t_ptr", 1.0))
        predictor.calibration.t_route = float(cal.get("t_route", 1.0))
        predictor.calibration.t_action = float(cal.get("t_action", 1.0))
        predictor.calibration.tau = float(cal.get("tau", 0.5))
        if isinstance(cal.get("policy"), dict):
            predictor.calibration.policy = PointerSelectionPolicy.from_dict(cal["policy"])
    return predictor


def main() -> int:
    ap = argparse.ArgumentParser(description="Minimal K=32 MCP inference demo for PSD 0.3B.")
    ap.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--variant", choices=("bf16", "w4a16"), default="bf16")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    args = ap.parse_args()

    device = select_device(args.device)
    print(f"Loading PSD 0.3B ({args.variant}) from {args.model_dir} onto {device}...")
    predictor = load_psd_predictor(args.model_dir, variant=args.variant, device=device)

    # Build a deterministic K=32 near-neighbor MCP test split and pick 1 exec + 1 abstain sample
    splits = build_near_neighbor_mcp_dataset(
        n_train=16,
        n_valid=8,
        n_test=16,
        catalog_size=32,
        counterfactual_ratio=0.25,
        seed=42,
    )
    test_samples = splits["test"]
    exec_sample = next(s for s in test_samples if s.route_idx == 0 and s.target_slots)
    abstain_sample = next(s for s in test_samples if s.is_counterfactual)

    for label, sample in (("EXEC (K=32)", exec_sample), ("COUNTERFACTUAL ABSTAIN (K=32)", abstain_sample)):
        pred = predictor.predict(sample)
        print(f"\n=== {label} ===")
        print(f"Query:          {sample.query}")
        print(f"Catalog Size:   K={len(sample.candidates)}")
        print(f"Predicted Route:{pred['route']} (action={pred['action']}, conf={pred['confidence']:.3f})")
        print(f"Selected Tools: {pred['selected_item_ids']}")
        print(f"Parsed Calls:   {json.dumps(pred['calls'], ensure_ascii=False)}")
        print(
            f"Timing:         stage1={pred['stage1_ms']:.1f}ms, "
            f"stage2={pred['stage2_ms']:.1f}ms ({pred['n_gen_tokens']} tok), "
            f"e2e={pred['e2e_ms']:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
