"""Repeatable read-only Benchmark #1 (Home-Control) aggregate importer.

Reads verified aggregate reports and evaluation JSONs from a local read-only
``vesta-edge-brain`` checkout without EVER modifying that repository and without
copying any raw private household entities, raw user utterances, or personal paths.

Example usage:
    python -m ptrslot.benchmarks.home_control_readonly \\
        --vesta-root /path/to/vesta-edge-brain/v3-g4-train \\
        --version-tag v3.8_clean \\
        --status provisional \\
        --out experiments/benchmark1_home_control/baseline_summary.json

Refreshing after a future iteration (e.g., v3.10 final):
    python -m ptrslot.benchmarks.home_control_readonly \\
        --vesta-root /path/to/vesta-edge-brain/v3-g4-train \\
        --version-tag v3.10 \\
        --status final \\
        --v3-eval-dir /path/to/vesta-edge-brain/v3-g4-train/build/v3_10/eval \\
        --out experiments/benchmark1_home_control/baseline_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _resolve_default_vesta_root() -> Path:
    """Resolve read-only vesta-edge-brain path via ``VESTA_ROOT`` env var or sibling workspace."""
    env_val = os.environ.get("VESTA_ROOT")
    if env_val:
        return Path(env_val)
    here = Path(__file__).resolve()
    # Walk up to sibling workspaces directory (e.g., <workspaces>/vesta-edge-brain/v3-g4-train)
    for parent in here.parents:
        cand = parent / "vesta-edge-brain" / "v3-g4-train"
        if cand.is_dir():
            return cand
    return Path("..") / ".." / "vesta-edge-brain" / "v3-g4-train"


DEFAULT_VESTA_ROOT = _resolve_default_vesta_root()
DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parents[3]
    / "experiments"
    / "benchmark1_home_control"
    / "baseline_summary.json"
)

_PERSONAL_PATH_RE = re.compile(r"(?:/Users/|/home/)[A-Za-z0-9._-]+/")
_PRIVATE_EID_RE = re.compile(
    r'"entity_id"\s*:\s*"(?:light|cover|climate|switch|fan|lock|scene|sensor|camera|select|water_heater|media_player)\.'
    r'(?:ke_ting|zhu_wo|ci_wo|can_ting|chu_fang|xuan_guan|shu_fang|yang_tai|wei_sheng_jian|er_tong_fang)[a-z0-9_]*"'
)


def _strip_md(cell: str) -> str:
    return re.sub(r"[*`†‡]", "", cell).strip()


def _parse_md_tables(md_text: str) -> List[List[List[str]]]:
    """Parse all GitHub-Flavored Markdown tables into lists of rows of stripped cell strings."""
    tables: List[List[List[str]]] = []
    cur: List[List[str]] = []
    for raw_line in md_text.splitlines():
        line = raw_line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            # Skip separator rows like |---|---:|
            if all(re.fullmatch(r"[:\-\s]+", c) for c in cells):
                continue
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return tables


def _extract_first_float(text: str) -> Optional[float]:
    m = re.search(r"(-?\d+(?:\.\d+)?)", text)
    return float(m.group(1)) if m else None


def _extract_all_floats(text: str) -> List[float]:
    return [float(x) for x in re.findall(r"(-?\d+(?:\.\d+)?)", text)]


def _extract_fraction(text: str) -> Optional[Tuple[int, int]]:
    m = re.search(r"(\d+)\s*/\s*(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def parse_round2_report(report_path: Path) -> Dict[str, Any]:
    """Parse aggregate quantization-asymmetry and near-neighbor metrics from the eval_120 diagnosis report."""
    text = report_path.read_text(encoding="utf-8")
    tables = _parse_md_tables(text)

    ar_rows: Dict[str, Dict[str, Any]] = {}
    ptr_rows: Dict[str, Dict[str, Any]] = {}
    pos_rows: Dict[str, Dict[str, Any]] = {}

    for tbl in tables:
        if len(tbl) < 2:
            continue
        header = [_strip_md(c) for c in tbl[0]]
        h_joined = " | ".join(header)

        # Table 1.1: Autoregressive tool-calling summary
        if "总分 (/120)" in h_joined and "实体幻觉率" in h_joined:
            for row in tbl[1:]:
                if len(row) < 20:
                    continue
                name = _strip_md(row[0])
                disk_mb = _extract_first_float(_strip_md(row[1]))
                mem_nums = _extract_all_floats(_strip_md(row[2]))
                total_pct = _extract_first_float(_strip_md(row[4]))
                total_cnt = re.search(r"\((\d+)\)", _strip_md(row[4]))
                ha_frac = _extract_fraction(_strip_md(row[8]))
                hall_pct = _extract_first_float(_strip_md(row[14]))
                nn_nums = _extract_all_floats(_strip_md(row[15]))
                flip_nums = _extract_all_floats(_strip_md(row[19]))
                ar_rows[name] = {
                    "disk_mb": disk_mb,
                    "peak_mlx_mb": mem_nums[0] if len(mem_nums) >= 1 else None,
                    "peak_rss_mb": mem_nums[1] if len(mem_nums) >= 2 else None,
                    "e2e_accuracy_pct": total_pct,
                    "e2e_correct": int(total_cnt.group(1)) if total_cnt else None,
                    "e2e_total": 120,
                    "ha_correct": ha_frac[0] if ha_frac else None,
                    "ha_total": ha_frac[1] if ha_frac else None,
                    "entity_hallucination_pct": hall_pct,
                    "near_neighbor_share_of_total_err_pct": nn_nums[0] if len(nn_nums) >= 1 else None,
                    "near_neighbor_share_of_ha_err_pct": nn_nums[1] if len(nn_nums) >= 2 else None,
                    "near_neighbor_count": int(nn_nums[2]) if len(nn_nums) >= 3 else None,
                    "flip_3seed_pairwise_pct": flip_nums[0] if len(flip_nums) >= 1 else None,
                    "flip_3seed_any_pct": flip_nums[1] if len(flip_nums) >= 2 else None,
                }

        # Table 1.2: Non-AR pointer head models
        elif "target_entity (/120)" in h_joined and "HA Entity (/71)" in h_joined:
            for row in tbl[1:]:
                if len(row) < 14:
                    continue
                name = _strip_md(row[0])
                prec = _strip_md(row[1])
                key = f"{name} [{prec}]"
                target_ent_pct = _extract_first_float(_strip_md(row[5]))
                ha_frac = _extract_fraction(_strip_md(row[7]))
                real40_frac = _extract_fraction(_strip_md(row[8]))
                hall_pct = _extract_first_float(_strip_md(row[10]))
                nn_frac = _extract_fraction(_strip_md(row[11]))
                flip_nums = _extract_all_floats(_strip_md(row[13]))
                ptr_rows[key] = {
                    "route_acc_pct": _extract_first_float(_strip_md(row[3])),
                    "tool_acc_pct": _extract_first_float(_strip_md(row[4])),
                    "target_entity_acc_pct": target_ent_pct,
                    "ha_entity_correct": ha_frac[0] if ha_frac else None,
                    "ha_entity_total": ha_frac[1] if ha_frac else None,
                    "real40_entity_correct": real40_frac[0] if real40_frac else None,
                    "real40_entity_total": real40_frac[1] if real40_frac else None,
                    "entity_hallucination_pct": hall_pct,
                    "near_neighbor_errors": nn_frac[0] if nn_frac else None,
                    "false_none_errors": nn_frac[1] if nn_frac else None,
                    "flip_3seed_pairwise_pct": flip_nums[0] if len(flip_nums) >= 1 else None,
                    "flip_3seed_any_pct": flip_nums[1] if len(flip_nums) >= 2 else None,
                }

        # Table 5.2: 3-Seed position bias table
        elif "成对平均翻转率" in h_joined and "Cold Prefill" in h_joined:
            for row in tbl[1:]:
                if len(row) < 7:
                    continue
                name = _strip_md(row[0])
                pair_flip = _extract_first_float(_strip_md(row[3]))
                any_nums = _extract_all_floats(_strip_md(row[4]))
                pos_rows[name] = {
                    "pairwise_flip_rate_pct": pair_flip,
                    "any_flip_rate_pct": any_nums[0] if any_nums else None,
                }

    mnn_bf16_free = ar_rows.get("MNN-Pocket-0.3B Tuned BF16 Free", {})
    mnn_4bit_free = ar_rows.get("MNN-Pocket-0.3B Tuned 4-bit Free", {})
    mnn_4bit_trie = ar_rows.get("MNN-Pocket-0.3B Tuned 4-bit + Trie", {})
    qwen_4bit_free = ar_rows.get("Qwen3-0.6B Tuned 4-bit Free", {})
    qwen_4bit_trie = ar_rows.get("Qwen3-0.6B Tuned 4-bit + Trie", {})

    ptr_bf16 = ptr_rows.get("MNN-Pocket-0.3B Cold-Start (Full 1-Ep) [BF16 / MLX]", {})
    ptr_4bit = ptr_rows.get("MNN-Pocket-0.3B Cold-Start (Full 1-Ep) [4-bit / MLX]", {})

    return {
        "source_report": report_path.name,
        "protocol": {
            "eval_split": "eval_120 (60 unseen virtual, 40 anonymized real-home, 20 adversarial)",
            "num_tools": 10,
            "zero_leakage": True,
        },
        "quantization_asymmetry": {
            "ar_mnn03b_bf16_free": {
                "e2e_accuracy_pct": mnn_bf16_free.get("e2e_accuracy_pct"),
                "entity_hallucination_pct": mnn_bf16_free.get("entity_hallucination_pct"),
                "flip_3seed_pairwise_pct": mnn_bf16_free.get("flip_3seed_pairwise_pct"),
            },
            "ar_mnn03b_4bit_free": {
                "e2e_accuracy_pct": mnn_4bit_free.get("e2e_accuracy_pct"),
                "entity_hallucination_pct": mnn_4bit_free.get("entity_hallucination_pct"),
                "flip_3seed_pairwise_pct": mnn_4bit_free.get("flip_3seed_pairwise_pct"),
            },
            "ar_mnn03b_4bit_trie": {
                "e2e_accuracy_pct": mnn_4bit_trie.get("e2e_accuracy_pct"),
                "entity_hallucination_pct": mnn_4bit_trie.get("entity_hallucination_pct"),
                "near_neighbor_share_of_ha_err_pct": mnn_4bit_trie.get("near_neighbor_share_of_ha_err_pct"),
                "flip_3seed_pairwise_pct": mnn_4bit_trie.get("flip_3seed_pairwise_pct"),
            },
            "pointer_mnn03b_bf16": {
                "target_entity_acc_pct": ptr_bf16.get("target_entity_acc_pct"),
                "entity_hallucination_pct": ptr_bf16.get("entity_hallucination_pct"),
                "near_neighbor_errors": ptr_bf16.get("near_neighbor_errors"),
                "flip_3seed_pairwise_pct": ptr_bf16.get("flip_3seed_pairwise_pct"),
            },
            "pointer_mnn03b_4bit": {
                "target_entity_acc_pct": ptr_4bit.get("target_entity_acc_pct"),
                "entity_hallucination_pct": ptr_4bit.get("entity_hallucination_pct"),
                "near_neighbor_errors": ptr_4bit.get("near_neighbor_errors"),
                "flip_3seed_pairwise_pct": ptr_4bit.get("flip_3seed_pairwise_pct"),
            },
        },
        "near_neighbor_and_permutation_diagnosis": {
            "qwen3_06b_4bit_free": {
                "e2e_accuracy_pct": qwen_4bit_free.get("e2e_accuracy_pct"),
                "entity_hallucination_pct": qwen_4bit_free.get("entity_hallucination_pct"),
                "near_neighbor_share_of_ha_err_pct": qwen_4bit_free.get("near_neighbor_share_of_ha_err_pct"),
                "flip_3seed_pairwise_pct": qwen_4bit_free.get("flip_3seed_pairwise_pct"),
                "flip_3seed_any_pct": qwen_4bit_free.get("flip_3seed_any_pct"),
            },
            "qwen3_06b_4bit_trie": {
                "e2e_accuracy_pct": qwen_4bit_trie.get("e2e_accuracy_pct"),
                "entity_hallucination_pct": qwen_4bit_trie.get("entity_hallucination_pct"),
                "near_neighbor_share_of_ha_err_pct": qwen_4bit_trie.get("near_neighbor_share_of_ha_err_pct"),
                "near_neighbor_count": qwen_4bit_trie.get("near_neighbor_count"),
                "flip_3seed_pairwise_pct": qwen_4bit_trie.get("flip_3seed_pairwise_pct"),
                "flip_3seed_any_pct": qwen_4bit_trie.get("flip_3seed_any_pct"),
            },
            "pointer_mnn03b_bf16_flip_pairwise_pct": ptr_bf16.get("flip_3seed_pairwise_pct"),
            "pointer_mnn03b_4bit_flip_pairwise_pct": ptr_4bit.get("flip_3seed_pairwise_pct"),
            "position_bias_table": pos_rows,
        },
    }


def _parse_dual_slash_cell(cell: str) -> Tuple[str, Optional[str]]:
    """Split cells formatted like `114/120 (95.00%) / 118/120 (98.33%)` into (raw, fixed)."""
    clean = _strip_md(cell)
    parts = [p.strip() for p in re.split(r"\s+/\s+", clean) if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[1]
    return clean, None


def _parse_pct_and_frac(
    segment: str,
    num_key: str = "correct",
    den_key: str = "total",
) -> Dict[str, Any]:
    frac = _extract_fraction(segment)
    pct_m = re.search(r"(\d+(?:\.\d+)?)%", segment)
    return {
        num_key: frac[0] if frac else None,
        den_key: frac[1] if frac else None,
        "pct": float(pct_m.group(1)) if pct_m else (
            round(100.0 * frac[0] / frac[1], 2) if frac and frac[1] > 0 else None
        ),
    }


def _parse_calib_quad(segment: str) -> Dict[str, Optional[float]]:
    nums = _extract_all_floats(segment)
    return {
        "brier": nums[0] if len(nums) >= 1 else None,
        "ece": nums[1] if len(nums) >= 2 else None,
        "coverage_at_5pct_error_pct": nums[2] if len(nums) >= 3 else None,
        "confident_error_rate_09_all_pct": nums[3] if len(nums) >= 4 else None,
    }


def parse_round3_report(report_path: Path) -> Dict[str, Any]:
    """Parse eval_120 (10-tool) BF16 vs PTQ 4-bit vs Self-OPD QAT 4-bit aggregates."""
    text = report_path.read_text(encoding="utf-8")
    tables = _parse_md_tables(text)

    variants: Dict[str, Dict[str, Any]] = {
        "bf16": {},
        "ptq_4bit": {},
        "qat_4bit": {},
    }
    calibration: Dict[str, Dict[str, Any]] = {}

    for tbl in tables:
        if len(tbl) < 2:
            continue
        header = [_strip_md(c) for c in tbl[0]]
        h_joined = " | ".join(header)

        # Table 3.1: Accuracy & breakdown
        if "colab_bf16" in h_joined and "colab_qat_4bit" in h_joined and "维度" in h_joined:
            for row in tbl[1:]:
                if len(row) < 4:
                    continue
                metric = _strip_md(row[0])
                cols = {"bf16": row[1], "ptq_4bit": row[2], "qat_4bit": row[3]}
                for vkey, cell in cols.items():
                    if "磁盘体积" in metric:
                        nums = _extract_all_floats(_strip_md(cell))
                        variants[vkey]["disk_mb"] = nums[0] if len(nums) >= 1 else None
                        variants[vkey]["heads_mb"] = nums[1] if len(nums) >= 2 else None
                    elif "120 题 E2E 总分" in metric:
                        raw_s, fixed_s = _parse_dual_slash_cell(cell)
                        variants[vkey]["e2e_raw"] = _parse_pct_and_frac(raw_s)
                        if fixed_s:
                            variants[vkey]["e2e_decoder_fixed"] = _parse_pct_and_frac(fixed_s)
                    elif "120 题实体精确匹配" in metric:
                        variants[vkey]["entity_exact"] = _parse_pct_and_frac(_strip_md(cell))
                    elif "Real40" in metric:
                        raw_s, fixed_s = _parse_dual_slash_cell(cell)
                        variants[vkey]["real40_raw"] = _parse_pct_and_frac(raw_s)
                        if fixed_s:
                            variants[vkey]["real40_decoder_fixed"] = _parse_pct_and_frac(fixed_s)
                    elif "实体幻觉率" in metric:
                        variants[vkey]["entity_hallucination_pct"] = _extract_first_float(_strip_md(cell))
                    elif "Stage 2 幻觉" in metric:
                        raw_s, fixed_s = _parse_dual_slash_cell(cell)
                        variants[vkey]["stage2_error_raw"] = _parse_pct_and_frac(
                            raw_s, num_key="errors", den_key="evaluated"
                        )
                        if fixed_s:
                            variants[vkey]["stage2_error_decoder_fixed"] = _parse_pct_and_frac(
                                fixed_s, num_key="errors", den_key="evaluated"
                            )

        # Table 3.2: Calibration
        elif "校准前" in h_joined and "校准后" in h_joined:
            for row in tbl[1:]:
                if len(row) < 3:
                    continue
                label = _strip_md(row[0])
                before_cell = _strip_md(row[1])
                after_cell = _strip_md(row[2])
                if "修后:" in after_cell:
                    parts = after_cell.split("修后:", 1)
                    calibration[label] = {
                        "after_valid_T_raw": _parse_calib_quad(parts[0]),
                        "after_valid_T_decoder_fixed": _parse_calib_quad(parts[1]),
                    }
                else:
                    calibration[label] = {
                        "before_T1": _parse_calib_quad(before_cell),
                        "after_valid_T": _parse_calib_quad(after_cell),
                    }

        # Table 3.3: Position bias, RSS, Latency
        elif "colab_bf16" in h_joined and "colab_qat_4bit" in h_joined and "指标" in h_joined:
            for row in tbl[1:]:
                if len(row) < 4:
                    continue
                metric = _strip_md(row[0])
                cols = {"bf16": _strip_md(row[1]), "ptq_4bit": _strip_md(row[2]), "qat_4bit": _strip_md(row[3])}
                for vkey, cell in cols.items():
                    if "Entity 3-Seed" in metric:
                        nums = _extract_all_floats(cell)
                        variants[vkey]["entity_3seed_pairwise_flip_pct"] = nums[0] if len(nums) >= 1 else None
                        variants[vkey]["entity_3seed_any_flip_pct"] = nums[1] if len(nums) >= 2 else None
                    elif "E2E 3-Seed" in metric:
                        nums = _extract_all_floats(cell)
                        variants[vkey]["e2e_3seed_pairwise_flip_pct"] = nums[0] if len(nums) >= 1 else None
                        variants[vkey]["e2e_3seed_any_flip_pct"] = nums[1] if len(nums) >= 2 else None
                    elif "峰值 RSS" in metric:
                        variants[vkey]["peak_rss_mb"] = _extract_first_float(cell)
                    elif "Cold Prefill E2E" in metric:
                        nums = _extract_all_floats(cell)
                        variants[vkey]["cold_e2e_p50_ms"] = nums[0] if len(nums) >= 1 else None
                        variants[vkey]["cold_e2e_p95_ms"] = nums[1] if len(nums) >= 2 and "—" not in cell else None
                    elif "Warm Prefix Cache E2E" in metric:
                        nums = _extract_all_floats(cell)
                        variants[vkey]["warm_e2e_p50_ms"] = nums[0] if len(nums) >= 1 else None
                        variants[vkey]["warm_e2e_p95_ms"] = nums[1] if len(nums) >= 2 and "—" not in cell else None

    return {
        "source_report": report_path.name,
        "status": "final",
        "protocol": {
            "eval_split": "eval_120 (60 unseen virtual, 40 anonymized real-home, 20 adversarial)",
            "calibration_split": "valid_v2 (480 cases, 40 disjoint virtual homes)",
            "num_tools": 10,
            "backbone": "MNN-Pocket-0.3B (Qwen3ForCausalLM, 303M, 64K vocab)",
            "external_heads_fp32_mb": 2.04,
            "zero_leakage": True,
        },
        "variants": variants,
        "calibration_eval120": calibration,
    }


def _extract_v3_variant_aggregate(eval_json_path: Path, rss_json_path: Optional[Path] = None) -> Dict[str, Any]:
    """Extract strictly anonymized aggregate metrics from a v3 eval_500 JSON (and optional RSS JSON)."""
    raw = json.loads(eval_json_path.read_text(encoding="utf-8"))
    ev500 = raw.get("eval_500", {})

    modules_agg: Dict[str, Dict[str, Any]] = {}
    for mname, mvals in (ev500.get("modules") or {}).items():
        tot = int(mvals.get("total", 0))
        cor = int(mvals.get("correct", 0))
        modules_agg[mname] = {
            "total": tot,
            "correct": cor,
            "accuracy_pct": round(100.0 * cor / max(tot, 1), 2),
            "slot_exact": mvals.get("slot_exact"),
            "hallucinated": mvals.get("hallucinated"),
        }

    cal = ev500.get("calibration") or {}
    cal_summary: Dict[str, Any] = {
        "fit_partition": cal.get("fit_partition"),
        "fitted_params": cal.get("fitted_params"),
        "route_after_valid_T": (cal.get("route") or {}).get("after_valid_T"),
        "tool_after_valid_T": (cal.get("tool") or {}).get("after_valid_T"),
        "e2e_joint_before_T1": (cal.get("e2e_joint") or {}).get("before_T1"),
        "e2e_joint_after_valid_T": (cal.get("e2e_joint") or {}).get("after_valid_T"),
    }

    agg: Dict[str, Any] = {
        "source_file": eval_json_path.name,
        "schema_version": raw.get("schema_version"),
        "head_rms_norm": raw.get("head_rms_norm"),
        "use_pinyin_channel": raw.get("use_pinyin_channel"),
        "torch_imported": raw.get("torch_imported"),
        "disk_mb": raw.get("disk_mb"),
        "load_s": raw.get("load_s"),
        "eval_peak_mlx_mb": raw.get("peak_mlx_mb"),
        "eval_peak_rss_mb": raw.get("peak_rss_mb"),
        "eval_500": {
            "total": ev500.get("total"),
            "correct": ev500.get("correct"),
            "e2e_accuracy_pct": ev500.get("e2e_accuracy_pct"),
            "modules": modules_agg,
            "calibration": cal_summary,
            "position_bias_m9": ev500.get("position_bias_m9"),
            "latency_real_home": ev500.get("latency_real_home"),
        },
        "eval_120_longitudinal": raw.get("eval_120_longitudinal"),
        "redlines_summary": {
            k: {rk: rv for rk, rv in v.items() if rk != "details"}
            for k, v in (raw.get("redlines_V3_1_to_V3_7") or {}).items()
            if isinstance(v, dict)
        },
        "all_redlines_passed": raw.get("all_redlines_passed"),
    }

    if rss_json_path is not None and rss_json_path.exists():
        rss_raw = json.loads(rss_json_path.read_text(encoding="utf-8"))
        agg["standalone_rss_benchmark"] = {
            "source_file": rss_json_path.name,
            "torch_imported": rss_raw.get("torch_imported"),
            "disk_total_mb": rss_raw.get("disk_total_mb"),
            "heads_safetensors_mb": rss_raw.get("heads_safetensors_mb"),
            "rss_after_load_mb": rss_raw.get("rss_after_load_mb"),
            "peak_rss_mb": rss_raw.get("peak_rss_mb"),
            "peak_mlx_mb": rss_raw.get("peak_mlx_mb"),
            "ram_4gb_headroom_mb": rss_raw.get("ram_4gb_headroom_mb"),
            "cached_prefix_tokens": rss_raw.get("cached_prefix_tokens"),
            "latency_ms": rss_raw.get("latency_ms"),
        }

    return agg


def _infer_v3_eval_dir_and_prefix(vesta_root: Path, version_tag: str) -> Tuple[Optional[Path], str]:
    """Map e.g. `v3.8_clean` -> (`<vesta_root>/build/v3_8/eval`, `v3_8_clean`)."""
    norm_prefix = version_tag.replace(".", "_")
    m = re.match(r"^(v\d+)[._](\d+)", version_tag)
    if m:
        short_dir = f"{m.group(1)}_{m.group(2)}"
        cand = vesta_root / "build" / short_dir / "eval"
        if cand.is_dir():
            return cand, norm_prefix
    cand2 = vesta_root / "build" / norm_prefix / "eval"
    if cand2.is_dir():
        return cand2, norm_prefix
    return None, norm_prefix


def parse_v3_suite(
    eval_dir: Path,
    version_tag: str,
    status: str,
    prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Parse aggregate v3 (eval_500, 17-tool) JSONs for a given version tag."""
    pref = prefix or version_tag.replace(".", "_")
    variant_specs = (
        ("fused_bf16", f"{pref}_fused_bf16_eval500.json", None),
        ("ptq_4bit", f"{pref}_ptq_4bit_eval500.json", f"{pref}_ptq_4bit_rss.json"),
        ("qat_4bit", f"{pref}_qat_4bit_eval500.json", f"{pref}_qat_4bit_rss.json"),
        ("qat_4bit_policy", f"{pref}_qat_4bit_policy_eval500.json", f"{pref}_qat_4bit_policy_rss.json"),
    )

    variants: Dict[str, Any] = {}
    for vkey, eval_fname, rss_fname in variant_specs:
        ep = eval_dir / eval_fname
        if ep.exists():
            rp = (eval_dir / rss_fname) if rss_fname else None
            variants[vkey] = _extract_v3_variant_aggregate(ep, rp)

    if not variants:
        raise FileNotFoundError(f"No {pref}_*_eval500.json aggregate files found under {eval_dir}")

    return {
        "version_tag": version_tag,
        "status": status,
        "status_note": (
            "Provisional snapshot; vesta-edge-brain will run ~2 additional refinement rounds. "
            "Refresh cleanly via `python -m ptrslot.benchmarks.home_control_readonly --version-tag <ver> --status final`."
            if status == "provisional"
            else "Frozen final aggregate snapshot imported read-only from vesta-edge-brain."
        ),
        "protocol": {
            "eval_split": "eval_500 (10 commercial modules M1-M10, anonymized aggregate scores only)",
            "num_tools": 17,
            "num_domains": 12,
            "backbone": "MNN-Pocket-0.3B (Qwen3ForCausalLM, 303M, 64K vocab)",
            "external_heads_fp32_mb": 2.042,
            "zero_leakage": True,
        },
        "variants": variants,
    }


def assert_no_private_leak(payload: Dict[str, Any]) -> None:
    """Hard-assert that serialized summary contains zero private household entity IDs or personal paths."""
    serialized = json.dumps(payload, ensure_ascii=False)
    if _PERSONAL_PATH_RE.search(serialized):
        raise ValueError("Privacy guard failed: serialized summary contains a personal user home path")
    if _PRIVATE_EID_RE.search(serialized):
        raise ValueError("Privacy guard failed: serialized summary contains a private household entity_id")
    if "real_ha_entities" in serialized:
        raise ValueError("Privacy guard failed: serialized summary references raw real_ha_entities")


def build_benchmark1_summary(
    vesta_root: Path,
    version_tag: str = "v3.8_clean",
    status: str = "provisional",
    v3_eval_dir: Optional[Path] = None,
    v3_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Read-only aggregate builder for Benchmark #1 (Home-Control)."""
    vesta_root = Path(vesta_root)
    r2_path = vesta_root / "docs" / "reports" / "round2-mnn03b-kev-trie-2026-12-14.md"
    r3_path = vesta_root / "docs" / "reports" / "round3-colab-cuda-2026-12-14.md"

    if not r2_path.exists():
        raise FileNotFoundError(f"Diagnosis report not found: {r2_path}")
    if not r3_path.exists():
        raise FileNotFoundError(f"eval_120 report not found: {r3_path}")

    resolved_eval_dir = v3_eval_dir
    resolved_prefix = v3_prefix
    if resolved_eval_dir is None:
        inferred_dir, inferred_prefix = _infer_v3_eval_dir_and_prefix(vesta_root, version_tag)
        resolved_eval_dir = inferred_dir
        resolved_prefix = resolved_prefix or inferred_prefix
    if resolved_eval_dir is None or not resolved_eval_dir.is_dir():
        raise FileNotFoundError(
            f"Could not locate v3 eval directory for version_tag={version_tag!r} under {vesta_root}"
        )

    summary: Dict[str, Any] = {
        "benchmark": "benchmark1_home_control",
        "import_mode": "read_only_aggregate",
        "privacy_guarantee": (
            "Strictly anonymized aggregate metrics only. Zero private household entity IDs, "
            "zero raw user utterances, and zero raw evaluation records are copied from vesta-edge-brain."
        ),
        "round2_empirical_diagnosis": parse_round2_report(r2_path),
        "round3_eval120_10tool": parse_round3_report(r3_path),
        "v3_commercial_eval500_17tool": parse_v3_suite(
            eval_dir=resolved_eval_dir,
            version_tag=version_tag,
            status=status,
            prefix=resolved_prefix,
        ),
    }

    assert_no_private_leak(summary)
    return summary


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Import strictly read-only aggregate metrics for Benchmark #1 (Home-Control)."
    )
    ap.add_argument(
        "--vesta-root",
        type=Path,
        default=DEFAULT_VESTA_ROOT,
        help="Read-only path to vesta-edge-brain checkout.",
    )
    ap.add_argument(
        "--version-tag",
        default="v3.8_clean",
        help="Version tag for the v3 eval_500 17-tool suite (e.g. v3.8_clean, v3.10).",
    )
    ap.add_argument(
        "--status",
        choices=("provisional", "final"),
        default="provisional",
        help="Snapshot status for the v3 suite (default: provisional).",
    )
    ap.add_argument(
        "--v3-eval-dir",
        type=Path,
        default=None,
        help="Optional explicit directory containing <prefix>_*_eval500.json files.",
    )
    ap.add_argument(
        "--v3-prefix",
        default=None,
        help="Optional filename prefix override inside --v3-eval-dir (defaults to version_tag with '.' -> '_').",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output JSON path (default: experiments/benchmark1_home_control/baseline_summary.json).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    summary = build_benchmark1_summary(
        vesta_root=args.vesta_root,
        version_tag=args.version_tag,
        status=args.status,
        v3_eval_dir=args.v3_eval_dir,
        v3_prefix=args.v3_prefix,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Imported Benchmark #1 aggregate summary -> {args.out} "
        f"(v3={args.version_tag}, status={args.status}, privacy_check=PASS)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
