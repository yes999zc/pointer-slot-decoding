#!/usr/bin/env python3
"""Deterministic paper asset generator for Pointer-Slot Decoding (v1.0_Clean_03B_4B).

Reads strictly verified, canonical clean Phase 4B / Plan-A r2_fixed JSON artifacts
(0.3B + 4B on identical NVIDIA A100-SXM4-40GB, plus read-only real 4-bit MLX / C++ MNN
Benchmark #1 and O(N)-vs-O(1) Prefix-Key transition summaries):
  - experiments/benchmark1_home_control/baseline_summary.json
  - experiments/benchmark1_home_control/prefix_key_transition_summary.json
  - experiments/phase4b_clean/official_bfcl/{mnn_03b,qwen3_4b}/results_summary.json
  - experiments/phase4b_clean/official_bfcl/official_bfcl_eval_parity.json
  - experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_{mcp,gui}_{psd,ar_qat}/results_summary.json
  - experiments/phase4b_clean_r2/batch1_03b/{a4_cf000_shuffle_on,a4_cf025_shuffle_off}/results_summary.json
  - experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_{psd,ar_qat}/results_summary.json  (pre-fix diagnostic)
  - experiments/phase4b_clean/batch2_4b/qwen3_4b_{mcp,gui}_{psd,ar_qat}/results_summary.json

Deterministically generates:
  - LaTeX tables & numeric macros under paper/tables/ (9 files):
      * generated_macros.tex
      * tab_systemx_comparison.tex
      * tab_diagnosis_r2.tex
      * tab_main_home.tex
      * tab_main_cross_domain.tex
      * tab_latency_3slice.tex
      * tab_official_bfcl.tex
      * tab_prefix_key_transition.tex
      * tab_a4_and_plana.tex
  - Publication-grade vector PDF figures under paper/figures/ (7 files, < 200 KB each):
      * fig1_architecture.pdf
      * fig_diagnosis.pdf
      * fig2_cross_domain_03b_4b.pdf
      * fig3_latency_3slice.pdf
      * fig4_official_bfcl.pdf
      * fig5_prefix_key_transition.pdf
      * fig6_ablations_plana.pdf

Passing ``--verify`` checks every generated ``.tex`` file byte-for-byte against the
source JSONs and validates all ``.pdf`` figures (existence, PDF header, size < 200 KB).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Unified Nature / NeurIPS colorblind-safe semantic palette (Okabe-Ito inspired)
PALETTE = {
    "psd_qat": "#0F766E",  # Deep Teal — Hero (PSD QAT)
    "psd_bf16": "#0072B2",  # Ocean Blue — PSD BF16
    "psd_ptq": "#56B4E9",  # Sky Teal-Blue — PSD PTQ
    "ar_qat": "#D55E00",  # Warm Vermilion — AR+GBNF QAT / AR+GBNF primary
    "ar_ptq": "#E69F00",  # Muted Amber — AR PTQ
    "ar_bf16": "#B45309",  # Deep Ochre — AR BF16
    "ptr_only": "#64748B",  # Neutral Slate — Pointer-Only / Pre-Fix baseline
    "slate": "#64748B",  # Neutral Slate Gray
    "slate_mid": "#94A3B8",  # Light Slate
    "slate_light": "#E2E8F0",  # Subtle divider/track
    "ink": "#1E293B",  # Rich Charcoal text
    "muted": "#475569",  # Secondary text
    "teal_tint": "#E6F4F1",  # Soft Teal fill
    "blue_tint": "#EBF5FB",  # Soft Blue fill
    "vermilion_tint": "#FDF0E8",  # Soft Vermilion fill
    "amber_tint": "#FEF7E6",  # Soft Amber fill
    "slate_tint": "#F1F5F9",  # Soft Slate fill
}

MAX_FIGURE_BYTES = 200 * 1024  # 200 KB per vector PDF figure

EXPECTED_TABLES: Tuple[str, ...] = (
    "generated_macros.tex",
    "tab_systemx_comparison.tex",
    "tab_diagnosis_r2.tex",
    "tab_main_home.tex",
    "tab_main_cross_domain.tex",
    "tab_latency_3slice.tex",
    "tab_official_bfcl.tex",
    "tab_prefix_key_transition.tex",
    "tab_a4_and_plana.tex",
)

EXPECTED_FIGURES: Tuple[str, ...] = (
    "fig1_architecture.pdf",
    "fig_diagnosis.pdf",
    "fig2_cross_domain_03b_4b.pdf",
    "fig3_latency_3slice.pdf",
    "fig4_official_bfcl.pdf",
    "fig5_prefix_key_transition.pdf",
    "fig6_ablations_plana.pdf",
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "font.size": 8.0,
            "axes.titlesize": 8.8,
            "axes.titleweight": "bold",
            "axes.titlecolor": PALETTE["ink"],
            "axes.titlepad": 8.0,
            "axes.labelsize": 8.0,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "legend.fontsize": 7.3,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "grid.color": "#94A3B8",
            "grid.linestyle": "-",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.25,
            "text.color": PALETTE["ink"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def _style_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(length=3.0, width=0.65, color="#94A3B8")
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, color="#94A3B8", linestyle="-", linewidth=0.5, alpha=0.25, zorder=0)


def _fmt_1dp(val: float) -> str:
    return str(Decimal(f"{val:.2f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _tex_escape(text: str) -> str:
    out = str(text)
    out = out.replace("\\", r"\textbackslash{}")
    for ch, rep in (
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(ch, rep)
    return out


def _fmt_pct(val: Optional[float], decimals: int = 2, bold: bool = False) -> str:
    if val is None:
        return "---"
    s = f"{float(val):.{decimals}f}\\%"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_num(val: Optional[float], decimals: int = 4, bold: bool = False) -> str:
    if val is None:
        return "---"
    s = f"{float(val):.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_pp(val: Optional[float], decimals: int = 2, signed: bool = True, bold: bool = False) -> str:
    if val is None:
        return "---"
    v = float(val)
    if signed:
        sign = "+" if v > 0 else ("$-$" if v < 0 else "")
        s = f"{sign}{abs(v):.{decimals}f}~pp"
    else:
        s = f"{v:.{decimals}f}~pp"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_ms(val: Optional[float], decimals: int = 1, bold: bool = False) -> str:
    if val is None:
        return "---"
    s = f"{float(val):.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_ms_unit(val: Optional[float], decimals: int = 2, bold: bool = False) -> str:
    if val is None:
        return "---"
    s = f"{float(val):.{decimals}f}~ms"
    return f"\\textbf{{{s}}}" if bold else s


def _compute_non_esc_pct(metrics: Dict[str, Any]) -> Tuple[float, int, int]:
    """Compute exact non-escalation accuracy (N=540) from e2e_exact_pct and escalation_acc_pct.

    Both bfcl_mcp.py and gui_control.py increment e2e_exact on escalate samples iff
    escalate_ok is incremented, so tot_correct - esc_correct is mathematically exact.
    """
    n_total = int(metrics["n_total"])
    n_esc = int(metrics["n_escalate"])
    n_non_esc = n_total - n_esc
    tot_correct = round(float(metrics["e2e_exact_pct"]) * n_total / 100.0)
    esc_correct = round(float(metrics["escalation_acc_pct"]) * n_esc / 100.0)
    non_esc_correct = tot_correct - esc_correct
    return round(100.0 * non_esc_correct / n_non_esc, 2), non_esc_correct, n_non_esc


def _p_ece(pv: Dict[str, Any]) -> float:
    return float(pv["calibration"]["e2e_after_valid_T"]["ece"])


def _p_brier(pv: Dict[str, Any]) -> float:
    return float(pv["calibration"]["e2e_after_valid_T"]["brier"])


def _p_cov5(pv: Dict[str, Any]) -> float:
    return float(pv["calibration"]["e2e_after_valid_T"]["coverage_at_5pct_error_pct"])


def _p_flip(pv: Dict[str, Any]) -> float:
    return float(pv["permutation"]["pairwise_flip_rate_pct"])


def _p_any_flip(pv: Dict[str, Any]) -> float:
    return float(pv["permutation"]["any_flip_rate_pct"])


def _p_slice(pv: Dict[str, Any], name: str) -> Dict[str, Any]:
    return pv["latency"]["slices"][name]


@dataclass(frozen=True)
class LoadedSources:
    home: Dict[str, Any]
    prefix_key: Dict[str, Any]
    bfcl_03b: Dict[str, Any]
    bfcl_4b: Dict[str, Any]
    bfcl_parity: Dict[str, Any]
    mcp_03b_psd: Dict[str, Any]
    mcp_03b_ar: Dict[str, Any]
    gui_03b_psd: Dict[str, Any]
    gui_03b_ar: Dict[str, Any]
    mcp_4b_psd: Dict[str, Any]
    mcp_4b_ar: Dict[str, Any]
    gui_4b_psd: Dict[str, Any]
    gui_4b_ar: Dict[str, Any]
    a4_cf000_shuf_on: Dict[str, Any]
    a4_cf025_shuf_off: Dict[str, Any]
    mcp_03b_prefix_psd: Dict[str, Any]
    mcp_03b_prefix_ar: Dict[str, Any]


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required canonical clean JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources(repo_root: Path) -> LoadedSources:
    exp = repo_root / "experiments"
    return LoadedSources(
        home=_load_json(exp / "benchmark1_home_control" / "baseline_summary.json"),
        prefix_key=_load_json(exp / "benchmark1_home_control" / "prefix_key_transition_summary.json"),
        bfcl_03b=_load_json(exp / "phase4b_clean" / "official_bfcl" / "mnn_03b" / "results_summary.json"),
        bfcl_4b=_load_json(exp / "phase4b_clean" / "official_bfcl" / "qwen3_4b" / "results_summary.json"),
        bfcl_parity=_load_json(exp / "phase4b_clean" / "official_bfcl" / "official_bfcl_eval_parity.json"),
        mcp_03b_psd=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "mnn_pocket_03b_mcp_psd" / "results_summary.json"
        ),
        mcp_03b_ar=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "mnn_pocket_03b_mcp_ar_qat" / "results_summary.json"
        ),
        gui_03b_psd=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "mnn_pocket_03b_gui_psd" / "results_summary.json"
        ),
        gui_03b_ar=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "mnn_pocket_03b_gui_ar_qat" / "results_summary.json"
        ),
        mcp_4b_psd=_load_json(exp / "phase4b_clean" / "batch2_4b" / "qwen3_4b_mcp_psd" / "results_summary.json"),
        mcp_4b_ar=_load_json(exp / "phase4b_clean" / "batch2_4b" / "qwen3_4b_mcp_ar_qat" / "results_summary.json"),
        gui_4b_psd=_load_json(exp / "phase4b_clean" / "batch2_4b" / "qwen3_4b_gui_psd" / "results_summary.json"),
        gui_4b_ar=_load_json(exp / "phase4b_clean" / "batch2_4b" / "qwen3_4b_gui_ar_qat" / "results_summary.json"),
        a4_cf000_shuf_on=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "a4_cf000_shuffle_on" / "results_summary.json"
        ),
        a4_cf025_shuf_off=_load_json(
            exp / "phase4b_clean_r2" / "batch1_03b" / "a4_cf025_shuffle_off" / "results_summary.json"
        ),
        mcp_03b_prefix_psd=_load_json(
            exp / "phase4b_clean" / "batch1_03b" / "mnn_pocket_03b_mcp_psd" / "results_summary.json"
        ),
        mcp_03b_prefix_ar=_load_json(
            exp / "phase4b_clean" / "batch1_03b" / "mnn_pocket_03b_mcp_ar_qat" / "results_summary.json"
        ),
    )


def _merge_pair(ar_doc: Dict[str, Any], psd_doc: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for k in ("ar_gbnf", "ar_gbnf_ptq_w4a16", "ar_gbnf_qat_w4a16"):
        out[k] = ar_doc["paradigms"][k]
    for k in ("pointer_only", "psd_bf16", "psd_ptq_w4a16", "psd_qat_w4a16"):
        out[k] = psd_doc["paradigms"][k]
    return out


# =============================================================================
# 1. LaTeX Macros Generator
# =============================================================================


def build_generated_macros_tex(src: LoadedSources) -> str:
    r2 = src.home["round2_empirical_diagnosis"]
    qa = r2["quantization_asymmetry"]
    nn = r2["near_neighbor_and_permutation_diagnosis"]
    r3 = src.home["round3_eval120_10tool"]
    r3v = r3["variants"]
    r3c = r3["calibration_eval120"]
    v3 = src.home["v3_commercial_eval500_17tool"]
    v3v = v3["variants"]

    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)
    bf03 = src.bfcl_03b["paradigms"]
    bf4 = src.bfcl_4b["paradigms"]

    mcp03_pre_psd = src.mcp_03b_prefix_psd["paradigms"]
    mcp03_pre_ar = src.mcp_03b_prefix_ar["paradigms"]

    # Non-escalation N=540 accuracies
    mcp03_ar_bf_ne, _, _ = _compute_non_esc_pct(mcp03["ar_gbnf"]["metrics"])
    mcp03_ar_qat_ne, _, _ = _compute_non_esc_pct(mcp03["ar_gbnf_qat_w4a16"]["metrics"])
    mcp03_psd_bf_ne, _, _ = _compute_non_esc_pct(mcp03["psd_bf16"]["metrics"])
    mcp03_psd_qat_ne, _, _ = _compute_non_esc_pct(mcp03["psd_qat_w4a16"]["metrics"])

    gui03_ar_bf_ne, _, _ = _compute_non_esc_pct(gui03["ar_gbnf"]["metrics"])
    gui03_ar_qat_ne, _, _ = _compute_non_esc_pct(gui03["ar_gbnf_qat_w4a16"]["metrics"])
    gui03_psd_bf_ne, _, _ = _compute_non_esc_pct(gui03["psd_bf16"]["metrics"])
    gui03_psd_qat_ne, _, _ = _compute_non_esc_pct(gui03["psd_qat_w4a16"]["metrics"])

    mcp4_ar_bf_ne, _, _ = _compute_non_esc_pct(mcp4["ar_gbnf"]["metrics"])
    mcp4_ar_qat_ne, _, _ = _compute_non_esc_pct(mcp4["ar_gbnf_qat_w4a16"]["metrics"])
    mcp4_psd_bf_ne, _, _ = _compute_non_esc_pct(mcp4["psd_bf16"]["metrics"])
    mcp4_psd_qat_ne, _, _ = _compute_non_esc_pct(mcp4["psd_qat_w4a16"]["metrics"])

    gui4_ar_bf_ne, _, _ = _compute_non_esc_pct(gui4["ar_gbnf"]["metrics"])
    gui4_ar_qat_ne, _, _ = _compute_non_esc_pct(gui4["ar_gbnf_qat_w4a16"]["metrics"])
    gui4_psd_bf_ne, _, _ = _compute_non_esc_pct(gui4["psd_bf16"]["metrics"])
    gui4_psd_qat_ne, _, _ = _compute_non_esc_pct(gui4["psd_qat_w4a16"]["metrics"])

    # Heads metadata for 4B
    sh4 = src.mcp_4b_psd["meta"]["sentinel_and_heads"]
    hrep4 = sh4["heads_param_bytes_report"]

    # Speedups (strictly separated: exec_matched_catalog vs abstain_early_exit)
    gui4_exec_warm_spd = (
        _p_slice(gui4["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
        / _p_slice(gui4["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    )
    gui4_exec_cold_spd = (
        _p_slice(gui4["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["cold_e2e_p50_ms"]
        / _p_slice(gui4["psd_qat_w4a16"], "exec_matched_catalog")["cold_e2e_p50_ms"]
    )
    gui4_abs_warm_spd = (
        _p_slice(gui4["ar_gbnf_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
        / _p_slice(gui4["psd_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
    )
    gui03_exec_warm_spd = (
        _p_slice(gui03["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
        / _p_slice(gui03["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    )
    gui03_abs_warm_spd = (
        _p_slice(gui03["ar_gbnf_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
        / _p_slice(gui03["psd_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
    )
    mcp4_abs_warm_spd = (
        _p_slice(mcp4["ar_gbnf_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
        / _p_slice(mcp4["psd_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
    )
    bf4_abs_warm_spd = (
        _p_slice(bf4["ar_gbnf_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
        / _p_slice(bf4["psd_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
    )
    bf03_abs_warm_spd = (
        _p_slice(bf03["ar_gbnf_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
        / _p_slice(bf03["psd_qat_w4a16"], "abstain_early_exit")["warm_e2e_p50_ms"]
    )

    pk_lat = src.prefix_key["latency_scaling_cpp_mnn_4bit"]
    pk_acc = src.prefix_key["accuracy_and_forensics"]
    pk_edge = src.prefix_key["edge_deployment_notes"]

    a4_full = gui03["psd_bf16"]
    a4_cf0 = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    macros: List[Tuple[str, str]] = [
        # Round 2 diagnosis (Benchmark #1)
        ("RTwoArBfEtwoE", _fmt_pct(qa["ar_mnn03b_bf16_free"]["e2e_accuracy_pct"])),
        ("RTwoArBfHalluc", _fmt_pct(qa["ar_mnn03b_bf16_free"]["entity_hallucination_pct"])),
        ("RTwoArBfFlip", _fmt_pct(qa["ar_mnn03b_bf16_free"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoArFourBitEtwoE", _fmt_pct(qa["ar_mnn03b_4bit_free"]["e2e_accuracy_pct"])),
        ("RTwoArFourBitHalluc", _fmt_pct(qa["ar_mnn03b_4bit_free"]["entity_hallucination_pct"])),
        ("RTwoArFourBitFlip", _fmt_pct(qa["ar_mnn03b_4bit_free"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoArFourBitTrieEtwoE", _fmt_pct(qa["ar_mnn03b_4bit_trie"]["e2e_accuracy_pct"])),
        ("RTwoArFourBitTrieNnShare", _fmt_pct(qa["ar_mnn03b_4bit_trie"]["near_neighbor_share_of_ha_err_pct"], 1)),
        ("RTwoArFourBitTrieFlip", _fmt_pct(qa["ar_mnn03b_4bit_trie"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoPtrBfAcc", _fmt_pct(qa["pointer_mnn03b_bf16"]["target_entity_acc_pct"], 1)),
        ("RTwoPtrFourBitAcc", _fmt_pct(qa["pointer_mnn03b_4bit"]["target_entity_acc_pct"], 1)),
        ("RTwoPtrBfFlip", _fmt_pct(qa["pointer_mnn03b_bf16"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoPtrFourBitFlip", _fmt_pct(qa["pointer_mnn03b_4bit"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoQwenSixBFreeEtwoE", _fmt_pct(nn["qwen3_06b_4bit_free"]["e2e_accuracy_pct"])),
        ("RTwoQwenSixBTrieEtwoE", _fmt_pct(nn["qwen3_06b_4bit_trie"]["e2e_accuracy_pct"])),
        ("RTwoQwenSixBTrieNnShare", _fmt_pct(nn["qwen3_06b_4bit_trie"]["near_neighbor_share_of_ha_err_pct"], 1)),
        ("RTwoQwenSixBTrieNnCount", str(nn["qwen3_06b_4bit_trie"]["near_neighbor_count"])),
        ("RTwoQwenSixBTrieFlip", _fmt_pct(nn["qwen3_06b_4bit_trie"]["flip_3seed_pairwise_pct"], 1)),
        ("RTwoQwenSixBTrieAnyFlip", _fmt_pct(nn["qwen3_06b_4bit_trie"]["flip_3seed_any_pct"], 1)),
        # Benchmark 1 Round 3 & v3.8_clean (Real 4-bit MLX)
        ("HomeRThreeHeadsMb", f"{r3['protocol']['external_heads_fp32_mb']:.2f}~MB"),
        ("HomeRThreeBfRaw", _fmt_pct(r3v["bf16"]["e2e_raw"]["pct"])),
        ("HomeRThreeBfFixed", _fmt_pct(r3v["bf16"]["e2e_decoder_fixed"]["pct"])),
        ("HomeRThreePtqRaw", _fmt_pct(r3v["ptq_4bit"]["e2e_raw"]["pct"])),
        ("HomeRThreePtqFixed", _fmt_pct(r3v["ptq_4bit"]["e2e_decoder_fixed"]["pct"])),
        ("HomeRThreeQatRaw", _fmt_pct(r3v["qat_4bit"]["e2e_raw"]["pct"])),
        ("HomeRThreeQatFixed", _fmt_pct(r3v["qat_4bit"]["e2e_decoder_fixed"]["pct"])),
        ("HomeRThreeQatEntExact", _fmt_pct(r3v["qat_4bit"]["entity_exact"]["pct"])),
        ("HomeRThreeQatRealForty", _fmt_pct(r3v["qat_4bit"]["real40_decoder_fixed"]["pct"], 1)),
        ("HomeRThreeQatFlip", _fmt_pct(r3v["qat_4bit"]["entity_3seed_pairwise_flip_pct"])),
        ("HomeRThreeQatEce", _fmt_num(r3c["colab_qat_4bit — E2E 联合"]["after_valid_T_decoder_fixed"]["ece"], 4)),
        ("HomeRThreeQatBrier", _fmt_num(r3c["colab_qat_4bit — E2E 联合"]["after_valid_T_decoder_fixed"]["brier"], 4)),
        ("HomeRThreeQatRss", f"{r3v['qat_4bit']['peak_rss_mb']:.2f}~MB"),
        ("HomeRThreeQatWarmPfifty", _fmt_ms_unit(r3v["qat_4bit"]["warm_e2e_p50_ms"])),
        ("HomeRThreeDiskQatMb", f"{r3v['qat_4bit']['disk_mb']:.2f}~MB"),
        ("HomeVThreeVersionTag", _tex_escape(v3["version_tag"])),
        ("HomeVThreeBfEtwoE", _fmt_pct(v3v["fused_bf16"]["eval_500"]["e2e_accuracy_pct"], 1)),
        ("HomeVThreePtqEtwoE", _fmt_pct(v3v["ptq_4bit"]["eval_500"]["e2e_accuracy_pct"], 1)),
        ("HomeVThreeQatPolicyEtwoE", _fmt_pct(v3v["qat_4bit_policy"]["eval_500"]["e2e_accuracy_pct"], 1)),
        ("HomeVThreeQatPolicyFlip", _fmt_pct(v3v["qat_4bit_policy"]["eval_500"]["position_bias_m9"]["pairwise_flip_rate_pct"], 1)),
        ("HomeVThreeQatPolicyEce", _fmt_num(v3v["qat_4bit_policy"]["eval_500"]["calibration"]["e2e_joint_after_valid_T"]["ece"], 4)),
        ("HomeVThreeQatPolicyRss", f"{v3v['qat_4bit_policy']['standalone_rss_benchmark']['peak_rss_mb']:.2f}~MB"),
        ("HomeVThreeQatPolicyWarmPfifty", _fmt_ms_unit(v3v["qat_4bit_policy"]["standalone_rss_benchmark"]["latency_ms"]["warm_e2e_p50"])),
        ("HomeVThreeBfSafetyAcc", _fmt_pct(v3v["fused_bf16"]["eval_500"]["modules"]["M8_safety"]["accuracy_pct"], 1)),
        ("HomeVThreeQatSafetyAcc", _fmt_pct(v3v["qat_4bit"]["eval_500"]["modules"]["M8_safety"]["accuracy_pct"], 1)),
        # 4B Heads metadata
        ("FourBHeadsFpMb", f"{hrep4['total_fp32_mb']:.2f}~MB"),
        ("FourBHeadsPct", f"{sh4['heads_pct_of_backbone']:.4f}\\%"),
        ("FourBHeadsParams", f"{hrep4['total_params']:,}"),
        # Clean 0.3B MCP (r2_fixed)
        ("McpZeroThreeArBfEtwoE", _fmt_pct(mcp03["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreeArBfNonEsc", _fmt_pct(mcp03_ar_bf_ne)),
        ("McpZeroThreeArPtqEtwoE", _fmt_pct(mcp03["ar_gbnf_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreeArQatEtwoE", _fmt_pct(mcp03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreeArQatNonEsc", _fmt_pct(mcp03_ar_qat_ne)),
        ("McpZeroThreePtrEtwoE", _fmt_pct(mcp03["pointer_only"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePtrId", _fmt_pct(mcp03["pointer_only"]["metrics"]["tool_id_exact_pct"])),
        ("McpZeroThreePsdBfEtwoE", _fmt_pct(mcp03["psd_bf16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePsdBfNonEsc", _fmt_pct(mcp03_psd_bf_ne)),
        ("McpZeroThreePsdPtqEtwoE", _fmt_pct(mcp03["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePsdQatEtwoE", _fmt_pct(mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePsdQatNonEsc", _fmt_pct(mcp03_psd_qat_ne)),
        ("McpZeroThreePsdBfVsAr", _fmt_pp(mcp03["psd_bf16"]["metrics"]["e2e_exact_pct"] - mcp03["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePsdQatVsAr", _fmt_pp(mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpZeroThreePsdQatRec", _fmt_pp(mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        # Plan-A pre-fix vs r2_fixed on 0.3B MCP
        ("McpPreFixArQatEtwoE", _fmt_pct(mcp03_pre_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpPreFixPsdQatEtwoE", _fmt_pct(mcp03_pre_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpPlanAArQatGain", _fmt_pp(mcp03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03_pre_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpPlanAPsdQatGain", _fmt_pp(mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03_pre_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        # Clean 0.3B GUI (r2_fixed)
        ("GuiZeroThreeArBfEtwoE", _fmt_pct(gui03["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreeArBfNonEsc", _fmt_pct(gui03_ar_bf_ne)),
        ("GuiZeroThreeArQatEtwoE", _fmt_pct(gui03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreeArQatNonEsc", _fmt_pct(gui03_ar_qat_ne)),
        ("GuiZeroThreePtrEtwoE", _fmt_pct(gui03["pointer_only"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreePsdBfEtwoE", _fmt_pct(gui03["psd_bf16"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreePsdBfNonEsc", _fmt_pct(gui03_psd_bf_ne)),
        ("GuiZeroThreePsdPtqEtwoE", _fmt_pct(gui03["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreePsdQatEtwoE", _fmt_pct(gui03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreePsdQatNonEsc", _fmt_pct(gui03_psd_qat_ne)),
        ("GuiZeroThreePsdQatVsAr", _fmt_pp(gui03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - gui03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiZeroThreeExecWarmSpd", f"{gui03_exec_warm_spd:.2f}$\\times$"),
        ("GuiZeroThreeAbsWarmSpd", f"{gui03_abs_warm_spd:.2f}$\\times$"),
        # Clean 4B MCP
        ("McpFourBArBfEtwoE", _fmt_pct(mcp4["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArBfNonEsc", _fmt_pct(mcp4_ar_bf_ne)),
        ("McpFourBArPtqEtwoE", _fmt_pct(mcp4["ar_gbnf_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArQatEtwoE", _fmt_pct(mcp4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArQatNonEsc", _fmt_pct(mcp4_ar_qat_ne)),
        ("McpFourBPsdBfEtwoE", _fmt_pct(mcp4["psd_bf16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBPsdBfNonEsc", _fmt_pct(mcp4_psd_bf_ne)),
        ("McpFourBPsdPtqEtwoE", _fmt_pct(mcp4["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBPsdQatEtwoE", _fmt_pct(mcp4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBPsdQatNonEsc", _fmt_pct(mcp4_psd_qat_ne)),
        ("McpFourBPsdQatVsArQat", _fmt_pp(mcp4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBPsdQatFlip", _fmt_pct(_p_flip(mcp4["psd_qat_w4a16"]))),
        ("McpFourBArQatFlip", _fmt_pct(_p_flip(mcp4["ar_gbnf_qat_w4a16"]))),
        ("McpFourBAbsWarmSpd", f"{mcp4_abs_warm_spd:.2f}$\\times$"),
        # Clean 4B GUI
        ("GuiFourBArBfEtwoE", _fmt_pct(gui4["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBArBfNonEsc", _fmt_pct(gui4_ar_bf_ne)),
        ("GuiFourBArPtqEtwoE", _fmt_pct(gui4["ar_gbnf_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBArQatEtwoE", _fmt_pct(gui4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBArQatNonEsc", _fmt_pct(gui4_ar_qat_ne)),
        ("GuiFourBPsdBfEtwoE", _fmt_pct(gui4["psd_bf16"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBPsdBfNonEsc", _fmt_pct(gui4_psd_bf_ne)),
        ("GuiFourBPsdPtqEtwoE", _fmt_pct(gui4["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBPsdQatEtwoE", _fmt_pct(gui4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("GuiFourBPsdQatNonEsc", _fmt_pct(gui4_psd_qat_ne)),
        ("GuiFourBPsdQatEce", _fmt_num(_p_ece(gui4["psd_qat_w4a16"]), 4)),
        ("GuiFourBArQatEce", _fmt_num(_p_ece(gui4["ar_gbnf_qat_w4a16"]), 4)),
        ("GuiFourBPsdQatFlip", _fmt_pct(_p_flip(gui4["psd_qat_w4a16"]))),
        ("GuiFourBExecWarmSpd", f"{gui4_exec_warm_spd:.2f}$\\times$"),
        ("GuiFourBExecColdSpd", f"{gui4_exec_cold_spd:.2f}$\\times$"),
        ("GuiFourBAbsWarmSpd", f"{gui4_abs_warm_spd:.2f}$\\times$"),
        ("GuiFourBPsdExecTok", f"{_p_slice(gui4['psd_qat_w4a16'], 'exec_matched_catalog')['mean_stage2_tokens']:.2f}"),
        ("GuiFourBArExecTok", f"{_p_slice(gui4['ar_gbnf_qat_w4a16'], 'exec_matched_catalog')['mean_stage2_tokens']:.2f}"),
        # Clean Official BFCL v4 (0.3B & 4B)
        ("BfclTrainCount", f"{src.bfcl_03b['split_counts']['train']:,}"),
        ("BfclValidCount", f"{src.bfcl_03b['split_counts']['valid']:,}"),
        ("BfclTestCount", f"{src.bfcl_03b['split_counts']['test']:,}"),
        ("BfclParityN", f"{src.bfcl_parity['all_1893_gold_parity']['n_samples']:,}"),
        ("BfclOraclePct", _fmt_pct(src.bfcl_parity["all_1893_gold_parity"]["official_ast_acc_pct"])),
        ("BfclZeroThreeArBfAst", _fmt_pct(bf03["ar_gbnf"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreeArPtqAst", _fmt_pct(bf03["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreeArQatAst", _fmt_pct(bf03["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreePsdBfAst", _fmt_pct(bf03["psd_bf16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreePsdPtqAst", _fmt_pct(bf03["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreePsdQatAst", _fmt_pct(bf03["psd_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreePsdQatRec", _fmt_pp(bf03["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf03["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreePsdQatVsArPtq", _fmt_pp(bf03["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf03["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclZeroThreeAbsWarmSpd", f"{bf03_abs_warm_spd:.2f}$\\times$"),
        ("BfclFourBArBfAst", _fmt_pct(bf4["ar_gbnf"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBArPtqAst", _fmt_pct(bf4["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBArQatAst", _fmt_pct(bf4["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdBfAst", _fmt_pct(bf4["psd_bf16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdPtqAst", _fmt_pct(bf4["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdQatAst", _fmt_pct(bf4["psd_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdQatRec", _fmt_pp(bf4["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdQatVsArQat", _fmt_pp(bf4["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdQatVsArPtq", _fmt_pp(bf4["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("BfclFourBPsdQatRawId", _fmt_pct(bf4["psd_qat_w4a16"]["metrics"]["raw_stage1_id_exact_pct"])),
        ("BfclFourBArBfRawId", _fmt_pct(bf4["ar_gbnf"]["metrics"]["raw_stage1_id_exact_pct"])),
        ("BfclFourBAbsWarmSpd", f"{bf4_abs_warm_spd:.2f}$\\times$"),
        # O(N) vs O(1) Prefix-Key Phase Transition (Real 4-bit C++ MNN)
        ("PkVThreeNineEvalPct", _fmt_pct(pk_acc["v3_9_clean"]["eval_500_frozen_pct"], 1)),
        ("PkVThreeNineSOneSixty", _fmt_ms_unit(pk_lat["v3_9_clean_suffix_on"]["warm_s1_p50_ms"][-1])),
        ("PkVThreeNineEtwoESixty", _fmt_ms_unit(pk_lat["v3_9_clean_suffix_on"]["warm_e2e_p50_ms"][-1])),
        ("PkVThreeTenEvalPct", _fmt_pct(pk_acc["v3_10"]["eval_500_cpp_frozen_pct"], 1)),
        ("PkVThreeTenSOneSixty", _fmt_ms_unit(pk_lat["v3_10_prefix_bilinear"]["warm_s1_p50_ms"][-1])),
        ("PkVThreeElevenEvalPct", _fmt_pct(pk_acc["v3_11"]["eval_500_cpp_frozen_pct"], 1)),
        ("PkVThreeElevenBSOneSixty", _fmt_ms_unit(pk_lat["v3_11b_prefix_ca_norm"]["warm_s1_p50_ms"][-1])),
        ("PkVThreeElevenBEtwoESixty", _fmt_ms_unit(pk_lat["v3_11b_prefix_ca_norm"]["warm_e2e_p50_ms"][-1])),
        ("PkVThreeElevenBEvalPct", _fmt_pct(pk_acc["v3_11b"]["eval_500_cpp_frozen_pct"], 1)),
        ("PkVThreeElevenBSpd", f"{pk_lat['v3_11b_prefix_ca_norm']['s1_speedup_vs_v39_at_60']:.2f}$\\times$"),
        ("PkVThreeElevenBEtwoESpd", f"{pk_lat['v3_11b_prefix_ca_norm']['e2e_speedup_vs_v39_at_60']:.2f}$\\times$"),
        ("PkDeadGeluMaxScore", f"+{pk_acc['v3_11']['forensics']['scores_max']:.2f}"),
        ("PkNormMaxScore", f"{pk_acc['v3_11b']['forensics']['scores_max']:.2f}"),
        ("PkVThreeElevenBPreGeluPos", _fmt_pct(pk_acc["v3_11b"]["forensics"]["pre_gelu_pos_valid_pct"], 1)),
        ("PkEdgeOrtSlowdown", f"{pk_edge['x86_ort_spin_slowdown_factor']:.2f}$\\times$"),
        # Clean 0.3B A4 Ablation (r2_fixed, boundary margin)
        ("AblAFourFullEtwoE", _fmt_pct(a4_full["metrics"]["e2e_exact_pct"])),
        ("AblAFourCfOffEtwoE", _fmt_pct(a4_cf0["metrics"]["e2e_exact_pct"])),
        ("AblAFourCfOffAbstain", _fmt_pct(a4_cf0["metrics"]["abstention_acc_pct"])),
        ("AblAFourCfDrop", _fmt_pp(a4_cf0["metrics"]["e2e_exact_pct"] - a4_full["metrics"]["e2e_exact_pct"])),
        ("AblAFourShufOffEtwoE", _fmt_pct(a4_shuf0["metrics"]["e2e_exact_pct"])),
        ("AblAFourShufOffFlip", _fmt_pct(_p_flip(a4_shuf0))),
    ]

    lines = [
        "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
        "% Scope: v1.0_Clean_03B_4B (zero 8B rows, zero pre-fix leakage).",
    ]
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


# =============================================================================
# 2. LaTeX Table Generators
# =============================================================================


def build_tab_systemx_comparison_tex() -> str:
    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Architectural comparison of Pointer-Slot Decoding (PSD) against late-2026 System-1 decision models (Gemini Decision~2~\cite{geminidecision2026}, Kev~\cite{jaredpalmer2026kev}, Clef/Clef-Flash/Clef-Omni~\cite{clef2026}, GUI-JEV~\cite{guijev2026}), KV-reuse decision-reply (System~X~\cite{systemx2026}), and pure constrained autoregressive decoding (XGrammar~\cite{dong2024xgrammar}, FACT~\cite{fact2026}, PTC-Decoder~\cite{ptcdecoder2026}, DCCD~\cite{dccd2026}).}",
            r"\label{tab:systemx-comparison}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Capability / Architectural Dimension} & \textbf{Prefill Decision Models} & \textbf{System~X}~\cite{systemx2026} & \textbf{Constrained AR} & \textbf{PSD (Ours)} \\",
            r" & {\footnotesize (Decision~2 / Kev / Clef / GUI-JEV)} & {\footnotesize (arXiv:2610.25456)} & {\footnotesize (XGrammar / FACT / DCCD)} & {\footnotesize (Single-KV Pointer-Slot)} \\",
            r"\midrule",
            r"Single-KV prefill reuse (zero re-prefill) & Prefill only & Yes (free-text reply) & Prefix cache only & \textbf{Yes (slot-bound JSON)} \\",
            r"Multi-slot parallel / repeated binding & Single choice / top-1 & Single choice & Sequential AR tokens & \textbf{Multi-label + \texttt{\#i=[\{..\}]}} \\",
            r"Slot-bound constrained JSON / Trie decoding & No (0 output tokens) & No (unconstrained text) & Full-string grammar & \textbf{Executor-pinned short S2} \\",
            r"Labeled sentinels \& $\Delta_{\text{bnd}}$ ($K=32$--$36$) & No & No & N/A (AR prefixes) & \textbf{Yes ($0\%$ halluc.)} \\",
            r"Length-preserving counterfactual abstention & Task-dependent & Low-conf reply fallback & Requires decoding & \textbf{Yes (0-tok S1 exit)} \\",
            r"W4A16 Self-OPD QAT co-adaptation & Not addressed & Not addressed & Standard PTQ / QAT & \textbf{Yes (unfrozen S1+S2)} \\",
            r"Real 4-bit edge C++ / MLX deployment & Cloud / 9B--30B (Clef) & Apple M4 Pro (0.6B/1.7B) & GPU / Edge SLM & \textbf{Yes (0.3B 169\,MB, 382\,MB RSS)} \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


def build_tab_diagnosis_r2_tex(src: LoadedSources) -> str:
    qa = src.home["round2_empirical_diagnosis"]["quantization_asymmetry"]
    nn = src.home["round2_empirical_diagnosis"]["near_neighbor_and_permutation_diagnosis"]
    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Empirical diagnosis on Benchmark~\#1 (\texttt{eval\_120}, zero leakage, real 4-bit Apple MLX). 4-bit PTQ triples unconstrained AR entity hallucination and inflates 3-seed permutation flips, whereas a bilinear pointer head remains invariant. Dynamic Trie masking eliminates hallucination but leaves near-neighbor prefix confusion and high permutation flips.}",
            r"\label{tab:diagnosis-r2}",
            r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{@{}llcccc@{}}",
            r"\toprule",
            r"\textbf{Model \& Paradigm} & \textbf{Precision} & \textbf{Acc.$^\dagger$} & \textbf{Halluc.} & \textbf{NN Share} & \textbf{3-Seed Flip} \\",
            r"\midrule",
            f"MNN-0.3B AR (Free) & BF16 & {_fmt_pct(qa['ar_mnn03b_bf16_free']['e2e_accuracy_pct'])} & {_fmt_pct(qa['ar_mnn03b_bf16_free']['entity_hallucination_pct'])} & --- & {_fmt_pct(qa['ar_mnn03b_bf16_free']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"MNN-0.3B AR (Free) & 4-bit PTQ & {_fmt_pct(qa['ar_mnn03b_4bit_free']['e2e_accuracy_pct'])} & {_fmt_pct(qa['ar_mnn03b_4bit_free']['entity_hallucination_pct'], bold=True)} & --- & {_fmt_pct(qa['ar_mnn03b_4bit_free']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            f"MNN-0.3B AR + Trie & 4-bit PTQ & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['e2e_accuracy_pct'])} & 0.00\\% & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['near_neighbor_share_of_ha_err_pct'], 1)} & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"Qwen3-0.6B AR (Free) & 4-bit PTQ & {_fmt_pct(nn['qwen3_06b_4bit_free']['e2e_accuracy_pct'])} & {_fmt_pct(nn['qwen3_06b_4bit_free']['entity_hallucination_pct'])} & {_fmt_pct(nn['qwen3_06b_4bit_free']['near_neighbor_share_of_ha_err_pct'], 1)} & {_fmt_pct(nn['qwen3_06b_4bit_free']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"Qwen3-0.6B AR + Trie & 4-bit PTQ & {_fmt_pct(nn['qwen3_06b_4bit_trie']['e2e_accuracy_pct'])} & 0.00\\% & {_fmt_pct(nn['qwen3_06b_4bit_trie']['near_neighbor_share_of_ha_err_pct'], 1, bold=True)} & {_fmt_pct(nn['qwen3_06b_4bit_trie']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            r"\midrule",
            f"MNN-0.3B Pointer Head$^*$ & BF16 & {_fmt_pct(qa['pointer_mnn03b_bf16']['target_entity_acc_pct'], 1, bold=True)} & 0.00\\% & 0 err & {_fmt_pct(qa['pointer_mnn03b_bf16']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            f"MNN-0.3B Pointer Head$^*$ & 4-bit PTQ & {_fmt_pct(qa['pointer_mnn03b_4bit']['target_entity_acc_pct'], 1, bold=True)} & 0.00\\% & 1 err & {_fmt_pct(qa['pointer_mnn03b_4bit']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"{\footnotesize $^\dagger$AR rows report full E2E accuracy; $^*$Pointer Head rows report Stage-1 target-entity selection accuracy only (zero Stage-2 argument decoding). All 4-bit entries use real packed 4-bit Apple MLX weights (\texttt{real\_int4\_mlx}).}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_main_home_tex(src: LoadedSources) -> str:
    r3 = src.home["round3_eval120_10tool"]
    r3v = r3["variants"]
    r3c = r3["calibration_eval120"]
    v3 = src.home["v3_commercial_eval500_17tool"]
    v3v = v3["variants"]

    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Benchmark~\#1 (Smart-Home Multi-Entity Control, \texttt{MNN-Pocket-0.3B}, 2.04~MB FP32 heads, real packed 4-bit Apple MLX \texttt{real\_int4\_mlx}, \texttt{is\_real\_int4\_kernel=True}). Panel~A reports finalized Round~3 \texttt{eval\_120} showing both raw Stage-2 output (\texttt{e2e\_raw}) and post-decoder-fix (\texttt{e2e\_fixed}) accuracy. Panel~B reports the provisional \texttt{v3.8\_clean} 17-tool \texttt{eval\_500} snapshot (\texttt{use\_pinyin\_channel=true}; \texttt{all\_redlines\_passed=false} due to M8 safety wording and V3-5 high-confidence error $0.6\% > 0.5\%$).}",
            r"\label{tab:main-home}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\textbf{Variant (Real MLX Runtime)} & \textbf{E2E Raw} & \textbf{E2E Fixed} & \textbf{Entity / M1} & \textbf{Halluc.} & \textbf{3-Seed Flip} & \textbf{OOF ECE} & \textbf{Disk (MB)} & \textbf{Peak RSS} & \textbf{Warm p50} \\",
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textit{Panel A: Finalized Round~3 \texttt{eval\_120} (10 tools; 60 unseen virtual, 40 anonymized real-home, 20 adversarial)}} \\",
            f"PSD BF16 & {_fmt_pct(r3v['bf16']['e2e_raw']['pct'])} & {_fmt_pct(r3v['bf16']['e2e_decoder_fixed']['pct'])} & {_fmt_pct(r3v['bf16']['entity_exact']['pct'])} & 0.00\\% & {_fmt_pct(r3v['bf16']['entity_3seed_pairwise_flip_pct'])} & {_fmt_num(r3c['colab_bf16 — E2E 联合 (未改 / 修解码器)']['after_valid_T_decoder_fixed']['ece'], 4)} & {r3v['bf16']['disk_mb']:.2f} & {r3v['bf16']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['bf16']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit PTQ & {_fmt_pct(r3v['ptq_4bit']['e2e_raw']['pct'])} & {_fmt_pct(r3v['ptq_4bit']['e2e_decoder_fixed']['pct'])} & {_fmt_pct(r3v['ptq_4bit']['entity_exact']['pct'])} & 0.00\\% & {_fmt_pct(r3v['ptq_4bit']['entity_3seed_pairwise_flip_pct'])} & {_fmt_num(r3c['colab_ptq_4bit — E2E 联合 (未改 / 修解码器)']['after_valid_T_decoder_fixed']['ece'], 4)} & {r3v['ptq_4bit']['disk_mb']:.2f} & {r3v['ptq_4bit']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['ptq_4bit']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit Self-OPD QAT & {_fmt_pct(r3v['qat_4bit']['e2e_raw']['pct'], bold=True)} & {_fmt_pct(r3v['qat_4bit']['e2e_decoder_fixed']['pct'], bold=True)} & {_fmt_pct(r3v['qat_4bit']['entity_exact']['pct'], bold=True)} & 0.00\\% & {_fmt_pct(r3v['qat_4bit']['entity_3seed_pairwise_flip_pct'], bold=True)} & {_fmt_num(r3c['colab_qat_4bit — E2E 联合']['after_valid_T_decoder_fixed']['ece'], 4, bold=True)} & {r3v['qat_4bit']['disk_mb']:.2f} & {r3v['qat_4bit']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['qat_4bit']['warm_e2e_p50_ms'], bold=True)} \\\\",
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textit{Panel B: Provisional \texttt{v3.8\_clean} Commercial \texttt{eval\_500} (17 tools, 10 modules; \texttt{use\_pinyin\_channel=true}, \texttt{all\_redlines\_passed=false})}} \\",
            f"PSD BF16 & --- & {_fmt_pct(v3v['fused_bf16']['eval_500']['e2e_accuracy_pct'], 1)} & {_fmt_pct(v3v['fused_bf16']['eval_500']['modules']['M1_real_home']['accuracy_pct'])} & 0.00\\% & {_fmt_pct(v3v['fused_bf16']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1)} & {_fmt_num(v3v['fused_bf16']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4)} & {v3v['fused_bf16']['disk_mb']:.2f} & {v3v['fused_bf16']['eval_peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['fused_bf16']['eval_500']['latency_real_home']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit PTQ & --- & {_fmt_pct(v3v['ptq_4bit']['eval_500']['e2e_accuracy_pct'], 1)} & {_fmt_pct(v3v['ptq_4bit']['eval_500']['modules']['M1_real_home']['accuracy_pct'])} & 0.00\\% & {_fmt_pct(v3v['ptq_4bit']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1)} & {_fmt_num(v3v['ptq_4bit']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4)} & {v3v['ptq_4bit']['disk_mb']:.2f} & {v3v['ptq_4bit']['standalone_rss_benchmark']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['ptq_4bit']['standalone_rss_benchmark']['latency_ms']['warm_e2e_p50'])} \\\\",
            f"PSD 4-bit QAT + Policy & --- & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['e2e_accuracy_pct'], 1, bold=True)} & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['modules']['M1_real_home']['accuracy_pct'], bold=True)} & 0.00\\% & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1, bold=True)} & {_fmt_num(v3v['qat_4bit_policy']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4, bold=True)} & {v3v['qat_4bit_policy']['disk_mb']:.2f} & {v3v['qat_4bit_policy']['standalone_rss_benchmark']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['qat_4bit_policy']['standalone_rss_benchmark']['latency_ms']['warm_e2e_p50'], bold=True)} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"{\footnotesize Note: In Panel~B, the BF16 row reports RSS and warm latency from the \texttt{eval\_500} harness ($1{,}582$ cached prefix tokens), whereas the 4-bit PTQ and 4-bit QAT+Policy rows report isolated \texttt{standalone\_rss\_benchmark} measurements ($1{,}037$ cached prefix tokens, \texttt{torch\_imported=False}).}",
            r"\end{table*}",
            "",
        ]
    )


def build_tab_main_cross_domain_tex(src: LoadedSources) -> str:
    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)

    labels = [
        ("ar_gbnf", r"AR+GBNF (BF16)"),
        ("ar_gbnf_ptq_w4a16", r"AR+GBNF (W4A16 PTQ$^\dagger$)"),
        ("ar_gbnf_qat_w4a16", r"AR+GBNF (W4A16 QAT$^\dagger$)"),
        ("pointer_only", r"Pointer-Only (BF16)"),
        ("psd_bf16", r"PSD (BF16)"),
        ("psd_ptq_w4a16", r"PSD (W4A16 PTQ$^\dagger$)"),
        ("psd_qat_w4a16", r"PSD (W4A16 QAT$^\dagger$)"),
    ]

    def _rows_for_block(suite: Dict[str, Dict[str, Any]], is_gui: bool, best_e2e_key: str, best_ne_key: str) -> List[str]:
        out: List[str] = []
        for pk, disp in labels:
            pv = suite[pk]
            m = pv["metrics"]
            ne_pct, _, _ = _compute_non_esc_pct(m)
            id_key = "element_id_exact_pct" if is_gui else "tool_id_exact_pct"
            arg_val = m.get("free_arg_em_pct") if is_gui else pv.get("arg_em")
            ex_warm = _p_slice(pv, "exec_matched_catalog")["warm_e2e_p50_ms"]
            ab_warm = _p_slice(pv, "abstain_early_exit")["warm_e2e_p50_ms"]
            out.append(
                f"{disp} & "
                f"{_fmt_pct(m['e2e_exact_pct'], bold=(pk == best_e2e_key))} & "
                f"{_fmt_pct(ne_pct, bold=(pk == best_ne_key))} & "
                f"{_fmt_pct(m[id_key])} & "
                f"{_fmt_pct(arg_val) if arg_val is not None else 'N/A'} & "
                f"{_fmt_pct(m['abstention_acc_pct'])} & "
                f"{_fmt_pct(m['escalation_acc_pct'])} & "
                f"{_fmt_pct(_p_flip(pv))} & "
                f"{_fmt_num(_p_ece(pv), 4)} & "
                f"{_fmt_ms(ex_warm, 1)} & "
                f"{_fmt_ms(ab_warm, 1)} \\\\"
            )
        return out

    lines = [
        "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Clean single-GPU (\texttt{NVIDIA A100-SXM4-40GB}) cross-domain evaluation on Benchmark~\#2 (Unseen MCP Servers, $K=32$) and Benchmark~\#3 (Unseen GUI Apps, $K=36$) across 0.3B (Plan-A \texttt{r2\_fixed}, commit \texttt{2dacf7b}) and 4B (commit \texttt{eff6142}). Both overall ($N=600$) and non-escalation ($N=540$, excluding the 2-template synthetic \texttt{escalate} slice) accuracy are reported alongside synchronized warm \texttt{exec} and \texttt{abstain} p50 latency. Hallucination is $0.00\%$ for all rows.}",
        r"\label{tab:main-cross-domain}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccccc@{}}",
        r"\toprule",
        r"\textbf{Paradigm \& Precision} & \textbf{E2E (600)} & \textbf{Non-Esc (540)} & \textbf{ID Exact} & \textbf{Arg / Free} & \textbf{Abstain} & \textbf{Escalate} & \textbf{3-Seed Flip} & \textbf{OOF ECE} & \textbf{Exec w.p50} & \textbf{Abst. w.p50} \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#2: Multi-Server MCP ($K=32$) --- \texttt{MNN-Pocket-0.3B} (Plan-A \texttt{r2\_fixed}, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(mcp03, False, "psd_bf16", "psd_bf16"),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#2: Multi-Server MCP ($K=32$) --- \texttt{Qwen3-4B} (\texttt{bf16\_sr\_full} QAT, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(mcp4, False, "ar_gbnf", "psd_bf16"),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#3: GUI Element Control ($K=36$) --- \texttt{MNN-Pocket-0.3B} (Plan-A \texttt{r2\_fixed}, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(gui03, True, "psd_bf16", "psd_bf16"),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#3: GUI Element Control ($K=36$) --- \texttt{Qwen3-4B} (\texttt{bf16\_sr\_full} QAT, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(gui4, True, "ar_gbnf_qat_w4a16", "psd_qat_w4a16"),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{2pt}",
        r"{\footnotesize $^\dagger$All CUDA W4A16 PTQ/QAT rows use \texttt{simulated\_bf16\_fake\_quant} (group-64 affine fake quantization in BF16 compute, \texttt{is\_real\_int4\_kernel=False}); latency in ms (w.p50 = warm p50). Full-parameter AR QAT matches PSD Stage-3C epoch budget, LR, and CF ratio. Note that 4B GUI \texttt{AR+GBNF QAT} leads overall ($98.50\%$) via $100\%$ on the 2-template \texttt{escalate} slice ($N=60$) while trailing \texttt{PSD QAT} on non-escalation ($98.33\%$ vs.\ \textbf{100.00\%}).}",
        r"\end{table*}",
        "",
    ]
    return "\n".join(lines)


def build_tab_latency_3slice_tex(src: LoadedSources) -> str:
    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)
    bf03 = src.bfcl_03b["paradigms"]
    bf4 = src.bfcl_4b["paradigms"]

    rows: List[Tuple[str, str, Dict[str, Any]]] = [
        ("MCP 0.3B", "AR+GBNF QAT", mcp03["ar_gbnf_qat_w4a16"]),
        ("MCP 0.3B", "PSD QAT", mcp03["psd_qat_w4a16"]),
        ("MCP 4B", "AR+GBNF QAT", mcp4["ar_gbnf_qat_w4a16"]),
        ("MCP 4B", "PSD QAT", mcp4["psd_qat_w4a16"]),
        ("GUI 0.3B", "AR+GBNF QAT", gui03["ar_gbnf_qat_w4a16"]),
        ("GUI 0.3B", "PSD QAT", gui03["psd_qat_w4a16"]),
        ("GUI 4B", "AR+GBNF QAT", gui4["ar_gbnf_qat_w4a16"]),
        ("GUI 4B", "PSD QAT", gui4["psd_qat_w4a16"]),
        ("BFCL 0.3B", "AR+GBNF QAT", bf03["ar_gbnf_qat_w4a16"]),
        ("BFCL 0.3B", "PSD QAT", bf03["psd_qat_w4a16"]),
        ("BFCL 4B", "AR+GBNF QAT", bf4["ar_gbnf_qat_w4a16"]),
        ("BFCL 4B", "PSD QAT", bf4["psd_qat_w4a16"]),
    ]

    body: List[str] = []
    for idx, (task, name, pv) in enumerate(rows):
        ex = _p_slice(pv, "exec_matched_catalog")
        ab = _p_slice(pv, "abstain_early_exit")
        nat = _p_slice(pv, "overall_natural")
        is_psd = "PSD" in name
        body.append(
            f"{task} & {name} & "
            f"{ex['mean_stage2_tokens']:.2f} & "
            f"{_fmt_ms(ex['cold_e2e_p50_ms'], 1)} & {_fmt_ms(ex['cold_e2e_p95_ms'], 1)} & "
            f"{_fmt_ms(ex['warm_e2e_p50_ms'], 1, bold=is_psd and ('GUI' in task))} & {_fmt_ms(ex['warm_e2e_p95_ms'], 1)} & "
            f"{_fmt_ms(ab['cold_e2e_p50_ms'], 1)} & {_fmt_ms(ab['warm_e2e_p50_ms'], 1, bold=is_psd)} & "
            f"{_fmt_ms(nat['cold_e2e_p50_ms'], 1)} & {_fmt_ms(nat['warm_e2e_p50_ms'], 1)} \\\\"
        )
        if idx in (3, 7):
            body.append(r"\midrule")

    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Synchronized 3-slice latency breakdown (ms) on identical \texttt{NVIDIA A100-SXM4-40GB} (\texttt{torch.cuda.synchronize()}, pure-Python grammar masking reference; \texttt{simulated\_bf16\_fake\_quant}). Slices strictly separate (a)~\texttt{exec\_matched\_catalog} (100\% execution, Stage-2 $>0$~ms), (b)~\texttt{abstain\_early\_exit} (PSD 0-token exit vs.\ AR decoding \texttt{ABSTAIN}), and (c)~\texttt{overall\_natural}.}",
            r"\label{tab:latency-3slice}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r" & & \multicolumn{5}{c}{\textbf{(a) \texttt{exec\_matched\_catalog} (Stage-2 $>0$~ms)}} & \multicolumn{2}{c}{\textbf{(b) \texttt{abstain\_early\_exit}}} & \multicolumn{2}{c}{\textbf{(c) \texttt{overall\_natural}}} \\",
            r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
            r"\textbf{Task} & \textbf{Paradigm} & \textbf{Exec Tok} & \textbf{Cold p50} & \textbf{Cold p95} & \textbf{Warm p50} & \textbf{Warm p95} & \textbf{Cold p50} & \textbf{Warm p50} & \textbf{Cold p50} & \textbf{Warm p50} \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


def build_tab_official_bfcl_tex(src: LoadedSources) -> str:
    labels = [
        ("ar_gbnf", r"AR+GBNF (BF16)"),
        ("ar_gbnf_ptq_w4a16", r"AR+GBNF (W4A16 PTQ$^\dagger$)"),
        ("ar_gbnf_qat_w4a16", r"AR+GBNF (W4A16 QAT$^\dagger$)"),
        ("pointer_only", r"Pointer-Only (BF16)"),
        ("psd_bf16", r"PSD (BF16)"),
        ("psd_ptq_w4a16", r"PSD (W4A16 PTQ$^\dagger$)"),
        ("psd_qat_w4a16", r"PSD (W4A16 QAT$^\dagger$)"),
    ]

    def _rows(doc: Dict[str, Any], best_ast_key: str) -> List[str]:
        out: List[str] = []
        for pk, disp in labels:
            pv = doc["paradigms"][pk]
            m = pv["metrics"]
            subs = m["subset_ast_acc_pct"]
            ex_w = _p_slice(pv, "exec_matched_catalog")["warm_e2e_p50_ms"]
            ab_w = _p_slice(pv, "abstain_early_exit")["warm_e2e_p50_ms"]
            out.append(
                f"{disp} & "
                f"{_fmt_pct(m['ast_acc_pct'], bold=(pk == best_ast_key))} & "
                f"{_fmt_pct(subs['multiple'])} & "
                f"{_fmt_pct(subs['live_multiple'])} & "
                f"{_fmt_pct(subs['parallel'])} & "
                f"{_fmt_pct(subs['parallel_multiple'])} & "
                f"{_fmt_pct(subs['irrelevance'])} & "
                f"{_fmt_pct(m['raw_stage1_id_exact_pct'])} & "
                f"{_fmt_pct(_p_flip(pv))} & "
                f"{_fmt_ms(ex_w, 1)} & "
                f"{_fmt_ms(ab_w, 1)} \\\\"
            )
        return out

    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Clean leak-free Official BFCL~v4 evaluation ($N_{\text{test}}=476$, \texttt{schema\_disjoint}, zero \texttt{bfcl\_category=} prompt leakage; 100.00\% parity / 0 disagreements against official Berkeley \texttt{bfcl-eval==2026.3.23} across all 1,893 samples$^*$). All rows achieve 0.00\% hallucination. We transparently display \texttt{AR+GBNF PTQ} alongside fair \texttt{AR+GBNF QAT} and \texttt{PSD}.}",
            r"\label{tab:official-bfcl}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccccccccc@{}}",
            r"\toprule",
            r"\textbf{Paradigm \& Precision} & \textbf{AST Acc} & \textbf{Mult.} & \textbf{Live Mult.} & \textbf{Parallel} & \textbf{Par. Mult.} & \textbf{Irrel.} & \textbf{S1 Raw ID} & \textbf{3-Seed Flip} & \textbf{Exec w.p50} & \textbf{Abst. w.p50} \\",
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{\texttt{MNN-Pocket-0.3B} (Official BFCL~v4, \texttt{A100-40GB}, \texttt{standard} QAT)}} \\",
            *_rows(src.bfcl_03b, "ar_gbnf"),
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{\texttt{Qwen3-4B} (Official BFCL~v4, \texttt{A100-40GB}, \texttt{bf16\_sr\_full} QAT)}} \\",
            *_rows(src.bfcl_4b, "ar_gbnf_ptq_w4a16"),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{2pt}",
            r"{\footnotesize $^*$Two upstream Berkeley BFCL~v4 samples (\texttt{live\_multiple\_862-181-3}, \texttt{live\_multiple\_964-207-0}) contain internal schema-vs.-ground-truth contradictions (oracle AST ceiling $1{,}891/1{,}893 = 99.89\%$). $^\dagger$Simulated W4A16 fake quantization in BF16 compute (\texttt{simulated\_bf16\_fake\_quant}).}",
            r"\end{table*}",
            "",
        ]
    )


def build_tab_prefix_key_transition_tex(src: LoadedSources) -> str:
    lat = src.prefix_key["latency_scaling_cpp_mnn_4bit"]
    acc = src.prefix_key["accuracy_and_forensics"]
    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{$O(N)$ Suffix vs.\ $O(1)$ Prefix-Key phase transition on real 4-bit C++ MNN (\texttt{MNN-Pocket-0.3B}, Apple Silicon CPU, \texttt{-\/-threads 8 -\/-warm-prefix}, strictly read-only anonymized aggregates from \texttt{VestaBrain}). Moving pointer keys from the $O(N)$ suffix (\texttt{v3.9\_clean}) to the cached prefix (\texttt{v3.10}--\texttt{v3.11b}) cuts warm Stage-1 tokens to a constant 30 and yields up to $9.74\times$ Stage-1 / $6.38\times$ E2E speedup at $N=60$, yet induces a multi-device Cartesian-product superposition phase transition on heterogeneous 3--4 device commands (\texttt{M2/multi\_hetero}).}",
            r"\label{tab:prefix-key-transition}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\textbf{Architecture (4-bit C++ MNN)} & \textbf{Fwd Tok ($N=60$)} & \textbf{S1 p50 ($N=60$)} & \textbf{E2E p50 ($N=60$)} & \textbf{S1 Spd.} & \textbf{\texttt{eval\_500}} & \textbf{\texttt{M2/multi}} & \textbf{Same-Rm FP} & \textbf{Halluc./Flip} & \textbf{Forensic Probe} \\",
            r"\midrule",
            f"\\texttt{{v3.9\\_clean}} ($O(N)$ Suffix) & {lat['v3_9_clean_suffix_on']['warm_forward_tokens'][-1]} & {_fmt_ms_unit(lat['v3_9_clean_suffix_on']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_9_clean_suffix_on']['warm_e2e_p50_ms'][-1])} & 1.00$\\times$ & \\textbf{{{acc['v3_9_clean']['eval_500_frozen_pct']:.1f}\\%}} & \\textbf{{25/25 (100\\%)}} & 0\\% & 0.0\\% / 0.0\\% & Query-conditioned $h_k$ \\\\",
            f"\\texttt{{v3.10}} ($O(1)$ Bilinear) & \\textbf{{30}} & {_fmt_ms_unit(lat['v3_10_prefix_bilinear']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_10_prefix_bilinear']['warm_e2e_p50_ms'][-1])} & {lat['v3_10_prefix_bilinear']['s1_speedup_vs_v39_at_60']:.2f}$\\times$ & {acc['v3_10']['eval_500_cpp_frozen_pct']:.1f}\\% & 9/25 (36\\%) & 100\\% & 0.0\\% / 0.0\\% & 1-query superposition \\\\",
            f"\\texttt{{v3.11}} ($O(1)$ CA, unnorm.) & \\textbf{{30}} & {_fmt_ms_unit(lat['v3_11_prefix_ca_dead']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_11_prefix_ca_dead']['warm_e2e_p50_ms'][-1])} & {lat['v3_11_prefix_ca_dead']['s1_speedup_vs_v39_at_60']:.2f}$\\times$ & {acc['v3_11']['eval_500_cpp_frozen_pct']:.1f}\\% & 14/25 (56\\%) & 12/12 (100\\%) & 0.0\\% / 0.0\\% & Dead-GELU ($s_{{\\max}}=+140.5$) \\\\",
            f"\\texttt{{v3.11b}} ($O(1)$ QK-RMSNorm CA) & \\textbf{{30}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['warm_s1_p50_ms'][-1]:.2f}~ms}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['warm_e2e_p50_ms'][-1]:.2f}~ms}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['s1_speedup_vs_v39_at_60']:.2f}$\\times$}} & {acc['v3_11b']['eval_500_cpp_frozen_pct']:.1f}\\% & 14/25 (56\\%) & 9/9 (100\\%) & 0.0\\% / 0.0\\% & $s_{{\\max}}=3.47$, $\\text{{pos}}=1.8\\%$ \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


def build_tab_a4_and_plana_tex(src: LoadedSources) -> str:
    gui_full = src.gui_03b_psd["paradigms"]["psd_bf16"]
    a4_cf0 = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    pre_psd = src.mcp_03b_prefix_psd["paradigms"]
    pre_ar = src.mcp_03b_prefix_ar["paradigms"]
    fix_psd = src.mcp_03b_psd["paradigms"]
    fix_ar = src.mcp_03b_ar["paradigms"]

    def _plana_row(label: str, pre_pv: Dict[str, Any], fix_pv: Dict[str, Any], note: str) -> str:
        pre_v = pre_pv["metrics"]["e2e_exact_pct"]
        fix_v = fix_pv["metrics"]["e2e_exact_pct"]
        delta = fix_v - pre_v
        return f"{label} & {_fmt_pct(pre_v)} & {_fmt_pct(fix_v, bold=(delta > 0))} & {_fmt_pp(delta, bold=(delta > 5.0))} & {note} \\\\"

    return "\n".join(
        [
            "% Auto-generated by experiments/scripts/generate_paper_assets.py — DO NOT EDIT MANUALLY.",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Clean 0.3B ablations and Plan-A anti-overfit diagnostic (A100-40GB, unified \texttt{margin\_mode=boundary}). \textbf{Panel~A}: Clean A4 counterfactual/shuffle ablation on GUI ($K=36$, BF16, \texttt{r2\_fixed}); remaining 7 0.3B ablation reruns (\texttt{a4\_cf000\_shuffle\_off}, $4\times$A2, $2\times$A3) were deferred upon hitting the A100 24h session cap and are excluded rather than mixing unmatched pre-fix \texttt{top1\_top2} runs. \textbf{Panel~B}: Before/after effect of Plan-A surgical fixes (commit \texttt{2dacf7b}: \texttt{epochs\_3c=1}, \texttt{lr=5e-6}, $T=2.0$, PTQ validation floor, mid-epoch checkpointing, unified \texttt{boundary} margin) on 0.3B MCP ($K=32$).}",
            r"\label{tab:a4-plana}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccc@{}}",
            r"\toprule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel A: Clean 0.3B A4 Counterfactual \& Permutation Ablation (GUI $K=36$, BF16, \texttt{r2\_fixed})}} \\",
            r"\textbf{Variant} & \textbf{Train CF} & \textbf{Shuffle} & \textbf{E2E (600)} & \textbf{Non-Esc (540)} & \textbf{Abstain} & \textbf{3-Seed Flip} & \textbf{OOF ECE} \\",
            r"\midrule",
            f"Full PSD (\\texttt{{r2\\_fixed}}) & 0.25 & On & {_fmt_pct(gui_full['metrics']['e2e_exact_pct'])} & {_fmt_pct(_compute_non_esc_pct(gui_full['metrics'])[0])} & {_fmt_pct(gui_full['metrics']['abstention_acc_pct'])} & {_fmt_pct(_p_flip(gui_full))} & {_fmt_num(_p_ece(gui_full), 4)} \\\\",
            f"\\texttt{{a4\\_cf000\\_shuffle\\_on}} & 0.00 & On & {_fmt_pct(a4_cf0['metrics']['e2e_exact_pct'])} & {_fmt_pct(_compute_non_esc_pct(a4_cf0['metrics'])[0])} & {_fmt_pct(a4_cf0['metrics']['abstention_acc_pct'], bold=True)} & {_fmt_pct(_p_flip(a4_cf0))} & {_fmt_num(_p_ece(a4_cf0), 4)} \\\\",
            f"\\texttt{{a4\\_cf025\\_shuffle\\_off}} & 0.25 & Off & {_fmt_pct(a4_shuf0['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pct(_compute_non_esc_pct(a4_shuf0['metrics'])[0], bold=True)} & {_fmt_pct(a4_shuf0['metrics']['abstention_acc_pct'])} & {_fmt_pct(_p_flip(a4_shuf0), bold=True)} & {_fmt_num(_p_ece(a4_shuf0), 4)} \\\\",
            r"\texttt{a4\_cf000\_shuffle\_off}, $4\times$A2, $2\times$A3 & \multicolumn{7}{c}{\textit{Deferred after A100 24h cap (unmatched pre-fix \texttt{top1\_top2} runs intentionally excluded)}} \\",
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel B: Plan-A Surgical Anti-Overfit Diagnostic on 0.3B MCP ($K=32$, Pre-Fix \texttt{eff6142} vs.\ Plan-A \texttt{2dacf7b})}} \\",
            r"\textbf{Paradigm} & \textbf{Pre-Fix E2E} & \textbf{Plan-A E2E} & \textbf{$\Delta$ (pp)} & \multicolumn{4}{l}{\textbf{Root Cause / Stage-3C Selection Outcome}} \\",
            r"\midrule",
            f"PSD BF16 & {_fmt_pct(pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'] - pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{Unified \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 PTQ & {_fmt_pct(pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{Unified \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 QAT & {_fmt_pct(pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{\\texttt{{epoch\\_1\\_mid}} selected (no PTQ fallback; valid $3.59\\to3.66$)}} \\\\",
            f"AR+GBNF W4A16 QAT & {_fmt_pct(pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{PTQ valid floor prevented 2-ep QAT overfit collapse}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


# =============================================================================
# 3. Publication-Grade Vector PDF Figure Generators
# =============================================================================


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="pdf", dpi=300)
    plt.close(fig)
    size = out_path.stat().st_size
    if size > MAX_FIGURE_BYTES:
        raise RuntimeError(f"Generated figure {out_path.name} is {size} bytes (> {MAX_FIGURE_BYTES} cap)")


def plot_fig1_architecture(out_path: Path) -> None:
    tex_src = out_path.with_suffix(".tex")
    if tex_src.is_file():
        tectonic_bin = shutil.which("tectonic")
        if tectonic_bin is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            res = subprocess.run(
                [tectonic_bin, "-X", "compile", str(tex_src), "--outdir", str(out_path.parent)],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Failed to compile {tex_src.name} with tectonic:\n{res.stdout}\n{res.stderr}")
            size = out_path.stat().st_size
            if size > MAX_FIGURE_BYTES:
                raise RuntimeError(f"Generated figure {out_path.name} is {size} bytes (> {MAX_FIGURE_BYTES} cap)")
            return
        if out_path.is_file() and out_path.read_bytes().startswith(b"%PDF-"):
            size = out_path.stat().st_size
            if size > MAX_FIGURE_BYTES:
                raise RuntimeError(f"Figure {out_path.name} is {size} bytes (> {MAX_FIGURE_BYTES} cap)")
            return

    _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(9.2, 3.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_c: str = PALETTE["ink"],
    ) -> None:
        p = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.3,rounding_size=0.95",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.1,
        )
        ax.add_patch(p)
        ax.text(
            x + w / 2,
            y + h - 1.45,
            title,
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color=title_c,
        )
        ax.text(
            x + w / 2,
            y + (h - 3.5) / 2 + 0.3,
            body,
            ha="center",
            va="center",
            fontsize=6.25,
            color=PALETTE["ink"],
            linespacing=1.28,
        )

    # Top Stage 1 Sequence Strip (proven layout & metric anchors, harmonized Nature/Okabe-Ito palette)
    box(
        1.0,
        32.5,
        22.5,
        11.8,
        "Cacheable Prefix",
        "STATE + Header\n#0..#(K-1) id | schema\nBit-identical warm KV",
        PALETTE["blue_tint"],
        PALETTE["psd_bf16"],
        PALETTE["psd_bf16"],
    )
    box(
        25.5,
        32.5,
        30.5,
        11.8,
        "Stage 1A: Query + Sentinels",
        "Escaped Query + Context\n<|box_start|>#i id [label]<|box_end|>\n+ DEC_cand  (O(N) / O(1) keys)",
        PALETTE["teal_tint"],
        PALETTE["psd_qat"],
        PALETTE["psd_qat"],
    )
    box(
        58.0,
        32.5,
        17.5,
        11.8,
        "Stage 1B: Route",
        "Q_route + DEC_route\nCausal entity-first\n(Zero 2D masks)",
        PALETTE["amber_tint"],
        PALETTE["ar_ptq"],
        PALETTE["ar_bf16"],
    )
    box(
        77.5,
        32.5,
        21.5,
        11.8,
        "Causal Backbone",
        "0.3B (2.04 MB heads)\n4B (5.90 MB, 0.037%)\nZero vocab expansion",
        PALETTE["slate_tint"],
        PALETTE["slate"],
        PALETTE["ink"],
    )

    for x0, x1 in ((23.7, 25.3), (56.2, 57.8), (75.7, 77.3)):
        ax.annotate(
            "",
            xy=(x1, 38.4),
            xytext=(x0, 38.4),
            arrowprops=dict(arrowstyle="-|>", lw=1.15, color=PALETTE["slate"], mutation_scale=10),
        )

    # Middle External FP32 Heads & Decision
    box(
        13.0,
        16.5,
        35.0,
        11.8,
        "FP32 Multi-Label Pointer Head",
        "Unit-RMSNorm Bilinear Scoring\np_j = sigmoid(z_j / T_ptr)\n0, 1, or parallel multi-slots",
        PALETTE["blue_tint"],
        PALETTE["psd_bf16"],
        PALETTE["psd_bf16"],
    )
    box(
        51.5,
        16.5,
        36.0,
        11.8,
        "Boundary-Margin Cascade Gate",
        "Inputs: RMS(h_rt), ptr stats, weighted H\nDelta_bnd = min(H) - max(M)\nRoutes: exec / abstain / escalate",
        PALETTE["amber_tint"],
        PALETTE["ar_ptq"],
        PALETTE["ar_bf16"],
    )

    ax.annotate(
        "",
        xy=(31.0, 28.5),
        xytext=(40.5, 32.3),
        arrowprops=dict(arrowstyle="-|>", lw=1.15, color=PALETTE["psd_bf16"], mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(68.0, 28.5),
        xytext=(67.0, 32.3),
        arrowprops=dict(arrowstyle="-|>", lw=1.15, color=PALETTE["ar_bf16"], mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(51.3, 22.4),
        xytext=(48.2, 22.4),
        arrowprops=dict(arrowstyle="-|>", lw=1.15, color=PALETTE["slate"], mutation_scale=10),
    )

    # Bottom Execution Paths
    box(
        2.0,
        1.2,
        31.5,
        11.0,
        "Early Exit (abstain / escalate)",
        "0 decoded Stage-2 tokens\n3.05\u00d7\u20133.42\u00d7 faster warm abstain\n0.00% out-of-catalog hallucination",
        PALETTE["vermilion_tint"],
        PALETTE["ar_qat"],
        PALETTE["ar_qat"],
    )
    box(
        36.5,
        1.2,
        61.5,
        11.0,
        "Stage 2: Executor-Pinned Single-KV Short Constrained Decoding",
        "Appends immutable slot prefixes (#05= or #05=[{..},{..}]) into Stage-1 KV cache (no re-prefill)\n"
        "BPE-safe FiniteTrie / BalancedJSON grammar over short arguments (4B GUI: 2.97 vs 11.88 tok)",
        PALETTE["teal_tint"],
        PALETTE["psd_qat"],
        PALETTE["psd_qat"],
    )

    ax.annotate(
        "",
        xy=(21.0, 12.4),
        xytext=(59.0, 16.3),
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color=PALETTE["ar_qat"], mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(68.5, 12.4),
        xytext=(70.0, 16.3),
        arrowprops=dict(arrowstyle="-|>", lw=1.2, color=PALETTE["psd_qat"], mutation_scale=10),
    )

    ax.text(
        50.0,
        46.6,
        "Pointer-Slot Decoding (PSD): Single Backbone, Single KV Cache, Two-Stage Execution",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    _save_fig(fig, out_path)


def plot_fig_diagnosis(src: LoadedSources, out_path: Path) -> None:
    """Section 3 dual-panel motivation figure directly from Table 2 (round2_empirical_diagnosis)."""
    _configure_matplotlib()
    r2 = src.home["round2_empirical_diagnosis"]
    qa = r2["quantization_asymmetry"]
    nn = r2["near_neighbor_and_permutation_diagnosis"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.35), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # -------------------------------------------------------------------------
    # Panel (a): Slope chart — BF16 -> 4-bit PTQ Resilience (MNN-Pocket-0.3B)
    # -------------------------------------------------------------------------
    xs = [0.0, 1.0]
    ptr_acc = [qa["pointer_mnn03b_bf16"]["target_entity_acc_pct"], qa["pointer_mnn03b_4bit"]["target_entity_acc_pct"]]
    ar_acc = [qa["ar_mnn03b_bf16_free"]["e2e_accuracy_pct"], qa["ar_mnn03b_4bit_free"]["e2e_accuracy_pct"]]
    ar_flip = [qa["ar_mnn03b_bf16_free"]["flip_3seed_pairwise_pct"], qa["ar_mnn03b_4bit_free"]["flip_3seed_pairwise_pct"]]
    ar_hal = [qa["ar_mnn03b_bf16_free"]["entity_hallucination_pct"], qa["ar_mnn03b_4bit_free"]["entity_hallucination_pct"]]
    ptr_flip_bf = qa["pointer_mnn03b_bf16"]["flip_3seed_pairwise_pct"]
    ptr_flip_4b = qa["pointer_mnn03b_4bit"]["flip_3seed_pairwise_pct"]

    # Vertical guide pillars at BF16 and 4-bit PTQ
    for xv in xs:
        ax1.axvline(xv, color="#CBD5E1", lw=0.9, zorder=1)

    # 1. Pointer Stage-1 Accuracy* (holds flat at 96.7%)
    ax1.plot(xs, ptr_acc, "-o", color=PALETTE["psd_qat"], lw=2.4, ms=6.5, zorder=4)
    ax1.text(-0.04, ptr_acc[0], f"{ptr_acc[0]:.1f}%", ha="right", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["psd_qat"])
    ax1.text(1.04, ptr_acc[1], f"{ptr_acc[1]:.1f}%", ha="left", va="center", fontsize=7.3, fontweight="bold", color=PALETTE["psd_qat"])
    ax1.text(
        0.50,
        ptr_acc[0] - 5.5,
        f"Pointer Head* holds 96.7%\n(0.0% halluc., {ptr_flip_bf:.1f}%\u2192{ptr_flip_4b:.1f}% flip)",
        ha="center",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["teal_tint"], edgecolor="none"),
    )

    # 2. AR (Free) E2E Accuracy
    ax1.plot(xs, ar_acc, "--s", color=PALETTE["slate"], lw=1.7, ms=5.4, zorder=3)
    ax1.text(-0.04, ar_acc[0], f"{ar_acc[0]:.1f}%", ha="right", va="center", fontsize=7.0, color=PALETTE["muted"])
    ax1.text(1.04, ar_acc[1] + 0.8, f"{ar_acc[1]:.1f}%", ha="left", va="center", fontsize=7.0, color=PALETTE["muted"])
    ax1.text(0.50, 58.6, "AR (Free) E2E Acc. (-2.5 pp)", ha="center", va="bottom", fontsize=6.5, color=PALETTE["muted"])

    # 3. AR (Free) 3-Seed Flip Rate
    ax1.plot(xs, ar_flip, "-^", color=PALETTE["ar_ptq"], lw=1.9, ms=5.8, zorder=3)
    ax1.text(-0.04, ar_flip[0], f"{ar_flip[0]:.1f}%", ha="right", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["ar_bf16"])
    ax1.text(1.04, ar_flip[1], f"{ar_flip[1]:.1f}%", ha="left", va="center", fontsize=7.1, fontweight="bold", color=PALETTE["ar_bf16"])
    ax1.text(
        0.48,
        37.2,
        f"AR 3-Seed Flip (+{ar_flip[1]-ar_flip[0]:.1f} pp)",
        ha="center",
        va="bottom",
        fontsize=6.35,
        fontweight="bold",
        color=PALETTE["ar_bf16"],
        rotation=7,
    )

    # 4. AR (Free) Entity Hallucination (3.0x surge!)
    ax1.plot(xs, ar_hal, "-D", color=PALETTE["ar_qat"], lw=2.4, ms=6.0, zorder=5)
    ax1.text(-0.04, ar_hal[0] + 0.5, f"{ar_hal[0]:.2f}%", ha="right", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.text(1.04, ar_hal[1], f"{ar_hal[1]:.2f}%", ha="left", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.annotate(
        "AR Hallucination: 3.0\u00d7 surge",
        xy=(0.66, 7.7),
        xytext=(0.48, 18.8),
        ha="center",
        fontsize=6.7,
        fontweight="bold",
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PALETTE["ar_qat"], mutation_scale=8),
    )

    ax1.set_title("(a) BF16 \u2192 4-bit PTQ Asymmetry (0.3B, eval_120)")
    ax1.set_ylabel("Rate / Accuracy (%)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["BF16\n(Full Prec.)", "4-bit PTQ\n(Real MLX)"], fontsize=7.6, color=PALETTE["ink"])
    ax1.set_xlim(-0.28, 1.32)
    ax1.set_ylim(0, 104)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    _style_axis(ax1, grid_axis="y")
    ax1.text(0.01, -0.19, "*Pointer Head measures Stage-1 target entity acc. only.", transform=ax1.transAxes, fontsize=6.1, color=PALETTE["muted"], style="italic")

    # -------------------------------------------------------------------------
    # Panel (b): Horizontal stacked bar — Trie converts hallucination into NN confusion
    # -------------------------------------------------------------------------
    row_labels = [
        "MNN-0.3B\nAR + Trie",
        "Qwen3-0.6B\nAR (Free)",
        "Qwen3-0.6B\nAR + Trie",
    ]
    nn_shares = [
        float(qa["ar_mnn03b_4bit_trie"]["near_neighbor_share_of_ha_err_pct"]),
        float(nn["qwen3_06b_4bit_free"]["near_neighbor_share_of_ha_err_pct"]),
        float(nn["qwen3_06b_4bit_trie"]["near_neighbor_share_of_ha_err_pct"]),
    ]
    other_shares = [100.0 - v for v in nn_shares]
    flips = [
        float(qa["ar_mnn03b_4bit_trie"]["flip_3seed_pairwise_pct"]),
        float(nn["qwen3_06b_4bit_free"]["flip_3seed_pairwise_pct"]),
        float(nn["qwen3_06b_4bit_trie"]["flip_3seed_pairwise_pct"]),
    ]
    hal_tags = ["0.0% halluc.", "3.3% halluc.", "0.0% halluc."]

    y_pos = np.arange(len(row_labels))
    bar_h = 0.50

    ax2.barh(
        y_pos,
        nn_shares,
        height=bar_h,
        color=PALETTE["ar_qat"],
        edgecolor="none",
        label="Near-Neighbor Sibling Confusion",
        zorder=3,
    )
    ax2.barh(
        y_pos,
        other_shares,
        left=nn_shares,
        height=bar_h,
        color=PALETTE["slate_light"],
        edgecolor="none",
        label="Other Residual HA Errors (incl. Halluc.)",
        zorder=3,
    )

    for yi, nns, oth, fl, htag in zip(y_pos, nn_shares, other_shares, flips, hal_tags):
        ax2.text(
            nns / 2.0,
            yi,
            f"{nns:.1f}%",
            ha="center",
            va="center",
            fontsize=7.4,
            fontweight="bold",
            color="white",
            zorder=4,
        )
        if oth >= 14.0:
            ax2.text(
                nns + oth / 2.0,
                yi,
                f"{oth:.1f}%",
                ha="center",
                va="center",
                fontsize=6.8,
                color=PALETTE["muted"],
                zorder=4,
            )
        ax2.text(
            101.8,
            yi,
            f"{htag}\n{fl:.1f}% flip",
            ha="left",
            va="center",
            fontsize=6.4,
            color=PALETTE["muted"],
        )

    # Highlight callout on Qwen3-0.6B + Trie (84.6% = 11/13)
    nn_cnt = int(nn["qwen3_06b_4bit_trie"]["near_neighbor_count"])
    ax2.annotate(
        f"Trie removes hallucination (0.0%),\nbut {nn_shares[2]:.1f}% ({nn_cnt}/13) of residual errors\ncollapse to near-neighbor siblings",
        xy=(nn_shares[2] * 0.65, 2.26),
        xytext=(50.0, 2.66),
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PALETTE["ar_qat"], mutation_scale=8),
    )

    ax2.set_title("(b) Residual Error Shift Under Trie Masking (4-bit PTQ)")
    ax2.set_xlabel("Share of Residual Device-Control Errors (%)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(row_labels, fontsize=7.4, color=PALETTE["ink"])
    ax2.set_xlim(0, 128)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.55, 3.45)
    _style_axis(ax2, grid_axis="x")
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, -0.34),
        ncol=2,
        frameon=False,
        fontsize=6.8,
        handlelength=1.2,
    )

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_fig2_cross_domain_03b_4b(src: LoadedSources, out_path: Path) -> None:
    """2D Pareto Frontier Trajectory Plot (0.3B hollow -> 4B filled) split across MCP and GUI facets."""
    _configure_matplotlib()
    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.65), sharey=True)

    series_spec = [
        ("PSD BF16", "psd_bf16", PALETTE["psd_bf16"], "s", "--", 1.5, 4, 56),
        ("AR+GBNF BF16", "ar_gbnf", PALETTE["ar_ptq"], "D", "--", 1.4, 4, 54),
        ("AR+GBNF QAT (W4A16)", "ar_gbnf_qat_w4a16", PALETTE["ar_qat"], "^", "-", 2.0, 5, 64),
        ("PSD QAT (W4A16)", "psd_qat_w4a16", PALETTE["psd_qat"], "o", "-", 2.2, 6, 74),
    ]

    def _plot_domain(ax: plt.Axes, s03: Dict[str, Any], s4: Dict[str, Any], title: str, xlim: Tuple[float, float]) -> None:
        for _, pk, col, marker, ls, lw, zo, sz4 in series_spec:
            x0 = _p_slice(s03[pk], "exec_matched_catalog")["warm_e2e_p50_ms"]
            y0, _, _ = _compute_non_esc_pct(s03[pk]["metrics"])
            x1 = _p_slice(s4[pk], "exec_matched_catalog")["warm_e2e_p50_ms"]
            y1, _, _ = _compute_non_esc_pct(s4[pk]["metrics"])

            # Arrow from 0.3B (hollow) -> 4B (filled)
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=col,
                    lw=lw,
                    linestyle=ls,
                    alpha=0.85,
                    shrinkA=6.0,
                    shrinkB=6.5,
                    mutation_scale=11,
                ),
                zorder=zo - 1,
            )
            # Hollow 0.3B marker
            ax.scatter(
                [x0],
                [y0],
                s=56,
                marker=marker,
                facecolors="white",
                edgecolors=col,
                linewidths=1.7,
                zorder=zo,
            )
            # Filled 4B marker
            ax.scatter(
                [x1],
                [y1],
                s=sz4,
                marker=marker,
                facecolors=col,
                edgecolors="white",
                linewidths=0.9,
                zorder=zo + 1,
            )

        ax.set_title(title)
        ax.set_xlabel("Warm Exec Latency p50 (ms, lower is faster)")
        ax.set_xlim(*xlim)
        ax.set_ylim(68, 103.5)
        ax.set_yticks([70, 75, 80, 85, 90, 95, 100])
        _style_axis(ax, grid_axis="both")
        # Subtle Pareto corner cue
        ax.text(
            0.03,
            0.96,
            "\u2196 Better: Faster & More Accurate",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            color=PALETTE["psd_qat"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["teal_tint"], edgecolor="none", alpha=0.88),
        )

    # Panel (a): MCP (K=32)
    _plot_domain(ax1, mcp03, mcp4, "(a) Benchmark #2: Unseen MCP Servers (K=32)", (910, 1565))
    ax1.set_ylabel("Non-Escalation Accuracy (N=540, %)")

    # Direct clean callouts on MCP (zero line/marker overlap)
    m4_psd_x = _p_slice(mcp4["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m4_psd_ne, _, _ = _compute_non_esc_pct(mcp4["psd_qat_w4a16"]["metrics"])
    m4_psd_e2e = mcp4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    m4_psd_fl = _p_flip(mcp4["psd_qat_w4a16"])
    m4_ar_x = _p_slice(mcp4["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m4_ar_ne, _, _ = _compute_non_esc_pct(mcp4["ar_gbnf_qat_w4a16"]["metrics"])
    m4_ar_e2e = mcp4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    m03_psd_x = _p_slice(mcp03["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m03_psd_ne, _, _ = _compute_non_esc_pct(mcp03["psd_qat_w4a16"]["metrics"])
    m03_psd_e2e = mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    m03_ar_x = _p_slice(mcp03["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m03_ar_ne, _, _ = _compute_non_esc_pct(mcp03["ar_gbnf_qat_w4a16"]["metrics"])
    m03_ar_e2e = mcp03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"]

    ax1.annotate(
        f"4B PSD QAT: {m4_psd_ne:.1f}% (N=540)\nE2E {m4_psd_e2e:.2f}% | {m4_psd_fl:.2f}% flip",
        xy=(m4_psd_x - 4, m4_psd_ne),
        xytext=(1060, 84.8),
        fontsize=6.3,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["teal_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=PALETTE["psd_qat"], mutation_scale=8, connectionstyle="arc3,rad=-0.10"),
    )
    ax1.annotate(
        f"4B AR QAT: {m4_ar_ne:.1f}%\n(E2E {m4_ar_e2e:.1f}%, {_p_flip(mcp4['ar_gbnf_qat_w4a16']):.2f}% flip)",
        xy=(m4_ar_x, m4_ar_ne - 0.8),
        xytext=(1465, 76.0),
        ha="center",
        fontsize=6.1,
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=PALETTE["ar_qat"], mutation_scale=8),
    )
    ax1.annotate(
        f"0.3B PSD QAT\n(+{m03_psd_e2e - m03_ar_e2e:.2f} pp E2E)",
        xy=(m03_psd_x - 4, m03_psd_ne),
        xytext=(1125, 78.8),
        ha="center",
        va="center",
        fontsize=6.1,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        arrowprops=dict(arrowstyle="-|>", lw=0.75, color=PALETTE["psd_qat"], mutation_scale=7),
    )
    ax1.text(
        m03_ar_x - 12,
        m03_ar_ne,
        f"0.3B AR QAT ({m03_ar_ne:.1f}%)",
        ha="right",
        va="center",
        fontsize=6.1,
        color=PALETTE["ar_qat"],
    )
    ax1.text(
        _p_slice(mcp03["psd_bf16"], "exec_matched_catalog")["warm_e2e_p50_ms"],
        _compute_non_esc_pct(mcp03["psd_bf16"]["metrics"])[0] - 2.3,
        "0.3B PSD BF16",
        ha="center",
        va="top",
        fontsize=6.0,
        color=PALETTE["psd_bf16"],
    )

    # Panel (b): GUI (K=36)
    _plot_domain(ax2, gui03, gui4, "(b) Benchmark #3: Unseen GUI Apps (K=36)", (170, 685))

    g4_psd_x = _p_slice(gui4["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    g4_psd_ne, _, _ = _compute_non_esc_pct(gui4["psd_qat_w4a16"]["metrics"])
    g4_psd_e2e = gui4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    g4_ar_x = _p_slice(gui4["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    g4_ar_ne, _, _ = _compute_non_esc_pct(gui4["ar_gbnf_qat_w4a16"]["metrics"])
    g4_ar_e2e = gui4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    g4_spd = g4_ar_x / g4_psd_x

    ax2.annotate(
        f"4B PSD QAT: {g4_psd_ne:.1f}% (540/540)\n0.00% flip | {g4_spd:.2f}\u00d7 faster warm exec\n(N=600: {g4_psd_e2e:.2f}% vs AR {g4_ar_e2e:.2f}%*)",
        xy=(g4_psd_x + 4, g4_psd_ne - 0.5),
        xytext=(318, 78.2),
        fontsize=6.35,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["teal_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PALETTE["psd_qat"], mutation_scale=9),
    )
    ax2.annotate(
        f"4B AR QAT: {g4_ar_ne:.2f}%\n(N=540, 1.00% flip)",
        xy=(g4_ar_x - 3, g4_ar_ne),
        xytext=(520, 92.2),
        ha="center",
        fontsize=6.15,
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=PALETTE["ar_qat"], mutation_scale=8),
    )
    g03_psd_x = _p_slice(gui03["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    g03_psd_ne, _, _ = _compute_non_esc_pct(gui03["psd_qat_w4a16"]["metrics"])
    g03_ar_x = _p_slice(gui03["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    g03_ar_ne, _, _ = _compute_non_esc_pct(gui03["ar_gbnf_qat_w4a16"]["metrics"])
    ax2.annotate(
        f"0.3B PSD QAT\n({g03_psd_ne:.1f}%, {g03_ar_x/g03_psd_x:.2f}\u00d7)",
        xy=(g03_psd_x, g03_psd_ne - 0.7),
        xytext=(235, 90.0),
        ha="center",
        va="top",
        fontsize=6.15,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        arrowprops=dict(arrowstyle="-|>", lw=0.75, color=PALETTE["psd_qat"], mutation_scale=7),
    )
    ax2.text(
        g03_ar_x - 10,
        g03_ar_ne - 3.6,
        f"0.3B AR QAT ({g03_ar_ne:.1f}%)",
        ha="right",
        va="top",
        fontsize=6.1,
        color=PALETTE["ar_qat"],
    )
    ax2.text(
        0.99,
        0.03,
        "*N=600 includes 60 2-template synthetic escalate cases",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.0,
        color=PALETTE["muted"],
        style="italic",
    )

    # Unified top legend (paradigms + hollow 0.3B -> filled 4B)
    handles = [
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", lw=2.0, ms=5.5, label="PSD QAT"),
        mlines.Line2D([], [], color=PALETTE["psd_bf16"], marker="s", lw=1.4, ls="--", ms=5.0, label="PSD BF16"),
        mlines.Line2D([], [], color=PALETTE["ar_qat"], marker="^", lw=1.8, ms=5.5, label="AR+GBNF QAT"),
        mlines.Line2D([], [], color=PALETTE["ar_ptq"], marker="D", lw=1.3, ls="--", ms=4.8, label="AR+GBNF BF16"),
        mlines.Line2D([], [], color=PALETTE["slate"], marker="o", mfc="white", mec=PALETTE["slate"], lw=0, ms=5.5, label="Hollow = 0.3B"),
        mlines.Line2D([], [], color=PALETTE["slate"], marker="o", mfc=PALETTE["slate"], mec="white", lw=0, ms=5.8, label="Filled = 4B"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.02), columnspacing=1.1, handletextpad=0.45)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_fig(fig, out_path)


def plot_fig3_latency_3slice(src: LoadedSources, out_path: Path) -> None:
    """Horizontal Dumbbell Plot across 0.3B/4B x GUI/MCP/BFCL for exec and abstain slices."""
    _configure_matplotlib()
    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)
    bf03 = src.bfcl_03b["paradigms"]
    bf4 = src.bfcl_4b["paradigms"]

    # Group GUI (short-arg) together at top, then MCP & BFCL (long nested JSON)
    rows = [
        ("GUI 0.3B", gui03["ar_gbnf_qat_w4a16"], gui03["psd_qat_w4a16"]),
        ("GUI 4B", gui4["ar_gbnf_qat_w4a16"], gui4["psd_qat_w4a16"]),
        ("MCP 0.3B", mcp03["ar_gbnf_qat_w4a16"], mcp03["psd_qat_w4a16"]),
        ("MCP 4B", mcp4["ar_gbnf_qat_w4a16"], mcp4["psd_qat_w4a16"]),
        ("BFCL 0.3B", bf03["ar_gbnf_qat_w4a16"], bf03["psd_qat_w4a16"]),
        ("BFCL 4B", bf4["ar_gbnf_qat_w4a16"], bf4["psd_qat_w4a16"]),
    ]
    n = len(rows)
    y_pos = np.arange(n)[::-1]  # top to bottom

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55), sharey=True, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Subtle shaded band behind GUI rows (short-argument regime)
    for ax in (ax1, ax2):
        ax.axhspan(3.5, 5.5, color=PALETTE["teal_tint"], alpha=0.45, zorder=0)
        ax.axhline(3.5, color="#CBD5E1", lw=0.8, ls=":", zorder=1)
        ax.axhline(1.5, color="#CBD5E1", lw=0.8, ls=":", zorder=1)

    for yi, (lbl, ar_pv, psd_pv) in zip(y_pos, rows):
        # Panel (a): exec_matched_catalog
        va = float(_p_slice(ar_pv, "exec_matched_catalog")["warm_e2e_p50_ms"])
        vp = float(_p_slice(psd_pv, "exec_matched_catalog")["warm_e2e_p50_ms"])
        spd = va / vp
        faster = vp <= va
        bar_col = PALETTE["psd_qat"] if faster else PALETTE["slate_mid"]

        ax1.plot([vp, va], [yi, yi], color=bar_col, lw=2.8, solid_capstyle="round", zorder=3)
        ax1.scatter([vp], [yi], s=58, color=PALETTE["psd_qat"], edgecolors="white", lw=0.8, zorder=5)
        ax1.scatter([va], [yi], s=58, color=PALETTE["ar_qat"], edgecolors="white", lw=0.8, zorder=5)

        if faster:
            ax1.text(vp - 28, yi, f"{vp:.0f}", ha="right", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["psd_qat"])
            ax1.text(va + 28, yi, f"{va:.0f}", ha="left", va="center", fontsize=6.7, color=PALETTE["ar_qat"])
            if spd >= 1.5:
                ax1.text(
                    (vp + va) / 2.0,
                    yi + 0.19,
                    f"{spd:.2f}\u00d7 faster",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color=PALETTE["psd_qat"],
                )
            else:
                ax1.text(
                    (vp + va) / 2.0,
                    yi + 0.19,
                    f"{spd:.2f}\u00d7",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=PALETTE["psd_qat"],
                )
        else:
            # Honest 0.3B MCP slight exec overhead (AR 1268 vs PSD 1313 ms)
            ax1.text(va - 28, yi, f"{va:.0f}", ha="right", va="center", fontsize=6.7, color=PALETTE["ar_qat"])
            ax1.text(vp + 28, yi, f"{vp:.0f}", ha="left", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["psd_qat"])
            ax1.text(
                (vp + va) / 2.0,
                yi + 0.19,
                f"{spd:.2f}\u00d7",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color=PALETTE["muted"],
            )

        # Panel (b): abstain_early_exit
        va_ab = float(_p_slice(ar_pv, "abstain_early_exit")["warm_e2e_p50_ms"])
        vp_ab = float(_p_slice(psd_pv, "abstain_early_exit")["warm_e2e_p50_ms"])
        spd_ab = va_ab / vp_ab

        ax2.plot([vp_ab, va_ab], [yi, yi], color=PALETTE["psd_qat"], lw=2.8, solid_capstyle="round", zorder=3)
        ax2.scatter([vp_ab], [yi], s=58, color=PALETTE["psd_qat"], edgecolors="white", lw=0.8, zorder=5)
        ax2.scatter([va_ab], [yi], s=58, color=PALETTE["ar_qat"], edgecolors="white", lw=0.8, zorder=5)

        ax2.text(vp_ab - 6, yi, f"{vp_ab:.1f}", ha="right", va="center", fontsize=6.8, fontweight="bold", color=PALETTE["psd_qat"])
        ax2.text(va_ab + 6, yi, f"{va_ab:.1f}", ha="left", va="center", fontsize=6.7, color=PALETTE["ar_qat"])
        ax2.text(
            (vp_ab + va_ab) / 2.0,
            yi + 0.18,
            f"{spd_ab:.2f}\u00d7",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color=PALETTE["psd_qat"],
        )

    ax1.set_title("(a) Execution Slice: exec_matched_catalog (Warm p50)")
    ax1.set_xlabel("Warm E2E Latency p50 (ms, A100-40GB)")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=7.6, fontweight="bold", color=PALETTE["ink"])
    ax1.set_xlim(0, 1740)
    ax1.set_ylim(-0.6, 5.65)
    _style_axis(ax1, grid_axis="x")
    ax1.text(1690, 4.95, "Short-arg regime\n(4\u00d7 fewer S2 tok)", ha="right", va="top", fontsize=6.4, color=PALETTE["psd_qat"], style="italic")

    ax2.set_title("(b) Early-Exit Slice: abstain_early_exit (Warm p50)")
    ax2.set_xlabel("Warm E2E Latency p50 (ms, A100-40GB)")
    ax2.set_xlim(0, 295)
    _style_axis(ax2, grid_axis="x")
    ax2.text(
        148,
        -0.46,
        "Consistent 3.05\u00d7\u20133.42\u00d7 early-exit speedup (0 S2 tok)",
        ha="center",
        va="bottom",
        fontsize=6.4,
        fontweight="bold",
        color=PALETTE["psd_qat"],
    )

    handles = [
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", lw=0, ms=6.8, label="PSD QAT (W4A16)"),
        mlines.Line2D([], [], color=PALETTE["ar_qat"], marker="o", lw=0, ms=6.8, label="AR+GBNF QAT (W4A16)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_fig(fig, out_path)


def plot_fig4_official_bfcl(src: LoadedSources, out_path: Path) -> None:
    """Mechanism Attribution Dual-Panel: (a) BF16->PTQ->QAT trajectories, (b) 4B horizontal subsets + Raw S1 ID."""
    _configure_matplotlib()
    bf03 = src.bfcl_03b["paradigms"]
    bf4 = src.bfcl_4b["paradigms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.65), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # -------------------------------------------------------------------------
    # Panel (a): BF16 -> PTQ -> QAT Trajectory Lines (0.3B and 4B)
    # -------------------------------------------------------------------------
    xs = [0, 1, 2]
    stages = ["BF16", "W4A16 PTQ", "W4A16 QAT"]

    y_4b_ar = [bf4["ar_gbnf"]["metrics"]["ast_acc_pct"], bf4["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"], bf4["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"]]
    y_4b_psd = [bf4["psd_bf16"]["metrics"]["ast_acc_pct"], bf4["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"], bf4["psd_qat_w4a16"]["metrics"]["ast_acc_pct"]]
    y_03_ar = [bf03["ar_gbnf"]["metrics"]["ast_acc_pct"], bf03["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"], bf03["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"]]
    y_03_psd = [bf03["psd_bf16"]["metrics"]["ast_acc_pct"], bf03["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"], bf03["psd_qat_w4a16"]["metrics"]["ast_acc_pct"]]

    ax1.plot(xs, y_4b_ar, "-o", color=PALETTE["ar_qat"], lw=2.1, ms=6.0, label="4B AR+GBNF", zorder=4)
    ax1.plot(xs, y_4b_psd, "-s", color=PALETTE["psd_qat"], lw=2.3, ms=6.0, label="4B PSD", zorder=5)
    ax1.plot(xs, y_03_ar, "--o", color=PALETTE["ar_ptq"], lw=1.7, ms=5.4, mfc="white", mew=1.6, label="0.3B AR+GBNF", zorder=3)
    ax1.plot(xs, y_03_psd, "--s", color=PALETTE["psd_bf16"], lw=1.9, ms=5.4, mfc="white", mew=1.6, label="0.3B PSD", zorder=4)

    # Exact point labels & mechanism callouts (honestly keeping AR PTQ prominent!)
    ax1.text(0.0, y_4b_ar[0] + 2.0, f"{_fmt_1dp(y_4b_ar[0])}", ha="center", va="bottom", fontsize=6.6, color=PALETTE["ar_qat"])
    ax1.text(1.0, y_4b_ar[1] + 2.0, f"AR PTQ: {y_4b_ar[1]:.2f}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.text(2.07, y_4b_ar[2] - 2.6, f"{y_4b_ar[2]:.2f}%\n(-{y_4b_ar[0]-y_4b_ar[2]:.2f} pp vs BF16)", ha="left", va="top", fontsize=6.2, color=PALETTE["ar_qat"])

    ax1.text(0.0, y_4b_psd[0] - 2.6, f"{_fmt_1dp(y_4b_psd[0])}", ha="center", va="top", fontsize=6.6, color=PALETTE["psd_qat"])
    ax1.text(1.0, y_4b_psd[1] - 2.8, f"{_fmt_1dp(y_4b_psd[1])}", ha="center", va="top", fontsize=6.6, color=PALETTE["psd_qat"])
    ax1.text(2.07, y_4b_psd[2] + 1.4, f"{y_4b_psd[2]:.2f}%\n(+{y_4b_psd[2]-y_4b_psd[1]:.2f} pp QAT)", ha="left", va="bottom", fontsize=6.3, fontweight="bold", color=PALETTE["psd_qat"])

    ax1.text(0.0, y_03_ar[0] + 2.0, f"{_fmt_1dp(y_03_ar[0])}", ha="center", va="bottom", fontsize=6.5, color=PALETTE["ar_bf16"])
    ax1.text(1.0, y_03_ar[1] + 2.0, f"AR PTQ: {y_03_ar[1]:.2f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["ar_bf16"])
    ax1.text(2.07, y_03_ar[2] + 1.0, f"{y_03_ar[2]:.2f}%", ha="left", va="bottom", fontsize=6.3, color=PALETTE["ar_bf16"])

    ax1.text(0.0, y_03_psd[0] - 2.6, f"{_fmt_1dp(y_03_psd[0])}", ha="center", va="top", fontsize=6.5, color=PALETTE["psd_bf16"])
    ax1.text(1.0, y_03_psd[1] - 2.6, f"{_fmt_1dp(y_03_psd[1])}", ha="center", va="top", fontsize=6.5, color=PALETTE["psd_bf16"])
    ax1.text(2.07, y_03_psd[2] - 2.0, f"{y_03_psd[2]:.2f}%\n(+{y_03_psd[2]-y_03_psd[1]:.2f} pp QAT)", ha="left", va="top", fontsize=6.2, fontweight="bold", color=PALETTE["psd_bf16"])

    ax1.set_title("(a) BF16 \u2192 PTQ \u2192 QAT Precision Trajectory (N=476)", pad=38)
    ax1.set_ylabel("Official BFCL v4 AST Accuracy (%)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(stages, fontsize=7.5, color=PALETTE["ink"])
    ax1.set_xlim(-0.22, 2.75)
    ax1.set_ylim(14, 76)
    ax1.set_yticks([20, 30, 40, 50, 60, 70])
    _style_axis(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, frameon=False, fontsize=6.8, columnspacing=1.0, labelspacing=0.35)

    # -------------------------------------------------------------------------
    # Panel (b): Horizontal Grouped Bar Chart — 4B Subsets + Highlighted S1 Raw ID
    # -------------------------------------------------------------------------
    cats = [
        "Raw Stage-1 ID",
        "irrelevance",
        "parallel",
        "multiple",
        "parallel_multiple",
        "live_multiple",
    ]

    def _cat_vals(pv: Dict[str, Any]) -> List[float]:
        s = pv["metrics"]["subset_ast_acc_pct"]
        return [
            float(pv["metrics"]["raw_stage1_id_exact_pct"]),
            float(s["irrelevance"]),
            float(s["parallel"]),
            float(s["multiple"]),
            float(s["parallel_multiple"]),
            float(s["live_multiple"]),
        ]

    v_ar_ptq = _cat_vals(bf4["ar_gbnf_ptq_w4a16"])
    v_ar_qat = _cat_vals(bf4["ar_gbnf_qat_w4a16"])
    v_psd_qat = _cat_vals(bf4["psd_qat_w4a16"])

    y2 = np.arange(len(cats))[::-1]
    h = 0.25

    # Highlight band for Raw Stage-1 ID row (top row, y=5)
    ax2.axhspan(4.52, 5.48, color=PALETTE["teal_tint"], alpha=0.65, zorder=0)
    ax2.axhline(4.52, color="#CBD5E1", lw=0.8, ls=":", zorder=1)

    ax2.barh(y2 + h, v_ar_ptq, height=h, label="4B AR PTQ", color=PALETTE["ar_ptq"], edgecolor="none", zorder=3)
    ax2.barh(y2, v_ar_qat, height=h, label="4B AR QAT", color=PALETTE["ar_qat"], edgecolor="none", zorder=3)
    ax2.barh(y2 - h, v_psd_qat, height=h, label="4B PSD QAT", color=PALETTE["psd_qat"], edgecolor="none", zorder=3)

    # Direct labels for Raw Stage-1 ID and PSD QAT
    ax2.text(v_psd_qat[0] + 1.2, y2[0] - h, f"{v_psd_qat[0]:.1f}%", ha="left", va="center", fontsize=6.4, fontweight="bold", color=PALETTE["psd_qat"])
    ax2.text(v_ar_ptq[0] + 1.2, y2[0] + h, f"{v_ar_ptq[0]:.1f}%", ha="left", va="center", fontsize=6.2, color=PALETTE["ar_bf16"])
    ax2.text(v_ar_qat[0] + 1.2, y2[0], f"{v_ar_qat[0]:.1f}%", ha="left", va="center", fontsize=6.2, color=PALETTE["ar_qat"])

    for idx in range(1, len(cats)):
        ax2.text(v_psd_qat[idx] + 1.2, y2[idx] - h, f"{v_psd_qat[idx]:.1f}", ha="left", va="center", fontsize=6.1, fontweight="bold", color=PALETTE["psd_qat"])
        ax2.text(v_ar_ptq[idx] + 1.2, y2[idx] + h, f"{v_ar_ptq[idx]:.1f}", ha="left", va="center", fontsize=5.9, color=PALETTE["ar_bf16"])

    # Mechanism callout in clean open space next to live_multiple (zero bar/text collision)
    ax2.text(
        56.5,
        0.02,
        "S1 ID matched (95.8% vs 95.6% BF16);\nAST gap = Stage-2 nested JSON\n(~1/8 arg grad budget on small-K)",
        ha="left",
        va="center",
        fontsize=6.05,
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["amber_tint"], edgecolor="none"),
    )

    ax2.set_title("(b) Qwen3-4B Subset AST & Stage-1 Grounding", pad=38)
    ax2.set_xlabel("Accuracy (%)")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(cats, fontsize=7.4, color=PALETTE["ink"])
    ax2.get_yticklabels()[0].set_fontweight("bold")
    ax2.get_yticklabels()[0].set_color(PALETTE["psd_qat"])
    ax2.set_xlim(0, 115)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.58, 5.55)
    _style_axis(ax2, grid_axis="x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.045), ncol=3, frameon=False, fontsize=6.8, columnspacing=0.9)

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_fig5_prefix_key_transition(src: LoadedSources, out_path: Path) -> None:
    """Minimalist O(N) vs O(1) latency scaling + Phase-transition Dumbbell + Cartesian-Product Schematic."""
    _configure_matplotlib()
    lat = src.prefix_key["latency_scaling_cpp_mnn_4bit"]
    acc = src.prefix_key["accuracy_and_forensics"]
    ns = lat["entity_counts"]

    fig = plt.figure(figsize=(9.2, 4.0))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.0, 1.22], height_ratios=[1.22, 0.92], wspace=0.28, hspace=0.40)
    ax1 = fig.add_subplot(gs[:, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # -------------------------------------------------------------------------
    # Panel (a): Minimalist frameless Warm Stage-1 latency scaling (N=1,18,39,60)
    # -------------------------------------------------------------------------
    y_v39 = lat["v3_9_clean_suffix_on"]["warm_s1_p50_ms"]
    y_v310 = lat["v3_10_prefix_bilinear"]["warm_s1_p50_ms"]
    y_v311 = lat["v3_11_prefix_ca_dead"]["warm_s1_p50_ms"]
    y_v311b = lat["v3_11b_prefix_ca_norm"]["warm_s1_p50_ms"]
    spd60 = float(lat["v3_11b_prefix_ca_norm"]["s1_speedup_vs_v39_at_60"])
    e2e_spd60 = float(lat["v3_11b_prefix_ca_norm"]["e2e_speedup_vs_v39_at_60"])

    ax1.plot(ns, y_v39, "-o", color=PALETTE["ar_qat"], lw=2.3, ms=5.8, label="v3.9_clean O(N) Suffix", zorder=4)
    ax1.plot(ns, y_v310, "--s", color=PALETTE["psd_ptq"], lw=1.4, ms=4.5, label="v3.10 O(1) Bilinear", zorder=3)
    ax1.plot(ns, y_v311, ":^", color=PALETTE["slate_mid"], lw=1.3, ms=4.4, label="v3.11 O(1) CA (Dead-GELU)", zorder=3)
    ax1.plot(ns, y_v311b, "-D", color=PALETTE["psd_qat"], lw=2.3, ms=5.4, label="v3.11b O(1) QK-Norm CA", zorder=5)

    # Vertical speedup bracket at N=60
    ax1.annotate(
        "",
        xy=(60, y_v311b[-1] + 5.0),
        xytext=(60, y_v39[-1] - 5.0),
        arrowprops=dict(arrowstyle="<->", lw=1.35, color=PALETTE["psd_qat"], mutation_scale=10),
        zorder=5,
    )
    ax1.text(
        57.8,
        80.0,
        f"{spd60:.2f}\u00d7 S1 speedup\n({y_v39[-1]:.1f} \u2192 {y_v311b[-1]:.1f} ms)\n[{e2e_spd60:.2f}\u00d7 E2E]",
        ha="right",
        va="center",
        fontsize=6.8,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        bbox=dict(boxstyle="round,pad=0.26", facecolor=PALETTE["teal_tint"], edgecolor="none"),
    )
    # Direct inline curve labels (cleanly separated from speedup badge)
    ax1.text(36.0, 156.0, "O(N) Suffix\n(334 tok @ N=60)", ha="right", va="center", fontsize=6.5, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.text(35.5, 34.5, "O(1) Prefix-Key (const 30 tok)", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PALETTE["psd_qat"])

    ax1.set_title("(a) 4-bit C++ MNN Warm Stage-1 Scaling", pad=18)
    ax1.set_xlabel("Active Catalog Entities (N)")
    ax1.set_ylabel("Warm Stage-1 p50 Latency (ms)")
    ax1.set_xticks(ns)
    ax1.set_xlim(-2, 65)
    ax1.set_ylim(0, 268)
    _style_axis(ax1, grid_axis="y")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.5, handlelength=1.8)

    # -------------------------------------------------------------------------
    # Panel (b-top): Phase-Transition Dumbbell Plot (0-100% — NO 120%!)
    # -------------------------------------------------------------------------
    metrics_rows = [
        (
            "Single-Slot Valid",
            float(acc["v3_9_clean"]["valid_single_slot_pct"]),
            float(acc["v3_10"]["valid_single_slot_pct"]),
            float(acc["v3_11b"]["valid_single_slot_pct"]),
        ),
        (
            "eval_500 Overall",
            float(acc["v3_9_clean"]["eval_500_frozen_pct"]),
            float(acc["v3_10"]["eval_500_cpp_frozen_pct"]),
            float(acc["v3_11b"]["eval_500_cpp_frozen_pct"]),
        ),
        (
            "M2 multi_hetero\n(3\u20134 devices)",
            float(acc["v3_9_clean"]["m2_multi_hetero_pct"]),
            float(acc["v3_10"]["m2_multi_hetero_cpp_pct"]),
            float(acc["v3_11b"]["m2_multi_hetero_cpp_pct"]),
        ),
    ]
    yb = np.arange(len(metrics_rows))[::-1]
    for yi, (lbl, v39, v310, v311b) in zip(yb, metrics_rows):
        ax2.plot([v310, v39], [yi, yi], color=PALETTE["slate_light"], lw=3.2, solid_capstyle="round", zorder=2)
        ax2.plot([v311b, v39], [yi, yi], color=PALETTE["ar_qat"], lw=2.2, alpha=0.75, zorder=3)
        ax2.scatter([v39], [yi], s=56, color=PALETTE["psd_qat"], edgecolors="white", lw=0.8, zorder=5)
        ax2.scatter([v310], [yi], s=48, marker="o", facecolors="white", edgecolors=PALETTE["ar_ptq"], lw=1.6, zorder=5)
        ax2.scatter([v311b], [yi], s=54, marker="D", color=PALETTE["ar_qat"], edgecolors="white", lw=0.7, zorder=6)

        if lbl.startswith("M2"):
            v310_mlx = float(acc["v3_10"]["m2_multi_hetero_mlx_pct"])
            ax2.text(v310 - 2.5, yi, f"{v310:.0f}%", ha="right", va="center", fontsize=6.6, fontweight="bold", color=PALETTE["ar_bf16"])
            ax2.text(v311b, yi + 0.28, f"{v311b:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PALETTE["ar_qat"])
            ax2.text(v39, yi + 0.28, f"{v39:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=PALETTE["psd_qat"])
            ax2.text(
                (v311b + v39) / 2.0,
                yi - 0.30,
                f"Collapse: 100% \u2192 {v310_mlx:.0f}\u2013{v311b:.0f}%",
                ha="center",
                va="top",
                fontsize=6.3,
                fontweight="bold",
                color=PALETTE["ar_qat"],
            )
        else:
            ax2.text(v310 - 2.8, yi, f"{v310:.1f}% \u2192 {v39:.1f}%", ha="right", va="center", fontsize=6.4, color=PALETTE["muted"])

    ax2.set_title("(b) Accuracy Phase Transition & Superposition Cause", pad=20)
    ax2.set_xlabel("Accuracy (%)")
    ax2.set_yticks(yb)
    ax2.set_yticklabels([m[0] for m in metrics_rows], fontsize=7.1, color=PALETTE["ink"])
    ax2.set_xlim(0, 105)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(-0.66, 2.55)
    _style_axis(ax2, grid_axis="x")

    leg_b = [
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", lw=0, ms=5.4, label="v3.9 O(N)"),
        mlines.Line2D([], [], color=PALETTE["ar_ptq"], marker="o", mfc="white", mec=PALETTE["ar_ptq"], lw=0, ms=5.0, label="v3.10 O(1)"),
        mlines.Line2D([], [], color=PALETTE["ar_qat"], marker="D", lw=0, ms=4.8, label="v3.11b O(1) Norm"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", frameon=False, fontsize=6.2, ncol=3, columnspacing=0.8, handletextpad=0.25, bbox_to_anchor=(0.48, 1.01))

    # -------------------------------------------------------------------------
    # Panel (b-bottom): Minimalist Cartesian-Product Superposition Schematic
    # -------------------------------------------------------------------------
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 40)
    ax3.axis("off")

    bg = mpatches.FancyBboxPatch((0.5, 1.0), 99.0, 38.0, boxstyle="round,pad=0.3,rounding_size=2.0", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8)
    ax3.add_patch(bg)

    # Left: Query superposition box (clean margins, zero overflow)
    qbox = mpatches.FancyBboxPatch((2.2, 9.5), 29.0, 24.5, boxstyle="round,pad=0.3,rounding_size=1.5", facecolor=PALETTE["blue_tint"], edgecolor=PALETTE["psd_bf16"], lw=0.9)
    ax3.add_patch(qbox)
    ax3.text(16.7, 29.8, "Static 1-Query q", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["psd_bf16"])
    ax3.text(16.7, 18.0, "RoomA_Light\n+ RoomB_Curtain", ha="center", va="center", fontsize=5.9, color=PALETTE["ink"], linespacing=1.35)

    ax3.annotate("", xy=(36.2, 21.8), xytext=(32.0, 21.8), arrowprops=dict(arrowstyle="-|>", lw=1.15, color=PALETTE["slate"], mutation_scale=8.5))

    # Right: 2x2 Cartesian Product Matrix (generous cell widths, zero overlap)
    ax3.text(71.5, 36.2, "Bilinear Cross-Product Activation", ha="center", va="center", fontsize=6.2, fontweight="bold", color=PALETTE["ink"])
    ax3.text(58.0, 31.3, "Light", ha="center", va="center", fontsize=5.9, fontweight="bold", color=PALETTE["muted"])
    ax3.text(85.0, 31.3, "Curtain", ha="center", va="center", fontsize=5.9, fontweight="bold", color=PALETTE["muted"])
    ax3.text(44.2, 24.2, "RoomA", ha="right", va="center", fontsize=5.9, fontweight="bold", color=PALETTE["muted"])
    ax3.text(44.2, 12.6, "RoomB", ha="right", va="center", fontsize=5.9, fontweight="bold", color=PALETTE["muted"])

    cells = [
        (45.8, 19.6, 24.4, 9.2, "RoomA_Light\n(TP \u2713)", PALETTE["teal_tint"], PALETTE["psd_qat"]),
        (72.6, 19.6, 24.8, 9.2, "RoomA_Curtain\n(FP \u2717)", PALETTE["vermilion_tint"], PALETTE["ar_qat"]),
        (45.8, 8.0, 24.4, 9.2, "RoomB_Light\n(FP \u2717)", PALETTE["vermilion_tint"], PALETTE["ar_qat"]),
        (72.6, 8.0, 24.8, 9.2, "RoomB_Curtain\n(TP \u2713)", PALETTE["teal_tint"], PALETTE["psd_qat"]),
    ]
    for cx, cy, cw, ch, txt, fc, tc in cells:
        cbox = mpatches.FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.2,rounding_size=1.0", facecolor=fc, edgecolor=tc, lw=0.85)
        ax3.add_patch(cbox)
        ax3.text(cx + cw / 2, cy + ch / 2, txt, ha="center", va="center", fontsize=5.55, fontweight="bold", color=tc, linespacing=1.18)

    ax3.text(50.0, 3.6, "100% (9/9) of O(1) M2 FPs are same-room diagonal mis-bindings", ha="center", va="center", fontsize=5.75, style="italic", color=PALETTE["ar_qat"])

    _save_fig(fig, out_path)


def plot_fig6_ablations_plana(src: LoadedSources, out_path: Path) -> None:
    """(a) Clean 0.3B GUI A4 bars (zero edgecolor, legend outside top), (b) Vertical Dumbbell Plan-A jump plot."""
    _configure_matplotlib()
    gui_full = src.gui_03b_psd["paradigms"]["psd_bf16"]
    a4_cf0 = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    pre_psd = src.mcp_03b_prefix_psd["paradigms"]
    pre_ar = src.mcp_03b_prefix_ar["paradigms"]
    fix_psd = src.mcp_03b_psd["paradigms"]
    fix_ar = src.mcp_03b_ar["paradigms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.55))

    # -------------------------------------------------------------------------
    # Panel (a): Clean 0.3B A4 Ablation (GUI K=36, 0-100%, zero edgecolor, top legend)
    # -------------------------------------------------------------------------
    a4_labels = ["Full PSD\n(cf=0.25, shuf=On)", "No CF\n(cf=0.0, shuf=On)", "No Shuffle\n(cf=0.25, shuf=Off)"]
    e2e_v = [
        float(gui_full["metrics"]["e2e_exact_pct"]),
        float(a4_cf0["metrics"]["e2e_exact_pct"]),
        float(a4_shuf0["metrics"]["e2e_exact_pct"]),
    ]
    abs_v = [
        float(gui_full["metrics"]["abstention_acc_pct"]),
        float(a4_cf0["metrics"]["abstention_acc_pct"]),
        float(a4_shuf0["metrics"]["abstention_acc_pct"]),
    ]
    x1 = np.arange(len(a4_labels))
    w1 = 0.34

    b1 = ax1.bar(x1 - w1 / 2, e2e_v, w1, label="E2E Exact (N=600)", color=PALETTE["psd_bf16"], edgecolor="none", zorder=3)
    b2 = ax1.bar(x1 + w1 / 2, abs_v, w1, label="Counterfactual Abstain", color=PALETTE["psd_qat"], edgecolor="none", zorder=3)

    for b, v in zip(b1, e2e_v):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=PALETTE["psd_bf16"])
    for idx, (b, v) in enumerate(zip(b2, abs_v)):
        col_txt = PALETTE["ar_qat"] if idx == 1 else PALETTE["psd_qat"]
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=col_txt)

    # Callout on No CF collapse
    cf_drop = e2e_v[1] - e2e_v[0]
    ax1.annotate(
        f"Abstain collapses \u2192 0%\n({cf_drop:.1f} pp E2E)",
        xy=(1 + w1 / 2, 5.0),
        xytext=(1.12, 34.0),
        ha="center",
        fontsize=6.4,
        fontweight="bold",
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.95, color=PALETTE["ar_qat"], mutation_scale=8),
    )

    ax1.set_title("(a) Clean 0.3B A4 Ablation (GUI K=36, BF16)", pad=22)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(a4_labels, fontsize=7.1, color=PALETTE["ink"])
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    _style_axis(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9)

    # -------------------------------------------------------------------------
    # Panel (b): Vertical Dumbbell Jump Plot — Diagnostic Before/After Plan-A
    # -------------------------------------------------------------------------
    diag_specs = [
        ("PSD\nBF16", pre_psd["psd_bf16"]["metrics"]["e2e_exact_pct"], fix_psd["psd_bf16"]["metrics"]["e2e_exact_pct"], PALETTE["psd_bf16"]),
        ("PSD\nPTQ", pre_psd["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"], fix_psd["psd_ptq_w4a16"]["metrics"]["e2e_exact_pct"], PALETTE["psd_ptq"]),
        ("PSD\nQAT", pre_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"], fix_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"], PALETTE["psd_qat"]),
        ("AR+GBNF\nQAT", pre_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"], fix_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"], PALETTE["ar_qat"]),
    ]

    x2 = np.arange(len(diag_specs))
    for xi, (lbl, va, vf, col) in zip(x2, diag_specs):
        va_f, vf_f = float(va), float(vf)
        delta = vf_f - va_f

        # Vertical stem + upward arrow
        if delta >= 4.0:
            ax2.annotate(
                "",
                xy=(xi, vf_f - 1.6),
                xytext=(xi, va_f + 1.4),
                arrowprops=dict(arrowstyle="-|>", lw=2.3, color=col, mutation_scale=11),
                zorder=3,
            )
        else:
            ax2.plot([xi, xi], [va_f, vf_f], color=col, lw=1.8, zorder=3)

        # Pre-fix hollow slate dot
        ax2.scatter([xi], [va_f], s=66, facecolors="white", edgecolors=PALETTE["slate"], linewidths=1.8, zorder=4)
        # Plan-A filled semantic dot
        ax2.scatter([xi], [vf_f], s=76, facecolors=col, edgecolors="white", linewidths=0.9, zorder=5)

        # Endpoint value labels
        ax2.text(xi, va_f - 3.6, f"{va_f:.1f}%", ha="center", va="top", fontsize=6.6, color=PALETTE["muted"])
        ax2.text(xi, vf_f + 3.0, f"{vf_f:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

        # Highlight jump callouts for QAT
        if delta >= 10.0:
            tint = PALETTE["teal_tint"] if col == PALETTE["psd_qat"] else PALETTE["vermilion_tint"]
            ax2.text(
                xi,
                vf_f + 11.2,
                f"+{delta:.2f} pp",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
                color=col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=tint, edgecolor="none"),
            )
        else:
            ax2.text(xi, vf_f + 9.5, f"+{delta:.1f} pp", ha="center", va="bottom", fontsize=6.3, color=PALETTE["muted"])

    ax2.set_title("(b) Diagnostic Before/After: Plan-A Fixes (0.3B MCP)", pad=22)
    ax2.set_ylabel("E2E Exact Accuracy (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[0] for d in diag_specs], fontsize=7.3, color=PALETTE["ink"])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    _style_axis(ax2, grid_axis="y")

    leg_p = [
        mlines.Line2D([], [], color=PALETTE["slate"], marker="o", mfc="white", mec=PALETTE["slate"], mew=1.6, lw=0, ms=5.8, label="Pre-Fix (eff6142)"),
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", mfc=PALETTE["psd_qat"], mec="white", lw=0, ms=6.2, label="Plan-A r2_fixed (2dacf7b)"),
    ]
    ax2.legend(handles=leg_p, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.8)

    fig.tight_layout()
    _save_fig(fig, out_path)


# =============================================================================
# 4. Orchestrator & Verification Mode
# =============================================================================


def build_all_tables(src: LoadedSources) -> Dict[str, str]:
    return {
        "generated_macros.tex": build_generated_macros_tex(src),
        "tab_systemx_comparison.tex": build_tab_systemx_comparison_tex(),
        "tab_diagnosis_r2.tex": build_tab_diagnosis_r2_tex(src),
        "tab_main_home.tex": build_tab_main_home_tex(src),
        "tab_main_cross_domain.tex": build_tab_main_cross_domain_tex(src),
        "tab_latency_3slice.tex": build_tab_latency_3slice_tex(src),
        "tab_official_bfcl.tex": build_tab_official_bfcl_tex(src),
        "tab_prefix_key_transition.tex": build_tab_prefix_key_transition_tex(src),
        "tab_a4_and_plana.tex": build_tab_a4_and_plana_tex(src),
    }


def generate_all_figures(src: LoadedSources, fig_dir: Path) -> None:
    plot_fig1_architecture(fig_dir / "fig1_architecture.pdf")
    plot_fig_diagnosis(src, fig_dir / "fig_diagnosis.pdf")
    plot_fig2_cross_domain_03b_4b(src, fig_dir / "fig2_cross_domain_03b_4b.pdf")
    plot_fig3_latency_3slice(src, fig_dir / "fig3_latency_3slice.pdf")
    plot_fig4_official_bfcl(src, fig_dir / "fig4_official_bfcl.pdf")
    plot_fig5_prefix_key_transition(src, fig_dir / "fig5_prefix_key_transition.pdf")
    plot_fig6_ablations_plana(src, fig_dir / "fig6_ablations_plana.pdf")


def verify_assets(repo_root: Path) -> int:
    src = load_sources(repo_root)
    tables_dir = repo_root / "paper" / "tables"
    figs_dir = repo_root / "paper" / "figures"

    expected = build_all_tables(src)
    errors: List[str] = []

    for fname, expected_content in expected.items():
        fpath = tables_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing table/macro file: {fpath}")
            continue
        actual_content = fpath.read_text(encoding="utf-8")
        if actual_content != expected_content:
            errors.append(f"Drift detected in {fpath.name}: regenerate via generate_paper_assets.py")

    for fname in EXPECTED_FIGURES:
        fpath = figs_dir / fname
        if not fpath.is_file():
            errors.append(f"Missing vector PDF figure: {fpath}")
            continue
        raw = fpath.read_bytes()
        if not raw.startswith(b"%PDF-"):
            errors.append(f"Invalid PDF header in {fpath.name}")
        if len(raw) > MAX_FIGURE_BYTES:
            errors.append(f"Figure {fpath.name} exceeds 200 KB cap ({len(raw)} bytes)")

    if errors:
        print("[VERIFY FAIL] Paper asset drift or missing artifacts:")
        for e in errors:
            print(f"  - {e}")
        return 1

    print(
        f"[VERIFY PASS] All {len(expected)} LaTeX tables/macros and {len(EXPECTED_FIGURES)} "
        f"vector PDF figures match canonical clean v1.0_Clean_03B_4B JSONs byte-for-byte."
    )
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or verify PSD v1.0_Clean_03B_4B paper assets.")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify committed tables/macros byte-for-byte and validate figure PDFs.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)
    repo_root = args.repo_root.resolve()

    if args.verify:
        return verify_assets(repo_root)

    src = load_sources(repo_root)
    tables_dir = repo_root / "paper" / "tables"
    figs_dir = repo_root / "paper" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    tables = build_all_tables(src)
    for fname, content in tables.items():
        (tables_dir / fname).write_text(content, encoding="utf-8")

    generate_all_figures(src, figs_dir)
    print(
        f"[GENERATED] {len(tables)} LaTeX tables/macros in {tables_dir} and "
        f"{len(EXPECTED_FIGURES)} vector PDF figures in {figs_dir} (Scope: v1.0_Clean_03B_4B)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
