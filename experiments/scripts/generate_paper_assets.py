#!/usr/bin/env python3
"""Deterministic paper asset generator for Pointer-Slot Decoding.

Reads the experiment JSON artifacts
(0.3B + 4B on identical NVIDIA A100-SXM4-40GB, plus read-only real 4-bit MLX / C++ MNN
Benchmark #1 and O(N)-vs-O(1) Prefix-Key transition summaries):
  - experiments/benchmark1_home_control/baseline_summary.json
  - experiments/benchmark1_home_control/prefix_key_transition_summary.json
  - experiments/phase4b_clean/official_bfcl/{mnn_03b,qwen3_4b}/results_summary.json
  - experiments/phase4b_clean/official_bfcl/official_bfcl_eval_parity.json
  - experiments/phase4b_clean_r2/batch1_03b/mnn_pocket_03b_{mcp,gui}_{psd,ar_qat}/results_summary.json
  - experiments/phase4b_clean_r2/batch1_03b/{a4_cf000_shuffle_on,a4_cf025_shuffle_off}/results_summary.json
  - experiments/phase4b_clean/batch1_03b/mnn_pocket_03b_mcp_{psd,ar_qat}/results_summary.json  (unfloored diagnostic)
  - experiments/phase4b_clean/batch2_4b/qwen3_4b_{mcp,gui}_{psd,ar_qat}/results_summary.json

Deterministically generates:
  - LaTeX tables & numeric macros under paper/tables/ (12 files):
      * generated_macros.tex
      * tab_systemx_comparison.tex
      * tab_diagnosis_r2.tex
      * tab_main_home.tex
      * tab_main_cross_domain.tex
      * tab_3seed_mcp.tex
      * tab_latency_3slice.tex
      * tab_xgrammar_and_mlx_latency.tex
      * tab_official_bfcl.tex
      * tab_stage2_calibration.tex
      * tab_prefix_key_transition.tex
      * tab_ablations.tex
  - Localized Simplified Chinese LaTeX tables under paper/zh/tables/ (7 files, when paper/zh/ exists)
  - Vector PDF figures under paper/figures/ (8 files, < 200 KB each):
      * fig1_architecture.pdf
      * fig_diagnosis.pdf
      * fig2_cross_domain_03b_4b.pdf
      * fig3_latency_3slice.pdf
      * fig4_official_bfcl.pdf
      * fig5_prefix_key_transition.pdf
      * fig6_ablations_stabilized.pdf
      * fig7_calibration_and_breakeven.pdf

Passing ``--verify`` checks every generated ``.tex`` file against the
source JSONs and validates all ``.pdf`` figures (existence, PDF header, size < 200 KB).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import subprocess
import sys
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import matplotlib
from scipy.stats import binomtest

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.lines as mlines  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colorblind-safe semantic palette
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
    "tab_3seed_mcp.tex",
    "tab_latency_3slice.tex",
    "tab_xgrammar_and_mlx_latency.tex",
    "tab_official_bfcl.tex",
    "tab_stage2_calibration.tex",
    "tab_prefix_key_transition.tex",
    "tab_ablations.tex",
)

EXPECTED_ZH_TABLES: Tuple[str, ...] = (
    "tab_main_cross_domain.tex",
    "tab_3seed_mcp.tex",
    "tab_latency_3slice.tex",
    "tab_xgrammar_and_mlx_latency.tex",
    "tab_official_bfcl.tex",
    "tab_stage2_calibration.tex",
    "tab_ablations.tex",
)

EXPECTED_FIGURES: Tuple[str, ...] = (
    "fig1_architecture.pdf",
    "fig_diagnosis.pdf",
    "fig2_cross_domain_03b_4b.pdf",
    "fig3_latency_3slice.pdf",
    "fig4_official_bfcl.pdf",
    "fig5_prefix_key_transition.pdf",
    "fig6_ablations_stabilized.pdf",
    "fig7_calibration_and_breakeven.pdf",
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
        return "--"
    s = f"{float(val):.{decimals}f}\\%"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_num(val: Optional[float], decimals: int = 4, bold: bool = False) -> str:
    if val is None:
        return "--"
    s = f"{float(val):.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_pp(val: Optional[float], decimals: int = 2, signed: bool = True, bold: bool = False) -> str:
    if val is None:
        return "--"
    v = float(val)
    if signed:
        sign = "+" if v > 0 else ("$-$" if v < 0 else "")
        s = f"{sign}{abs(v):.{decimals}f}~pp"
    else:
        s = f"{v:.{decimals}f}~pp"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_ms(val: Optional[float], decimals: int = 1, bold: bool = False) -> str:
    if val is None:
        return "--"
    s = f"{float(val):.{decimals}f}"
    return f"\\textbf{{{s}}}" if bold else s


def _fmt_ms_unit(val: Optional[float], decimals: int = 2, bold: bool = False) -> str:
    if val is None:
        return "--"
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


def _two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> Tuple[float, float, float, float]:
    p1 = k1 / n1
    p2 = k2 / n2
    diff = p1 - p2
    p_pool = (k1 + k2) / (n1 + n2)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2))
    z = diff / se_pool if se_pool > 0 else 0.0
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    se_unpooled = math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
    ci95_pp = 1.959963984540054 * se_unpooled * 100.0
    return round(diff * 100.0, 2), round(z, 2), p_val, round(ci95_pp, 2)


def _mcnemar_exact(a: List[int], b: List[int]) -> Dict[str, Any]:
    assert len(a) == len(b)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n_disc = b10 + b01
    p = float(binomtest(b10, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"n": len(a), "b10": b10, "b01": b01, "p": p}


def _fmt_p_tex(p: float) -> str:
    if p < 1e-6:
        return r"$<10^{-6}$"
    if p < 1e-4:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0**exp)
        return f"${mant:.2f}\\times 10^{{{exp}}}$"
    return f"{p:.4f}"


def _p_slice_opt(pv: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    lat = pv.get("latency")
    if not isinstance(lat, dict):
        return None
    slices = lat.get("slices")
    if not isinstance(slices, dict):
        return None
    return slices.get(name)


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
    # Same-GPU ablation, 3-seed, XGrammar, BFCL, and calibration artifacts
    mcp_4b_ar_floored: Dict[str, Any]
    t2_03b_bfcl_s2: Dict[str, Any]
    bfcl_03b_ar8: Dict[str, Any]
    bfcl_4b_s2: Dict[str, Any]
    b2_s43_psd: Dict[str, Any]
    b2_s43_ar: Dict[str, Any]
    b2_s44_psd: Dict[str, Any]
    b2_s44_ar: Dict[str, Any]
    b1_a100_a2_no_rms: Dict[str, Any]
    b1_a100_a2_no_margin: Dict[str, Any]
    b1_a100_a2_route_first: Dict[str, Any]
    b1_a100_a3_freeze: Dict[str, Any]
    b1_a100_a3_nokl: Dict[str, Any]
    t1_l4_a2_no_rms: Dict[str, Any]
    t1_l4_a2_no_margin: Dict[str, Any]
    t1_l4_a2_route_first: Dict[str, Any]
    t1_l4_a2_lower: Dict[str, Any]
    t1_l4_a3_freeze: Dict[str, Any]
    t1_l4_a3_nokl: Dict[str, Any]
    t1_l4_a4_cf000_off: Dict[str, Any]
    t4_xgrammar: Dict[str, Any]
    s2_conf_03b_mcp: Dict[str, Any]
    # Pure Apple MLX 4-bit M2 Ultra same-hardware latency control
    p14_mlx_m2ultra: Dict[str, Any]


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required experiment JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_sources(repo_root: Path) -> LoadedSources:
    exp = repo_root / "experiments"
    p13 = exp / "phase13_v12"
    p14 = exp / "phase14_mlx"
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
        mcp_4b_ar_floored=_load_json(
            p13 / "track3_4b_mcp_ar_qat_plana" / "qwen3_4b_mcp_ar_qat" / "results_summary.json"
        ),
        t2_03b_bfcl_s2=_load_json(
            p13 / "track2_03b_bfcl_s2_aligned" / "mnn_pocket_03b_bfcl_v12_s2_aligned" / "results_summary.json"
        ),
        bfcl_03b_ar8=_load_json(
            p13 / "route_b3_a100_bfcl" / "mnn_pocket_03b_bfcl_v12_ar_8ep_ctrl" / "results_summary.json"
        ),
        bfcl_4b_s2=_load_json(
            p13 / "route_b3_a100_bfcl" / "qwen3_4b_bfcl_v12_s2_aligned" / "results_summary.json"
        ),
        b2_s43_psd=_load_json(p13 / "route_b2_a100_3seed" / "seed43_psd" / "results_summary.json"),
        b2_s43_ar=_load_json(p13 / "route_b2_a100_3seed" / "seed43_ar_qat" / "results_summary.json"),
        b2_s44_psd=_load_json(p13 / "route_b2_a100_3seed" / "seed44_psd" / "results_summary.json"),
        b2_s44_ar=_load_json(p13 / "route_b2_a100_3seed" / "seed44_ar_qat" / "results_summary.json"),
        b1_a100_a2_no_rms=_load_json(p13 / "route_b1_a100_track1" / "a2_no_rms" / "results_summary.json"),
        b1_a100_a2_no_margin=_load_json(p13 / "route_b1_a100_track1" / "a2_no_margin" / "results_summary.json"),
        b1_a100_a2_route_first=_load_json(p13 / "route_b1_a100_track1" / "a2_route_first" / "results_summary.json"),
        b1_a100_a3_freeze=_load_json(p13 / "route_b1_a100_track1" / "a3_freeze_stage1" / "results_summary.json"),
        b1_a100_a3_nokl=_load_json(p13 / "route_b1_a100_track1" / "a3_no_kl_anchor" / "results_summary.json"),
        t1_l4_a2_no_rms=_load_json(p13 / "track1_03b_ablations" / "a2_no_rms" / "results_summary.json"),
        t1_l4_a2_no_margin=_load_json(p13 / "track1_03b_ablations" / "a2_no_margin" / "results_summary.json"),
        t1_l4_a2_route_first=_load_json(p13 / "track1_03b_ablations" / "a2_route_first" / "results_summary.json"),
        t1_l4_a2_lower=_load_json(p13 / "track1_03b_ablations" / "a2_lower_bound" / "results_summary.json"),
        t1_l4_a3_freeze=_load_json(p13 / "track1_03b_ablations" / "a3_freeze_stage1" / "results_summary.json"),
        t1_l4_a3_nokl=_load_json(p13 / "track1_03b_ablations" / "a3_no_kl_anchor" / "results_summary.json"),
        t1_l4_a4_cf000_off=_load_json(p13 / "track1_03b_ablations" / "a4_cf000_shuffle_off" / "results_summary.json"),
        t4_xgrammar=_load_json(p13 / "track4_compiled_grammar_bench" / "compiled_grammar_benchmark.json"),
        s2_conf_03b_mcp=_load_json(p13 / "stage2_confidence_ablation_03b_mcp.json"),
        p14_mlx_m2ultra=_load_json(p14 / "mlx_m2ultra_ar_vs_psd_latency.json"),
    )


def _pk_acc_dict(prefix_key: Dict[str, Any]) -> Dict[str, Any]:
    return prefix_key.get("accuracy_and_diagnostics") or prefix_key["accuracy_and_forensics"]


def _pk_diag_dict(entry: Dict[str, Any]) -> Dict[str, Any]:
    return entry.get("diagnostics") or entry["forensics"]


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
    pk_acc = _pk_acc_dict(src.prefix_key)
    pk_edge = src.prefix_key["edge_deployment_notes"]

    a4_full = gui03["psd_bf16"]
    a4_cf0 = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    # Macros for the 4B control, BFCL budget alignment, 3-seed, XGrammar, ablation, calibration, and MLX results
    t3_ar = src.mcp_4b_ar_floored["paradigms"]
    t3_ar_q = t3_ar["ar_gbnf_qat_w4a16"]
    t3_ar_q_ne, _, _ = _compute_non_esc_pct(t3_ar_q["metrics"])
    t3_d_e2e, _, t3_p_e2e, _ = _two_prop_ztest(
        round(mcp4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] * 6),
        600,
        round(t3_ar_q["metrics"]["e2e_exact_pct"] * 6),
        600,
    )
    t3_d_arg, _, t3_p_arg, _ = _two_prop_ztest(
        round(mcp4["psd_qat_w4a16"]["metrics"]["arg_exact_pct"] * 3.9),
        390,
        round(t3_ar_q["metrics"]["arg_exact_pct"] * 3.9),
        390,
    )
    t3_flip_ratio = _p_flip(t3_ar_q) / _p_flip(mcp4["psd_qat_w4a16"])

    # 3-seed {42,43,44} using symmetric floor-protected runs, seed=42
    s3_psd_q = [x["paradigms"]["psd_qat_w4a16"] for x in (src.mcp_03b_psd, src.b2_s43_psd, src.b2_s44_psd)]
    s3_ar_q = [x["paradigms"]["ar_gbnf_qat_w4a16"] for x in (src.mcp_03b_ar, src.b2_s43_ar, src.b2_s44_ar)]
    s3_e2e_p = [x["metrics"]["e2e_exact_pct"] for x in s3_psd_q]
    s3_e2e_a = [x["metrics"]["e2e_exact_pct"] for x in s3_ar_q]
    s3_ne_p = [_compute_non_esc_pct(x["metrics"])[0] for x in s3_psd_q]
    s3_ne_a = [_compute_non_esc_pct(x["metrics"])[0] for x in s3_ar_q]
    s3_id_p = [x["metrics"]["tool_id_exact_pct"] for x in s3_psd_q]
    s3_id_a = [x["metrics"]["tool_id_exact_pct"] for x in s3_ar_q]
    s3_abs_p = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in s3_psd_q)
    s3_abs_a = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in s3_ar_q)
    s3_fl_p = statistics.mean(_p_flip(x) for x in s3_psd_q)
    s3_fl_a = statistics.mean(_p_flip(x) for x in s3_ar_q)
    s3_fl_ratio = s3_fl_a / s3_fl_p
    s3_fl_red = (1.0 - s3_fl_p / s3_fl_a) * 100.0
    s3_mc_q = _mcnemar_exact(
        src.b2_s43_psd["paradigms"]["psd_qat_w4a16"]["per_sample_e2e_ok"]
        + src.b2_s44_psd["paradigms"]["psd_qat_w4a16"]["per_sample_e2e_ok"],
        src.b2_s43_ar["paradigms"]["ar_gbnf_qat_w4a16"]["per_sample_e2e_ok"]
        + src.b2_s44_ar["paradigms"]["ar_gbnf_qat_w4a16"]["per_sample_e2e_ok"],
    )

    # Official BFCL v4 budget-aligned runs
    t2p = src.t2_03b_bfcl_s2["paradigms"]
    bfcl03_p = src.bfcl_03b_ar8["paradigms"]
    bfcl4b_p = src.bfcl_4b_s2["paradigms"]
    bfcl4b_q_cal = bfcl4b_p["psd_qat_w4a16"]["calibration"]
    bfcl4b_cal_none = bfcl4b_q_cal["e2e_after_valid_T"]
    bfcl4b_cal_gm = bfcl4b_q_cal["e2e_after_valid_T_s2_geom_mean"]
    bfcl4b_cal_sp = bfcl4b_q_cal["e2e_after_valid_T_s2_seq_prod"]
    bfcl4b_ar_cal = bfcl4b_p["ar_gbnf_qat_w4a16"]["calibration"]["e2e_after_valid_T"]
    bfcl4b_ece_drop = bfcl4b_cal_none["ece"] / bfcl4b_cal_sp["ece"]
    s2c_modes = src.s2_conf_03b_mcp["modes"]

    # A100 XGrammar token-matched projections
    xgr_be = src.t4_xgrammar["break_even_analysis"]
    xgr_mcp_be = xgr_be["4b_mcp_exec"]["xgrammar_compiled"]
    xgr_gui_be = xgr_be["4b_gui_exec"]["xgrammar_compiled"]
    xgr_abs_be = xgr_be["4b_abstain"]["xgrammar_compiled"]

    # Same-GPU A100 a3_no_kl_anchor QAT Non-Esc vs Full QAT Non-Esc
    b1_nokl_q_ne, _, _ = _compute_non_esc_pct(src.b1_a100_a3_nokl["paradigms"]["psd_qat_w4a16"]["metrics"])

    # M2 Ultra pure-MLX 4-bit
    mlx_sl = src.p14_mlx_m2ultra["slices"]

    macros: List[Tuple[str, str]] = [
        # Quantization diagnosis (Benchmark #1)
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
        # Benchmark 1 eval_120 and provisional 17-tool suite (real 4-bit MLX)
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
        ("HomeRThreeQatEtwoEFlip", _fmt_pct(r3v["qat_4bit"]["e2e_3seed_pairwise_flip_pct"])),
        ("HomeRThreeQatEce", _fmt_num(r3c["colab_qat_4bit — E2E 联合"]["after_valid_T_decoder_fixed"]["ece"], 4)),
        ("HomeRThreeQatEceRaw", _fmt_num(r3c["colab_qat_4bit — E2E 联合"]["after_valid_T_raw"]["ece"], 4)),
        ("HomeRThreeQatBrier", _fmt_num(r3c["colab_qat_4bit — E2E 联合"]["after_valid_T_decoder_fixed"]["brier"], 4)),
        ("HomeRThreeQatRss", f"{r3v['qat_4bit']['peak_rss_mb']:.2f}~MB"),
        ("HomeRThreeQatWarmPfifty", _fmt_ms_unit(r3v["qat_4bit"]["warm_e2e_p50_ms"])),
        ("HomeRThreeDiskQatMb", f"{r3v['qat_4bit']['disk_mb']:.2f}~MB"),
        ("HomeVThreeVersionTag", "provisional 17-tool suite"),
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
        # 0.3B MCP (floor-protected, seed=42)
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
        # Unfloored vs. floor-protected QAT on 0.3B MCP
        ("McpPreFixArQatEtwoE", _fmt_pct(mcp03_pre_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpPreFixPsdQatEtwoE", _fmt_pct(mcp03_pre_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFlooredArQatGain", _fmt_pp(mcp03["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03_pre_ar["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFlooredPsdQatGain", _fmt_pp(mcp03["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"] - mcp03_pre_psd["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        # 0.3B GUI (floor-protected)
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
        # 4B MCP (+ floor-protected AR QAT)
        ("McpFourBArBfEtwoE", _fmt_pct(mcp4["ar_gbnf"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArBfNonEsc", _fmt_pct(mcp4_ar_bf_ne)),
        ("McpFourBArPtqEtwoE", _fmt_pct(mcp4["ar_gbnf_ptq_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArQatEtwoE", _fmt_pct(mcp4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"])),
        ("McpFourBArQatNonEsc", _fmt_pct(mcp4_ar_qat_ne)),
        ("McpFourBArFlooredQatEtwoE", _fmt_pct(t3_ar_q["metrics"]["e2e_exact_pct"])),
        ("McpFourBArFlooredQatNonEsc", _fmt_pct(t3_ar_q_ne)),
        ("McpFourBArFlooredQatFlip", _fmt_pct(_p_flip(t3_ar_q))),
        ("McpFourBArFlooredQatAbs", _fmt_pct(t3_ar_q["metrics"]["abstention_acc_pct"])),
        ("McpFourBArFlooredQatArg", _fmt_pct(t3_ar_q["metrics"]["arg_exact_pct"])),
        ("McpFourBArFlooredQatEce", _fmt_num(_p_ece(t3_ar_q), 4)),
        ("McpFourBPsdQatVsFlooredDiff", _fmt_pp(t3_d_e2e)),
        ("McpFourBPsdQatVsFlooredP", _fmt_p_tex(t3_p_e2e)),
        ("McpFourBPsdQatVsFlooredArgDiff", _fmt_pp(t3_d_arg)),
        ("McpFourBPsdQatVsFlooredArgP", _fmt_p_tex(t3_p_arg)),
        ("McpFourBPsdQatVsFlooredFlipRatio", f"{t3_flip_ratio:.2f}$\\times$"),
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
        # Official BFCL v4 (baseline and Stage-2-aligned runs)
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
        # BFCL budget-aligned macros
        ("VTwelveBfclZeroThreePsdQat", _fmt_pct(t2p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclZeroThreePsdPtq", _fmt_pct(t2p["psd_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclZeroThreeArEightQat", _fmt_pct(bfcl03_p["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclZeroThreeArEightBf", _fmt_pct(bfcl03_p["ar_gbnf"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBPsdQat", _fmt_pct(bfcl4b_p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBPsdBf", _fmt_pct(bfcl4b_p["psd_bf16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBArSixQat", _fmt_pct(bfcl4b_p["ar_gbnf_qat_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBArSixBf", _fmt_pct(bfcl4b_p["ar_gbnf"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBPsdQatParsedId", _fmt_pct(bfcl4b_p["psd_qat_w4a16"]["metrics"]["parsed_stage2_id_exact_pct"])),
        ("VTwelveBfclFourBPsdQatRawId", _fmt_pct(bfcl4b_p["psd_qat_w4a16"]["metrics"]["raw_stage1_id_exact_pct"])),
        ("VTwelveBfclFourBArSixQatParsedId", _fmt_pct(bfcl4b_p["ar_gbnf_qat_w4a16"]["metrics"]["parsed_stage2_id_exact_pct"])),
        ("VTwelveBfclFourBVsFourEpBf", _fmt_pp(bfcl4b_p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBVsFourEpPtq", _fmt_pp(bfcl4b_p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"])),
        ("VTwelveBfclFourBGapFourEpBf", _fmt_pp(abs(bfcl4b_p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf"]["metrics"]["ast_acc_pct"]), signed=False)),
        ("VTwelveBfclFourBGapFourEpPtq", _fmt_pp(abs(bfcl4b_p["psd_qat_w4a16"]["metrics"]["ast_acc_pct"] - bf4["ar_gbnf_ptq_w4a16"]["metrics"]["ast_acc_pct"]), signed=False)),
        # 3-seed {42,43,44} macros
        ("SeedThreePsdQatEtwoE", f"{statistics.mean(s3_e2e_p):.2f}$\\pm${statistics.stdev(s3_e2e_p):.2f}\\%"),
        ("SeedThreeArQatEtwoE", f"{statistics.mean(s3_e2e_a):.2f}$\\pm${statistics.stdev(s3_e2e_a):.2f}\\%"),
        ("SeedThreePsdQatNonEsc", f"{statistics.mean(s3_ne_p):.2f}$\\pm${statistics.stdev(s3_ne_p):.2f}\\%"),
        ("SeedThreeArQatNonEsc", f"{statistics.mean(s3_ne_a):.2f}$\\pm${statistics.stdev(s3_ne_a):.2f}\\%"),
        ("SeedThreePsdQatId", f"{statistics.mean(s3_id_p):.2f}$\\pm${statistics.stdev(s3_id_p):.2f}\\%"),
        ("SeedThreeArQatId", f"{statistics.mean(s3_id_a):.2f}$\\pm${statistics.stdev(s3_id_a):.2f}\\%"),
        ("SeedThreePsdQatAbs", _fmt_pct(s3_abs_p)),
        ("SeedThreeArQatAbs", _fmt_pct(s3_abs_a)),
        ("SeedThreePsdQatFlip", _fmt_pct(s3_fl_p)),
        ("SeedThreeArQatFlip", _fmt_pct(s3_fl_a)),
        ("SeedThreeFlipRatio", f"{s3_fl_ratio:.2f}$\\times$"),
        ("SeedThreeFlipRedPct", f"{s3_fl_red:.1f}\\%"),
        ("SeedThreeMcNemarP", _fmt_p_tex(s3_mc_q["p"])),
        # XGrammar token-matched projections
        ("XgrMcpSpd", f"{xgr_mcp_be['canonical_4b_projection']['projected_speedup_x']:.2f}$\\times$"),
        ("XgrGuiSpd", f"{xgr_gui_be['canonical_4b_projection']['projected_speedup_x']:.2f}$\\times$"),
        ("XgrAbsSpd", f"{xgr_abs_be['canonical_4b_projection']['projected_speedup_x']:.2f}$\\times$"),
        ("XgrMcpMaskSpd", f"{xgr_be['4b_mcp_exec']['xgrammar_vs_python_ar_mask_speedup_x']:.2f}$\\times$"),
        ("XgrGuiMaskSpd", f"{xgr_be['4b_gui_exec']['xgrammar_vs_python_ar_mask_speedup_x']:.2f}$\\times$"),
        ("XgrBreakEvenMcp", f"{xgr_mcp_be['break_even_saved_tokens']:.2f}"),
        ("XgrBreakEvenGui", f"{xgr_gui_be['break_even_saved_tokens']:.2f}"),
        # Stage-2 joint confidence calibration
        ("CalFourBNoneEce", _fmt_num(bfcl4b_cal_none["ece"], 4)),
        ("CalFourBSeqProdEce", _fmt_num(bfcl4b_cal_sp["ece"], 4)),
        ("CalFourBEceDrop", f"{bfcl4b_ece_drop:.2f}$\\times$"),
        ("CalFourBNoneErrZeroNine", _fmt_pct(bfcl4b_cal_none["error_rate_within_09_pct"])),
        ("CalFourBSeqProdErrZeroNine", _fmt_pct(bfcl4b_cal_sp["error_rate_within_09_pct"])),
        ("CalFourBNoneCovFive", _fmt_pct(bfcl4b_cal_none["coverage_at_5pct_error_pct"])),
        ("CalFourBSeqProdCovFive", _fmt_pct(bfcl4b_cal_sp["coverage_at_5pct_error_pct"])),
        ("CalFourBGeomCovOne", _fmt_pct(bfcl4b_cal_gm["coverage_at_1pct_error_pct"])),
        ("CalFourBSeqProdCovOne", _fmt_pct(bfcl4b_cal_sp["coverage_at_1pct_error_pct"])),
        ("CalFourBArHeaderEce", _fmt_num(bfcl4b_ar_cal["ece"], 4)),
        ("CalZeroThreeGeomCovOne", _fmt_pct(s2c_modes["geom_mean"]["coverage_at_1pct_error_pct"])),
        ("CalZeroThreeSeqProdCovOne", _fmt_pct(s2c_modes["seq_prod"]["coverage_at_1pct_error_pct"])),
        # a3_no_kl_anchor Non-Esc comparison
        ("AblNoKlQatNonEsc", _fmt_pct(b1_nokl_q_ne)),
        # Pure Apple MLX 4-bit M2 Ultra control
        ("MlxFourBitAbsPsdMs", _fmt_ms_unit(mlx_sl["abstain_cf_k32"]["psd_mlx_4bit_matched"]["e2e_p50_ms"])),
        ("MlxFourBitAbsArMs", _fmt_ms_unit(mlx_sl["abstain_cf_k32"]["ar_gbnf_mlx_4bit_matched"]["e2e_p50_ms"])),
        ("MlxFourBitParPsdMs", _fmt_ms_unit(mlx_sl["exec_parallel_k32"]["psd_mlx_4bit_matched"]["e2e_p50_ms"])),
        ("MlxFourBitParArMs", _fmt_ms_unit(mlx_sl["exec_parallel_k32"]["ar_gbnf_mlx_4bit_matched"]["e2e_p50_ms"])),
        ("MlxFourBitParSpd", f"{mlx_sl['exec_parallel_k32']['psd_vs_ar_speedup_p50_matched']:.2f}$\\times$"),
        ("MlxFourBitNatPsdLiveMs", _fmt_ms_unit(mlx_sl["overall_natural_k32"]["psd_mlx_4bit_live"]["e2e_p50_ms"])),
        ("MlxFourBitNatArMs", _fmt_ms_unit(mlx_sl["overall_natural_k32"]["ar_gbnf_mlx_4bit_matched"]["e2e_p50_ms"])),
        ("MlxFourBitNatLiveSpd", f"{mlx_sl['overall_natural_k32']['psd_vs_ar_speedup_p50_live']:.2f}$\\times$"),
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
        ("PkDeadGeluMaxScore", f"+{_pk_diag_dict(pk_acc['v3_11'])['scores_max']:.2f}"),
        ("PkNormMaxScore", f"{_pk_diag_dict(pk_acc['v3_11b'])['scores_max']:.2f}"),
        ("PkVThreeElevenBPreGeluPos", _fmt_pct(_pk_diag_dict(pk_acc["v3_11b"])["pre_gelu_pos_valid_pct"], 1)),
        ("PkEdgeOrtSlowdown", f"{pk_edge['x86_ort_spin_slowdown_factor']:.2f}$\\times$"),
        # 0.3B A4 ablation (floor-protected, boundary margin)
        ("AblAFourFullEtwoE", _fmt_pct(a4_full["metrics"]["e2e_exact_pct"])),
        ("AblAFourCfOffEtwoE", _fmt_pct(a4_cf0["metrics"]["e2e_exact_pct"])),
        ("AblAFourCfOffAbstain", _fmt_pct(a4_cf0["metrics"]["abstention_acc_pct"])),
        ("AblAFourCfDrop", _fmt_pp(a4_cf0["metrics"]["e2e_exact_pct"] - a4_full["metrics"]["e2e_exact_pct"])),
        ("AblAFourShufOffEtwoE", _fmt_pct(a4_shuf0["metrics"]["e2e_exact_pct"])),
        ("AblAFourShufOffFlip", _fmt_pct(_p_flip(a4_shuf0))),
    ]

    lines: List[str] = []
    for name, val in macros:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    return "\n".join(lines) + "\n"


# =============================================================================
# 2. LaTeX Table Generators
# =============================================================================


def build_tab_systemx_comparison_tex() -> str:
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Architectural comparison of Pointer-Slot Decoding (PSD) against System-1 decision models \citep{geminidecision2026,jaredpalmer2026kev,clef2026,guijev2026}, KV-reuse decision-reply \citep{systemx2026}, and pure constrained autoregressive decoding \citep{dong2024xgrammar,fact2026,ptcdecoder2026,dccd2026}.}",
            r"\label{tab:systemx-comparison}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccc@{}}",
            r"\toprule",
            r"\textbf{Capability / Architectural Dimension} & \textbf{Prefill Decision Models} & \textbf{System~X} \citep{systemx2026} & \textbf{Constrained AR} & \textbf{PSD (Ours)} \\",
            r" & {\footnotesize (Decision~2 / Kev / Clef / GUI-JEV)} & {\footnotesize (arXiv:2610.25456)} & {\footnotesize (XGrammar / FACT / DCCD)} & {\footnotesize (Single-KV Pointer-Slot)} \\",
            r"\midrule",
            r"Single-KV prefill reuse (zero re-prefill) & Prefill only & Yes (free-text reply) & Prefix cache only & \textbf{Yes (slot-bound JSON)} \\",
            r"Multi-slot parallel / repeated binding & Single choice / top-1 & Single choice & Sequential AR tokens & \textbf{Multi-label + \texttt{\#i=[\{..\}]}} \\",
            r"Slot-bound constrained JSON / Trie decoding & No (0 output tokens) & No (unconstrained text) & Full-string grammar & \textbf{Executor-pinned short S2} \\",
            r"Labeled sentinels \& $\Delta_{\text{bnd}}$ ($K=32$--$36$) & No & No & N/A (AR prefixes) & \textbf{Yes ($0\%$ halluc.)} \\",
            r"Length-preserving counterfactual abstention & Task-dependent & Low-conf reply fallback & Requires decoding & \textbf{Yes (0-tok S1 exit)} \\",
            r"W4A16 Self-OPD QAT co-adaptation & Not addressed & Not addressed & Standard PTQ / QAT & \textbf{Yes (unfrozen S1+S2)} \\",
            r"Real 4-bit edge C++ / MLX deployment & Cloud / 9B--30B (Clef) & Apple M4 Pro (0.6B/1.7B) & GPU / Edge SLM & \textbf{Yes (0.3B 169\,MiB MLX / C++ MNN)} \\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_diagnosis_r2_tex(src: LoadedSources) -> str:
    qa = src.home["round2_empirical_diagnosis"]["quantization_asymmetry"]
    nn = src.home["round2_empirical_diagnosis"]["near_neighbor_and_permutation_diagnosis"]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Empirical diagnosis on Benchmark~\#1 (\texttt{eval\_120}, no train/test leakage, real packed 4-bit Apple MLX). 4-bit PTQ triples unconstrained AR entity hallucination and inflates 3-seed permutation flips, whereas a bilinear pointer head remains invariant. Dynamic Trie masking eliminates hallucination but leaves near-neighbor prefix confusion and high permutation flips.}",
            r"\label{tab:diagnosis-r2}",
            r"\vspace{4pt}",
            r"\resizebox{0.92\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccc@{}}",
            r"\toprule",
            r"\textbf{Model \& Paradigm} & \textbf{Precision} & \textbf{Acc.$^\dagger$} & \textbf{Halluc.} & \textbf{NN Share} & \textbf{3-Seed Flip} \\",
            r"\midrule",
            f"MNN-0.3B AR (Free) & BF16 & {_fmt_pct(qa['ar_mnn03b_bf16_free']['e2e_accuracy_pct'])} & {_fmt_pct(qa['ar_mnn03b_bf16_free']['entity_hallucination_pct'])} & -- & {_fmt_pct(qa['ar_mnn03b_bf16_free']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"MNN-0.3B AR (Free) & 4-bit PTQ & {_fmt_pct(qa['ar_mnn03b_4bit_free']['e2e_accuracy_pct'])} & {_fmt_pct(qa['ar_mnn03b_4bit_free']['entity_hallucination_pct'], bold=True)} & -- & {_fmt_pct(qa['ar_mnn03b_4bit_free']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            f"MNN-0.3B AR + Trie & 4-bit PTQ & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['e2e_accuracy_pct'])} & 0.00\\% & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['near_neighbor_share_of_ha_err_pct'], 1)} & {_fmt_pct(qa['ar_mnn03b_4bit_trie']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"Qwen3-0.6B AR (Free) & 4-bit PTQ & {_fmt_pct(nn['qwen3_06b_4bit_free']['e2e_accuracy_pct'])} & {_fmt_pct(nn['qwen3_06b_4bit_free']['entity_hallucination_pct'])} & {_fmt_pct(nn['qwen3_06b_4bit_free']['near_neighbor_share_of_ha_err_pct'], 1)} & {_fmt_pct(nn['qwen3_06b_4bit_free']['flip_3seed_pairwise_pct'], 1)} \\\\",
            f"Qwen3-0.6B AR + Trie & 4-bit PTQ & {_fmt_pct(nn['qwen3_06b_4bit_trie']['e2e_accuracy_pct'])} & 0.00\\% & {_fmt_pct(nn['qwen3_06b_4bit_trie']['near_neighbor_share_of_ha_err_pct'], 1, bold=True)} & {_fmt_pct(nn['qwen3_06b_4bit_trie']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            r"\midrule",
            f"MNN-0.3B Pointer Head$^*$ & BF16 & {_fmt_pct(qa['pointer_mnn03b_bf16']['target_entity_acc_pct'], 1, bold=True)} & 0.00\\% & 0 err & {_fmt_pct(qa['pointer_mnn03b_bf16']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            f"MNN-0.3B Pointer Head$^*$ & 4-bit PTQ & {_fmt_pct(qa['pointer_mnn03b_4bit']['target_entity_acc_pct'], 1, bold=True)} & 0.00\\% & 1 err & {_fmt_pct(qa['pointer_mnn03b_4bit']['flip_3seed_pairwise_pct'], 1, bold=True)} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{0.92\textwidth}\footnotesize",
            r"$^\dagger$AR rows report full E2E accuracy; $^*$Pointer Head rows report Stage-1 target-entity selection accuracy only (no Stage-2 argument decoding). All 4-bit entries use real packed 4-bit Apple MLX weights.",
            r"\end{minipage}",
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
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Benchmark~\#1 (Smart-Home Multi-Entity Control, MNN-Pocket-0.3B, 2.04~MB FP32 heads, real packed 4-bit Apple MLX, anonymized aggregates from an edge home-automation runtime). Panel~A reports the finalized \texttt{eval\_120} set with both raw Stage-2 output (\texttt{e2e\_raw}) and post-decoder-fix (\texttt{e2e\_fixed}) accuracy. Panel~B reports the provisional 17-tool \texttt{eval\_500} suite with a domain-specific pinyin channel. This suite misses two internal release thresholds: safety-refusal phrasing reaches 85.0\% exact wording with no prompt-injection penetration, and the high-confidence error rate is $0.6\%$ against a limit of $0.5\%$.}",
            r"\label{tab:main-home}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\textbf{Variant (Real MLX Runtime)} & \textbf{E2E Raw} & \textbf{E2E Fixed} & \textbf{Entity / M1} & \textbf{Halluc.} & \textbf{3-Seed Flip$^*$} & \textbf{OOF ECE$^\ddagger$} & \textbf{Disk (MB)} & \textbf{Peak RSS} & \textbf{Warm p50} \\",
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textit{Panel A: Finalized \texttt{eval\_120} Suite (10 tools; 60 unseen virtual, 40 anonymized real-home, 20 adversarial)}} \\",
            f"PSD BF16 & {_fmt_pct(r3v['bf16']['e2e_raw']['pct'])} & {_fmt_pct(r3v['bf16']['e2e_decoder_fixed']['pct'])} & {_fmt_pct(r3v['bf16']['entity_exact']['pct'])} & 0.00\\% & {_fmt_pct(r3v['bf16']['entity_3seed_pairwise_flip_pct'])} & {_fmt_num(r3c['colab_bf16 — E2E 联合 (未改 / 修解码器)']['after_valid_T_decoder_fixed']['ece'], 4)} & {r3v['bf16']['disk_mb']:.2f} & {r3v['bf16']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['bf16']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit PTQ & {_fmt_pct(r3v['ptq_4bit']['e2e_raw']['pct'])} & {_fmt_pct(r3v['ptq_4bit']['e2e_decoder_fixed']['pct'])} & {_fmt_pct(r3v['ptq_4bit']['entity_exact']['pct'])} & 0.00\\% & {_fmt_pct(r3v['ptq_4bit']['entity_3seed_pairwise_flip_pct'])} & {_fmt_num(r3c['colab_ptq_4bit — E2E 联合 (未改 / 修解码器)']['after_valid_T_decoder_fixed']['ece'], 4)} & {r3v['ptq_4bit']['disk_mb']:.2f} & {r3v['ptq_4bit']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['ptq_4bit']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit Self-OPD QAT & {_fmt_pct(r3v['qat_4bit']['e2e_raw']['pct'], bold=True)} & {_fmt_pct(r3v['qat_4bit']['e2e_decoder_fixed']['pct'], bold=True)} & {_fmt_pct(r3v['qat_4bit']['entity_exact']['pct'], bold=True)} & 0.00\\% & {_fmt_pct(r3v['qat_4bit']['entity_3seed_pairwise_flip_pct'], bold=True)} & {_fmt_num(r3c['colab_qat_4bit — E2E 联合']['after_valid_T_decoder_fixed']['ece'], 4, bold=True)} & {r3v['qat_4bit']['disk_mb']:.2f} & {r3v['qat_4bit']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(r3v['qat_4bit']['warm_e2e_p50_ms'], bold=True)} \\\\",
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textit{Panel B: Provisional 17-Tool Extended \texttt{eval\_500} Suite (10 modules, pinyin channel enabled)}} \\",
            f"PSD BF16 & -- & {_fmt_pct(v3v['fused_bf16']['eval_500']['e2e_accuracy_pct'], 1)} & {_fmt_pct(v3v['fused_bf16']['eval_500']['modules']['M1_real_home']['accuracy_pct'])} & 0.00\\% & {_fmt_pct(v3v['fused_bf16']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1)} & {_fmt_num(v3v['fused_bf16']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4)} & {v3v['fused_bf16']['disk_mb']:.2f} & {v3v['fused_bf16']['eval_peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['fused_bf16']['eval_500']['latency_real_home']['warm_e2e_p50_ms'])} \\\\",
            f"PSD 4-bit PTQ & -- & {_fmt_pct(v3v['ptq_4bit']['eval_500']['e2e_accuracy_pct'], 1)} & {_fmt_pct(v3v['ptq_4bit']['eval_500']['modules']['M1_real_home']['accuracy_pct'])} & 0.00\\% & {_fmt_pct(v3v['ptq_4bit']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1)} & {_fmt_num(v3v['ptq_4bit']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4)} & {v3v['ptq_4bit']['disk_mb']:.2f} & {v3v['ptq_4bit']['standalone_rss_benchmark']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['ptq_4bit']['standalone_rss_benchmark']['latency_ms']['warm_e2e_p50'])} \\\\",
            f"PSD 4-bit QAT + Policy & -- & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['e2e_accuracy_pct'], 1, bold=True)} & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['modules']['M1_real_home']['accuracy_pct'], bold=True)} & 0.00\\% & {_fmt_pct(v3v['qat_4bit_policy']['eval_500']['position_bias_m9']['pairwise_flip_rate_pct'], 1, bold=True)} & {_fmt_num(v3v['qat_4bit_policy']['eval_500']['calibration']['e2e_joint_after_valid_T']['ece'], 4, bold=True)} & {v3v['qat_4bit_policy']['disk_mb']:.2f} & {v3v['qat_4bit_policy']['standalone_rss_benchmark']['peak_rss_mb']:.2f}~MB & {_fmt_ms_unit(v3v['qat_4bit_policy']['standalone_rss_benchmark']['latency_ms']['warm_e2e_p50'], bold=True)} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^*$In Panel~A, \textbf{3-Seed Flip} reports Stage-1 \emph{entity} pairwise flip (\texttt{entity\_3seed\_pairwise\_flip\_pct}; e.g.\ \textbf{0.00\%} for 4-bit QAT vs.\ \textbf{2.50\%} full E2E pairwise flip \texttt{e2e\_3seed\_pairwise\_flip\_pct}). $^\ddagger$Panel~A \textbf{OOF ECE} reports post-decoder-fix E2E ECE (\texttt{after\_valid\_T\_decoder\_fixed}; e.g.\ \textbf{0.0183} for 4-bit QAT vs.\ \textbf{0.0517} raw \texttt{after\_valid\_T\_raw}). In Panel~B, the BF16 row reports RSS and warm latency from the \texttt{eval\_500} harness ($1{,}582$ cached prefix tokens), whereas the 4-bit PTQ and 4-bit QAT+Policy rows report isolated \texttt{standalone\_rss\_benchmark} measurements ($1{,}037$ cached prefix tokens, \texttt{torch\_imported=False}).",
            r"\end{minipage}",
            r"\end{table}",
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

    def _fmt_cross_row(disp: str, pv: Dict[str, Any], is_gui: bool, bold_e2e: bool, bold_ne: bool) -> str:
        m = pv["metrics"]
        ne_pct, _, _ = _compute_non_esc_pct(m)
        id_key = "element_id_exact_pct" if is_gui else "tool_id_exact_pct"
        arg_val = m.get("free_arg_em_pct") if is_gui else pv.get("arg_em")
        ex_s = _p_slice_opt(pv, "exec_matched_catalog")
        ab_s = _p_slice_opt(pv, "abstain_early_exit")
        ex_warm = ex_s["warm_e2e_p50_ms"] if ex_s is not None else None
        ab_warm = ab_s["warm_e2e_p50_ms"] if ab_s is not None else None
        return (
            f"{disp} & "
            f"{_fmt_pct(m['e2e_exact_pct'], bold=bold_e2e)} & "
            f"{_fmt_pct(ne_pct, bold=bold_ne)} & "
            f"{_fmt_pct(m[id_key])} & "
            f"{_fmt_pct(arg_val) if arg_val is not None else 'N/A'} & "
            f"{_fmt_pct(m['abstention_acc_pct'])} & "
            f"{_fmt_pct(m['escalation_acc_pct'])} & "
            f"{_fmt_pct(_p_flip(pv))} & "
            f"{_fmt_num(_p_ece(pv), 4)} & "
            f"{_fmt_ms(ex_warm, 1)} & "
            f"{_fmt_ms(ab_warm, 1)} \\\\"
        )

    def _rows_for_block(suite: Dict[str, Dict[str, Any]], is_gui: bool, best_e2e_key: str, best_ne_key: str) -> List[str]:
        return [_fmt_cross_row(disp, suite[pk], is_gui, pk == best_e2e_key, pk == best_ne_key) for pk, disp in labels]

    t3p = src.mcp_4b_ar_floored["paradigms"]
    mcp4_rows = [
        _fmt_cross_row(r"AR+GBNF (BF16, baseline)", mcp4["ar_gbnf"], False, True, False),
        _fmt_cross_row(r"AR+GBNF (W4A16 PTQ$^\dagger$, baseline)", mcp4["ar_gbnf_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"AR+GBNF (W4A16 QAT$^\dagger$, unfloored)", mcp4["ar_gbnf_qat_w4a16"], False, False, False),
        _fmt_cross_row(r"AR+GBNF (BF16, floor-protected rerun)", t3p["ar_gbnf"], False, False, False),
        _fmt_cross_row(r"AR+GBNF (W4A16 PTQ$^\dagger$, floor-protected rerun)", t3p["ar_gbnf_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"\textbf{AR+GBNF (W4A16 QAT$^\dagger$, floor-prot.$^\ddagger$)}", t3p["ar_gbnf_qat_w4a16"], False, False, False),
        _fmt_cross_row(r"Pointer-Only (BF16)", mcp4["pointer_only"], False, False, False),
        _fmt_cross_row(r"PSD (BF16)", mcp4["psd_bf16"], False, False, True),
        _fmt_cross_row(r"PSD (W4A16 PTQ$^\dagger$)", mcp4["psd_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"\textbf{PSD (W4A16 QAT$^\dagger$)}", mcp4["psd_qat_w4a16"], False, False, False),
    ]

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Single-GPU (NVIDIA A100-SXM4-40GB) cross-domain evaluation on Benchmark~\#2 (Server-Disjoint MCP, $K=32$; isomorphic tool families) and Benchmark~\#3 (Unseen GUI Apps, $K=36$) across 0.3B (Floor-Protected QAT protocol, \texttt{seed=42}; see Table~\ref{tab:3seed-mcp} for 3-seed \texttt{\{42,43,44\}} macro statistics) and 4B (\texttt{bf16\_sr\_full}). For 4B MCP, we include both unfloored AR+GBNF QAT (91.00\%) and the floor-protected stabilized AR+GBNF QAT fairness control (95.17\%, \texttt{lr=5e-6}, $T=2.0$, \texttt{ptq\_valid\_floor}). Both overall ($N=600$) and non-escalation ($N=540$) accuracy are reported alongside synchronized warm \texttt{exec} and \texttt{abstain} p50 latency. Out-of-catalog hallucination is $0.00\%$ for all rows.}",
        r"\label{tab:main-cross-domain}",
        r"\vspace{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lcccccccccc@{}}",
        r"\toprule",
        r"\textbf{Paradigm \& Precision} & \textbf{E2E (600)} & \textbf{Non-Esc (540)} & \textbf{ID Exact} & \textbf{Arg / Free} & \textbf{Abstain} & \textbf{Escalate} & \textbf{3-Seed Flip} & \textbf{OOF ECE} & \textbf{Exec w.p50} & \textbf{Abst.\ w.p50} \\",
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#2: Multi-Server MCP ($K=32$), MNN-Pocket-0.3B (Floor-Protected QAT protocol, \texttt{seed=42}; 3-seed in Table~\ref{tab:3seed-mcp})}} \\",
        *_rows_for_block(mcp03, False, "psd_bf16", "psd_bf16"),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#2: Multi-Server MCP ($K=32$), Qwen3-4B (\texttt{bf16\_sr\_full} QAT, incl.\ Floor-Protected AR QAT control)}} \\",
        *mcp4_rows,
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#3: GUI Element Control ($K=36$), MNN-Pocket-0.3B (Floor-Protected QAT protocol, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(gui03, True, "psd_bf16", "psd_bf16"),
        r"\midrule",
        r"\multicolumn{11}{@{}l}{\textit{Benchmark \#3: GUI Element Control ($K=36$), Qwen3-4B (\texttt{bf16\_sr\_full} QAT, \texttt{margin\_mode=boundary})}} \\",
        *_rows_for_block(gui4, True, "ar_gbnf_qat_w4a16", "psd_qat_w4a16"),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{3pt}",
        r"\begin{minipage}{\textwidth}\footnotesize",
        r"$^\dagger$All CUDA W4A16 PTQ/QAT rows use simulated BF16 fake quantization (group-64 affine fake quantization in BF16 compute, not a packed INT4 kernel); latency in ms (w.p50 = warm p50). Note that Pointer-Only (BF16) Exec w.p50 (e.g.\ 71.7~ms on 4B GUI) equals PSD Abst.\ w.p50 (71.4~ms) because Pointer-Only executes Stage-1 prefill only with 0 decoded Stage-2 tokens. $^\ddagger$The floor-protected 4B AR+GBNF QAT control uses stronger stabilization (\texttt{lr=5e-6}, $T=2.0$, \texttt{ptq\_valid\_floor}) than 4B PSD QAT (\texttt{lr=1.5e-5}, $T=1.0$, unfloored); PSD QAT shows a directional E2E edge ($+2.00$~pp, $p=0.0712$, not significant at $\alpha=0.05$) and Non-Esc ($+2.22$~pp, $p=0.0706$), while significantly leading Abstain ($+16.00$~pp, $p<10^{-6}$), Tool-ID ($+2.50$~pp, $p=0.0101$), and flips ($3.18\times$ lower), whereas floor-protected AR QAT leads Arg EM ($98.72\%$ vs.\ $95.64\%$, $p=0.0095$) and ECE ($0.0119$ vs.\ $0.0283$).",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ]
    return "\n".join(lines)


def build_tab_3seed_mcp_tex(src: LoadedSources) -> str:
    s42_p, s42_a = src.mcp_03b_psd, src.mcp_03b_ar
    s43_p, s43_a = src.b2_s43_psd, src.b2_s43_ar
    s44_p, s44_a = src.b2_s44_psd, src.b2_s44_ar

    rows: List[str] = []
    for pk_p, pk_a, plbl in (
        ("psd_bf16", "ar_gbnf", "BF16"),
        ("psd_ptq_w4a16", "ar_gbnf_ptq_w4a16", "W4A16 PTQ"),
        ("psd_qat_w4a16", "ar_gbnf_qat_w4a16", "W4A16 QAT"),
    ):
        ps_list = [x["paradigms"][pk_p] for x in (s42_p, s43_p, s44_p)]
        ar_list = [x["paradigms"][pk_a] for x in (s42_a, s43_a, s44_a)]
        e2e_p = [x["metrics"]["e2e_exact_pct"] for x in ps_list]
        e2e_a = [x["metrics"]["e2e_exact_pct"] for x in ar_list]
        ne_p = [_compute_non_esc_pct(x["metrics"])[0] for x in ps_list]
        ne_a = [_compute_non_esc_pct(x["metrics"])[0] for x in ar_list]
        id_p = [x["metrics"]["tool_id_exact_pct"] for x in ps_list]
        id_a = [x["metrics"]["tool_id_exact_pct"] for x in ar_list]
        abs_p = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in ps_list)
        abs_a = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in ar_list)
        esc_p = statistics.mean(x["metrics"]["escalation_acc_pct"] for x in ps_list)
        esc_a = statistics.mean(x["metrics"]["escalation_acc_pct"] for x in ar_list)
        fl_p = statistics.mean(_p_flip(x) for x in ps_list)
        fl_a = statistics.mean(_p_flip(x) for x in ar_list)
        mc = _mcnemar_exact(
            s43_p["paradigms"][pk_p]["per_sample_e2e_ok"] + s44_p["paradigms"][pk_p]["per_sample_e2e_ok"],
            s43_a["paradigms"][pk_a]["per_sample_e2e_ok"] + s44_a["paradigms"][pk_a]["per_sample_e2e_ok"],
        )
        rows.append(
            f"\\textbf{{{plbl}}} & "
            f"{statistics.mean(e2e_p):.2f}$\\pm${statistics.stdev(e2e_p):.2f}\\% & "
            f"{statistics.mean(e2e_a):.2f}$\\pm${statistics.stdev(e2e_a):.2f}\\% & "
            f"\\textbf{{{statistics.mean(ne_p):.2f}$\\pm${statistics.stdev(ne_p):.2f}\\%}} & "
            f"{statistics.mean(ne_a):.2f}$\\pm${statistics.stdev(ne_a):.2f}\\% & "
            f"\\textbf{{{statistics.mean(id_p):.2f}$\\pm${statistics.stdev(id_p):.2f}\\%}} & "
            f"{statistics.mean(id_a):.2f}$\\pm${statistics.stdev(id_a):.2f}\\% & "
            f"\\textbf{{{abs_p:.2f}\\%}} / {abs_a:.2f}\\% & "
            f"{esc_p:.2f}\\% / {esc_a:.2f}\\% & "
            f"\\textbf{{{fl_p:.2f}\\%}} / {fl_a:.2f}\\% ({fl_a/fl_p:.2f}$\\times$) & "
            f"$b_{{10}}={mc['b10']}, b_{{01}}={mc['b01']}$, $p={_fmt_p_tex(mc['p']).strip('$')}$ \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Same-GPU (A100-40GB) 3-seed (\texttt{seed} $\in \{42,43,44\}$, symmetric Floor-Protected Self-OPD QAT for both PSD and AR+GBNF) macro $\text{mean}\pm\text{SD}$ ($\text{ddof}=1$) on 0.3B MCP ($K=32$, fixed test split $N=600$). Exact paired McNemar tests span \texttt{\{43,44\}} ($N=1{,}200$; earlier \texttt{seed=42} logs pre-date \texttt{per\_sample\_e2e\_ok}). At 0.3B capacity, PSD and AR+GBNF tie in 3-seed macro E2E while PSD leads Non-Esc, Tool-ID, Abstain, and permutation invariance ($1.44\times$--$1.59\times$ lower flips) across all precisions.}",
            r"\label{tab:3seed-mcp}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccccccccc@{}}",
            r"\toprule",
            r"\textbf{Precision} & \textbf{PSD E2E} & \textbf{AR E2E} & \textbf{PSD Non-Esc} & \textbf{AR Non-Esc} & \textbf{PSD ID} & \textbf{AR ID} & \textbf{Abs (P/A)} & \textbf{Esc (P/A)} & \textbf{Flip (P/A)} & \textbf{McNemar $p$} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"Note: On \texttt{seed=43} QAT, AR+GBNF's 77-sample E2E edge decomposes into 40 samples (51.9\%) from 0.3B Escalate collapse (0.00\% PSD vs.\ 66.67\% AR) and 37 samples (48.1\%) from Non-Esc Stage-2 Arg EM variance (61.79\% vs.\ 80.00\%). Scaling to 4B eliminates 0.3B escalation collapse (100.00\% Esc on 4B PSD QAT).",
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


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
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Synchronized 3-slice latency breakdown (ms) on identical NVIDIA A100-SXM4-40GB (\texttt{torch.cuda.synchronize()}, pure-Python grammar masking reference; simulated BF16 fake quantization). The slices separate (a)~\texttt{exec\_matched\_catalog} (100\% execution, Stage-2 $>0$~ms), (b)~\texttt{abstain\_early\_exit} (PSD 0-token exit vs.\ AR decoding \texttt{ABSTAIN}), and (c)~\texttt{overall\_natural}.}",
            r"\label{tab:latency-3slice}",
            r"\vspace{4pt}",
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
            r"\end{table}",
            "",
        ]
    )


def build_tab_xgrammar_and_mlx_latency_tex(src: LoadedSources) -> str:
    xgr = src.t4_xgrammar
    be_all = xgr["break_even_analysis"]
    xgr_rows: List[str] = []
    for wk, wlbl in (
        ("4b_mcp_exec", r"4B MCP Exec ($K=32$)"),
        ("4b_gui_exec", r"4B GUI Exec ($K=36$)"),
        ("4b_abstain", r"4B MCP Abstain"),
    ):
        be_w = be_all[wk]
        ms_sp = be_w.get("xgrammar_vs_python_ar_mask_speedup_x")
        for bn, blbl in (("python_pool", "Python Pool"), ("xgrammar_compiled", r"\texttt{xgrammar 0.2.9}")):
            b = xgr["workloads"][wk]["backends"][bn]
            ar, ps = b["ar_gbnf"], b["psd"]
            be = be_w[bn]
            proj = be["canonical_4b_projection"]
            ms_col = f"{ms_sp:.2f}$\\times$" if (bn == "xgrammar_compiled" and ms_sp is not None) else "--"
            xgr_rows.append(
                f"{wlbl} & {blbl} & "
                f"{ar['stage1_warm_p50_ms']:.1f} & {ar['ms_per_gen_token_mask']:.3f} & "
                f"{ps['stage1_warm_p50_ms']:.1f} & {ps.get('stage2_inject_p50_ms', 0.0):.1f} & "
                f"{be['break_even_saved_tokens']:.2f} & {proj['canonical_saved_tokens']:.2f} & "
                f"{proj['projected_ar_e2e_ms']:.1f} / {proj['projected_psd_e2e_ms']:.1f} & "
                f"\\textbf{{{proj['projected_speedup_x']:.2f}$\\times$}} ({ms_col}) \\\\"
            )

    mlx = src.p14_mlx_m2ultra["slices"]
    mlx_rows: List[str] = []
    for sk, slbl in (
        ("abstain_cf_k32", r"Abstain CF (0-tok exit)"),
        ("escalate_k32", r"Escalate (0-tok exit)"),
        ("exec_single_k32", r"Exec Single-Tool"),
        ("exec_all_k32", r"Exec All (Single+Par.)"),
        ("exec_parallel_k32", r"Exec Parallel 2-Tool"),
        ("overall_natural_k32", r"Overall Natural (65/25/10)"),
    ):
        sl = mlx[sk]
        ar = sl["ar_gbnf_mlx_4bit_matched"]
        pm = sl["psd_mlx_4bit_matched"]
        pl = sl["psd_mlx_4bit_live"]
        sp_m = sl["psd_vs_ar_speedup_p50_matched"]
        sp_l = sl["psd_vs_ar_speedup_p50_live"]
        mlx_rows.append(
            f"{slbl} & {sl['n']} & "
            f"{ar['mean_gen_tokens']:.2f} / {pm['mean_gen_tokens']:.2f} & "
            f"{ar['stage1_p50_ms']:.1f} / {pm['stage1_p50_ms']:.1f} & "
            f"{ar['stage2_p50_ms']:.1f} / \\textbf{{{pm['stage2_p50_ms']:.1f}}} & "
            f"{ar['e2e_p50_ms']:.1f} & {pm['e2e_p50_ms']:.1f} ({pl['e2e_p50_ms']:.1f}) & "
            f"{ar['e2e_p95_ms']:.1f} / {pm['e2e_p95_ms']:.1f} & "
            f"{sl['token_delta_ar_minus_psd_matched']:.2f} & "
            f"{sp_m:.2f}$\\times$ ({sp_l:.2f}$\\times$ live) \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Cross-hardware latency break-even analysis: compiled C++ FSM masking on A100-40GB (HuggingFace PyTorch eager single-step dispatch + \texttt{xgrammar==0.2.9}) vs.\ bandwidth-bound real packed 4-bit edge inference on Apple M2 Ultra. \textbf{Panel~A}: Compiled-grammar micro-benchmark (\texttt{xgrammar==0.2.9} vs.\ pure-Python pool, base Qwen3-4B, \texttt{additivity\_err=0.0~ms}); the 4B projections use the measured Table~\ref{tab:latency-3slice} token counts (MCP 18.34/25.56, GUI 2.97/11.88, Abstain 0.0/3.0) and separate the fixed \texttt{stage2\_inject} cost from the decode slope, so the base-model empty-\texttt{\{\}} early-termination artifact is excluded. \textbf{Panel~B}: Same-hardware Apple M2 Ultra pure-MLX 4-bit edge control (no PyTorch, interleaved per-sample on the identical 162.60~MiB packed \texttt{uint32} 4-bit backbone; total core edge bundle 169.15~MiB, 428.4~MiB RSS + 1,166.6~MiB Metal GPU peak, 68.83\% E2E / 80.50\% Tool-ID / 100.00\% Abs / 0.00\% Esc; the weights are the PTQ-floor fallback).}",
            r"\label{tab:xgrammar-mlx-latency}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\multicolumn{10}{@{}l}{\textbf{Panel A: A100-40GB Compiled Grammar Control (\texttt{xgrammar==0.2.9} vs.\ Python Pool, 4B Projections)}} \\",
            r"\textbf{Workload ($N=32$)} & \textbf{Backend} & \textbf{AR S1} & \textbf{AR Mask/tok} & \textbf{PSD S1} & \textbf{PSD Inject} & \textbf{BE Tok} & \textbf{Saved Tok} & \textbf{Proj.\ AR / PSD (ms)} & \textbf{Canon.\ Spd (Mask)} \\",
            r"\midrule",
            *xgr_rows,
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textbf{Panel B: Same-Hardware Apple M2 Ultra Pure-MLX 4-Bit Edge Control (0.3B MCP $K=32$, Warm KV, No PyTorch)}} \\",
            r"\textbf{Traffic Slice} & \textbf{$N$} & \textbf{Tok (AR/PSD)} & \textbf{S1 (AR/PSD)} & \textbf{S2 (AR/PSD)} & \textbf{AR p50} & \textbf{PSD p50 (live)} & \textbf{p95 (AR/PSD)} & \textbf{Saved Tok} & \textbf{PSD vs.\ AR p50} \\",
            r"\midrule",
            *mlx_rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"Note: On A100-40GB 4B, the $\sim 55.4$~ms/tok decode slope reflects HuggingFace PyTorch eager single-step Python dispatch plus \texttt{xgrammar} C++ masking rather than the A100 HBM bandwidth limit, yielding a $2.31$--$2.33$ saved-token break-even (Stage-1 sentinel overhead $2.0$--$3.2$~ms; 1.21$\times$ MCP, 2.03$\times$ GUI, 3.52$\times$ Abstain). Under compiled C++/CUDA Graph + Marlin INT4 engines, hardware behavior converges to Panel~B's memory-bandwidth-bound regime (Apple M2 Ultra 800~GB/s bus, 0.3B 4-bit $\sim 4.5$~ms/tok), where PSD's $+24.8$~ms warm Stage-1 $O(N)$ suffix sets break-even at $\sim 5$--$6$ saved tokens: exact 3-tok \texttt{ABSTAIN} is faster for AR ($0.77\times$), single/natural traffic reaches parity ($0.98\times$ matched, $1.12\times$ live PSD), and parallel 2-tool dispatch ($12.38$ saved tokens) favors PSD by 1.10$\times$ in E2E.",
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_official_bfcl_tex(src: LoadedSources) -> str:
    def _bfcl_row(disp: str, pv: Dict[str, Any], bold_ast: bool = False) -> str:
        m = pv["metrics"]
        subs = m["subset_ast_acc_pct"]
        s2_id = m.get("parsed_stage2_id_exact_pct")
        s1_id = m.get("raw_stage1_id_exact_pct")
        ex_s = _p_slice_opt(pv, "exec_matched_catalog")
        ab_s = _p_slice_opt(pv, "abstain_early_exit")
        ex_w = ex_s["warm_e2e_p50_ms"] if ex_s is not None else None
        ab_w = ab_s["warm_e2e_p50_ms"] if ab_s is not None else None
        return (
            f"{disp} & "
            f"{_fmt_pct(m['ast_acc_pct'], bold=bold_ast)} & "
            f"{_fmt_pct(subs['multiple'])} & "
            f"{_fmt_pct(subs['live_multiple'])} & "
            f"{_fmt_pct(subs['parallel'])} & "
            f"{_fmt_pct(subs['parallel_multiple'])} & "
            f"{_fmt_pct(subs['irrelevance'])} & "
            f"{_fmt_pct(s2_id) if s2_id is not None else 'N/A'} & "
            f"{_fmt_pct(s1_id)} & "
            f"{_fmt_pct(_p_flip(pv))} & "
            f"{_fmt_ms(ex_w, 1)} & "
            f"{_fmt_ms(ab_w, 1)} \\\\"
        )

    b03 = src.bfcl_03b["paradigms"]
    t2 = src.t2_03b_bfcl_s2["paradigms"]
    b3a = src.bfcl_03b_ar8["paradigms"]
    b4 = src.bfcl_4b["paradigms"]
    b3b = src.bfcl_4b_s2["paradigms"]

    rows_03b = [
        _bfcl_row(r"AR+GBNF (BF16, 5 ep baseline)", b03["ar_gbnf"]),
        _bfcl_row(r"AR+GBNF (W4A16 PTQ$^\dagger$, 5 ep)", b03["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF (W4A16 QAT$^\dagger$, 5 ep)", b03["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"PSD (BF16, 2 ep 3B unaligned)", b03["psd_bf16"]),
        _bfcl_row(r"PSD (W4A16 QAT$^\dagger$, 2 ep 3B unaligned)", b03["psd_qat_w4a16"]),
        _bfcl_row(r"AR+GBNF (BF16, 8 ep fair control)", b3a["ar_gbnf"], bold_ast=True),
        _bfcl_row(r"AR+GBNF (W4A16 PTQ$^\dagger$, 8 ep)", b3a["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF (W4A16 QAT$^\dagger$, 8 ep floor-prot.)", b3a["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"Pointer-Only (BF16, S2-aligned)", t2["pointer_only"]),
        _bfcl_row(r"PSD (BF16, 5 ep 3B S2-aligned)", t2["psd_bf16"]),
        _bfcl_row(r"PSD (W4A16 PTQ$^\dagger$, S2-aligned)", t2["psd_ptq_w4a16"]),
        _bfcl_row(r"\textbf{PSD (W4A16 QAT$^\dagger$, S2-aligned floor-prot.)}", t2["psd_qat_w4a16"]),
    ]

    rows_4b = [
        _bfcl_row(r"AR+GBNF (BF16, 4 ep baseline)", b4["ar_gbnf"]),
        _bfcl_row(r"\textbf{AR+GBNF (W4A16 PTQ$^\dagger$, 4 ep optimal AR)}", b4["ar_gbnf_ptq_w4a16"], bold_ast=True),
        _bfcl_row(r"AR+GBNF (W4A16 QAT$^\dagger$, 4 ep unfloored)", b4["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"PSD (W4A16 QAT$^\dagger$, 2 ep 3B baseline)", b4["psd_qat_w4a16"]),
        _bfcl_row(r"AR+GBNF (BF16, 6 ep matched-ep overfit)", b3b["ar_gbnf"]),
        _bfcl_row(r"AR+GBNF (W4A16 PTQ$^\dagger$, 6 ep)", b3b["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF (W4A16 QAT$^\dagger$, 6 ep floor-prot.)", b3b["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"Pointer-Only (BF16, 6-ep study)", b3b["pointer_only"]),
        _bfcl_row(r"PSD (BF16, 4 ep 3B S2-aligned)", b3b["psd_bf16"]),
        _bfcl_row(r"PSD (W4A16 PTQ$^\dagger$, S2-aligned)", b3b["psd_ptq_w4a16"]),
        _bfcl_row(r"\textbf{PSD (W4A16 QAT$^\dagger$, S2-aligned floor-prot.)}", b3b["psd_qat_w4a16"]),
    ]

    return "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Leak-free Official BFCL~v4 evaluation ($N_{\text{test}}=476$, \texttt{schema\_disjoint}, zero \texttt{bfcl\_category=} prompt leakage; 100.00\% parity / 0 disagreements against official Berkeley \texttt{bfcl-eval==2026.3.23} across all 1,893 samples$^*$). We report both \textbf{Parsed S2 ID} (\texttt{parsed\_stage2\_id\_exact\_pct}) and \textbf{S1 Raw ID} (\texttt{raw\_stage1\_id\_exact\_pct}), and retain baseline 4-epoch 4B AR+GBNF BF16 (64.92\%) and PTQ (65.55\%) rows alongside Stage-2 budget-aligned and symmetric floor-protected runs. All rows achieve 0.00\% hallucination.}",
            r"\label{tab:official-bfcl}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccccc@{}}",
            r"\toprule",
            r"\textbf{Paradigm \& Precision} & \textbf{AST Acc} & \textbf{Mult.} & \textbf{Live Mult.} & \textbf{Parallel} & \textbf{Par.\ Mult.} & \textbf{Irrel.} & \textbf{Parsed S2 ID} & \textbf{S1 Raw ID} & \textbf{3-Seed Flip} & \textbf{Exec w.p50} & \textbf{Abst.\ w.p50} \\",
            r"\midrule",
            r"\multicolumn{12}{@{}l}{\textit{MNN-Pocket-0.3B (Official BFCL~v4, A100-40GB: Baseline 5-ep vs.\ S2-Aligned PSD \& 8-ep AR Control)}} \\",
            *rows_03b,
            r"\midrule",
            r"\multicolumn{12}{@{}l}{\textit{Qwen3-4B (Official BFCL~v4, A100-40GB: Baseline 4-ep vs.\ Symmetric 6-ep Floor-Protected Study)}} \\",
            *rows_4b,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^*$Two upstream Berkeley BFCL~v4 samples (\texttt{live\_multiple\_862-181-3}, \texttt{live\_multiple\_964-207-0}) contain internal schema-vs.-ground-truth contradictions (oracle AST ceiling $1{,}891/1{,}893 = 99.89\%$). $^\dagger$Simulated W4A16 group-64 fake quantization in BF16 compute. Budget-aligned evaluation runs omitted duplicate latency timing (--). At 4B, matching PSD's 6 total epochs caused AR+GBNF to overfit on $n_{\text{train}}=1{,}177$ ($64.92\%\to 61.76\%$ BF16; $65.55\%\to 59.87\%$ PTQ); 4B PSD QAT (60.08\%) matches/edges 6-ep AR QAT ($+0.21$~pp, $p=1.00$) with $+4.83$~pp Parsed S2 ID and $+0.84$~pp negative 4-bit drop, while retaining a $-4.84$~pp (BF16) / $-5.47$~pp (PTQ) small-$K$ slot-syntax gap vs.\ baseline 4-ep optimal AR.",
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_stage2_calibration_tex(src: LoadedSources) -> str:
    s2c = src.s2_conf_03b_mcp["modes"]
    bfcl4b_q = src.bfcl_4b_s2["paradigms"]["psd_qat_w4a16"]["calibration"]
    bfcl4b_ar = src.bfcl_4b_s2["paradigms"]["ar_gbnf_qat_w4a16"]["calibration"]["e2e_after_valid_T"]

    def _cal_row(setting: str, mode_lbl: str, cm: Dict[str, Any], bold_ece: bool = False, bold_cov5: bool = False, bold_cov1: bool = False) -> str:
        return (
            f"{setting} & {mode_lbl} & "
            f"{_fmt_pct(cm['acc_pct'])} & "
            f"{_fmt_num(cm['ece'], 4, bold=bold_ece)} & "
            f"{_fmt_num(cm['brier'], 4)} & "
            f"{_fmt_num(cm['nll'], 4)} & "
            f"{_fmt_pct(cm['coverage_at_5pct_error_pct'], bold=bold_cov5)} & "
            f"{_fmt_pct(cm['coverage_at_1pct_error_pct'], bold=bold_cov1)} & "
            f"{_fmt_pct(cm['confident_error_rate_09_all_pct'])} & "
            f"{_fmt_pct(cm['error_rate_within_09_pct'])} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{Stage-2 joint confidence calibration (no retraining) combining Stage-1 pointer/route probability with Stage-2 constrained token likelihood (\texttt{none} vs.\ length-normalized \texttt{geom\_mean} vs.\ exact sequence product \texttt{seq\_prod}). On 4B BFCL~v4 QAT, \texttt{seq\_prod} reduces the within-PSD ECE by 7.46$\times$ ($0.3431 \to 0.0460$), cuts \texttt{Err@0.9} ($37.24\% \to 5.63\%$), and lifts \texttt{Cov@$\le$5\%} ($0.00\% \to 27.10\%$). At the stricter $\le 1\%$ risk tail (\texttt{Cov@$\le$1\%}), \texttt{geom\_mean} beats \texttt{seq\_prod} at both scales ($7.77\% > 4.41\%$ at 4B; $11.00\% > 2.83\%$ at 0.3B).}",
            r"\label{tab:stage2-calibration}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}",
            r"\toprule",
            r"\textbf{Evaluation Setting} & \textbf{Confidence Mode} & \textbf{E2E Acc} & \textbf{ECE ($\downarrow$)} & \textbf{Brier ($\downarrow$)} & \textbf{NLL ($\downarrow$)} & \textbf{Cov@$\le$5\% ($\uparrow$)} & \textbf{Cov@$\le$1\% ($\uparrow$)} & \textbf{ConfErr@0.9} & \textbf{Err@0.9 ($\downarrow$)} \\",
            r"\midrule",
            _cal_row(r"Frozen 0.3B MCP BF16 (MPS)", r"\texttt{none} (Stage-1 only)", s2c["none_stage1_only"]),
            _cal_row(r"Frozen 0.3B MCP BF16 (MPS)", r"\texttt{geom\_mean} (edge default)", s2c["geom_mean"], bold_cov1=True),
            _cal_row(r"Frozen 0.3B MCP BF16 (MPS)", r"\texttt{seq\_prod} (exact product)", s2c["seq_prod"], bold_ece=True, bold_cov5=True),
            r"\midrule",
            _cal_row(r"4B BFCL~v4 PSD QAT (A100)", r"\texttt{none} (Stage-1 only)", bfcl4b_q["e2e_after_valid_T"]),
            _cal_row(r"4B BFCL~v4 PSD QAT (A100)", r"\texttt{geom\_mean}", bfcl4b_q["e2e_after_valid_T_s2_geom_mean"], bold_cov1=True),
            _cal_row(r"4B BFCL~v4 PSD QAT (A100)", r"\texttt{seq\_prod} (\textbf{7.46$\times$ ECE drop})", bfcl4b_q["e2e_after_valid_T_s2_seq_prod"], bold_ece=True, bold_cov5=True),
            _cal_row(r"\textit{Ref: 4B BFCL~v4 AR QAT}$^*$", r"\textit{header tokens only (no ext.\ head)}", bfcl4b_ar),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^*$\texttt{ARConstrainedBaseline} computes confidence from raw header-token log-probabilities without an external calibration head, so the calibration gain reported here is the within-PSD 7.46$\times$ ECE reduction (\texttt{none} $0.3431 \to$ \texttt{seq\_prod} $0.0460$).",
            r"\end{minipage}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_prefix_key_transition_tex(src: LoadedSources) -> str:
    lat = src.prefix_key["latency_scaling_cpp_mnn_4bit"]
    acc = _pk_acc_dict(src.prefix_key)
    return "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{$O(N)$ Suffix vs.\ $O(1)$ Prefix-Key phase transition on real 4-bit C++ MNN (MNN-Pocket-0.3B, Apple Silicon CPU, \texttt{-\/-threads 8 -\/-warm-prefix}, read-only anonymized aggregates from an edge home-automation runtime). Moving pointer keys from the $O(N)$ suffix to the cached prefix cuts warm Stage-1 tokens to a constant 30 and yields up to $9.74\times$ Stage-1 / $6.38\times$ E2E speedup at $N=60$, yet induces a multi-device Cartesian-product superposition phase transition on heterogeneous 3--4 device commands (\texttt{M2/multi\_hetero}).}",
            r"\label{tab:prefix-key-transition}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\textbf{Architecture (4-bit C++ MNN)} & \textbf{Fwd Tok ($N=60$)} & \textbf{S1 p50 ($N=60$)} & \textbf{E2E p50 ($N=60$)} & \textbf{S1 Spd.} & \textbf{\texttt{eval\_500}} & \textbf{\texttt{M2/multi}} & \textbf{Same-Rm FP} & \textbf{Halluc./Flip} & \textbf{Diagnostic Probe} \\",
            r"\midrule",
            f"$O(N)$ Suffix (Baseline) & {lat['v3_9_clean_suffix_on']['warm_forward_tokens'][-1]} & {_fmt_ms_unit(lat['v3_9_clean_suffix_on']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_9_clean_suffix_on']['warm_e2e_p50_ms'][-1])} & 1.00$\\times$ & \\textbf{{{acc['v3_9_clean']['eval_500_frozen_pct']:.1f}\\%}} & \\textbf{{25/25 (100\\%)}} & 0\\% & 0.0\\% / 0.0\\% & Query-conditioned $h_k$ \\\\",
            f"$O(1)$ Prefix Bilinear & \\textbf{{30}} & {_fmt_ms_unit(lat['v3_10_prefix_bilinear']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_10_prefix_bilinear']['warm_e2e_p50_ms'][-1])} & {lat['v3_10_prefix_bilinear']['s1_speedup_vs_v39_at_60']:.2f}$\\times$ & {acc['v3_10']['eval_500_cpp_frozen_pct']:.1f}\\% & 9/25 (36\\%) & 100\\% & 0.0\\% / 0.0\\% & 1-query superposition \\\\",
            f"$O(1)$ Prefix Cross-Attn (Unnorm.) & \\textbf{{30}} & {_fmt_ms_unit(lat['v3_11_prefix_ca_dead']['warm_s1_p50_ms'][-1])} & {_fmt_ms_unit(lat['v3_11_prefix_ca_dead']['warm_e2e_p50_ms'][-1])} & {lat['v3_11_prefix_ca_dead']['s1_speedup_vs_v39_at_60']:.2f}$\\times$ & {acc['v3_11']['eval_500_cpp_frozen_pct']:.1f}\\% & 14/25 (56\\%) & 12/12 (100\\%) & 0.0\\% / 0.0\\% & Dead-GELU ($s_{{\\max}}=+140.5$) \\\\",
            f"$O(1)$ Prefix Cross-Attn (QK-RMSNorm) & \\textbf{{30}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['warm_s1_p50_ms'][-1]:.2f}~ms}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['warm_e2e_p50_ms'][-1]:.2f}~ms}} & \\textbf{{{lat['v3_11b_prefix_ca_norm']['s1_speedup_vs_v39_at_60']:.2f}$\\times$}} & {acc['v3_11b']['eval_500_cpp_frozen_pct']:.1f}\\% & 14/25 (56\\%) & 9/9 (100\\%) & 0.0\\% / 0.0\\% & $s_{{\\max}}=3.47$, $\\text{{pos}}=1.8\\%$ \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )


def build_tab_ablations_tex(src: LoadedSources) -> str:
    gui_full = src.gui_03b_psd["paradigms"]["psd_bf16"]
    a4_cf0_on = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_cf0_off = src.t1_l4_a4_cf000_off["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    pre_psd = src.mcp_03b_prefix_psd["paradigms"]
    pre_ar = src.mcp_03b_prefix_ar["paradigms"]
    fix_psd = src.mcp_03b_psd["paradigms"]
    fix_ar = src.mcp_03b_ar["paradigms"]

    def _ab_row(lbl: str, gpu: str, pv: Dict[str, Any], bold_e2e: bool = False) -> str:
        m = pv["metrics"]
        ne, _, _ = _compute_non_esc_pct(m)
        return (
            f"{lbl} & {gpu} & {_fmt_pct(m['e2e_exact_pct'], bold=bold_e2e)} & "
            f"{_fmt_pct(ne)} & {_fmt_pct(m['abstention_acc_pct'])} & "
            f"{_fmt_pct(m['escalation_acc_pct'])} & {_fmt_pct(_p_flip(pv))} & {_fmt_num(_p_ece(pv), 4)} \\\\"
        )

    b1_a100_rows = [
        _ab_row(r"Full PSD BF16 (Floor-Protected protocol)", r"A100", fix_psd["psd_bf16"], bold_e2e=True),
        _ab_row(r"Full PSD W4A16 QAT (Floor-Protected)", r"A100", fix_psd["psd_qat_w4a16"]),
        _ab_row(r"No Unit-RMSNorm (\texttt{no\_rms}, BF16)", r"A100", src.b1_a100_a2_no_rms["paradigms"]["psd_bf16"]),
        _ab_row(r"No Boundary Margin (\texttt{no\_margin}, BF16)", r"A100", src.b1_a100_a2_no_margin["paradigms"]["psd_bf16"]),
        _ab_row(r"Route-First Order (\texttt{route\_first}, BF16)", r"A100", src.b1_a100_a2_route_first["paradigms"]["psd_bf16"]),
        _ab_row(r"Freeze Stage-1 in 3C (\texttt{freeze\_stage1}, QAT)", r"A100", src.b1_a100_a3_freeze["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"No S3B Pointer-KL (\texttt{no\_kl\_anchor}, BF16)", r"A100", src.b1_a100_a3_nokl["paradigms"]["psd_bf16"]),
        _ab_row(r"No S3B Pointer-KL (\texttt{no\_kl\_anchor}, QAT$^\dagger$)", r"A100", src.b1_a100_a3_nokl["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"No Unit-RMSNorm (\texttt{no\_rms}, BF16)", r"L4", src.t1_l4_a2_no_rms["paradigms"]["psd_bf16"]),
        _ab_row(r"Lower-Bound Head (\texttt{lower\_bound}, BF16)", r"L4", src.t1_l4_a2_lower["paradigms"]["psd_bf16"]),
        _ab_row(r"Freeze Stage-1 in 3C (\texttt{freeze\_stage1}, QAT)", r"L4", src.t1_l4_a3_freeze["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"No S3B Pointer-KL (\texttt{no\_kl\_anchor}, QAT)", r"L4", src.t1_l4_a3_nokl["paradigms"]["psd_qat_w4a16"]),
    ]

    return "\n".join(
        [
            r"\begin{table}[!htbp]",
            r"\centering",
            r"\caption{0.3B ablations (counterfactual/shuffle $2\times 2$ matrix, same-GPU A100 vs.\ L4 component/training ablations) and floor-protected QAT diagnostic (unified \texttt{margin\_mode=boundary}). \textbf{Panel~A}: $2\times 2$ counterfactual/shuffle matrix on GUI ($K=36$, BF16). \textbf{Panel~B}: Architecture and Stage-3 training ablations on 0.3B MCP ($K=32$) across A100 (\texttt{sm\_80}) and L4 (\texttt{sm\_89}); \texttt{freeze\_stage1} degrades consistently on both GPUs, whereas single-seed 0.3B BF16 variance ($\pm 7.5$~pp, Table~\ref{tab:3seed-mcp}) makes single-seed \texttt{margin}/\texttt{RMSNorm}/\texttt{KL} E2E deltas inconclusive without multi-seed averaging. \textbf{Panel~C}: Before/after Stage-3C anti-overfit diagnostic on 0.3B MCP.}",
            r"\label{tab:ablations}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccc@{}}",
            r"\toprule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel A: 0.3B $2\times 2$ Counterfactual \& Shuffle Ablation (GUI $K=36$, BF16)}} \\",
            r"\textbf{Variant} & \textbf{GPU / CF / Shuf} & \textbf{E2E (600)} & \textbf{Non-Esc (540)} & \textbf{Abstain} & \textbf{Escalate} & \textbf{3-Seed Flip} & \textbf{OOF ECE} \\",
            r"\midrule",
            _ab_row(r"Full PSD (Floor-Protected protocol)", r"A100 / 0.25 / On", gui_full),
            _ab_row(r"No CF, Shuffle On (\texttt{cf=0.0, shuf=On})", r"A100 / 0.00 / On", a4_cf0_on),
            _ab_row(r"No CF, Shuffle Off (\texttt{cf=0.0, shuf=Off})", r"L4 / 0.00 / Off", a4_cf0_off),
            _ab_row(r"CF On, Shuffle Off (\texttt{cf=0.25, shuf=Off})", r"A100 / 0.25 / Off", a4_shuf0, bold_e2e=True),
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel B: Same-GPU A100 \& Cross-GPU L4 Component/Training Ablations (0.3B MCP $K=32$, \texttt{seed=42})}} \\",
            r"\textbf{Variant} & \textbf{GPU} & \textbf{E2E (600)} & \textbf{Non-Esc (540)} & \textbf{Abstain} & \textbf{Escalate} & \textbf{3-Seed Flip} & \textbf{OOF ECE} \\",
            r"\midrule",
            *b1_a100_rows,
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{Panel C: Unfloored QAT Baseline vs.\ Floor-Protected QAT Protocol on 0.3B MCP ($K=32$)}} \\",
            r"\textbf{Paradigm} & \textbf{Unfloored E2E} & \textbf{Protected E2E} & \textbf{$\Delta$ (pp)} & \multicolumn{4}{l}{\textbf{Root Cause / Stage-3C Selection Outcome}} \\",
            r"\midrule",
            f"PSD BF16 & {_fmt_pct(pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'] - pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{Unified \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 PTQ & {_fmt_pct(pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{Unified \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 QAT & {_fmt_pct(pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{\\texttt{{epoch\\_1\\_mid}} selected (no PTQ fallback; valid $3.59\\to3.66$)}} \\\\",
            f"AR+GBNF W4A16 QAT & {_fmt_pct(pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{PTQ valid floor prevented 2-ep QAT overfit collapse}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^\dagger$On A100, \texttt{no\_kl\_anchor} QAT (77.00\% E2E) exceeds Full QAT (75.50\%) solely via higher Escalate (48.33\% vs.\ 21.67\%); on Non-Esc ($N=540$), it \emph{trails} Full QAT (\textbf{80.19\%} vs.\ \textbf{81.48\%}, $-1.29$~pp). Same-GPU L4 control logged 76.33\% BF16 vs.\ L4 \texttt{freeze\_stage1} 70.67\% (identical Stage-3A/3B config), directly confirming $\sim 5.66$~pp same-GPU single-seed 0.3B variance.",
            r"\end{minipage}",
            r"\end{table}",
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

    # Top Stage 1 Sequence Strip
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
        "Escaped Query + Context\n<|box_start|>#i id label<|box_end|>\n+ DEC_cand  (O(N) / O(1) keys)",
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
        "Unit-RMSNorm Bilinear Scoring\np_j^raw = sigmoid(z_j), p_j = sigmoid(z_j / T_ptr)\n0, 1, or parallel multi-slots",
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
        "Inputs: RMS(h_rt), p_j^raw stats, weighted H\nDelta_bnd = min(H) - max(M)\nRoutes: exec / abstain / escalate",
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
        "Early Exit (0 Decoded Tokens)",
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

    # 4. AR (Free) Entity Hallucination (3.0x rise)
    ax1.plot(xs, ar_hal, "-D", color=PALETTE["ar_qat"], lw=2.4, ms=6.0, zorder=5)
    ax1.text(-0.04, ar_hal[0] + 0.5, f"{ar_hal[0]:.2f}%", ha="right", va="center", fontsize=7.0, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.text(1.04, ar_hal[1], f"{ar_hal[1]:.2f}%", ha="left", va="center", fontsize=7.2, fontweight="bold", color=PALETTE["ar_qat"])
    ax1.annotate(
        "AR Hallucination: 3.0\u00d7 rise",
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
    _plot_domain(ax1, mcp03, mcp4, "(a) Benchmark #2: Server-Disjoint MCP (K=32)", (910, 1565))
    ax1.set_ylabel("Non-Escalation Accuracy (N=540, %)")

    # Direct clean callouts on MCP (zero line/marker overlap)
    m4_psd_x = _p_slice(mcp4["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m4_psd_ne, _, _ = _compute_non_esc_pct(mcp4["psd_qat_w4a16"]["metrics"])
    m4_psd_e2e = mcp4["psd_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    m4_psd_fl = _p_flip(mcp4["psd_qat_w4a16"])
    m4_ar_ne, _, _ = _compute_non_esc_pct(mcp4["ar_gbnf_qat_w4a16"]["metrics"])
    m4_ar_e2e = mcp4["ar_gbnf_qat_w4a16"]["metrics"]["e2e_exact_pct"]
    m03_psd_x = _p_slice(mcp03["psd_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m03_psd_ne, _, _ = _compute_non_esc_pct(mcp03["psd_qat_w4a16"]["metrics"])
    m03_ar_x = _p_slice(mcp03["ar_gbnf_qat_w4a16"], "exec_matched_catalog")["warm_e2e_p50_ms"]
    m03_ar_ne, _, _ = _compute_non_esc_pct(mcp03["ar_gbnf_qat_w4a16"]["metrics"])

    t3_ar_q = src.mcp_4b_ar_floored["paradigms"]["ar_gbnf_qat_w4a16"]
    t3_ar_x = _p_slice(t3_ar_q, "exec_matched_catalog")["warm_e2e_p50_ms"]
    t3_ar_ne, _, _ = _compute_non_esc_pct(t3_ar_q["metrics"])
    t3_ar_e2e = t3_ar_q["metrics"]["e2e_exact_pct"]
    ax1.scatter(
        [t3_ar_x],
        [t3_ar_ne],
        s=66,
        marker="*",
        facecolors=PALETTE["ar_bf16"],
        edgecolors="white",
        linewidths=0.7,
        zorder=7,
    )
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
        f"4B AR QAT (Floor-Protected): {t3_ar_ne:.1f}%\n(E2E {t3_ar_e2e:.2f}%, {_p_flip(t3_ar_q):.2f}% flip)\n[unfloored: {m4_ar_e2e:.1f}%]",
        xy=(t3_ar_x, t3_ar_ne - 0.6),
        xytext=(1425, 76.2),
        ha="center",
        fontsize=5.95,
        color=PALETTE["ar_qat"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor=PALETTE["vermilion_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.85, color=PALETTE["ar_qat"], mutation_scale=8),
    )
    ax1.annotate(
        "0.3B PSD QAT\n(seed=42; 3-seed tie)",
        xy=(m03_psd_x - 4, m03_psd_ne),
        xytext=(1120, 78.0),
        ha="center",
        va="center",
        fontsize=6.0,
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
            # 0.3B MCP slight exec overhead (AR 1268 vs PSD 1313 ms)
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

    # Exact point labels & mechanism callouts (keeping AR PTQ prominent)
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
    acc = _pk_acc_dict(src.prefix_key)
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

    ax1.plot(ns, y_v39, "-o", color=PALETTE["ar_qat"], lw=2.3, ms=5.8, label="O(N) Suffix (Baseline)", zorder=4)
    ax1.plot(ns, y_v310, "--s", color=PALETTE["psd_ptq"], lw=1.4, ms=4.5, label="O(1) Prefix Bilinear", zorder=3)
    ax1.plot(ns, y_v311, ":^", color=PALETTE["slate_mid"], lw=1.3, ms=4.4, label="O(1) Prefix Cross-Attn (Unnorm.)", zorder=3)
    ax1.plot(ns, y_v311b, "-D", color=PALETTE["psd_qat"], lw=2.3, ms=5.4, label="O(1) Prefix Cross-Attn (QK-RMSNorm)", zorder=5)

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
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", lw=0, ms=5.4, label="O(N) Suffix"),
        mlines.Line2D([], [], color=PALETTE["ar_ptq"], marker="o", mfc="white", mec=PALETTE["ar_ptq"], lw=0, ms=5.0, label="O(1) Bilinear"),
        mlines.Line2D([], [], color=PALETTE["ar_qat"], marker="D", lw=0, ms=4.8, label="O(1) QK-Norm CA"),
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


def plot_fig6_ablations_stabilized(src: LoadedSources, out_path: Path) -> None:
    """(a) Clean 0.3B GUI A4 bars (zero edgecolor, legend outside top), (b) Vertical dumbbell plot, unfloored vs. floor-protected QAT."""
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

    ax1.set_title("(a) 0.3B Counterfactual & Shuffle Ablation (GUI K=36, BF16)", pad=22)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(a4_labels, fontsize=7.1, color=PALETTE["ink"])
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    _style_axis(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.9)

    # -------------------------------------------------------------------------
    # Panel (b): Vertical Dumbbell Jump Plot — Unfloored vs. floor-protected QAT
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

        # Unfloored hollow slate dot
        ax2.scatter([xi], [va_f], s=66, facecolors="white", edgecolors=PALETTE["slate"], linewidths=1.8, zorder=4)
        # Floor-protected filled semantic dot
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

    ax2.set_title("(b) Unfloored vs. Floor-Protected QAT (0.3B MCP)", pad=22)
    ax2.set_ylabel("E2E Exact Accuracy (%)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([d[0] for d in diag_specs], fontsize=7.3, color=PALETTE["ink"])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    _style_axis(ax2, grid_axis="y")

    leg_p = [
        mlines.Line2D([], [], color=PALETTE["slate"], marker="o", mfc="white", mec=PALETTE["slate"], mew=1.6, lw=0, ms=5.8, label="Unfloored QAT Baseline"),
        mlines.Line2D([], [], color=PALETTE["psd_qat"], marker="o", mfc=PALETTE["psd_qat"], mec="white", lw=0, ms=6.2, label="Floor-Protected QAT Protocol"),
    ]
    ax2.legend(handles=leg_p, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.8)

    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_fig7_calibration_and_breakeven(src: LoadedSources, out_path: Path) -> None:
    """Dual-Panel Figure: (a) Stage-2 Joint Confidence Calibration, (b) Cross-Hardware Latency Break-Even."""
    _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.65), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel (a): Within-PSD Stage-2 Joint Confidence Calibration on 4B BFCL v4 QAT
    bfcl4b_q = src.bfcl_4b_s2["paradigms"]["psd_qat_w4a16"]["calibration"]
    c_none = bfcl4b_q["e2e_after_valid_T"]
    c_gm = bfcl4b_q["e2e_after_valid_T_s2_geom_mean"]
    c_sp = bfcl4b_q["e2e_after_valid_T_s2_seq_prod"]
    ece_ratio = c_none["ece"] / c_sp["ece"]

    modes = ["none\n(Stage-1 only)", "geom_mean\n(tail-safe)", "seq_prod\n(exact joint)"]
    x = np.arange(len(modes))
    w = 0.25
    ece_pct = [c_none["ece"] * 100.0, c_gm["ece"] * 100.0, c_sp["ece"] * 100.0]
    cov5 = [c_none["coverage_at_5pct_error_pct"], c_gm["coverage_at_5pct_error_pct"], c_sp["coverage_at_5pct_error_pct"]]
    cov1 = [c_none["coverage_at_1pct_error_pct"], c_gm["coverage_at_1pct_error_pct"], c_sp["coverage_at_1pct_error_pct"]]

    b1 = ax1.bar(x - w, ece_pct, w, label="ECE x 100 (lower better)", color=PALETTE["ar_qat"], edgecolor="none", zorder=3)
    b2 = ax1.bar(x, cov5, w, label="Cov@<=5% (higher better)", color=PALETTE["psd_qat"], edgecolor="none", zorder=3)
    b3 = ax1.bar(x + w, cov1, w, label="Cov@<=1% (tail rule)", color=PALETTE["psd_bf16"], edgecolor="none", zorder=3)

    for b, v in zip(b1, ece_pct):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v/100:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["ar_qat"])
    for b, v in zip(b2, cov5):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["psd_qat"])
    for b, v in zip(b3, cov1):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["psd_bf16"])

    ax1.annotate(
        f"{ece_ratio:.2f}\u00d7 within-PSD ECE drop\n(Err@0.9: {c_none['error_rate_within_09_pct']:.1f}% \u2192 {c_sp['error_rate_within_09_pct']:.1f}%)",
        xy=(2 - w, ece_pct[2] + 3.4),
        xytext=(1.32, 41.0),
        ha="center",
        fontsize=6.2,
        fontweight="bold",
        color=PALETTE["psd_qat"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor=PALETTE["teal_tint"], edgecolor="none"),
        arrowprops=dict(arrowstyle="-|>", lw=0.9, color=PALETTE["psd_qat"], mutation_scale=8),
    )
    ax1.set_title("(a) 4B BFCL v4 PSD QAT Stage-2 Calibration (0 Retraining)", pad=34)
    ax1.set_ylabel("Percentage / ECE \u00d7 100")
    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=7.2, color=PALETTE["ink"])
    ax1.set_ylim(0, 49)
    _style_axis(ax1, grid_axis="y")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.8)

    # Panel (b): Cross-Hardware Latency Break-Even (A100 4B XGrammar vs M2 Ultra 0.3B 4-bit MLX)
    xgr_be = src.t4_xgrammar["break_even_analysis"]
    mlx_sl = src.p14_mlx_m2ultra["slices"]

    # A100 4B XGrammar token-matched projections
    a100_pts = [
        (xgr_be["4b_abstain"]["xgrammar_compiled"]["canonical_4b_projection"]["canonical_saved_tokens"], xgr_be["4b_abstain"]["xgrammar_compiled"]["canonical_4b_projection"]["projected_speedup_x"], "4B Abstain\n(3.52\u00d7)"),
        (xgr_be["4b_mcp_exec"]["xgrammar_compiled"]["canonical_4b_projection"]["canonical_saved_tokens"], xgr_be["4b_mcp_exec"]["xgrammar_compiled"]["canonical_4b_projection"]["projected_speedup_x"], "4B MCP\n(1.21\u00d7)"),
        (xgr_be["4b_gui_exec"]["xgrammar_compiled"]["canonical_4b_projection"]["canonical_saved_tokens"], xgr_be["4b_gui_exec"]["xgrammar_compiled"]["canonical_4b_projection"]["projected_speedup_x"], "4B GUI\n(2.03\u00d7)"),
    ]
    # M2 Ultra 0.3B 4-bit MLX matched control
    mlx_pts = [
        (mlx_sl["abstain_cf_k32"]["token_delta_ar_minus_psd_matched"], mlx_sl["abstain_cf_k32"]["psd_vs_ar_speedup_p50_matched"], "MLX Abs\n(0.77\u00d7)"),
        (mlx_sl["exec_single_k32"]["token_delta_ar_minus_psd_matched"], mlx_sl["exec_single_k32"]["psd_vs_ar_speedup_p50_matched"], "MLX Single\n(0.98\u00d7)"),
        (mlx_sl["overall_natural_k32"]["token_delta_ar_minus_psd_matched"], mlx_sl["overall_natural_k32"]["psd_vs_ar_speedup_p50_matched"], "MLX Nat.\n(0.98\u00d7)"),
        (mlx_sl["exec_parallel_k32"]["token_delta_ar_minus_psd_matched"], mlx_sl["exec_parallel_k32"]["psd_vs_ar_speedup_p50_matched"], "MLX Par.\n(1.10\u00d7)"),
    ]

    ax2.axhline(1.0, color=PALETTE["slate"], lw=1.0, ls="--", zorder=1)
    ax2.axvline(2.32, color=PALETTE["psd_qat"], lw=0.9, ls=":", alpha=0.75, zorder=1)
    ax2.axvline(5.5, color=PALETTE["ar_qat"], lw=0.9, ls=":", alpha=0.75, zorder=1)

    ax2.scatter([p[0] for p in a100_pts], [p[1] for p in a100_pts], s=66, marker="o", color=PALETTE["psd_qat"], edgecolors="white", lw=0.8, label="A100 4B (xgrammar 0.2.9, BE=2.3 tok)", zorder=5)
    ax2.plot([p[0] for p in mlx_pts], [p[1] for p in mlx_pts], "-s", color=PALETTE["ar_qat"], lw=1.7, ms=5.8, mfc=PALETTE["ar_qat"], mec="white", mew=0.7, label="M2 Ultra 0.3B 4-bit MLX (BE~5.5 tok)", zorder=4)

    ax2.text(a100_pts[0][0] + 0.35, a100_pts[0][1] - 0.12, a100_pts[0][2], ha="left", va="center", fontsize=6.1, fontweight="bold", color=PALETTE["psd_qat"])
    ax2.text(a100_pts[1][0] + 0.35, a100_pts[1][1] + 0.12, a100_pts[1][2], ha="left", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["psd_qat"])
    ax2.text(a100_pts[2][0] + 0.35, a100_pts[2][1], a100_pts[2][2], ha="left", va="center", fontsize=6.1, fontweight="bold", color=PALETTE["psd_qat"])

    ax2.text(mlx_pts[0][0], mlx_pts[0][1] - 0.15, "MLX Abs\n(0.77\u00d7)", ha="center", va="top", fontsize=5.9, color=PALETTE["ar_qat"])
    ax2.text(mlx_pts[3][0] - 0.1, mlx_pts[3][1] + 0.16, "MLX Parallel\n(1.10\u00d7)", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PALETTE["ar_qat"])
    ax2.text(5.7, 0.38, "M2 Ultra BE\n(~5\u20136 tok)", ha="left", va="bottom", fontsize=5.9, color=PALETTE["ar_qat"], style="italic")
    ax2.text(2.45, 2.75, "A100 BE\n(2.3 tok)", ha="left", va="top", fontsize=5.9, color=PALETTE["psd_qat"], style="italic")

    ax2.set_title("(b) Cross-Hardware PSD vs. AR Latency Break-Even", pad=34)
    ax2.set_xlabel("Saved Autoregressive Tokens (AR \u2212 PSD)")
    ax2.set_ylabel("PSD Speedup vs. AR+GBNF (p50, \u00d7)")
    ax2.set_xlim(0.5, 13.8)
    ax2.set_ylim(0.3, 3.85)
    _style_axis(ax2, grid_axis="both")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, frameon=False, fontsize=6.2)

    fig.tight_layout()
    _save_fig(fig, out_path)


# =============================================================================
# 4. Localized Simplified Chinese Table Generators (paper/zh/tables/)
# =============================================================================


def build_zh_tab_main_cross_domain_tex(src: LoadedSources) -> str:
    mcp03 = _merge_pair(src.mcp_03b_ar, src.mcp_03b_psd)
    gui03 = _merge_pair(src.gui_03b_ar, src.gui_03b_psd)
    mcp4 = _merge_pair(src.mcp_4b_ar, src.mcp_4b_psd)
    gui4 = _merge_pair(src.gui_4b_ar, src.gui_4b_psd)

    labels = [
        ("ar_gbnf", r"AR+GBNF（BF16）"),
        ("ar_gbnf_ptq_w4a16", r"AR+GBNF（W4A16 PTQ$^\dagger$）"),
        ("ar_gbnf_qat_w4a16", r"AR+GBNF（W4A16 QAT$^\dagger$）"),
        ("pointer_only", r"仅指针头（BF16）"),
        ("psd_bf16", r"PSD（BF16）"),
        ("psd_ptq_w4a16", r"PSD（W4A16 PTQ$^\dagger$）"),
        ("psd_qat_w4a16", r"PSD（W4A16 QAT$^\dagger$）"),
    ]

    def _fmt_cross_row(disp: str, pv: Dict[str, Any], is_gui: bool, bold_e2e: bool, bold_ne: bool) -> str:
        m = pv["metrics"]
        ne_pct, _, _ = _compute_non_esc_pct(m)
        id_key = "element_id_exact_pct" if is_gui else "tool_id_exact_pct"
        arg_val = m.get("free_arg_em_pct") if is_gui else pv.get("arg_em")
        ex_s = _p_slice_opt(pv, "exec_matched_catalog")
        ab_s = _p_slice_opt(pv, "abstain_early_exit")
        ex_warm = ex_s["warm_e2e_p50_ms"] if ex_s is not None else None
        ab_warm = ab_s["warm_e2e_p50_ms"] if ab_s is not None else None
        return (
            f"{disp} & "
            f"{_fmt_pct(m['e2e_exact_pct'], bold=bold_e2e)} & "
            f"{_fmt_pct(ne_pct, bold=bold_ne)} & "
            f"{_fmt_pct(m[id_key])} & "
            f"{_fmt_pct(arg_val) if arg_val is not None else '不适用'} & "
            f"{_fmt_pct(m['abstention_acc_pct'])} & "
            f"{_fmt_pct(m['escalation_acc_pct'])} & "
            f"{_fmt_pct(_p_flip(pv))} & "
            f"{_fmt_num(_p_ece(pv), 4)} & "
            f"{_fmt_ms(ex_warm, 1)} & "
            f"{_fmt_ms(ab_warm, 1)} \\\\"
        )

    def _rows_for_block(suite: Dict[str, Dict[str, Any]], is_gui: bool, best_e2e_key: str, best_ne_key: str) -> List[str]:
        return [_fmt_cross_row(disp, suite[pk], is_gui, pk == best_e2e_key, pk == best_ne_key) for pk, disp in labels]

    t3p = src.mcp_4b_ar_floored["paradigms"]
    mcp4_rows = [
        _fmt_cross_row(r"AR+GBNF（BF16，基线）", mcp4["ar_gbnf"], False, True, False),
        _fmt_cross_row(r"AR+GBNF（W4A16 PTQ$^\dagger$，基线）", mcp4["ar_gbnf_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"AR+GBNF（W4A16 QAT$^\dagger$，无保底）", mcp4["ar_gbnf_qat_w4a16"], False, False, False),
        _fmt_cross_row(r"AR+GBNF（BF16，保底复测）", t3p["ar_gbnf"], False, False, False),
        _fmt_cross_row(r"AR+GBNF（W4A16 PTQ$^\dagger$，保底复测）", t3p["ar_gbnf_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"\textbf{AR+GBNF（W4A16 QAT$^\dagger$，保底保护$^\ddagger$）}", t3p["ar_gbnf_qat_w4a16"], False, False, False),
        _fmt_cross_row(r"仅指针头（BF16）", mcp4["pointer_only"], False, False, False),
        _fmt_cross_row(r"PSD（BF16）", mcp4["psd_bf16"], False, False, True),
        _fmt_cross_row(r"PSD（W4A16 PTQ$^\dagger$）", mcp4["psd_ptq_w4a16"], False, False, False),
        _fmt_cross_row(r"\textbf{PSD（W4A16 QAT$^\dagger$）}", mcp4["psd_qat_w4a16"], False, False, False),
    ]

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{同机单卡（NVIDIA A100-SXM4-40GB）在基准~\#2（服务名互斥 MCP，$K=32$，同构工具族）与基准~\#3（跨应用未见 GUI，$K=36$）上的 0.3B（保底保护 QAT 协议，\texttt{seed=42}；三随机种子统计见表~\ref{tab:3seed-mcp}）与 4B（\texttt{bf16\_sr\_full}）跨领域评测。4B MCP 同时列出无保底 AR+GBNF QAT（91.00\%）与保底保护 AR+GBNF QAT 对照（95.17\%，\texttt{lr=5e-6}，$T=2.0$，\texttt{ptq\_valid\_floor}）。表中并列报告总体准确率（$N=600$）、非升级准确率（$N=540$）以及同步热执行与热拒答 p50 延迟（ms）。所有行的目录外幻觉率均为 $0.00\%$。}",
            r"\label{tab:main-cross-domain}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccccccccc@{}}",
            r"\toprule",
            r"\textbf{范式与精度} & \textbf{端到端(600)} & \textbf{非升级(540)} & \textbf{标识精确率} & \textbf{参数精确率} & \textbf{拒答率} & \textbf{升级率} & \textbf{三种子翻转} & \textbf{折外 ECE} & \textbf{执行热 p50} & \textbf{拒答热 p50} \\",
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{基准 \#2：多服务器 MCP（$K=32$），MNN-Pocket-0.3B（保底保护 QAT 协议，\texttt{seed=42}；三随机种子见表~\ref{tab:3seed-mcp}）}} \\",
            *_rows_for_block(mcp03, False, "psd_bf16", "psd_bf16"),
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{基准 \#2：多服务器 MCP（$K=32$），Qwen3-4B（\texttt{bf16\_sr\_full} QAT，含保底保护 AR QAT 对照）}} \\",
            *mcp4_rows,
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{基准 \#3：跨应用 GUI 控件操作（$K=36$），MNN-Pocket-0.3B（保底保护 QAT 协议，\texttt{margin\_mode=boundary}）}} \\",
            *_rows_for_block(gui03, True, "psd_bf16", "psd_bf16"),
            r"\midrule",
            r"\multicolumn{11}{@{}l}{\textit{基准 \#3：跨应用 GUI 控件操作（$K=36$），Qwen3-4B（\texttt{bf16\_sr\_full} QAT，\texttt{margin\_mode=boundary}）}} \\",
            *_rows_for_block(gui4, True, "ar_gbnf_qat_w4a16", "psd_qat_w4a16"),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^\dagger$CUDA W4A16 PTQ/QAT 各行均采用 BF16 计算下的 group-64 仿射伪量化（非打包 INT4 核）；延迟单位为 ms。仅指针头（BF16）的执行热 p50（如 4B GUI 的 71.7~ms）与 PSD 拒答热 p50（71.4~ms）相近，因为仅指针头只运行阶段~1 预填充而不解码阶段~2 词元。$^\ddagger$4B 保底保护 AR+GBNF QAT 对照使用了比 4B PSD QAT（\texttt{lr=1.5e-5}，$T=1.0$，无保底）更强的稳定化设置（\texttt{lr=5e-6}，$T=2.0$，\texttt{ptq\_valid\_floor}）；PSD QAT 在端到端（$+2.00$~pp，$p=0.0712$，在 $\alpha=0.05$ 下不显著）与非升级（$+2.22$~pp，$p=0.0706$）上略高，在拒答（$+16.00$~pp，$p<10^{-6}$）、工具标识（$+2.50$~pp，$p=0.0101$）与翻转稳定性（低 $3.18\times$）上占优，而保底保护 AR QAT 在自由参数精确匹配（$98.72\%$ 对 $95.64\%$，$p=0.0095$）与仅阶段~1 ECE（$0.0119$ 对 $0.0283$）上更优。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_3seed_mcp_tex(src: LoadedSources) -> str:
    s42_p, s42_a = src.mcp_03b_psd, src.mcp_03b_ar
    s43_p, s43_a = src.b2_s43_psd, src.b2_s43_ar
    s44_p, s44_a = src.b2_s44_psd, src.b2_s44_ar

    rows: List[str] = []
    for pk_p, pk_a, plbl in (
        ("psd_bf16", "ar_gbnf", "BF16"),
        ("psd_ptq_w4a16", "ar_gbnf_ptq_w4a16", "W4A16 PTQ"),
        ("psd_qat_w4a16", "ar_gbnf_qat_w4a16", "W4A16 QAT"),
    ):
        ps_list = [x["paradigms"][pk_p] for x in (s42_p, s43_p, s44_p)]
        ar_list = [x["paradigms"][pk_a] for x in (s42_a, s43_a, s44_a)]
        e2e_p = [x["metrics"]["e2e_exact_pct"] for x in ps_list]
        e2e_a = [x["metrics"]["e2e_exact_pct"] for x in ar_list]
        ne_p = [_compute_non_esc_pct(x["metrics"])[0] for x in ps_list]
        ne_a = [_compute_non_esc_pct(x["metrics"])[0] for x in ar_list]
        id_p = [x["metrics"]["tool_id_exact_pct"] for x in ps_list]
        id_a = [x["metrics"]["tool_id_exact_pct"] for x in ar_list]
        abs_p = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in ps_list)
        abs_a = statistics.mean(x["metrics"]["abstention_acc_pct"] for x in ar_list)
        esc_p = statistics.mean(x["metrics"]["escalation_acc_pct"] for x in ps_list)
        esc_a = statistics.mean(x["metrics"]["escalation_acc_pct"] for x in ar_list)
        fl_p = statistics.mean(_p_flip(x) for x in ps_list)
        fl_a = statistics.mean(_p_flip(x) for x in ar_list)
        mc = _mcnemar_exact(
            s43_p["paradigms"][pk_p]["per_sample_e2e_ok"] + s44_p["paradigms"][pk_p]["per_sample_e2e_ok"],
            s43_a["paradigms"][pk_a]["per_sample_e2e_ok"] + s44_a["paradigms"][pk_a]["per_sample_e2e_ok"],
        )
        rows.append(
            f"\\textbf{{{plbl}}} & "
            f"{statistics.mean(e2e_p):.2f}$\\pm${statistics.stdev(e2e_p):.2f}\\% & "
            f"{statistics.mean(e2e_a):.2f}$\\pm${statistics.stdev(e2e_a):.2f}\\% & "
            f"\\textbf{{{statistics.mean(ne_p):.2f}$\\pm${statistics.stdev(ne_p):.2f}\\%}} & "
            f"{statistics.mean(ne_a):.2f}$\\pm${statistics.stdev(ne_a):.2f}\\% & "
            f"\\textbf{{{statistics.mean(id_p):.2f}$\\pm${statistics.stdev(id_p):.2f}\\%}} & "
            f"{statistics.mean(id_a):.2f}$\\pm${statistics.stdev(id_a):.2f}\\% & "
            f"\\textbf{{{abs_p:.2f}\\%}} / {abs_a:.2f}\\% & "
            f"{esc_p:.2f}\\% / {esc_a:.2f}\\% & "
            f"\\textbf{{{fl_p:.2f}\\%}} / {fl_a:.2f}\\% ({fl_a/fl_p:.2f}$\\times$) & "
            f"$b_{{10}}={mc['b10']}, b_{{01}}={mc['b01']}$, $p={_fmt_p_tex(mc['p']).strip('$')}$ \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{同卡（A100-40GB）0.3B MCP（$K=32$，固定测试集 $N=600$）三随机种子（\texttt{seed} $\in \{42,43,44\}$，PSD 与 AR+GBNF 对称采用保底保护 Self-OPD QAT）宏均值 $\pm$ 标准差（$\text{ddof}=1$）。精确配对 McNemar 检验在种子 \texttt{\{43,44\}} 上合并计算（$N=1{,}200$；早期 \texttt{seed=42} 日志早于逐样本 \texttt{per\_sample\_e2e\_ok} 字段）。在 0.3B 容量下，两者三随机种子端到端宏均值相当，而 PSD 在全部三种精度下的非升级准确率、工具标识准确率、拒答率与目录排列稳定性（翻转率低 $1.44\times$--$1.59\times$）均更优。}",
            r"\label{tab:3seed-mcp}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lcccccccccc@{}}",
            r"\toprule",
            r"\textbf{精度} & \textbf{PSD 端到端} & \textbf{AR 端到端} & \textbf{PSD 非升级} & \textbf{AR 非升级} & \textbf{PSD 工具标识} & \textbf{AR 工具标识} & \textbf{拒答(P/A)} & \textbf{升级(P/A)} & \textbf{翻转(P/A)} & \textbf{McNemar $p$} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"注：在 \texttt{seed=43} 的 QAT 中，AR+GBNF 的 77 例端到端差值可拆分为两部分：40 例（51.9\%）来自 0.3B 三路路由向两路坍塌（升级率 PSD 0.00\% 对 AR 66.67\%），37 例（48.1\%）来自非升级样本的阶段~2 参数精确匹配波动（61.79\% 对 80.00\%）。扩展至 4B 后，0.3B 的升级坍塌消失（4B PSD QAT 升级率为 100.00\%）。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_latency_3slice_tex(src: LoadedSources) -> str:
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
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{同机 NVIDIA A100-SXM4-40GB 上的同步三切片延迟拆解（单位：ms，外层 \texttt{torch.cuda.synchronize()}，纯 Python 词元池语法掩码参考，BF16 仿射伪量化）。三组切片分别统计：（a）匹配目录执行切片（100\% 执行，阶段~2 $>0$~ms），（b）拒答早退切片（PSD 零词元早退对比 AR 解码 \texttt{ABSTAIN}），以及（c）自然分布切片。}",
            r"\label{tab:latency-3slice}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llccccccccc@{}}",
            r"\toprule",
            r" & & \multicolumn{5}{c}{\textbf{（a）匹配目录执行切片（阶段~2 $>0$~ms）}} & \multicolumn{2}{c}{\textbf{（b）拒答早退切片}} & \multicolumn{2}{c}{\textbf{（c）自然分布切片}} \\",
            r"\cmidrule(lr){3-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}",
            r"\textbf{任务} & \textbf{范式} & \textbf{生成词元} & \textbf{冷 p50} & \textbf{冷 p95} & \textbf{热 p50} & \textbf{热 p95} & \textbf{冷 p50} & \textbf{热 p50} & \textbf{冷 p50} & \textbf{热 p50} \\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_xgrammar_and_mlx_latency_tex(src: LoadedSources) -> str:
    xgr = src.t4_xgrammar
    be_all = xgr["break_even_analysis"]
    xgr_rows: List[str] = []
    for wk, wlbl in (
        ("4b_mcp_exec", r"4B MCP 执行（$K=32$）"),
        ("4b_gui_exec", r"4B GUI 执行（$K=36$）"),
        ("4b_abstain", r"4B MCP 拒答"),
    ):
        be_w = be_all[wk]
        ms_sp = be_w.get("xgrammar_vs_python_ar_mask_speedup_x")
        for bn, blbl in (("python_pool", "Python 词元池"), ("xgrammar_compiled", r"\texttt{xgrammar 0.2.9}")):
            b = xgr["workloads"][wk]["backends"][bn]
            ar, ps = b["ar_gbnf"], b["psd"]
            be = be_w[bn]
            proj = be["canonical_4b_projection"]
            ms_col = f"{ms_sp:.2f}$\\times$" if (bn == "xgrammar_compiled" and ms_sp is not None) else "--"
            xgr_rows.append(
                f"{wlbl} & {blbl} & "
                f"{ar['stage1_warm_p50_ms']:.1f} & {ar['ms_per_gen_token_mask']:.3f} & "
                f"{ps['stage1_warm_p50_ms']:.1f} & {ps.get('stage2_inject_p50_ms', 0.0):.1f} & "
                f"{be['break_even_saved_tokens']:.2f} & {proj['canonical_saved_tokens']:.2f} & "
                f"{proj['projected_ar_e2e_ms']:.1f} / {proj['projected_psd_e2e_ms']:.1f} & "
                f"\\textbf{{{proj['projected_speedup_x']:.2f}$\\times$}} ({ms_col}) \\\\"
            )

    mlx = src.p14_mlx_m2ultra["slices"]
    mlx_rows: List[str] = []
    for sk, slbl in (
        ("abstain_cf_k32", r"反事实拒答（零词元早退）"),
        ("escalate_k32", r"歧义升级（零词元早退）"),
        ("exec_single_k32", r"单工具执行"),
        ("exec_all_k32", r"全部执行（单次+并行）"),
        ("exec_parallel_k32", r"并行双工具执行"),
        ("overall_natural_k32", r"自然分布（65/25/10）"),
    ):
        sl = mlx[sk]
        ar = sl["ar_gbnf_mlx_4bit_matched"]
        pm = sl["psd_mlx_4bit_matched"]
        pl = sl["psd_mlx_4bit_live"]
        sp_m = sl["psd_vs_ar_speedup_p50_matched"]
        sp_l = sl["psd_vs_ar_speedup_p50_live"]
        mlx_rows.append(
            f"{slbl} & {sl['n']} & "
            f"{ar['mean_gen_tokens']:.2f} / {pm['mean_gen_tokens']:.2f} & "
            f"{ar['stage1_p50_ms']:.1f} / {pm['stage1_p50_ms']:.1f} & "
            f"{ar['stage2_p50_ms']:.1f} / \\textbf{{{pm['stage2_p50_ms']:.1f}}} & "
            f"{ar['e2e_p50_ms']:.1f} & {pm['e2e_p50_ms']:.1f}（{pl['e2e_p50_ms']:.1f}） & "
            f"{ar['e2e_p95_ms']:.1f} / {pm['e2e_p95_ms']:.1f} & "
            f"{sl['token_delta_ar_minus_psd_matched']:.2f} & "
            f"{sp_m:.2f}$\\times$（实测 {sp_l:.2f}$\\times$） \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{跨硬件延迟盈亏平衡分析：A100-40GB 上的编译型 C++ 有限状态机掩码（HuggingFace PyTorch Eager 单步调度 + \texttt{xgrammar==0.2.9}）与 Apple M2 Ultra 上受内存带宽限制的真实打包 4-bit 端侧推理对比。子表~A 为编译型语法微基准（基座 Qwen3-4B，可加性误差 0.0~ms），4B 映射采用表~\ref{tab:latency-3slice} 实测生成词元数（MCP 18.34/25.56、GUI 2.97/11.88、拒答 0.0/3.0）并将固定槽位前缀注入开销与单步解码斜率分离。子表~B 为同硬件 Apple M2 Ultra 纯 MLX 4-bit 端侧对照（无 PyTorch，在同一 162.60~MiB 打包 \texttt{uint32} 4-bit 骨干上逐样本交替测量；核心端侧包 169.15~MiB，进程 RSS 428.4~MiB，Metal 峰值 1,166.6~MiB，端到端 68.83\%、工具标识 80.50\%、拒答 100.00\%、升级 0.00\%，权重来自 PTQ 保底回退）。}",
            r"\label{tab:xgrammar-mlx-latency}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccc@{}}",
            r"\toprule",
            r"\multicolumn{10}{@{}l}{\textbf{子表 A：A100-40GB 编译型语法掩码对照（\texttt{xgrammar==0.2.9} 对比纯 Python 词元池，4B 词元映射）}} \\",
            r"\textbf{负载（$N=32$）} & \textbf{掩码后端} & \textbf{AR 阶段1} & \textbf{掩码/词元} & \textbf{PSD 阶段1} & \textbf{PSD 注入} & \textbf{平衡词元} & \textbf{节省词元} & \textbf{映射 AR/PSD (ms)} & \textbf{加速比（掩码）} \\",
            r"\midrule",
            *xgr_rows,
            r"\midrule",
            r"\multicolumn{10}{@{}l}{\textbf{子表 B：同硬件 Apple M2 Ultra 纯 MLX 4-bit 端侧对照（0.3B MCP $K=32$，热缓存，无 PyTorch）}} \\",
            r"\textbf{流量切片} & \textbf{$N$} & \textbf{词元(AR/PSD)} & \textbf{阶段1(AR/PSD)} & \textbf{阶段2(AR/PSD)} & \textbf{AR p50} & \textbf{PSD p50（实测）} & \textbf{p95(AR/PSD)} & \textbf{节省词元} & \textbf{相对加速比} \\",
            r"\midrule",
            *mlx_rows,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"注：在 A100-40GB 4B 上，约 $55.4$~ms/词元 的解码斜率来自 HuggingFace PyTorch Eager 单步 Python 调度与 \texttt{xgrammar} C++ 掩码，而非 A100 显存带宽上限，因此阶段~1 哨兵开销仅 2.0--3.2~ms，盈亏平衡点位于 2.31--2.33 个节省词元（MCP $1.21\times$、GUI $2.03\times$、拒答 $3.52\times$）。在编译级 C++/CUDA Graph 与 Marlin INT4 引擎下，延迟特性趋近于子表~B 的带宽受限区间（Apple M2 Ultra 800~GB/s 总线，0.3B 4-bit 约 $4.5$~ms/词元），此时 PSD 热阶段~1 的 $+24.8$~ms $O(N)$ 后缀开销将盈亏平衡点推至约 5--6 个节省词元：3 词元 \texttt{ABSTAIN} 下 AR 更快（$0.77\times$），单工具与自然分布流量基本持平（匹配口径 $0.98\times$，实测口径 $1.12\times$），并行双工具调用（节省 12.38 个词元）下 PSD 端到端快 $1.10\times$。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_official_bfcl_tex(src: LoadedSources) -> str:
    def _bfcl_row(disp: str, pv: Dict[str, Any], bold_ast: bool = False) -> str:
        m = pv["metrics"]
        subs = m["subset_ast_acc_pct"]
        s2_id = m.get("parsed_stage2_id_exact_pct")
        s1_id = m.get("raw_stage1_id_exact_pct")
        ex_s = _p_slice_opt(pv, "exec_matched_catalog")
        ab_s = _p_slice_opt(pv, "abstain_early_exit")
        ex_w = ex_s["warm_e2e_p50_ms"] if ex_s is not None else None
        ab_w = ab_s["warm_e2e_p50_ms"] if ab_s is not None else None
        return (
            f"{disp} & "
            f"{_fmt_pct(m['ast_acc_pct'], bold=bold_ast)} & "
            f"{_fmt_pct(subs['multiple'])} & "
            f"{_fmt_pct(subs['live_multiple'])} & "
            f"{_fmt_pct(subs['parallel'])} & "
            f"{_fmt_pct(subs['parallel_multiple'])} & "
            f"{_fmt_pct(subs['irrelevance'])} & "
            f"{_fmt_pct(s2_id) if s2_id is not None else '不适用'} & "
            f"{_fmt_pct(s1_id)} & "
            f"{_fmt_pct(_p_flip(pv))} & "
            f"{_fmt_ms(ex_w, 1)} & "
            f"{_fmt_ms(ab_w, 1)} \\\\"
        )

    b03 = src.bfcl_03b["paradigms"]
    t2 = src.t2_03b_bfcl_s2["paradigms"]
    b3a = src.bfcl_03b_ar8["paradigms"]
    b4 = src.bfcl_4b["paradigms"]
    b3b = src.bfcl_4b_s2["paradigms"]

    rows_03b = [
        _bfcl_row(r"AR+GBNF（BF16，5 轮基线）", b03["ar_gbnf"]),
        _bfcl_row(r"AR+GBNF（W4A16 PTQ$^\dagger$，5 轮）", b03["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF（W4A16 QAT$^\dagger$，5 轮）", b03["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"PSD（BF16，阶段3B 2 轮未对齐）", b03["psd_bf16"]),
        _bfcl_row(r"PSD（W4A16 QAT$^\dagger$，阶段3B 2 轮未对齐）", b03["psd_qat_w4a16"]),
        _bfcl_row(r"AR+GBNF（BF16，8 轮同轮数对照）", b3a["ar_gbnf"], bold_ast=True),
        _bfcl_row(r"AR+GBNF（W4A16 PTQ$^\dagger$，8 轮）", b3a["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF（W4A16 QAT$^\dagger$，8 轮保底）", b3a["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"仅指针头（BF16，阶段2对齐）", t2["pointer_only"]),
        _bfcl_row(r"PSD（BF16，阶段3B 5 轮对齐）", t2["psd_bf16"]),
        _bfcl_row(r"PSD（W4A16 PTQ$^\dagger$，阶段2对齐）", t2["psd_ptq_w4a16"]),
        _bfcl_row(r"\textbf{PSD（W4A16 QAT$^\dagger$，阶段2对齐保底）}", t2["psd_qat_w4a16"]),
    ]

    rows_4b = [
        _bfcl_row(r"AR+GBNF（BF16，4 轮基线）", b4["ar_gbnf"]),
        _bfcl_row(r"\textbf{AR+GBNF（W4A16 PTQ$^\dagger$，4 轮最优 AR）}", b4["ar_gbnf_ptq_w4a16"], bold_ast=True),
        _bfcl_row(r"AR+GBNF（W4A16 QAT$^\dagger$，4 轮无保底）", b4["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"PSD（W4A16 QAT$^\dagger$，阶段3B 2 轮基线）", b4["psd_qat_w4a16"]),
        _bfcl_row(r"AR+GBNF（BF16，6 轮同轮数过拟合）", b3b["ar_gbnf"]),
        _bfcl_row(r"AR+GBNF（W4A16 PTQ$^\dagger$，6 轮）", b3b["ar_gbnf_ptq_w4a16"]),
        _bfcl_row(r"AR+GBNF（W4A16 QAT$^\dagger$，6 轮保底）", b3b["ar_gbnf_qat_w4a16"]),
        _bfcl_row(r"仅指针头（BF16，6 轮对照）", b3b["pointer_only"]),
        _bfcl_row(r"PSD（BF16，阶段3B 4 轮对齐）", b3b["psd_bf16"]),
        _bfcl_row(r"PSD（W4A16 PTQ$^\dagger$，阶段2对齐）", b3b["psd_ptq_w4a16"]),
        _bfcl_row(r"\textbf{PSD（W4A16 QAT$^\dagger$，阶段2对齐保底）}", b3b["psd_qat_w4a16"]),
    ]

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{官方 BFCL~v4 评测结果（$N_{\text{test}}=476$，\texttt{schema\_disjoint} 模式互斥划分，渲染提示词不含 \texttt{bfcl\_category=} 标签；在全部 1,893 条样本上与官方 \texttt{bfcl-eval==2026.3.23} 保持 100.00\% 一致、0 分歧$^*$）。表中分别列出解析后阶段~2 标识精确率与阶段~1 原始标识精确率，同时保留 4 轮 4B AR+GBNF BF16（64.92\%）和 PTQ（65.55\%）基线，以及阶段~2 预算对齐和对称保底保护实验行。所有行的目录外幻觉率均为 0.00\%。}",
            r"\label{tab:official-bfcl}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccccccc@{}}",
            r"\toprule",
            r"\textbf{范式与精度} & \textbf{AST 总分} & \textbf{多选单调} & \textbf{真实多选} & \textbf{同工具并行} & \textbf{多工具并行} & \textbf{无关拒答} & \textbf{阶段2标识} & \textbf{阶段1标识} & \textbf{三种子翻转} & \textbf{执行热 p50} & \textbf{拒答热 p50} \\",
            r"\midrule",
            r"\multicolumn{12}{@{}l}{\textit{MNN-Pocket-0.3B（官方 BFCL~v4，A100-40GB：5 轮基线对比阶段~2 对齐 PSD 与 8 轮 AR 对照）}} \\",
            *rows_03b,
            r"\midrule",
            r"\multicolumn{12}{@{}l}{\textit{Qwen3-4B（官方 BFCL~v4，A100-40GB：4 轮基线对比对称 6 轮保底保护对照）}} \\",
            *rows_4b,
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^*$上游 Berkeley BFCL~v4 有两条样本（\texttt{live\_multiple\_862-181-3}、\texttt{live\_multiple\_964-207-0}）存在参数 schema 与标准答案自身矛盾，因此理论 AST 上限为 $1{,}891/1{,}893 = 99.89\%$。$^\dagger$BF16 计算下的 W4A16 group-64 仿射伪量化；预算对齐复测行省略了重复延迟计时（--）。在 4B 上，将 AR+GBNF 增至与 PSD 相同的 6 轮总训练量后，AR 在 $n_{\text{train}}=1{,}177$ 上出现过拟合（BF16 由 $64.92\%$ 降至 $61.76\%$，PTQ 由 $65.55\%$ 降至 $59.87\%$）；4B PSD QAT（60.08\%）与 6 轮 AR QAT 持平（$+0.21$~pp，$p=1.00$），解析后阶段~2 标识高 $4.83$~pp 且较 BF16 提升 $0.84$~pp，但相对 4 轮最优 AR 基线仍低 $4.84$~pp（BF16）与 $5.47$~pp（PTQ）。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_stage2_calibration_tex(src: LoadedSources) -> str:
    s2c = src.s2_conf_03b_mcp["modes"]
    bfcl4b_q = src.bfcl_4b_s2["paradigms"]["psd_qat_w4a16"]["calibration"]
    bfcl4b_ar = src.bfcl_4b_s2["paradigms"]["ar_gbnf_qat_w4a16"]["calibration"]["e2e_after_valid_T"]

    def _cal_row(setting: str, mode_lbl: str, cm: Dict[str, Any], bold_ece: bool = False, bold_cov5: bool = False, bold_cov1: bool = False) -> str:
        return (
            f"{setting} & {mode_lbl} & "
            f"{_fmt_pct(cm['acc_pct'])} & "
            f"{_fmt_num(cm['ece'], 4, bold=bold_ece)} & "
            f"{_fmt_num(cm['brier'], 4)} & "
            f"{_fmt_num(cm['nll'], 4)} & "
            f"{_fmt_pct(cm['coverage_at_5pct_error_pct'], bold=bold_cov5)} & "
            f"{_fmt_pct(cm['coverage_at_1pct_error_pct'], bold=bold_cov1)} & "
            f"{_fmt_pct(cm['confident_error_rate_09_all_pct'])} & "
            f"{_fmt_pct(cm['error_rate_within_09_pct'])} \\\\"
        )

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{无需重训的阶段~2 联合置信度校准：将阶段~1 指针与路由概率同阶段~2 受限生成词元似然结合（对比仅阶段~1 的 \texttt{none}、长度归一化几何均值 \texttt{geom\_mean} 与精确序列乘积 \texttt{seq\_prod}）。在 4B BFCL~v4 QAT 上，\texttt{seq\_prod} 使 PSD 内部 ECE 降为原来的 $1/7.46$（$0.3431 \to 0.0460$），高置信内错率由 $37.24\%$ 降至 $5.63\%$，覆盖率@$\le$5\% 由 $0.00\%$ 升至 $27.10\%$。在更严格的 $\le 1\%$ 风险尾部（覆盖率@$\le$1\%），\texttt{geom\_mean} 在两个参数规模上均优于 \texttt{seq\_prod}（4B 为 $7.77\% > 4.41\%$；0.3B 为 $11.00\% > 2.83\%$）。}",
            r"\label{tab:stage2-calibration}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}llcccccccc@{}}",
            r"\toprule",
            r"\textbf{评测设定} & \textbf{置信度模式} & \textbf{端到端准确率} & \textbf{ECE（$\downarrow$）} & \textbf{Brier（$\downarrow$）} & \textbf{NLL（$\downarrow$）} & \textbf{覆盖率@$\le$5\%} & \textbf{覆盖率@$\le$1\%} & \textbf{高置信总错率} & \textbf{高置信内错率} \\",
            r"\midrule",
            _cal_row(r"冻结 0.3B MCP BF16（MPS）", r"\texttt{none}（仅阶段~1）", s2c["none_stage1_only"]),
            _cal_row(r"冻结 0.3B MCP BF16（MPS）", r"\texttt{geom\_mean}（端侧默认）", s2c["geom_mean"], bold_cov1=True),
            _cal_row(r"冻结 0.3B MCP BF16（MPS）", r"\texttt{seq\_prod}（精确序列乘积）", s2c["seq_prod"], bold_ece=True, bold_cov5=True),
            r"\midrule",
            _cal_row(r"4B BFCL~v4 PSD QAT（A100）", r"\texttt{none}（仅阶段~1）", bfcl4b_q["e2e_after_valid_T"]),
            _cal_row(r"4B BFCL~v4 PSD QAT（A100）", r"\texttt{geom\_mean}（几何均值）", bfcl4b_q["e2e_after_valid_T_s2_geom_mean"], bold_cov1=True),
            _cal_row(r"4B BFCL~v4 PSD QAT（A100）", r"\texttt{seq\_prod}（ECE 降为 $1/7.46$）", bfcl4b_q["e2e_after_valid_T_s2_seq_prod"], bold_ece=True, bold_cov5=True),
            _cal_row(r"\textit{对照：4B BFCL~v4 AR QAT}$^*$", r"\textit{仅首部词元（无外部头）}", bfcl4b_ar),
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^*$\texttt{ARConstrainedBaseline} 仅由首部词元对数概率计算置信度，不含外部校准头，因此本表衡量的是 PSD 内部的 7.46$\times$ ECE 降幅（\texttt{none} $0.3431 \to$ \texttt{seq\_prod} $0.0460$）。高置信总错率与高置信内错率分别对应置信度 $\ge 0.9$ 时的全体错误占比与子集内错误率。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_zh_tab_ablations_tex(src: LoadedSources) -> str:
    gui_full = src.gui_03b_psd["paradigms"]["psd_bf16"]
    a4_cf0_on = src.a4_cf000_shuf_on["paradigms"]["psd_bf16"]
    a4_cf0_off = src.t1_l4_a4_cf000_off["paradigms"]["psd_bf16"]
    a4_shuf0 = src.a4_cf025_shuf_off["paradigms"]["psd_bf16"]

    pre_psd = src.mcp_03b_prefix_psd["paradigms"]
    pre_ar = src.mcp_03b_prefix_ar["paradigms"]
    fix_psd = src.mcp_03b_psd["paradigms"]
    fix_ar = src.mcp_03b_ar["paradigms"]

    def _ab_row(lbl: str, gpu: str, pv: Dict[str, Any], bold_e2e: bool = False) -> str:
        m = pv["metrics"]
        ne, _, _ = _compute_non_esc_pct(m)
        return (
            f"{lbl} & {gpu} & {_fmt_pct(m['e2e_exact_pct'], bold=bold_e2e)} & "
            f"{_fmt_pct(ne)} & {_fmt_pct(m['abstention_acc_pct'])} & "
            f"{_fmt_pct(m['escalation_acc_pct'])} & {_fmt_pct(_p_flip(pv))} & {_fmt_num(_p_ece(pv), 4)} \\\\"
        )

    b1_a100_rows = [
        _ab_row(r"完整 PSD BF16（保底保护协议）", r"A100", fix_psd["psd_bf16"], bold_e2e=True),
        _ab_row(r"完整 PSD W4A16 QAT（保底保护）", r"A100", fix_psd["psd_qat_w4a16"]),
        _ab_row(r"去掉单位 RMSNorm（\texttt{no\_rms}，BF16）", r"A100", src.b1_a100_a2_no_rms["paradigms"]["psd_bf16"]),
        _ab_row(r"去掉边界间隔（\texttt{no\_margin}，BF16）", r"A100", src.b1_a100_a2_no_margin["paradigms"]["psd_bf16"]),
        _ab_row(r"路由在先因果序（\texttt{route\_first}，BF16）", r"A100", src.b1_a100_a2_route_first["paradigms"]["psd_bf16"]),
        _ab_row(r"阶段3C冻结阶段1头（\texttt{freeze\_stage1}，QAT）", r"A100", src.b1_a100_a3_freeze["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"去掉阶段3B指针KL锚定（\texttt{no\_kl\_anchor}，BF16）", r"A100", src.b1_a100_a3_nokl["paradigms"]["psd_bf16"]),
        _ab_row(r"去掉阶段3B指针KL锚定（\texttt{no\_kl\_anchor}，QAT$^\dagger$）", r"A100", src.b1_a100_a3_nokl["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"去掉单位 RMSNorm（\texttt{no\_rms}，BF16）", r"L4", src.t1_l4_a2_no_rms["paradigms"]["psd_bf16"]),
        _ab_row(r"简化线性读出头（\texttt{lower\_bound}，BF16）", r"L4", src.t1_l4_a2_lower["paradigms"]["psd_bf16"]),
        _ab_row(r"阶段3C冻结阶段1头（\texttt{freeze\_stage1}，QAT）", r"L4", src.t1_l4_a3_freeze["paradigms"]["psd_qat_w4a16"]),
        _ab_row(r"去掉阶段3B指针KL锚定（\texttt{no\_kl\_anchor}，QAT）", r"L4", src.t1_l4_a3_nokl["paradigms"]["psd_qat_w4a16"]),
    ]

    return "\n".join(
        [
            r"\begin{table*}[!htbp]",
            r"\centering",
            r"\caption{0.3B 消融实验（反事实与打乱 $2\times 2$ 矩阵、同卡 A100 与跨卡 L4 组件及训练消融）与保底保护 QAT 诊断（统一采用 \texttt{margin\_mode=boundary}）。子表~A 为 GUI（$K=36$，BF16）上的 $2\times 2$ 反事实与打乱矩阵。子表~B 为 0.3B MCP（$K=32$）在 A100（\texttt{sm\_80}）与 L4（\texttt{sm\_89}）上的架构和阶段~3 训练消融；\texttt{freeze\_stage1} 在两张显卡上均一致下降，而 0.3B BF16 单种子方差较大（$\pm 7.5$~pp，见表~\ref{tab:3seed-mcp}），因此单种子的边界间隔、RMSNorm 与 KL 锚定差值不能单独作为单调增益依据。子表~C 为 0.3B MCP 上阶段~3C 防过拟合协议的前后对照。}",
            r"\label{tab:ablations}",
            r"\vspace{4pt}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{@{}lccccccc@{}}",
            r"\toprule",
            r"\multicolumn{8}{@{}l}{\textbf{子表 A：0.3B $2\times 2$ 反事实删减与动态打乱消融（GUI $K=36$，BF16）}} \\",
            r"\textbf{变体} & \textbf{硬件 / 反事实 / 打乱} & \textbf{端到端(600)} & \textbf{非升级(540)} & \textbf{拒答率} & \textbf{升级率} & \textbf{三种子翻转} & \textbf{折外 ECE} \\",
            r"\midrule",
            _ab_row(r"完整 PSD（保底保护协议）", r"A100 / 0.25 / 开启", gui_full),
            _ab_row(r"无反事实，开启打乱（\texttt{cf=0.0}）", r"A100 / 0.00 / 开启", a4_cf0_on),
            _ab_row(r"无反事实，关闭打乱（\texttt{cf=0.0}）", r"L4 / 0.00 / 关闭", a4_cf0_off),
            _ab_row(r"保留反事实，关闭打乱（\texttt{cf=0.25}）", r"A100 / 0.25 / 关闭", a4_shuf0, bold_e2e=True),
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{子表 B：同卡 A100 与跨卡 L4 组件及训练消融（0.3B MCP $K=32$，\texttt{seed=42}）}} \\",
            r"\textbf{变体} & \textbf{硬件} & \textbf{端到端(600)} & \textbf{非升级(540)} & \textbf{拒答率} & \textbf{升级率} & \textbf{三种子翻转} & \textbf{折外 ECE} \\",
            r"\midrule",
            *b1_a100_rows,
            r"\midrule",
            r"\multicolumn{8}{@{}l}{\textbf{子表 C：0.3B MCP（$K=32$）无保底 QAT 基线与保底保护 QAT 协议对比}} \\",
            r"\textbf{范式} & \textbf{无保底端到端} & \textbf{保底端到端} & \textbf{变化量} & \multicolumn{4}{l}{\textbf{差异原因与阶段~3C 检查点选择结果}} \\",
            r"\midrule",
            f"PSD BF16 & {_fmt_pct(pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_bf16']['metrics']['e2e_exact_pct'] - pre_psd['psd_bf16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{统一采用边界间隔 \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 PTQ & {_fmt_pct(pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_ptq_w4a16']['metrics']['e2e_exact_pct'])} & \\multicolumn{{4}}{{l}}{{统一采用边界间隔 \\texttt{{margin\\_mode=boundary}}}} \\\\",
            f"PSD W4A16 QAT & {_fmt_pct(pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_psd['psd_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{选中 \\texttt{{epoch\\_1\\_mid}}（未触发 PTQ 回退；验证分 $3.59\\to3.66$）}} \\\\",
            f"AR+GBNF W4A16 QAT & {_fmt_pct(pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'])} & {_fmt_pct(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & {_fmt_pp(fix_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'] - pre_ar['ar_gbnf_qat_w4a16']['metrics']['e2e_exact_pct'], bold=True)} & \\multicolumn{{4}}{{l}}{{PTQ 验证集下限阻止了 2 轮 QAT 过拟合退化}} \\\\",
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\vspace{3pt}",
            r"\begin{minipage}{\textwidth}\footnotesize",
            r"$^\dagger$在 A100 上，\texttt{no\_kl\_anchor} QAT 的总体端到端准确率（77.00\%）高于完整 QAT（75.50\%），完全来自更高的合成升级恢复率（48.33\% 对 21.67\%）；在非升级样本（$N=540$）上，它低于完整 QAT（80.19\% 对 81.48\%，$-1.29$~pp）。同卡 L4 上完整 BF16 为 76.33\%，而具有相同阶段~3A/3B 配置的 \texttt{freeze\_stage1} 为 70.67\%，反映出 0.3B 单种子约 $5.66$~pp 的固有波动。",
            r"\end{minipage}",
            r"\end{table*}",
            "",
        ]
    )


def build_all_zh_tables(src: LoadedSources) -> Dict[str, str]:
    return {
        "tab_main_cross_domain.tex": build_zh_tab_main_cross_domain_tex(src),
        "tab_3seed_mcp.tex": build_zh_tab_3seed_mcp_tex(src),
        "tab_latency_3slice.tex": build_zh_tab_latency_3slice_tex(src),
        "tab_xgrammar_and_mlx_latency.tex": build_zh_tab_xgrammar_and_mlx_latency_tex(src),
        "tab_official_bfcl.tex": build_zh_tab_official_bfcl_tex(src),
        "tab_stage2_calibration.tex": build_zh_tab_stage2_calibration_tex(src),
        "tab_ablations.tex": build_zh_tab_ablations_tex(src),
    }


# =============================================================================
# 5. Orchestrator & Verification Mode
# =============================================================================


def build_all_tables(src: LoadedSources) -> Dict[str, str]:
    return {
        "generated_macros.tex": build_generated_macros_tex(src),
        "tab_systemx_comparison.tex": build_tab_systemx_comparison_tex(),
        "tab_diagnosis_r2.tex": build_tab_diagnosis_r2_tex(src),
        "tab_main_home.tex": build_tab_main_home_tex(src),
        "tab_main_cross_domain.tex": build_tab_main_cross_domain_tex(src),
        "tab_3seed_mcp.tex": build_tab_3seed_mcp_tex(src),
        "tab_latency_3slice.tex": build_tab_latency_3slice_tex(src),
        "tab_xgrammar_and_mlx_latency.tex": build_tab_xgrammar_and_mlx_latency_tex(src),
        "tab_official_bfcl.tex": build_tab_official_bfcl_tex(src),
        "tab_stage2_calibration.tex": build_tab_stage2_calibration_tex(src),
        "tab_prefix_key_transition.tex": build_tab_prefix_key_transition_tex(src),
        "tab_ablations.tex": build_tab_ablations_tex(src),
    }


def generate_all_figures(src: LoadedSources, fig_dir: Path) -> None:
    plot_fig1_architecture(fig_dir / "fig1_architecture.pdf")
    plot_fig_diagnosis(src, fig_dir / "fig_diagnosis.pdf")
    plot_fig2_cross_domain_03b_4b(src, fig_dir / "fig2_cross_domain_03b_4b.pdf")
    plot_fig3_latency_3slice(src, fig_dir / "fig3_latency_3slice.pdf")
    plot_fig4_official_bfcl(src, fig_dir / "fig4_official_bfcl.pdf")
    plot_fig5_prefix_key_transition(src, fig_dir / "fig5_prefix_key_transition.pdf")
    plot_fig6_ablations_stabilized(src, fig_dir / "fig6_ablations_stabilized.pdf")
    plot_fig7_calibration_and_breakeven(src, fig_dir / "fig7_calibration_and_breakeven.pdf")


def verify_assets(repo_root: Path) -> int:
    src = load_sources(repo_root)
    tables_dir = repo_root / "paper" / "tables"
    figs_dir = repo_root / "paper" / "figures"
    zh_dir = repo_root / "paper" / "zh"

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

    zh_count = 0
    if zh_dir.is_dir():
        zh_tables_dir = zh_dir / "tables"
        expected_zh = build_all_zh_tables(src)
        for fname, expected_content in expected_zh.items():
            fpath = zh_tables_dir / fname
            if not fpath.is_file():
                errors.append(f"Missing localized ZH table file: {fpath}")
                continue
            actual_content = fpath.read_text(encoding="utf-8")
            if actual_content != expected_content:
                errors.append(f"Drift detected in paper/zh/tables/{fpath.name}: regenerate via generate_paper_assets.py")
            zh_count += 1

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

    zh_suffix = f", {zh_count} localized ZH tables," if zh_dir.is_dir() else ""
    print(
        f"[VERIFY PASS] All {len(expected)} LaTeX tables/macros{zh_suffix} and {len(EXPECTED_FIGURES)} "
        f"vector PDF figures match the experiment JSONs."
    )
    return 0


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate or verify the PSD paper assets.")
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory.",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify committed tables/macros against source JSONs and validate figure PDFs.",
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

    zh_dir = repo_root / "paper" / "zh"
    zh_written = 0
    if zh_dir.is_dir():
        zh_tables_dir = zh_dir / "tables"
        zh_tables_dir.mkdir(parents=True, exist_ok=True)
        zh_tables = build_all_zh_tables(src)
        for fname, content in zh_tables.items():
            (zh_tables_dir / fname).write_text(content, encoding="utf-8")
            zh_written += 1

    generate_all_figures(src, figs_dir)
    zh_msg = f", {zh_written} localized ZH tables in {zh_dir / 'tables'}," if zh_written else ""
    print(
        f"[GENERATED] {len(tables)} LaTeX tables/macros in {tables_dir}{zh_msg} and "
        f"{len(EXPECTED_FIGURES)} vector PDF figures in {figs_dir}."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
