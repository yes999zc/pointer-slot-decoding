#!/usr/bin/env python3
"""Deterministic PSD 2.0 metrics syncer for website JSON, diagrams, SHA-256 manifest, and LaTeX macros.

Reads ONLY the 3 pure-CPU frozen JSON artifacts in `verification_v2/`:
  - `verification_v2/dynamic_block_kv/results_dynamic_block_kv.json`
  - `verification_v2/conformal_pruning/results_conformal_pruning.json`
  - `verification_v2/quantized_capacity/results_quantized_capacity.json`

Deterministically emits:
  - `verification_v2/SHA256SUMS.txt`
  - `docs/data/psd2_core_metrics.json`
  - `paper_v2/tables/generated_v2_macros.tex`
  - `docs/assets/psd2_architecture.svg`
  - `docs/assets/psd2_how_it_works_en.svg` & `docs/assets/psd2_how_it_works_zh.svg`
  - `docs/assets/psd2_before_after_en.svg` & `docs/assets/psd2_before_after_zh.svg`
  - `paper_v2/figures/fig1_psd2_architecture.pdf` & `.data.json`
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIF_ROOT = REPO_ROOT / "verification_v2"


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sha256_manifest() -> Path:
    lines: List[str] = []
    files = sorted(
        p
        for p in VERIF_ROOT.rglob("*")
        if p.is_file()
        and p.name not in {"SHA256SUMS.txt", ".DS_Store"}
        and "__pycache__" not in p.parts
        and (p.suffix in {".py", ".json"} and p.parent != VERIF_ROOT)
    )
    for p in files:
        rel = p.relative_to(VERIF_ROOT).as_posix()
        lines.append(f"{_sha256(p)}  {rel}")
    out = VERIF_ROOT / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def extract_psd2_core_metrics() -> Dict[str, Any]:
    a = _load_json(VERIF_ROOT / "dynamic_block_kv" / "results_dynamic_block_kv.json")
    b = _load_json(VERIF_ROOT / "conformal_pruning" / "results_conformal_pruning.json")
    c = _load_json(VERIF_ROOT / "quantized_capacity" / "results_quantized_capacity.json")

    # Pillar 1: Dynamic Block KV, Unified RoPE & Online Ridge Whitening
    a_500_96 = a["pillar1_block_kv_blindness"]["grid_results_sigma_u_0"]["500"]["rho_0.96"]
    a_opt = a["pillar2_online_whitening"]["optimal_lambda_star_real_matrix"]
    a_swap = a["pillar2_online_whitening"]["hot_swap_T1000"]
    a_mod_g20 = a["pillar3_two_hop_routing"]["regimes"]["moderate_leakage_rho_out_0.65"]["G_20"]["metrics"]
    a_high_g20 = a["pillar3_two_hop_routing"]["regimes"]["high_boundary_leakage_rho_out_0.78"]["G_20"]["metrics"]

    # Pillar 2: Distribution-Free Conformal Pruning & Three-State Escalation
    b_p01 = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]
    b_3s = b["aggregate_5seed"]["three_state_pareto"]["0.010"]
    b_mon = b_p01["mondrian_k_cp"]
    b_rag = b_p01["rag_cp"]

    # Pillar 3: Zero-Padding 4-Bit Hadamard PTQ & BF16 Precision Bounds
    c_cliff = {
        (row["d"], row["b"]): row
        for row in c["experiment_a_phase_transition"]["phase_cliff_slice_rho098_twosided"]
    }
    c_out_2 = c["experiment_b_outlier_and_fwht"]["margin_breach_recovery"][-1]
    c_asym = c["experiment_c_asymmetric_precision"]["asymmetric_precision_table"]

    return {
        "schema_version": "2.0.1",
        "evidence_scope": (
            "Pure-CPU 5-seed (42..46) theoretical & matrix verification (zero GPU/PyTorch/MLX); "
            "reported strictly separately from real-hardware Apple M2 Ultra 4-bit MLX measurements."
        ),
        "pillars": {
            "dynamic_block_kv": {
                "directory": "dynamic_block_kv",
                "name": "Dynamic Block KV, Unified RoPE Alignment & Online Ridge Whitening",
                "unified_rope_n500_rho96_pct": round(a_500_96["acc_unified_block"]["mean"] * 100.0, 2),
                "naive_rope_n500_rho96_pct": round(a_500_96["acc_naive_rope_block"]["mean"] * 100.0, 2),
                "true_causal_n500_rho96_pct": round(a_500_96["acc_true_causal_prefix"]["mean"] * 100.0, 2),
                "whitened_n500_rho96_pct": round(a_500_96["acc_whitened_block"]["mean"] * 100.0, 2),
                "lambda_star_theory": round(a_opt["lambda_star_theory"], 6),
                "lambda_star_full_acc_pct": round(a_opt["theory_opt_full_acc"] * 100.0, 2),
                "unreg_full_acc_pct": round(a_opt["unreg_1e_6_full_acc"] * 100.0, 2),
                "unwhitened_full_acc_pct": round(a_opt["unwhitened_10_full_acc"] * 100.0, 2),
                "hot_swap_us": round(a_swap["full_hot_swap_cycle_us_mean"], 2),
                "cold_gram_inv_us": round(a_swap["cold_gram_plus_inv_us_mean"], 2),
                "hot_swap_speedup": round(a_swap["speedup_vs_cold_gram_plus_inv"], 2),
                "stepwise_cond_checks": int(a_swap["stepwise_cond_checks_total"]),
                "cond_violations": int(a_swap["cond_bound_violations"]),
                "twohop_mod_flat_err_pct": round(a_mod_g20["err_flat_same_catalog"]["mean"] * 100.0, 2),
                "twohop_mod_gray2_err_pct": round(a_mod_g20["err_gray_top2"]["mean"] * 100.0, 2),
                "twohop_mod_kv_savings_pct": round((1.0 - a_mod_g20["active_kv_gray_top2"]["mean"] / 500.0) * 100.0, 2),
                "twohop_high_top1_err_pct": round(a_high_g20["err_top1"]["mean"] * 100.0, 2),
                "twohop_high_gray2_err_pct": round(a_high_g20["err_gray_top2"]["mean"] * 100.0, 2),
                "twohop_high_kv_savings_pct": round((1.0 - a_high_g20["active_kv_gray_top2"]["mean"] / 500.0) * 100.0, 2),
            },
            "conformal_pruning": {
                "directory": "conformal_pruning",
                "name": "Mondrian-k Conformal Slot Pruning & Three-State Edge-Cloud Escalation",
                "mondrian_marginal_cov_pct": round(b_mon["marginal_cov_mean"] * 100.0, 2),
                "mondrian_marginal_cov_std_pct": round(b_mon["marginal_cov_std"] * 100.0, 2),
                "mondrian_k6_cov_pct": round(b_mon["per_k_cov"]["6"]["mean"] * 100.0, 2),
                "mondrian_mean_size": round(b_mon["mean_size_mean"], 2),
                "mondrian_p95_size": round(b_mon["p95_size_mean"], 1),
                "mondrian_compression_pct": round(b_mon["compression_pct_mean"], 2),
                "rag_mean_size": round(b_rag["mean_size_mean"], 2),
                "rag_k6_cov_pct": round(b_rag["per_k_cov"]["6"]["mean"] * 100.0, 2),
                "size_ratio_vs_rag": round(b_rag["mean_size_mean"] / b_mon["mean_size_mean"], 2),
                "pareto_cost_3state": round(b_3s["multi_slot_3state"]["expected_cost"]["mean"], 3),
                "pareto_cost_2state": round(b_3s["multi_slot_2state_no_ask"]["expected_cost"]["mean"], 3),
                "pareto_cost_rag_3state": round(b_3s["rag_3state"]["expected_cost"]["mean"], 3),
                "pareto_cost_cloud500": round(b_3s["full_500_cloud_always"]["expected_cost"]["mean"], 3),
                "cost_savings_vs_cloud500_x": round(
                    b_3s["full_500_cloud_always"]["expected_cost"]["mean"]
                    / b_3s["multi_slot_3state"]["expected_cost"]["mean"],
                    1,
                ),
                "selective_fe_risk_pct": round(b_3s["multi_slot_3state"]["risk_fe_selective"]["mean"] * 100.0, 2),
                "oov_ask_f1_pct": round(b_3s["multi_slot_3state"]["oov_ask_f1"]["mean"] * 100.0, 2),
                "oov_cloud_leak_pct": round(b_3s["multi_slot_3state"]["oov_to_cloud_leak_rate"]["mean"] * 100.0, 2),
            },
            "quantized_capacity": {
                "directory": "quantized_capacity",
                "name": "Zero-Padding Paley-Kronecker Hadamard 4-Bit Quantization & BF16 Precision Bounds",
                "d896_b3_raw_woguard_pct": round(c_cliff[(896, 3)]["raw_woguard_pass"] * 100.0, 1),
                "d896_b3_fwht_woguard_pct": round(c_cliff[(896, 3)]["fwht_woguard_pass"] * 100.0, 1),
                "d2560_b3_raw_woguard_pct": round(c_cliff[(2560, 3)]["raw_woguard_pass"] * 100.0, 1),
                "outlier_a2_raw_binding_pct": round(c_out_2["raw_4bit_binding_acc"] * 100.0, 2),
                "outlier_a2_fwht_binding_pct": round(c_out_2["fwht_4bit_binding_acc"] * 100.0, 2),
                "global_max_ip_invariance_err": float(c["experiment_b_outlier_and_fwht"]["global_max_ip_invariance_err"]),
                "asym_d128_snr_gain_db": round(c_asym[0]["snr_gain_db"], 2),
                "asym_d128_mem_overhead_pct": round(c_asym[0]["fp32_head_mem_overhead_pct"], 2),
                "asym_d128_opt_bit_gap_exact": round(c_asym[0]["theory_optimal_bit_gap_exact_finite_rate"], 2),
                "bf16_prob_underflow_pct": round(c_asym[0]["bf16_prob_underflow_rate"] * 100.0, 2),
            },
        },
    }


def render_latex_macros(core_data: Dict[str, Any]) -> str:
    p = core_data["pillars"]
    kv = p["dynamic_block_kv"]
    cp = p["conformal_pruning"]
    qt = p["quantized_capacity"]
    macros = [
        "% Auto-generated by scripts/sync_psd2_metrics.py — DO NOT HAND-EDIT",
        # Dynamic Block KV & Online Ridge Whitening
        f"\\newcommand{{\\KvUnifiedAcc}}{{{kv['unified_rope_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvNaiveRopeAcc}}{{{kv['naive_rope_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvCausalAcc}}{{{kv['true_causal_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvLambdaStarAcc}}{{{kv['lambda_star_full_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvUnregAcc}}{{{kv['unreg_full_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvUnwhitenedAcc}}{{{kv['unwhitened_full_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvHotSwapUs}}{{{kv['hot_swap_us']:.2f}}}",
        f"\\newcommand{{\\KvHotSwapSpeedup}}{{{kv['hot_swap_speedup']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\KvTwoHopModKvSave}}{{{kv['twohop_mod_kv_savings_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvTwoHopModFlatErr}}{{{kv['twohop_mod_flat_err_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvTwoHopModGrayErr}}{{{kv['twohop_mod_gray2_err_pct']:.2f}\\%}}",
        f"\\newcommand{{\\KvTwoHopHighTopOneErr}}{{{kv['twohop_high_top1_err_pct']:.2f}\\%}}",
        # Conformal Slot Pruning & Three-State Escalation
        f"\\newcommand{{\\CpMondrianCov}}{{{cp['mondrian_marginal_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\CpMondrianKSixCov}}{{{cp['mondrian_k6_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\CpMondrianSize}}{{{cp['mondrian_mean_size']:.2f}}}",
        f"\\newcommand{{\\CpMondrianCompPct}}{{{cp['mondrian_compression_pct']:.2f}\\%}}",
        f"\\newcommand{{\\CpRagSize}}{{{cp['rag_mean_size']:.2f}}}",
        f"\\newcommand{{\\CpSizeRatio}}{{{cp['size_ratio_vs_rag']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CpCostSaveCloud}}{{{cp['cost_savings_vs_cloud500_x']:.1f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\CpParetoCost}}{{{cp['pareto_cost_3state']:.3f}}}",
        f"\\newcommand{{\\CpCloudCost}}{{{cp['pareto_cost_cloud500']:.3f}}}",
        f"\\newcommand{{\\CpSelFeRisk}}{{{cp['selective_fe_risk_pct']:.2f}\\%}}",
        f"\\newcommand{{\\CpOovAskFOne}}{{{cp['oov_ask_f1_pct']:.2f}\\%}}",
        f"\\newcommand{{\\CpOovCloudLeak}}{{{cp['oov_cloud_leak_pct']:.2f}\\%}}",
        # Zero-Padding 4-Bit Hadamard PTQ & BF16 Precision Bounds
        f"\\newcommand{{\\QtOutlierRaw}}{{{qt['outlier_a2_raw_binding_pct']:.2f}\\%}}",
        f"\\newcommand{{\\QtOutlierFwht}}{{{qt['outlier_a2_fwht_binding_pct']:.2f}\\%}}",
        f"\\newcommand{{\\QtDEightRaw}}{{{qt['d896_b3_raw_woguard_pct']:.1f}\\%}}",
        f"\\newcommand{{\\QtDEightFwht}}{{{qt['d896_b3_fwht_woguard_pct']:.1f}\\%}}",
        f"\\newcommand{{\\QtBfUnderflow}}{{{qt['bf16_prob_underflow_pct']:.2f}\\%}}",
        f"\\newcommand{{\\QtAsymSnrGain}}{{{qt['asym_d128_snr_gain_db']:.2f}}}",
        f"\\newcommand{{\\QtAsymMemOver}}{{{qt['asym_d128_mem_overhead_pct']:.2f}\\%}}",
        f"\\newcommand{{\\QtAsymBitGap}}{{{qt['asym_d128_opt_bit_gap_exact']:.2f}}}",
    ]
    return "\n".join(macros) + "\n"


def write_latex_macros(core_data: Dict[str, Any]) -> Path:
    out = REPO_ROOT / "paper_v2" / "tables" / "generated_v2_macros.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_latex_macros(core_data), encoding="utf-8")
    return out


def write_how_it_works_svgs(core_data: Dict[str, Any]) -> List[Path]:
    kv = core_data["pillars"]["dynamic_block_kv"]
    cp = core_data["pillars"]["conformal_pruning"]
    qt = core_data["pillars"]["quantized_capacity"]

    specs = [
        (
            "psd2_how_it_works_en.svg",
            "How Pointer-Slot Decoding (PSD) 2.0 Works",
            "One quantized backbone, one reusable block KV cache, and three static-KV mechanisms replacing verbose JSON generation",
            "User Query + Static Catalog",
            "Prefill once into aligned block KV",
            "1. Open Backbone (4-Bit)",
            "0%-Pad Paley-Kronecker Hadamard",
            f"Rescues outliers {qt['outlier_a2_raw_binding_pct']:.2f}% → {qt['outlier_a2_fwht_binding_pct']:.0f}%",
            "2. Pointer &amp; Whitening Head",
            "Unified RoPE + Online Ridge (λ*)",
            f"{kv['hot_swap_us']:.2f} µs hot-swap · −{kv['twohop_mod_kv_savings_pct']:.2f}% KV",
            "3. Conformal Escalation Gate",
            "Mondrian-k + 3-State Pareto",
            f"{cp['mondrian_marginal_cov_pct']:.2f}% cov · {cp['mondrian_mean_size']:.2f} slots ({cp['size_ratio_vs_rag']:.2f}×)",
            "4. Outcome: 0-Tok Exit or Fill",
            "LOCAL slot / ASK abstain / ESCALATE",
            "0% out-of-catalog ID hallucination",
            "Shared Dynamic Block KV Cache  ·  Prefilled once, updated in-place via O(d²) Sherman-Morrison  ·  Apple M2 Ultra 4-Bit MLX: 169.15 MiB (5–6 tok break-even)",
        ),
        (
            "psd2_how_it_works_zh.svg",
            "一图看懂 Pointer-Slot Decoding (PSD) 2.0 工作原理",
            "单个 4-bit 开源底座 + 一份可复用分块 KV 缓存 + 三大静态 KV 核心机制，用指针选槽替代逐词拼 JSON",
            "用户指令 + 静态候选目录",
            "一次性预填充进对齐分块 KV",
            "1. 开源 4-Bit 底座",
            "零填充 Paley-Kronecker Hadamard",
            f"单通道离群救回 {qt['outlier_a2_raw_binding_pct']:.2f}% → {qt['outlier_a2_fwht_binding_pct']:.0f}%",
            "2. 指针与在线白化头",
            "统一 RoPE + Sherman-Morrison (λ*)",
            f"热插拔 {kv['hot_swap_us']:.2f} µs · 省 {kv['twohop_mod_kv_savings_pct']:.2f}% KV",
            "3. 保形剪枝与三态门控",
            "Mondrian-k + 端云帕累托决策",
            f"{cp['mondrian_marginal_cov_pct']:.2f}% 覆盖 · 均值 {cp['mondrian_mean_size']:.2f} 槽（小 {cp['size_ratio_vs_rag']:.2f}×）",
            "4. 执行出口：0 字停或原地填槽",
            "LOCAL 本地直出 / ASK 拒答 / ESCALATE",
            "机制级 0% 目录外工具幻觉",
            "共享动态分块 KV 缓存  ·  一次预填充，支持 O(d²) 在线增删工具  ·  Apple M2 Ultra 实测纯 MLX 4-Bit 打包体积 169.15 MiB（5–6 词元拐点）",
        ),
    ]

    written: List[Path] = []
    for fname, title, sub, inp_h, inp_s, b1h, b1m, b1s, b2h, b2m, b2s, b3h, b3m, b3s, b4h, b4m, b4s, kv_bar in specs:
        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 420" width="1280" height="420" role="img" aria-label="{title}">
  <defs>
    <style>
      .bg {{ fill: #FFFFFF; stroke: #E2E8F0; stroke-width: 1.5; }}
      .t {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, -apple-system, sans-serif; font-size: 20px; font-weight: 700; fill: #0F172A; }}
      .sub {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, -apple-system, sans-serif; font-size: 13px; fill: #475569; }}
      .card {{ fill: #F8FAFC; stroke: #CBD5E1; stroke-width: 1.4; }}
      .card-blue {{ fill: #EFF6FF; stroke: #1E40AF; stroke-width: 1.6; }}
      .card-teal {{ fill: #F0FDFA; stroke: #0A6B63; stroke-width: 1.6; }}
      .card-amber {{ fill: #FFFBEB; stroke: #B45309; stroke-width: 1.5; }}
      .kv {{ fill: #0F172A; }}
      .ch {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 14px; font-weight: 700; fill: #0F172A; }}
      .cm {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 12.5px; font-weight: 600; fill: #1E40AF; }}
      .cm-teal {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 12.5px; font-weight: 600; fill: #0A6B63; }}
      .cm-amber {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 12.5px; font-weight: 600; fill: #92400E; }}
      .cs {{ font-family: 'IBM Plex Mono', 'PingFang SC', monospace; font-size: 11.5px; fill: #334155; }}
      .kvt {{ font-family: 'IBM Plex Mono', 'PingFang SC', monospace; font-size: 12.5px; font-weight: 600; fill: #F8FAFC; }}
      .ar {{ stroke: #475569; stroke-width: 1.8; fill: none; marker-end: url(#arr); }}
      .kv-up {{ stroke: #1E40AF; stroke-width: 1.4; stroke-dasharray: 4 3; fill: none; marker-end: url(#arr-b); }}
    </style>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E40AF"/>
    </marker>
  </defs>

  <rect class="bg" x="1" y="1" width="1278" height="418" rx="12"/>
  <text x="34" y="42" class="t">{title}</text>
  <text x="34" y="66" class="sub">{sub}</text>

  <!-- Input Pill -->
  <rect class="card" x="34" y="92" width="1212" height="42" rx="8"/>
  <text x="54" y="118" class="ch">{inp_h}  <tspan class="sub" dx="8">{inp_s}</tspan></text>

  <!-- 4 Flow Blocks -->
  <rect class="card-teal" x="34" y="156" width="276" height="122" rx="10"/>
  <text x="52" y="188" class="ch">{b1h}</text>
  <text x="52" y="216" class="cm-teal">{b1m}</text>
  <text x="52" y="246" class="cs">{b1s}</text>

  <line class="ar" x1="310" y1="217" x2="342" y2="217"/>

  <rect class="card-blue" x="346" y="156" width="276" height="122" rx="10"/>
  <text x="364" y="188" class="ch">{b2h}</text>
  <text x="364" y="216" class="cm">{b2m}</text>
  <text x="364" y="246" class="cs">{b2s}</text>

  <line class="ar" x1="622" y1="217" x2="654" y2="217"/>

  <rect class="card-blue" x="658" y="156" width="276" height="122" rx="10"/>
  <text x="676" y="188" class="ch">{b3h}</text>
  <text x="676" y="216" class="cm">{b3m}</text>
  <text x="676" y="246" class="cs">{b3s}</text>

  <line class="ar" x1="934" y1="217" x2="966" y2="217"/>

  <rect class="card-amber" x="970" y="156" width="276" height="122" rx="10"/>
  <text x="988" y="188" class="ch">{b4h}</text>
  <text x="988" y="216" class="cm-amber">{b4m}</text>
  <text x="988" y="246" class="cs">{b4s}</text>

  <!-- Dashed read/write arrows to shared KV bar -->
  <line class="kv-up" x1="172" y1="322" x2="172" y2="282"/>
  <line class="kv-up" x1="484" y1="322" x2="484" y2="282"/>
  <line class="kv-up" x1="796" y1="322" x2="796" y2="282"/>
  <line class="kv-up" x1="1108" y1="322" x2="1108" y2="282"/>

  <!-- Shared Dynamic Block KV Cache Bar -->
  <rect class="kv" x="34" y="324" width="1212" height="58" rx="10"/>
  <text x="640" y="358" class="kvt" text-anchor="middle">{kv_bar}</text>
</svg>
"""
        out = REPO_ROOT / "docs" / "assets" / fname
        out.write_text(svg, encoding="utf-8")
        written.append(out)
    return written


def write_before_after_svgs(core_data: Dict[str, Any]) -> List[Path]:
    kv = core_data["pillars"]["dynamic_block_kv"]
    cp = core_data["pillars"]["conformal_pruning"]
    qt = core_data["pillars"]["quantized_capacity"]

    # 6 clean paired comparisons from the 3 pure PSD pillars
    # (label_en, label_zh, base_val_0_100, psd_val_0_100, base_lbl, psd_lbl, note_en, note_zh)
    metrics = [
        (
            "Block KV Offset Alignment (N=500, ρ=0.96)",
            "分块 KV 偏移对齐（N=500, ρ=0.96）",
            kv["naive_rope_n500_rho96_pct"],
            kv["unified_rope_n500_rho96_pct"],
            f"{kv['naive_rope_n500_rho96_pct']:.1f}% Naive RoPE",
            f"{kv['unified_rope_n500_rho96_pct']:.1f}% Unified RoPE",
        ),
        (
            "Catalog Key Whitening (256×384 Noisy Keys)",
            "目录键在线岭白化（256×384 含噪键矩阵）",
            kv["unreg_full_acc_pct"],
            kv["lambda_star_full_acc_pct"],
            f"{kv['unreg_full_acc_pct']:.2f}% Unregularized",
            f"{kv['lambda_star_full_acc_pct']:.2f}% Closed-Form λ*",
        ),
        (
            "4-Bit Single-Channel Outlier Rescue (α=2.0)",
            "4-Bit 单通道离群点绑定救回（α=2.0）",
            qt["outlier_a2_raw_binding_pct"],
            qt["outlier_a2_fwht_binding_pct"],
            f"{qt['outlier_a2_raw_binding_pct']:.2f}% Raw 4-Bit",
            f"{qt['outlier_a2_fwht_binding_pct']:.1f}% 0%-Pad Hadamard",
        ),
        (
            "3-Bit Two-Sided Phase Cliff (d=896, 0.3B Scale)",
            "3-Bit 紧致双侧相变悬崖（d=896, 0.3B 维度）",
            qt["d896_b3_raw_woguard_pct"],
            qt["d896_b3_fwht_woguard_pct"],
            f"{qt['d896_b3_raw_woguard_pct']:.1f}% Raw 3-Bit",
            f"{qt['d896_b3_fwht_woguard_pct']:.1f}% 0%-Pad Hadamard",
        ),
        (
            "Tail Distractor Numerical Integrity (No Underflow)",
            "尾部干扰项数值保持率（零概率下溢）",
            round(100.0 - qt["bf16_prob_underflow_pct"], 2),
            100.0,
            f"{100.0 - qt['bf16_prob_underflow_pct']:.1f}% BF16 Prob",
            "100.0% FP32 Log-Space",
        ),
        (
            "Conformal Catalog Compression @ ≥99% Coverage",
            "≥99% 覆盖率下的目录压缩率（500 工具）",
            round((1.0 - cp["rag_mean_size"] / 500.0) * 100.0, 2),
            cp["mondrian_compression_pct"],
            f"{(1.0 - cp['rag_mean_size'] / 500.0) * 100.0:.1f}% RAG ({cp['rag_mean_size']:.1f} tools)",
            f"{cp['mondrian_compression_pct']:.2f}% Mondrian-k ({cp['mondrian_mean_size']:.2f} tools)",
        ),
    ]

    written: List[Path] = []
    for is_zh in (False, True):
        fname = "psd2_before_after_zh.svg" if is_zh else "psd2_before_after_en.svg"
        title = (
            "朴素基线 vs. PSD 2.0 静态 KV 核心机制实测对比（纯 CPU 5 种子验证）"
            if is_zh
            else "Naive Baselines vs. PSD 2.0 Static-KV Core Mechanisms (5-Seed Pure-CPU Suite)"
        )
        sub = (
            "全部数值由 verification_v2/ 三份冻结 JSON 确定性生成 · 灰条为朴素基线，青绿条为 PSD 2.0 核心机制"
            if is_zh
            else "Generated deterministically from the 3 frozen JSONs in verification_v2/ · Gray = naive baseline, Verdigris = PSD 2.0 core"
        )
        W, H = 1200, 480
        BAR_X = 430
        BAR_W = 500
        rows_svg: List[str] = []
        y = 112
        for en_l, zh_l, v0, v1, l0, l1 in metrics:
            lbl = zh_l if is_zh else en_l
            w0 = max(4.0, (v0 / 100.0) * BAR_W)
            w1 = max(4.0, (v1 / 100.0) * BAR_W)
            rows_svg.append(
                f'  <text x="36" y="{y + 24}" class="lbl">{lbl}</text>\n'
                f'  <rect x="{BAR_X}" y="{y}" width="{w0:.1f}" height="16" rx="4" fill="#CBD5E1"/>\n'
                f'  <text x="{BAR_X + w0 + 10:.1f}" y="{y + 12}" class="val0">{l0}</text>\n'
                f'  <rect x="{BAR_X}" y="{y + 22}" width="{w1:.1f}" height="16" rx="4" fill="#0A6B63"/>\n'
                f'  <text x="{BAR_X + w1 + 10:.1f}" y="{y + 34}" class="val1">{l1}</text>'
            )
            y += 58

        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{title}">
  <defs>
    <style>
      .bg {{ fill: #FFFFFF; stroke: #E2E8F0; stroke-width: 1.5; }}
      .t {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 19px; font-weight: 700; fill: #0F172A; }}
      .sub {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 12.5px; fill: #475569; }}
      .lbl {{ font-family: 'IBM Plex Sans', 'PingFang SC', system-ui, sans-serif; font-size: 13.5px; font-weight: 600; fill: #1E293B; }}
      .val0 {{ font-family: 'IBM Plex Mono', 'PingFang SC', monospace; font-size: 11.5px; fill: #64748B; }}
      .val1 {{ font-family: 'IBM Plex Mono', 'PingFang SC', monospace; font-size: 12px; font-weight: 700; fill: #0A6B63; }}
      .grid {{ stroke: #F1F5F9; stroke-width: 1; }}
      .axis {{ font-family: 'IBM Plex Mono', monospace; font-size: 11px; fill: #94A3B8; }}
    </style>
  </defs>
  <rect class="bg" x="1" y="1" width="{W - 2}" height="{H - 2}" rx="12"/>
  <text x="36" y="40" class="t">{title}</text>
  <text x="36" y="64" class="sub">{sub}</text>
  <line class="grid" x1="{BAR_X}" y1="92" x2="{BAR_X}" y2="452"/>
  <line class="grid" x1="{BAR_X + BAR_W * 0.5:.0f}" y1="92" x2="{BAR_X + BAR_W * 0.5:.0f}" y2="452"/>
  <line class="grid" x1="{BAR_X + BAR_W}" y1="92" x2="{BAR_X + BAR_W}" y2="452"/>
  <text x="{BAR_X}" y="86" class="axis" text-anchor="middle">0%</text>
  <text x="{BAR_X + BAR_W * 0.5:.0f}" y="86" class="axis" text-anchor="middle">50%</text>
  <text x="{BAR_X + BAR_W}" y="86" class="axis" text-anchor="middle">100%</text>
{chr(10).join(rows_svg)}
</svg>
"""
        out = REPO_ROOT / "docs" / "assets" / fname
        out.write_text(svg, encoding="utf-8")
        written.append(out)
    return written


def write_arch_svg(core_data: Dict[str, Any]) -> Path:
    kv = core_data["pillars"]["dynamic_block_kv"]
    cp = core_data["pillars"]["conformal_pruning"]
    qt = core_data["pillars"]["quantized_capacity"]

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 470" width="1120" height="470" role="img" aria-labelledby="psd2-arch-title psd2-arch-desc">
  <title id="psd2-arch-title">Pointer-Slot Decoding (PSD) 2.0 Core Static-KV Architecture</title>
  <desc id="psd2-arch-desc">Three static-KV core mechanisms built over a packed 4-bit quantized single-KV backbone: Dynamic Block KV &amp; Online Ridge Whitening, Mondrian-k Conformal Slot Pruning &amp; Three-State Escalation, and Zero-Padding Paley-Kronecker Hadamard 4-Bit Quantization with FP32 Log-Space Readout.</desc>
  <defs>
    <style>
      .bg {{ fill: #F4F7FA; }}
      .panel {{ fill: #FFFFFF; stroke: #D8E0EA; stroke-width: 1.4; rx: 10; }}
      .panel-cobalt {{ fill: #EFF6FF; stroke: #1E40AF; stroke-width: 1.5; rx: 10; }}
      .panel-verdigris {{ fill: #F0FDFA; stroke: #0A6B63; stroke-width: 1.5; rx: 10; }}
      .panel-amber {{ fill: #FFFBEB; stroke: #B45309; stroke-width: 1.4; rx: 10; }}
      .chip {{ fill: #FFFFFF; stroke: #CBD5E1; stroke-width: 1.1; rx: 7; }}
      .title {{ font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif; font-size: 17px; font-weight: 700; fill: #0F172A; }}
      .subtitle {{ font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif; font-size: 12px; font-weight: 500; fill: #475569; }}
      .h-cobalt {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: 13px; font-weight: 700; fill: #1E40AF; }}
      .h-verdigris {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: 13px; font-weight: 700; fill: #0A6B63; }}
      .h-amber {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: 13px; font-weight: 700; fill: #92400E; }}
      .h-slate {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: 13px; font-weight: 700; fill: #1E293B; }}
      .body {{ font-family: 'IBM Plex Sans', system-ui, sans-serif; font-size: 11.8px; fill: #334155; }}
      .mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 11px; font-weight: 600; fill: #0F172A; }}
      .mono-cobalt {{ font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 11px; font-weight: 600; fill: #1E40AF; }}
      .arrow-cobalt {{ stroke: #1E40AF; stroke-width: 1.7; fill: none; marker-end: url(#ah-cobalt); }}
    </style>
    <marker id="ah-cobalt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E40AF"/>
    </marker>
  </defs>

  <rect class="bg" x="0" y="0" width="1120" height="470" rx="12"/>

  <text x="32" y="38" class="title">Pointer-Slot Decoding (PSD) 2.0 — Core Static-KV Inference Architecture</text>
  <text x="32" y="58" class="subtitle">Three white-box mechanisms solving v1.3.1 catalog scaling, pointer calibration, and 4-bit edge quantization over a single shared KV cache</text>

  <!-- Three Core Mechanism Columns -->
  <rect class="panel-verdigris" x="32" y="82" width="332" height="218"/>
  <text x="48" y="108" class="h-verdigris">1. Zero-Padding 4-Bit Backbone</text>
  <rect class="chip" x="48" y="122" width="300" height="72"/>
  <text x="60" y="142" class="mono">Paley-Kronecker Hadamard Q (0% Pad)</text>
  <text x="60" y="160" class="body">H₂₈ ⊗ H₃₂ (d=896) · H₂₀ ⊗ H₁₂₈ (d=2560)</text>
  <text x="60" y="178" class="body">Outlier rescue: {qt['outlier_a2_raw_binding_pct']:.2f}% → {qt['outlier_a2_fwht_binding_pct']:.0f}% (α=2.0)</text>
  <rect class="chip" x="48" y="206" width="300" height="78"/>
  <text x="60" y="226" class="mono">Asymmetric FP32 Log-Space Head</text>
  <text x="60" y="244" class="body">Avoids BF16 2⁻⁹ underflow ({qt['bf16_prob_underflow_pct']:.2f}% → 0.00%)</text>
  <text x="60" y="262" class="body">+{qt['asym_d128_opt_bit_gap_exact']:.2f} optimal bits at {qt['asym_d128_mem_overhead_pct']:.2f}% head memory</text>

  <line class="arrow-cobalt" x1="364" y1="191" x2="392" y2="191"/>

  <rect class="panel-cobalt" x="394" y="82" width="332" height="218"/>
  <text x="410" y="108" class="h-cobalt">2. Dynamic Block KV &amp; Whitening</text>
  <rect class="chip" x="410" y="122" width="300" height="72"/>
  <text x="422" y="142" class="mono-cobalt">Unified RoPE + Online Ridge (λ*)</text>
  <text x="422" y="160" class="body">N=500 RoPE: {kv['unified_rope_n500_rho96_pct']:.2f}% vs. {kv['naive_rope_n500_rho96_pct']:.2f}% naive</text>
  <text x="422" y="178" class="body">λ* accuracy: {kv['lambda_star_full_acc_pct']:.2f}% vs. {kv['unreg_full_acc_pct']:.2f}% unreg</text>
  <rect class="chip" x="410" y="206" width="300" height="78"/>
  <text x="422" y="226" class="mono-cobalt">Sherman-Morrison &amp; Two-Hop KV</text>
  <text x="422" y="244" class="body">Live hot-swap: {kv['hot_swap_us']:.2f} µs ({kv['hot_swap_speedup']:.2f}× vs. cold inv)</text>
  <text x="422" y="262" class="body">Gray-Zone Two-Hop: −{kv['twohop_mod_kv_savings_pct']:.2f}% active KV</text>

  <line class="arrow-cobalt" x1="726" y1="191" x2="754" y2="191"/>

  <rect class="panel-amber" x="756" y="82" width="332" height="218"/>
  <text x="772" y="108" class="h-amber">3. Conformal Pruning &amp; Escalation</text>
  <rect class="chip" x="772" y="122" width="300" height="72"/>
  <text x="784" y="142" class="mono">Set-Inclusion Mondrian-k Pruning</text>
  <text x="784" y="160" class="body">{cp['mondrian_marginal_cov_pct']:.2f}% coverage in {cp['mondrian_mean_size']:.2f} mean slots</text>
  <text x="784" y="178" class="body">{cp['size_ratio_vs_rag']:.2f}× smaller sets than single-vector RAG</text>
  <rect class="chip" x="772" y="206" width="300" height="78"/>
  <text x="784" y="226" class="mono">3-State Pareto (LOCAL / ASK / CLOUD)</text>
  <text x="784" y="244" class="body">Selective FE risk {cp['selective_fe_risk_pct']:.2f}% · OOV leak {cp['oov_cloud_leak_pct']:.2f}%</text>
  <text x="784" y="262" class="body">{cp['cost_savings_vs_cloud500_x']:.1f}× cheaper than 500-tool always-cloud</text>

  <!-- Real-Hardware Foundation Bar -->
  <rect class="panel" x="32" y="322" width="1056" height="74"/>
  <text x="50" y="348" class="h-slate">Preserved Real-Hardware Edge Runtime (Apple M2 Ultra Packed 4-Bit MLX · src/ptrslot/backends/mlx_runtime.py)</text>
  <text x="50" y="370" class="body">169.15 MiB total disk bundle · zero PyTorch dependency · 402.9–428.4 MiB RSS · ~5–6 saved-token break-even (1.09×–1.10× parallel 2-tool vs. 0.77× 3-tok abstain)</text>
  <text x="50" y="388" class="subtitle">Companion black-box MCP proxy (zero model fine-tuning): mcp-sifter · mcpsifter.bakeyzhang.dev · DOI 10.5281/zenodo.25775704</text>

  <!-- Evidence Boundary Footer -->
  <rect class="panel" x="32" y="410" width="1056" height="42"/>
  <text x="50" y="436" class="body"><tspan class="mono-cobalt">Evidence Boundary:</tspan>  Top 3 pillars = 5-seed pure-CPU proofs &amp; matrix suite (verification_v2/)  |  Bottom bar = Apple M2 Ultra hardware measurements (v1.3.1 baseline)</text>
</svg>
"""
    out = REPO_ROOT / "docs" / "assets" / "psd2_architecture.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def write_fig1_pdf(core_data: Dict[str, Any]) -> Optional[Path]:
    kv = core_data["pillars"]["dynamic_block_kv"]
    cp = core_data["pillars"]["conformal_pruning"]
    qt = core_data["pillars"]["quantized_capacity"]

    sidecar = {
        "schema_version": "2.0",
        "artifact_type": "diagram",
        "figure_id": "fig1_psd2_architecture",
        "source_jsons": [
            "verification_v2/dynamic_block_kv/results_dynamic_block_kv.json",
            "verification_v2/conformal_pruning/results_conformal_pruning.json",
            "verification_v2/quantized_capacity/results_quantized_capacity.json",
        ],
        "metrics_displayed": {
            "outlier_rescue_pct": [qt["outlier_a2_raw_binding_pct"], qt["outlier_a2_fwht_binding_pct"]],
            "bf16_underflow_pct": qt["bf16_prob_underflow_pct"],
            "unified_vs_naive_rope_pct": [kv["unified_rope_n500_rho96_pct"], kv["naive_rope_n500_rho96_pct"]],
            "lambda_star_vs_unreg_pct": [kv["lambda_star_full_acc_pct"], kv["unreg_full_acc_pct"]],
            "hot_swap_us": kv["hot_swap_us"],
            "twohop_kv_savings_pct": kv["twohop_mod_kv_savings_pct"],
            "mondrian_cov_pct": cp["mondrian_marginal_cov_pct"],
            "mondrian_mean_size": cp["mondrian_mean_size"],
            "size_ratio_vs_rag": cp["size_ratio_vs_rag"],
            "cost_savings_vs_cloud500_x": cp["cost_savings_vs_cloud500_x"],
        },
    }
    sidecar_path = REPO_ROOT / "paper_v2" / "figures" / "fig1_psd2_architecture.data.json"
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        return None

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(11.0, 4.7))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 47)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 1.2, r: float = 0.8) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle=f"round,pad=0.2,rounding_size={r}",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
            )
        )

    ax.text(2.0, 44.0, "Pointer-Slot Decoding (PSD) 2.0: Core Static-KV Inference Architecture", fontsize=11.4, fontweight="bold", color="#0F172A")
    ax.text(2.0, 41.6, "Three white-box static-KV mechanisms over a packed 4-bit edge backbone and single shared KV cache", fontsize=8.3, color="#475569")

    # Pillar 1: 4-bit Quantization
    box(2.0, 16.5, 32.5, 23.2, "#F0FDFA", "#0A6B63", lw=1.4)
    ax.text(3.4, 37.3, "1. Zero-Padding 4-Bit Backbone", fontsize=8.8, fontweight="bold", color="#0A6B63")
    box(3.4, 27.6, 29.7, 8.2, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(4.4, 33.8, "Paley-Kronecker Hadamard Q (0% Pad)", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.text(4.4, 31.4, r"$H_{28} \otimes H_{32}$ ($d=896$) · $H_{20} \otimes H_{128}$ ($d=2560$)", fontsize=7.1, color="#334155")
    ax.text(4.4, 29.1, rf"Outlier rescue: {qt['outlier_a2_raw_binding_pct']:.2f}% $\to$ {qt['outlier_a2_fwht_binding_pct']:.0f}% ($\alpha=2.0$)", fontsize=7.1, color="#334155")
    box(3.4, 17.9, 29.7, 8.4, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(4.4, 24.3, "Asymmetric FP32 Log-Space Head", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.text(4.4, 21.9, rf"Avoids BF16 $2^{{-9}}$ underflow ({qt['bf16_prob_underflow_pct']:.2f}% $\to$ 0.00%)", fontsize=7.1, color="#334155")
    ax.text(4.4, 19.6, f"+{qt['asym_d128_opt_bit_gap_exact']:.2f} optimal bits ({qt['asym_d128_mem_overhead_pct']:.2f}% memory)", fontsize=7.1, color="#334155")

    ax.annotate("", xy=(38.6, 28.1), xytext=(34.8, 28.1), arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.5))

    # Pillar 2: Dynamic Block KV & Whitening
    box(38.8, 16.5, 32.5, 23.2, "#EFF6FF", "#1E40AF", lw=1.4)
    ax.text(40.2, 37.3, "2. Dynamic Block KV & Whitening", fontsize=8.8, fontweight="bold", color="#1E40AF")
    box(40.2, 27.6, 29.7, 8.2, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(41.2, 33.8, r"Unified RoPE + Online Ridge ($\lambda^*$)", fontsize=7.6, fontweight="bold", color="#1E40AF")
    ax.text(41.2, 31.4, f"N=500 RoPE: {kv['unified_rope_n500_rho96_pct']:.2f}% vs. {kv['naive_rope_n500_rho96_pct']:.2f}% naive", fontsize=7.1, color="#334155")
    ax.text(41.2, 29.1, rf"$\lambda^*$ acc: {kv['lambda_star_full_acc_pct']:.2f}% vs. {kv['unreg_full_acc_pct']:.2f}% unreg", fontsize=7.1, color="#334155")
    box(40.2, 17.9, 29.7, 8.4, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(41.2, 24.3, "Sherman-Morrison & Two-Hop KV", fontsize=7.6, fontweight="bold", color="#1E40AF")
    ax.text(41.2, 21.9, rf"Hot-swap: {kv['hot_swap_us']:.2f} $\mu$s ({kv['hot_swap_speedup']:.2f}$\times$ vs. cold inv)", fontsize=7.1, color="#334155")
    ax.text(41.2, 19.6, f"Gray-Zone Two-Hop: −{kv['twohop_mod_kv_savings_pct']:.2f}% active KV", fontsize=7.1, color="#334155")

    ax.annotate("", xy=(75.4, 28.1), xytext=(71.6, 28.1), arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.5))

    # Pillar 3: Conformal Pruning & Escalation
    box(75.6, 16.5, 32.4, 23.2, "#FFFBEB", "#B45309", lw=1.4)
    ax.text(77.0, 37.3, "3. Conformal Pruning & Escalation", fontsize=8.8, fontweight="bold", color="#92400E")
    box(77.0, 27.6, 29.6, 8.2, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(78.0, 33.8, "Set-Inclusion Mondrian-k Pruning", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.text(78.0, 31.4, f"{cp['mondrian_marginal_cov_pct']:.2f}% coverage in {cp['mondrian_mean_size']:.2f} mean slots", fontsize=7.1, color="#334155")
    ax.text(78.0, 29.1, rf"{cp['size_ratio_vs_rag']:.2f}$\times$ smaller sets than RAG CP", fontsize=7.1, color="#334155")
    box(77.0, 17.9, 29.6, 8.4, "#FFFFFF", "#CBD5E1", lw=0.9)
    ax.text(78.0, 24.3, "3-State Pareto (LOCAL / ASK / CLOUD)", fontsize=7.6, fontweight="bold", color="#0F172A")
    ax.text(78.0, 21.9, f"Selective FE {cp['selective_fe_risk_pct']:.2f}% · OOV leak {cp['oov_cloud_leak_pct']:.2f}%", fontsize=7.1, color="#334155")
    ax.text(78.0, 19.6, rf"{cp['cost_savings_vs_cloud500_x']:.1f}$\times$ cheaper than 500-tool cloud", fontsize=7.1, color="#334155")

    # Hardware Foundation
    box(2.0, 7.2, 106.0, 7.2, "#FFFFFF", "#CBD5E1", lw=1.1)
    ax.text(3.4, 12.1, "Preserved Real-Hardware Edge Runtime (Apple M2 Ultra Packed 4-Bit MLX · src/ptrslot/backends/mlx_runtime.py)", fontsize=8.0, fontweight="bold", color="#0F172A")
    ax.text(3.4, 9.2, r"169.15 MiB bundle · zero PyTorch · 402.9–428.4 MiB RSS · ~5–6 saved-token break-even (1.09$\times$–1.10$\times$ parallel 2-tool vs. 0.77$\times$ 3-tok abstain)", fontsize=7.2, color="#334155")

    # Footer
    box(2.0, 1.4, 106.0, 4.2, "#F4F7FA", "#CBD5E1", lw=1.0)
    ax.text(3.4, 3.0, "Evidence Boundary: Top 3 pillars = 5-seed pure-CPU suite (verification_v2/)  |  Hardware bar = Apple M2 Ultra MLX measurements (v1.3.1 baseline)", fontsize=6.9, color="#334155")

    out_pdf = REPO_ROOT / "paper_v2" / "figures" / "fig1_psd2_architecture.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "", "Producer": "", "Author": ""})
    plt.close(fig)
    return out_pdf


def main() -> int:
    sha_out = build_sha256_manifest()
    core_data = extract_psd2_core_metrics()

    data_dir = REPO_ROOT / "docs" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    core_out = data_dir / "psd2_core_metrics.json"
    core_out.write_text(json.dumps(core_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    macro_out = write_latex_macros(core_data)
    svg_out = write_arch_svg(core_data)
    how_outs = write_how_it_works_svgs(core_data)
    ba_outs = write_before_after_svgs(core_data)
    fig_out = write_fig1_pdf(core_data)

    print(f"[SYNC OK] {sha_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {core_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {macro_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {svg_out.relative_to(REPO_ROOT)}")
    for p in how_outs + ba_outs:
        print(f"[SYNC OK] {p.relative_to(REPO_ROOT)}")
    if fig_out is not None:
        print(f"[SYNC OK] {fig_out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
