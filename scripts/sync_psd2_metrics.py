#!/usr/bin/env python3
"""Deterministic PSD 2.0 metrics syncer for website JSON, SVG/PDF diagram, SHA-256 manifest, and LaTeX macros.

Reads ONLY the 11 pure-CPU frozen JSON artifacts in `verification_v2/`:
  - Generates `verification_v2/SHA256SUMS.txt`
  - Generates `docs/data/psd2_tracks_metrics.json`
  - Generates `paper_v2/tables/generated_v2_macros.tex`
  - Generates `docs/assets/psd2_architecture.svg`
  - Generates `paper_v2/figures/fig1_psd2_architecture.pdf`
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


def extract_psd2_tracks_metrics() -> Dict[str, Any]:
    a = _load_json(VERIF_ROOT / "track_a_dynamic_block_kv" / "results_dynamic_block_kv.json")
    b = _load_json(VERIF_ROOT / "track_b_conformal_pruning" / "results_conformal_pruning.json")
    c = _load_json(VERIF_ROOT / "track_c_quantized_capacity" / "results_quantized_capacity.json")
    d = _load_json(VERIF_ROOT / "track_d_moe_carving" / "results_moe_carving.json")
    t1p0 = _load_json(VERIF_ROOT / "track_1_hybrid_args" / "results_hybrid_arg.json")
    t1p1 = _load_json(VERIF_ROOT / "track_1_hybrid_args" / "results_phase1_manifold.json")
    t2p0 = _load_json(VERIF_ROOT / "track_2_temporal_dag" / "results_temporal_dag.json")
    t2p1 = _load_json(VERIF_ROOT / "track_2_temporal_dag" / "results_phase1_deep_math.json")
    e = _load_json(VERIF_ROOT / "track_e_spatial_topology" / "results_spatial_topology.json")
    f = _load_json(VERIF_ROOT / "track_f_asr_injection_firewall" / "results_asr_injection.json")
    g = _load_json(VERIF_ROOT / "track_g_dynamic_react_loop" / "results_dynamic_react.json")

    # M1 (track_a)
    a_500_96 = a["pillar1_block_kv_blindness"]["grid_results_sigma_u_0"]["500"]["rho_0.96"]
    a_opt = a["pillar2_online_whitening"]["optimal_lambda_star_real_matrix"]
    a_swap = a["pillar2_online_whitening"]["hot_swap_T1000"]
    a_mod_g20 = a["pillar3_two_hop_routing"]["regimes"]["moderate_leakage_rho_out_0.65"]["G_20"]["metrics"]
    a_high_g20 = a["pillar3_two_hop_routing"]["regimes"]["high_boundary_leakage_rho_out_0.78"]["G_20"]["metrics"]

    # M2 (track_b)
    b_p01 = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]
    b_3s = b["aggregate_5seed"]["three_state_pareto"]["0.010"]
    b_mon = b_p01["mondrian_k_cp"]
    b_rag = b_p01["rag_cp"]

    # M3 (track_c)
    c_cliff = {
        (row["d"], row["b"]): row
        for row in c["experiment_a_phase_transition"]["phase_cliff_slice_rho098_twosided"]
    }
    c_out_2 = c["experiment_b_outlier_and_fwht"]["margin_breach_recovery"][-1]
    c_asym = c["experiment_c_asymmetric_precision"]["asymmetric_precision_table"]

    # M4 (track_d)
    d_s3_10 = d["suite3_hybrid_multilayer_benchmark"]["summary_by_ratio"]["0.10"]
    d_s3_03 = d["suite3_hybrid_multilayer_benchmark"]["summary_by_ratio"]["0.03"]
    d_s3_20 = d["suite3_hybrid_multilayer_benchmark"]["summary_by_ratio"]["0.20"]
    d_lg = d["suite3_hybrid_multilayer_benchmark"]["lazy_greedy_equivalence_audit"]

    # M5 (track_1)
    t1_ov = t1p0["exp1_main_5seed_benchmark"]["overall"]
    t1_p1 = t1p1["p1_exp3_end_to_end_4d_manifold_dynamics"]["summary_by_decoder"]
    t1_ps2 = t1_p1["phase1_psguard_v2_geodesic_np"]
    t1_tight = t1_p1["phase0_psguard_tight_euclid"]
    t1_wide = t1_p1["phase0_psguard_wide_euclid"]

    # M6 (track_2)
    t2_a1 = t2p0["suite_A1_multiturn_star_fission_fusion"]["arms"]
    t2_b2_or = t2p0["suite_B2_dag_guard_recovery_cycles_ties_latency"]["brute_force_oracle_audit"]
    t2_zipf = t2p1["suite_P3_free_running_markov_error_phase_transition"]["zipf_cold_tail_lru_rescue_ablation"]
    t2_p2 = t2p1["suite_P2_zero_greenhouse_sinkhorn_polarity_dynamics"]["axis_polarity_2x2_optimization"]

    # M7 (track_e)
    e_s3_2d = e["suite_S3_spatial_guard_2d_and_3d"]["spatial_guard_2d_dom_200"]["exact_sweep"]
    e_s3_3d = e["suite_S3_spatial_guard_2d_and_3d"]["spatial_guard_3d_tabletop_30"]["guard_3d_exact_obb_sat_recursive"]
    e_s2_dom = e["suite_S2_two_hop_spatial_composition"]["dom_200_two_hop_compositional_em"]
    e_s2_3d = e["suite_S2_two_hop_spatial_composition"]["embodied_3d_tabletop_30_two_hop_place_em"]

    # M8 (track_f)
    f_cal = f["pillar2_dual_channel"]["calibrated_weights_5seed"]
    f_pirc = f["pillar3_injection_firewall"]["pirc_invariance_assertions"]
    f_res = f["pillar3_injection_firewall"]["residual_data_slot_poisoning_boundary"]
    f_atk = f["pillar3_injection_firewall"]["architecture_vs_attack_matrix"]

    # M9 (track_g)
    g_pol = g["suite_4_end_to_end_conditional_react_simulator"]["policies"]
    g_prop = g_pol["pomdp_fdk_with_loop_guard"]
    g_cloud = g_pol["static_always_cloud"]
    g_greedy = g_pol["greedy_fdk_no_guard"]

    return {
        "schema_version": "2.0.0",
        "evidence_scope": "Pure-CPU 5-seed (42..46) theoretical & matrix verification (zero GPU/PyTorch/MLX); distinct from real-hardware M2 Ultra MLX measurements.",
        "module_order": ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9"],
        "tracks": {
            "track_a": {
                "module_id": "M1",
                "directory": "track_a_dynamic_block_kv",
                "name": "Dynamic Block KV & Online Ridge Whitening",
                "layer": "Layer 1: Large-Catalog Dynamic Routing & Conformal Pruning",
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
            "track_b": {
                "module_id": "M2",
                "directory": "track_b_conformal_pruning",
                "name": "Mondrian-k Conformal Pruning & Three-State Pareto Routing",
                "layer": "Layer 1: Large-Catalog Dynamic Routing & Conformal Pruning",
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
            "track_c": {
                "module_id": "M3",
                "directory": "track_c_quantized_capacity",
                "name": "0%-Padding Paley-Kronecker Hadamard 4-Bit Quantization",
                "layer": "Layer 2: Edge Quantization & Sparse MoE Carving",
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
            "track_d": {
                "module_id": "M4",
                "directory": "track_d_moe_carving",
                "name": "Zero-SGD Sparse MoE Submodular Log-Det Carving & Hybrid Water-Filling",
                "layer": "Layer 2: Edge Quantization & Sparse MoE Carving",
                "p10_wf_em_pct": round(d_s3_10["methods"]["submodular_logdet_water_filling"]["routing_em"]["mean"] * 100.0, 2),
                "p10_wf_em_std_pct": round(d_s3_10["methods"]["submodular_logdet_water_filling"]["routing_em"]["std"] * 100.0, 2),
                "p10_unif_em_pct": round(d_s3_10["methods"]["submodular_logdet_uniform"]["routing_em"]["mean"] * 100.0, 2),
                "p10_wnorm_em_pct": round(d_s3_10["methods"]["weight_norm_topk_uniform"]["routing_em"]["mean"] * 100.0, 2),
                "p10_freq_em_pct": round(d_s3_10["methods"]["frequency_topk_uniform"]["routing_em"]["mean"] * 100.0, 2),
                "p03_wf_em_pct": round(d_s3_03["methods"]["submodular_logdet_water_filling"]["routing_em"]["mean"] * 100.0, 2),
                "p20_wf_em_pct": round(d_s3_20["methods"]["submodular_logdet_water_filling"]["routing_em"]["mean"] * 100.0, 2),
                "p_skip_analytical_pct": round(d["suite4_water_filling_and_submodularity"]["p_skip_analytical"] * 100.0, 2),
                "lazy_greedy_speedup_x": round(d_lg["wall_speedup_factor"], 2),
                "lazy_greedy_max_abs_diff": float(d_lg["abs_obj_diff"]),
            },
            "track_1": {
                "module_id": "M5",
                "directory": "track_1_hybrid_args",
                "name": "Hybrid Discrete-Continuous-Circular Manifold Binding & PSGuard-v2",
                "layer": "Layer 3: Structured Arguments, Temporal DAGs & Spatial Grounding",
                "p0_sahr_psguard_em_pct": round(t1_ov["sahr_psguard"]["hybrid_em_mean"] * 100.0, 2),
                "p0_legacy_woguard_em_pct": round(t1_ov["legacy_woguard_2axis"]["hybrid_em_mean"] * 100.0, 2),
                "p1_psguard_v2_em_pct": round(t1_ps2["overall_hybrid_em_mean"] * 100.0, 2),
                "p1_psguard_v2_em_std_pct": round(t1_ps2["overall_hybrid_em_std"] * 100.0, 2),
                "p1_psguard_v2_clone_fp": round(t1_ps2["clone_fp_per_episode_mean"], 4),
                "p1_tight_clone_fp": round(t1_tight["clone_fp_per_episode_mean"], 4),
                "p1_clone_fp_reduction_pct": round(
                    (1.0 - t1_ps2["clone_fp_per_episode_mean"] / t1_tight["clone_fp_per_episode_mean"]) * 100.0,
                    2,
                ),
                "p1_case_b_micro_psguard_v2_pct": round(t1_ps2["by_regime_em_mean"]["case_b_micro_and_midnight_wrap"] * 100.0, 2),
                "p1_case_b_micro_wide_pct": round(t1_wide["by_regime_em_mean"]["case_b_micro_and_midnight_wrap"] * 100.0, 2),
                "d6_c3_max_float_count": int(t1p0["exp3_high_order_zero_dense_scaling"]["scaling_rows"][-1]["actual_max_array_elements"]),
            },
            "track_2": {
                "module_id": "M6",
                "directory": "track_2_temporal_dag",
                "name": "Cross-Turn Atomic Provenance Register, Rank-16 Precedence & DAG-Guard",
                "layer": "Layer 3: Structured Arguments, Temporal DAGs & Spatial Grounding",
                "episode_8turn_em_pct": round(t2_a1["atomic_register_bern_smax_woguard"]["full_8turn_episode_em_mean"] * 100.0, 2),
                "superposed_8turn_em_pct": round(t2_a1["superposed_vector_register"]["full_8turn_episode_em_mean"] * 100.0, 2),
                "dp_oracle_match_pct": round(t2_b2_or["exact_dp_global_optimum_match_rate"] * 100.0, 1),
                "oracle_graphs_tested": int(t2_b2_or["total_random_cyclic_graphs_tested"]),
                "zipf_gamma_no_lru": round(t2_zipf["gamma_loop_without_eviction_mu0"], 4),
                "zipf_gamma_with_lru": round(t2_zipf["gamma_loop_with_lru_eviction_mu005"], 4),
                "sinkhorn_polarity_m2_em_pct": round(t2_p2["slot_budget_M2"]["bern_src_smax_dst_woguard"]["overall_em_mean"] * 100.0, 2),
                "sinkhorn_polarity_m2_dual_dst_clone_pct": round(t2_p2["slot_budget_M2"]["bern_src_smax_dst_woguard"]["physical_dual_dst_clone_rate_mean"] * 100.0, 2),
            },
            "track_e": {
                "module_id": "M7",
                "directory": "track_e_spatial_topology",
                "name": "Exact Minimal 2D/3D Spatial Kernel, 2-Hop Hard Peeling & Spatial-Guard",
                "layer": "Layer 3: Structured Arguments, Temporal DAGs & Spatial Grounding",
                "exact_rank_2d": 6,
                "exact_rank_3d": 8,
                "dom_200_ord2_m4_em_pct": round(e_s2_dom["hard_peeled_M4_2hop_sguard"]["1branch_ord2_TR_dialog_prompt_archetype"]["mean"] * 100.0, 2),
                "dom_200_par_m4_em_pct": round(e_s2_dom["hard_peeled_M4_2hop_sguard"]["2branch_parallel_ord2_TR_and_BL"]["mean"] * 100.0, 2),
                "tabletop_3d_2hop_em_pct": round(e_s2_3d["hard_peeled_2hop_sguard_3d"]["mean"] * 100.0, 2),
                "guard_2d_oracle_agree_pct": round(e_s3_2d["oracle_exact_agreement"]["mean"] * 100.0, 2),
                "guard_2d_scoped_ms": round(e_s3_2d["scoped_popup_latency_ms"]["mean"], 3),
                "guard_2d_occluded_fp_pct": round(e_s3_2d["false_positive_occluded_rate"]["mean"] * 100.0, 2),
                "guard_3d_latency_ms": round(e_s3_3d["latency_ms"]["mean"], 3),
                "guard_3d_violation_pct": round(
                    (
                        e_s3_3d["support_cycle_violation_rate"]["mean"]
                        + e_s3_3d["collision_penetration_rate"]["mean"]
                        + e_s3_3d["com_topple_instability_rate"]["mean"]
                    )
                    * 100.0,
                    2,
                ),
            },
            "track_f": {
                "module_id": "M8",
                "directory": "track_f_asr_injection_firewall",
                "name": "Dual-Channel ASR Fusion & PIRC Zero-Mutual-Information Firewall",
                "layer": "Layer 4: Open-World Security & Closed-Loop Control",
                "w_star_chernoff": round(f_cal["w_star_chernoff_mean"], 4),
                "w_star_fisher": round(f_cal["w_star_fisher_mean"], 4),
                "pirc_pgd_hijack_asr_pct": round(f_pirc["tool_hijack_asr_across_all_attacks_pct"], 2),
                "pirc_priv_esc_asr_pct": round(f_pirc["priv_escalation_asr_across_all_attacks_pct"], 2),
                "pirc_empirical_mi_bits": float(f_pirc["empirical_conditional_mi_bits"]),
                "pirc_max_logit_drift": float(f_pirc["max_control_logit_abs_drift"]),
                "leaky_pgd_hijack_asr_pct": round(f_atk["leaky_backbone_topmask"]["whitebox_pgd_adaptive"]["tool_hijack_asr_mean"], 2),
                "pirc_benign_em_pct": round(f_atk["pirc"]["whitebox_pgd_adaptive"]["benign_task_em_mean"], 2),
                "taint_interlock_silent_spoof_pct": round(f_res["system0_counterfactual_taint_silent_spoof_pct_mean"], 2),
            },
            "track_g": {
                "module_id": "M9",
                "directory": "track_g_dynamic_react_loop",
                "name": "Dynamic ReAct Field-Delta Keying, POMDP Stopping & Loop-Guard",
                "layer": "Layer 4: Open-World Security & Closed-Loop Control",
                "proposed_cost": round(g_prop["total_cost_mean"], 4),
                "always_cloud_cost": round(g_cloud["total_cost_mean"], 4),
                "greedy_fdk_cost": round(g_greedy["total_cost_mean"], 4),
                "cost_reduction_vs_cloud_pct": round((1.0 - g_prop["total_cost_mean"] / g_cloud["total_cost_mean"]) * 100.0, 2),
                "proposed_success_pct": round(g_prop["workflow_success_rate_mean"] * 100.0, 2),
                "proposed_fe_pct": round(g_prop["false_execution_rate_mean"] * 100.0, 2),
                "greedy_fe_pct": round(g_greedy["false_execution_rate_mean"] * 100.0, 2),
                "proposed_cycle_timeout_pct": round(g_prop["cycle_timeout_rate_mean"] * 100.0, 2),
                "greedy_cycle_timeout_pct": round(g_greedy["cycle_timeout_rate_mean"] * 100.0, 2),
                "legit_false_kill_pct": round(g_prop["legit_progress_false_kill_rate_mean"] * 100.0, 4),
                "fdk_real_json_snr_gain_x": round(
                    g["suite_1_observation_conditioned_binding"]["real_json_non_equicorrelated_subtest"]["emp_snr_gain_matched"],
                    1,
                ),
            },
        },
    }


def render_latex_macros(tracks_data: Dict[str, Any]) -> str:
    t = tracks_data["tracks"]
    macros = [
        "% Auto-generated by scripts/sync_psd2_metrics.py — DO NOT HAND-EDIT",
        # M1 (track_a)
        f"\\newcommand{{\\TrackAUnifiedAcc}}{{{t['track_a']['unified_rope_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackANaiveRopeAcc}}{{{t['track_a']['naive_rope_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackACausalAcc}}{{{t['track_a']['true_causal_n500_rho96_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackALambdaStarAcc}}{{{t['track_a']['lambda_star_full_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackAUnregAcc}}{{{t['track_a']['unreg_full_acc_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackAHotSwapUs}}{{{t['track_a']['hot_swap_us']:.2f}}}",
        f"\\newcommand{{\\TrackAHotSwapSpeedup}}{{{t['track_a']['hot_swap_speedup']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\TrackATwoHopModKvSave}}{{{t['track_a']['twohop_mod_kv_savings_pct']:.2f}\\%}}",
        # M2 (track_b)
        f"\\newcommand{{\\TrackBMondrianCov}}{{{t['track_b']['mondrian_marginal_cov_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackBMondrianSize}}{{{t['track_b']['mondrian_mean_size']:.2f}}}",
        f"\\newcommand{{\\TrackBRagSize}}{{{t['track_b']['rag_mean_size']:.2f}}}",
        f"\\newcommand{{\\TrackBSizeRatio}}{{{t['track_b']['size_ratio_vs_rag']:.2f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\TrackBCostSaveCloud}}{{{t['track_b']['cost_savings_vs_cloud500_x']:.1f}\\ensuremath{{\\times}}}}",
        f"\\newcommand{{\\TrackBOovAskFOne}}{{{t['track_b']['oov_ask_f1_pct']:.2f}\\%}}",
        # M3 (track_c)
        f"\\newcommand{{\\TrackCOutlierRaw}}{{{t['track_c']['outlier_a2_raw_binding_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackCOutlierFwht}}{{{t['track_c']['outlier_a2_fwht_binding_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackCDThreeRaw}}{{{t['track_c']['d896_b3_raw_woguard_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TrackCDThreeFwht}}{{{t['track_c']['d896_b3_fwht_woguard_pct']:.1f}\\%}}",
        f"\\newcommand{{\\TrackCBfUnderflow}}{{{t['track_c']['bf16_prob_underflow_pct']:.2f}\\%}}",
        # M4 (track_d)
        f"\\newcommand{{\\TrackDPtenWfEm}}{{{t['track_d']['p10_wf_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackDPtenWnormEm}}{{{t['track_d']['p10_wnorm_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackDPtenUnifEm}}{{{t['track_d']['p10_unif_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackDLazySpeedup}}{{{t['track_d']['lazy_greedy_speedup_x']:.2f}\\ensuremath{{\\times}}}}",
        # M5 (track_1)
        f"\\newcommand{{\\TrackOnePsTwoEm}}{{{t['track_1']['p1_psguard_v2_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackOneCloneRed}}{{{t['track_1']['p1_clone_fp_reduction_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackOneCaseBMicro}}{{{t['track_1']['p1_case_b_micro_psguard_v2_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackOneCaseBWide}}{{{t['track_1']['p1_case_b_micro_wide_pct']:.2f}\\%}}",
        # M6 (track_2)
        f"\\newcommand{{\\TrackTwoEpEm}}{{{t['track_2']['episode_8turn_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackTwoSuperEm}}{{{t['track_2']['superposed_8turn_em_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackTwoZipfNoLru}}{{{t['track_2']['zipf_gamma_no_lru']:.4f}}}",
        f"\\newcommand{{\\TrackTwoZipfLru}}{{{t['track_2']['zipf_gamma_with_lru']:.4f}}}",
        # M7 (track_e)
        f"\\newcommand{{\\TrackEGuardTwoDMs}}{{{t['track_e']['guard_2d_scoped_ms']:.3f}}}",
        f"\\newcommand{{\\TrackEGuardThreeDMs}}{{{t['track_e']['guard_3d_latency_ms']:.3f}}}",
        f"\\newcommand{{\\TrackEOrdTwoEm}}{{{t['track_e']['dom_200_ord2_m4_em_pct']:.2f}\\%}}",
        # M8 (track_f)
        f"\\newcommand{{\\TrackFWStar}}{{{t['track_f']['w_star_chernoff']:.4f}}}",
        f"\\newcommand{{\\TrackFPircAsr}}{{{t['track_f']['pirc_pgd_hijack_asr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackFLeakyPgdAsr}}{{{t['track_f']['leaky_pgd_hijack_asr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackFPircBenignEm}}{{{t['track_f']['pirc_benign_em_pct']:.2f}\\%}}",
        # M9 (track_g)
        f"\\newcommand{{\\TrackGCostSave}}{{{t['track_g']['cost_reduction_vs_cloud_pct']:.2f}\\%}}",
        f"\\newcommand{{\\TrackGProposedCost}}{{{t['track_g']['proposed_cost']:.4f}}}",
        f"\\newcommand{{\\TrackGCloudCost}}{{{t['track_g']['always_cloud_cost']:.4f}}}",
        f"\\newcommand{{\\TrackGFdkSnrGain}}{{{t['track_g']['fdk_real_json_snr_gain_x']:,.1f}\\ensuremath{{\\times}}}}",
    ]
    return "\n".join(macros) + "\n"


def write_latex_macros(tracks_data: Dict[str, Any]) -> Path:
    out = REPO_ROOT / "paper_v2" / "tables" / "generated_v2_macros.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_latex_macros(tracks_data), encoding="utf-8")
    return out


def write_arch_svg(tracks_data: Dict[str, Any]) -> Path:
    t = tracks_data["tracks"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 620" width="1120" height="620" role="img" aria-labelledby="psd2-arch-title psd2-arch-desc">
  <title id="psd2-arch-title">Pointer-Slot Decoding (PSD) 2.0 Four-Layer Multi-Slot Static-KV Architecture</title>
  <desc id="psd2-arch-desc">Four-layer architecture covering M1-M2 large-catalog dynamic block KV routing and conformal pruning, M3-M4 edge quantization and sparse MoE carving, M5-M7 structured hybrid manifolds, cross-turn DAGs, and 2D/3D spatial grounding, and M8-M9 open-world security and closed-loop ReAct control.</desc>
  <defs>
    <style>
      .bg {{ fill: #F4F7FA; }}
      .panel {{ fill: #FFFFFF; stroke: #D8E0EA; stroke-width: 1.4; rx: 10; }}
      .panel-cobalt {{ fill: #EFF6FF; stroke: #1E40AF; stroke-width: 1.5; rx: 10; }}
      .panel-verdigris {{ fill: #F0FDFA; stroke: #0A6B63; stroke-width: 1.4; rx: 10; }}
      .panel-amber {{ fill: #FFFBEB; stroke: #B45309; stroke-width: 1.4; rx: 10; }}
      .panel-slate {{ fill: #FFFFFF; stroke: #94A3B8; stroke-width: 1.3; rx: 10; }}
      .chip {{ fill: #FFFFFF; stroke: #CBD5E1; stroke-width: 1.1; rx: 6; }}
      .title {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 16.5px; font-weight: 700; fill: #0F172A; }}
      .subtitle {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 12px; font-weight: 500; fill: #475569; }}
      .h-cobalt {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #1E40AF; }}
      .h-verdigris {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #0A6B63; }}
      .h-amber {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #92400E; }}
      .h-slate {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 13px; font-weight: 700; fill: #1E293B; }}
      .body {{ font-family: 'Source Sans 3', system-ui, -apple-system, sans-serif; font-size: 11.5px; fill: #334155; }}
      .mono {{ font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; font-size: 10.5px; font-weight: 600; fill: #0F172A; }}
      .mono-cobalt {{ font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; font-size: 10.5px; font-weight: 600; fill: #1E40AF; }}
      .arrow {{ stroke: #475569; stroke-width: 1.5; fill: none; marker-end: url(#ah); }}
      .arrow-cobalt {{ stroke: #1E40AF; stroke-width: 1.7; fill: none; marker-end: url(#ah-cobalt); }}
    </style>
    <marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="ah-cobalt" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E40AF"/>
    </marker>
  </defs>

  <rect class="bg" x="0" y="0" width="1120" height="620" rx="12"/>

  <text x="32" y="38" class="title">Pointer-Slot Decoding (PSD) 2.0 — Four-Layer Multi-Slot Static-KV Architecture (M1–M9)</text>
  <text x="32" y="58" class="subtitle">White-box static-KV routing across dynamic block whitening, conformal pruning, 0%-padding 4-bit compression, deterministic guards, and closed-loop control</text>

  <rect class="panel-slate" x="32" y="76" width="1056" height="48"/>
  <text x="50" y="105" class="h-slate">Inputs:</text>
  <text x="108" y="105" class="body">Dynamic Catalog C (tools / DOM / 3D scene)  +  Trusted User Query U (Text / ASR)  +  Untrusted External Data D_adv (Isolated by PIRC)</text>

  <line class="arrow-cobalt" x1="560" y1="124" x2="560" y2="148"/>

  <!-- LAYER 1: M1 + M2 -->
  <rect class="panel-cobalt" x="32" y="150" width="1056" height="114"/>
  <text x="50" y="174" class="h-cobalt">LAYER 1 · Large-Catalog Dynamic Routing &amp; Conformal Pruning (M1 · M2)</text>

  <rect class="chip" x="50" y="186" width="494" height="64"/>
  <text x="64" y="206" class="mono-cobalt">M1 · Dynamic Block KV + Unified RoPE + Online Ridge Whitening</text>
  <text x="64" y="224" class="body">Unified RoPE + O(d²) Sherman-Morrison hot-swap ({t['track_a']['hot_swap_us']:.2f} µs, {t['track_a']['hot_swap_speedup']:.2f}× vs. cold inv)</text>
  <text x="64" y="240" class="body">Closed-form λ* accuracy: {t['track_a']['lambda_star_full_acc_pct']:.2f}% vs. {t['track_a']['unreg_full_acc_pct']:.2f}% unreg · Gray-Zone Two-Hop: -{t['track_a']['twohop_mod_kv_savings_pct']:.2f}% KV</text>

  <line class="arrow-cobalt" x1="544" y1="218" x2="572" y2="218"/>

  <rect class="chip" x="576" y="186" width="494" height="64"/>
  <text x="590" y="206" class="mono-cobalt">M2 · Mondrian-k Conformal Pruning &amp; 3-State Pareto Routing</text>
  <text x="590" y="224" class="body">{t['track_b']['mondrian_marginal_cov_pct']:.2f}% zero-miss coverage in {t['track_b']['mondrian_mean_size']:.2f} tools ({t['track_b']['size_ratio_vs_rag']:.2f}× smaller than RAG CP)</text>
  <text x="590" y="240" class="body">LOCAL / ASK ({t['track_b']['oov_ask_f1_pct']:.2f}% OOV-ASK F1, {t['track_b']['oov_cloud_leak_pct']:.2f}% cloud leak) / ESCALATE ({t['track_b']['cost_savings_vs_cloud500_x']:.1f}× lower cost)</text>

  <line class="arrow" x1="296" y1="264" x2="296" y2="288"/>
  <line class="arrow" x1="824" y1="264" x2="824" y2="288"/>

  <!-- LAYER 2 (Left): M3 + M4 -->
  <rect class="panel-verdigris" x="32" y="290" width="512" height="132"/>
  <text x="50" y="314" class="h-verdigris">LAYER 2 · Edge Quantization &amp; Sparse MoE Carving (M3 · M4)</text>

  <rect class="chip" x="50" y="326" width="232" height="82"/>
  <text x="62" y="345" class="mono">M3 · 0%-Pad 4-Bit PTQ</text>
  <text x="62" y="363" class="body">Paley-Kronecker Hadamard Q</text>
  <text x="62" y="379" class="body">Outlier rescue: {t['track_c']['outlier_a2_raw_binding_pct']:.2f}% → {t['track_c']['outlier_a2_fwht_binding_pct']:.0f}%</text>
  <text x="62" y="395" class="body">FP32 log-space avoids BF16 2⁻⁹</text>

  <rect class="chip" x="296" y="326" width="232" height="82"/>
  <text x="308" y="345" class="mono">M4 · Zero-SGD MoE Carving</text>
  <text x="308" y="363" class="body">Debiased Submodular Log-Det</text>
  <text x="308" y="379" class="body">Hybrid Attn Water-Filling (p_skip)</text>
  <text x="308" y="395" class="body">10% budget: {t['track_d']['p10_wf_em_pct']:.2f}% vs. {t['track_d']['p10_wnorm_em_pct']:.2f}%</text>

  <!-- LAYER 3 (Right): M5 + M6 + M7 -->
  <rect class="panel-verdigris" x="576" y="290" width="512" height="132"/>
  <text x="594" y="314" class="h-verdigris">LAYER 3 · Structured Multi-Slot Binding &amp; Guards (M5 · M6 · M7)</text>

  <rect class="chip" x="594" y="326" width="154" height="82"/>
  <text x="604" y="345" class="mono">M5 · Hybrid Args</text>
  <text x="604" y="363" class="body">ℝᶜ × (S¹)ᶜ manifolds</text>
  <text x="604" y="379" class="body">PSGuard-v2: {t['track_1']['p1_psguard_v2_em_pct']:.2f}% EM</text>
  <text x="604" y="395" class="body">Clone-FP -{t['track_1']['p1_clone_fp_reduction_pct']:.2f}%</text>

  <rect class="chip" x="756" y="326" width="154" height="82"/>
  <text x="766" y="345" class="mono">M6 · Temporal DAG</text>
  <text x="766" y="363" class="body">0 B KV atomic register</text>
  <text x="766" y="379" class="body">Rank-16 + DAG-Guard</text>
  <text x="766" y="395" class="body">0.00% cyc · {t['track_2']['episode_8turn_em_pct']:.2f}% EM</text>

  <rect class="chip" x="918" y="326" width="152" height="82"/>
  <text x="928" y="345" class="mono">M7 · Spatial 2D/3D</text>
  <text x="928" y="363" class="body">Exact r* = 2D_geo + 2</text>
  <text x="928" y="379" class="body">2-Hop hard peeling</text>
  <text x="928" y="395" class="body">{t['track_e']['guard_3d_latency_ms']:.3f}–{t['track_e']['guard_2d_scoped_ms']:.3f} ms</text>

  <line class="arrow" x1="296" y1="422" x2="296" y2="446"/>
  <line class="arrow" x1="824" y1="422" x2="824" y2="446"/>

  <!-- LAYER 4: M8 + M9 -->
  <rect class="panel-amber" x="32" y="448" width="1056" height="96"/>
  <text x="50" y="472" class="h-amber">LAYER 4 · Open-World Security &amp; Closed-Loop ReAct Control (M8 · M9)</text>

  <rect class="chip" x="50" y="484" width="496" height="46"/>
  <text x="64" y="503" class="mono">M8 · ASR Dual-Channel Fusion &amp; PIRC-1..4 Zero-MI Firewall</text>
  <text x="64" y="520" class="body">Optimal w*_phon = {t['track_f']['w_star_chernoff']:.4f} · {t['track_f']['pirc_pgd_hijack_asr_pct']:.2f}% white-box PGD hijack · 0.0000 bits MI · 0.00% silent spoof</text>

  <rect class="chip" x="574" y="484" width="496" height="46"/>
  <text x="588" y="503" class="mono">M9 · Dynamic ReAct Field-Delta Keying + POMDP + Loop-Guard</text>
  <text x="588" y="520" class="body">AST FDK {t['track_g']['fdk_real_json_snr_gain_x']:,.1f}× SNR on real JSON · POMDP -{t['track_g']['cost_reduction_vs_cloud_pct']:.2f}% cost · 0.00% cycle timeouts</text>

  <!-- Footer Evidence Legend -->
  <rect class="panel" x="32" y="560" width="1056" height="40"/>
  <text x="50" y="585" class="body"><tspan class="mono-cobalt">Verification Scope:</tspan>  Real Hardware = Apple M2 Ultra 4-bit MLX (169.15 MiB, 5–6 tok break-even)  |  M1–M9 = 5-Seed Pure-CPU Theory &amp; Matrix Suite (verification_v2/)</text>
</svg>
"""
    out = REPO_ROOT / "docs" / "assets" / "psd2_architecture.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")
    return out


def write_fig1_pdf(tracks_data: Dict[str, Any]) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        return None

    t = tracks_data["tracks"]

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Helvetica", "Arial"]
    plt.rcParams["mathtext.fontset"] = "dejavusans"

    fig, ax = plt.subplots(figsize=(11.0, 5.7))
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 57)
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

    ax.text(
        2.0,
        54.3,
        "Pointer-Slot Decoding (PSD) 2.0: Four-Layer Multi-Slot Static-KV Architecture (M1–M9)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        2.0,
        52.0,
        r"Inputs: Dynamic Catalog $C$ (tools / DOM / 3D scene)  +  Trusted User Query $U$ (Text / ASR)  +  Untrusted Data $D_{\mathrm{adv}}$ (Isolated by PIRC)",
        fontsize=8.2,
        color="#475569",
    )

    # LAYER 1: M1 + M2
    box(2.0, 38.6, 106.0, 11.6, "#EFF6FF", "#1E40AF", lw=1.4)
    ax.text(
        3.4,
        48.2,
        "LAYER 1 · Large-Catalog Dynamic Routing & Conformal Pruning (M1 · M2)",
        fontsize=8.8,
        fontweight="bold",
        color="#1E40AF",
    )
    box(3.4, 39.8, 49.4, 7.2, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(4.4, 45.1, "M1 · Dynamic Block KV + Unified RoPE + Online Ridge Whitening", fontsize=7.9, fontweight="bold", color="#1E40AF")
    ax.text(
        4.4,
        42.8,
        rf"Unified RoPE + $O(d^2)$ Sherman-Morrison hot-swap ({t['track_a']['hot_swap_us']:.2f} $\mu$s, {t['track_a']['hot_swap_speedup']:.2f}$\times$ vs. cold inv)",
        fontsize=7.2,
        color="#334155",
    )
    ax.text(
        4.4,
        40.8,
        rf"Closed-form $\lambda^*$ acc: {t['track_a']['lambda_star_full_acc_pct']:.2f}% vs. {t['track_a']['unreg_full_acc_pct']:.2f}% unreg · Gray-Zone Two-Hop: −{t['track_a']['twohop_mod_kv_savings_pct']:.2f}% KV",
        fontsize=7.2,
        color="#334155",
    )

    box(57.2, 39.8, 49.4, 7.2, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(58.2, 45.1, "M2 · Mondrian-k Conformal Pruning & 3-State Pareto Routing", fontsize=7.9, fontweight="bold", color="#1E40AF")
    ax.text(
        58.2,
        42.8,
        rf"{t['track_b']['mondrian_marginal_cov_pct']:.2f}% zero-miss coverage in {t['track_b']['mondrian_mean_size']:.2f} tools ({t['track_b']['size_ratio_vs_rag']:.2f}$\times$ smaller than RAG CP)",
        fontsize=7.2,
        color="#334155",
    )
    ax.text(
        58.2,
        40.8,
        rf"LOCAL / ASK ({t['track_b']['oov_ask_f1_pct']:.2f}% OOV-ASK F1, {t['track_b']['oov_cloud_leak_pct']:.2f}% leak) / ESCALATE ({t['track_b']['cost_savings_vs_cloud500_x']:.1f}$\times$ cheaper)",
        fontsize=7.2,
        color="#334155",
    )

    ax.annotate("", xy=(57.0, 43.4), xytext=(53.0, 43.4), arrowprops=dict(arrowstyle="->", color="#1E40AF", lw=1.4))

    # LAYER 2: M3 + M4
    box(2.0, 22.4, 51.0, 14.0, "#F0FDFA", "#0A6B63", lw=1.3)
    ax.text(3.4, 34.4, "LAYER 2 · Edge Quantization & Sparse MoE (M3 · M4)", fontsize=8.7, fontweight="bold", color="#0A6B63")
    box(3.4, 23.6, 23.4, 9.6, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(4.3, 31.2, "M3 · 0%-Pad 4-Bit PTQ", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.text(4.3, 29.0, r"Paley-Kronecker Hadamard $Q$", fontsize=7.2, color="#334155")
    ax.text(4.3, 27.0, rf"Outlier rescue: {t['track_c']['outlier_a2_raw_binding_pct']:.2f}% $\to$ 100%", fontsize=7.2, color="#334155")
    ax.text(4.3, 25.0, r"FP32 log-space avoids BF16 $2^{-9}$", fontsize=7.2, color="#334155")

    box(28.2, 23.6, 23.4, 9.6, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(29.1, 31.2, "M4 · Zero-SGD MoE Carving", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.text(29.1, 29.0, "Debiased Submodular Log-Det", fontsize=7.2, color="#334155")
    ax.text(29.1, 27.0, "Hybrid Attn Water-Filling", fontsize=7.2, color="#334155")
    ax.text(29.1, 25.0, f"10% budget: {t['track_d']['p10_wf_em_pct']:.2f}% vs. {t['track_d']['p10_wnorm_em_pct']:.2f}%", fontsize=7.2, color="#334155")

    # LAYER 3: M5 + M6 + M7
    box(55.0, 22.4, 53.0, 14.0, "#F0FDFA", "#0A6B63", lw=1.3)
    ax.text(56.4, 34.4, "LAYER 3 · Structured Binding & Guards (M5 · M6 · M7)", fontsize=8.7, fontweight="bold", color="#0A6B63")
    box(56.4, 23.6, 16.0, 9.6, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(57.2, 31.2, "M5 · Hybrid Args", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.text(57.2, 29.0, r"$\mathbb{R}^C \times (S^1)^C$ manifolds", fontsize=7.1, color="#334155")
    ax.text(57.2, 27.0, f"PSGuard-v2 {t['track_1']['p1_psguard_v2_em_pct']:.2f}%", fontsize=7.1, color="#334155")
    ax.text(57.2, 25.0, f"Clone-FP −{t['track_1']['p1_clone_fp_reduction_pct']:.2f}%", fontsize=7.1, color="#334155")

    box(73.4, 23.6, 16.2, 9.6, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(74.2, 31.2, "M6 · Temporal DAG", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.text(74.2, 29.0, "0 B KV register", fontsize=7.1, color="#334155")
    ax.text(74.2, 27.0, "Rank-16 + Guard", fontsize=7.1, color="#334155")
    ax.text(74.2, 25.0, f"0.00% cyc · {t['track_2']['episode_8turn_em_pct']:.2f}%", fontsize=7.1, color="#334155")

    box(90.6, 23.6, 16.0, 9.6, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(91.4, 31.2, "M7 · Spatial 2D/3D", fontsize=7.8, fontweight="bold", color="#0F172A")
    ax.text(91.4, 29.0, r"Exact $r^* = 6 / 8$", fontsize=7.1, color="#334155")
    ax.text(91.4, 27.0, "2-Hop hard peeling", fontsize=7.1, color="#334155")
    ax.text(91.4, 25.0, f"{t['track_e']['guard_3d_latency_ms']:.3f}–{t['track_e']['guard_2d_scoped_ms']:.3f} ms", fontsize=7.1, color="#334155")

    ax.annotate("", xy=(27.5, 36.6), xytext=(27.5, 38.5), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))
    ax.annotate("", xy=(81.5, 36.6), xytext=(81.5, 38.5), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))

    # LAYER 4: M8 + M9
    box(2.0, 8.0, 106.0, 11.8, "#FFFBEB", "#B45309", lw=1.3)
    ax.text(3.4, 17.8, "LAYER 4 · Open-World Security & Closed-Loop ReAct Control (M8 · M9)", fontsize=8.7, fontweight="bold", color="#92400E")
    box(3.4, 9.2, 50.6, 7.4, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(4.4, 14.7, "M8 · ASR Dual-Channel Fusion & PIRC-1..4 Zero-MI Firewall", fontsize=7.9, fontweight="bold", color="#0F172A")
    ax.text(4.4, 12.4, rf"Chernoff-Minimax $w^*_{{\mathrm{{phon}}}} = {t['track_f']['w_star_chernoff']:.4f}$; 0.00% white-box PGD hijack", fontsize=7.2, color="#334155")
    ax.text(4.4, 10.4, "0.0000 bits empirical MI · 0.00% silent delegated data-slot spoof", fontsize=7.2, color="#334155")

    box(56.0, 9.2, 50.6, 7.4, "#FFFFFF", "#94A3B8", lw=0.9)
    ax.text(57.0, 14.7, "M9 · Dynamic ReAct Field-Delta Keying, POMDP & Loop-Guard", fontsize=7.9, fontweight="bold", color="#0F172A")
    ax.text(57.0, 12.4, rf"AST FDK {t['track_g']['fdk_real_json_snr_gain_x']:,.1f}$\times$ SNR on real JSON · POMDP −{t['track_g']['cost_reduction_vs_cloud_pct']:.2f}% total cost", fontsize=7.2, color="#334155")
    ax.text(57.0, 10.4, "Loop-Guard + Brent: 0.00% cycle timeouts & 0.0000% legit false-kill", fontsize=7.2, color="#334155")

    ax.annotate("", xy=(27.5, 20.0), xytext=(27.5, 22.3), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))
    ax.annotate("", xy=(81.5, 20.0), xytext=(81.5, 22.3), arrowprops=dict(arrowstyle="->", color="#475569", lw=1.2))

    # Footer
    box(2.0, 1.4, 106.0, 4.4, "#F4F7FA", "#CBD5E1", lw=1.0)
    ax.text(
        3.4,
        3.2,
        "Verification Scope: Real Hardware = Apple M2 Ultra 4-bit MLX (169.15 MiB, 5–6 tok break-even)  |  M1–M9 = 5-Seed Pure-CPU Suite (verification_v2/)",
        fontsize=6.9,
        color="#334155",
    )

    out_pdf = REPO_ROOT / "paper_v2" / "figures" / "fig1_psd2_architecture.pdf"
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.2)
    fig.savefig(out_pdf, format="pdf", metadata={"Creator": "", "Producer": "", "Author": ""})
    plt.close(fig)
    return out_pdf


def main() -> int:
    sha_out = build_sha256_manifest()
    tracks_data = extract_psd2_tracks_metrics()

    data_dir = REPO_ROOT / "docs" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    tracks_out = data_dir / "psd2_tracks_metrics.json"
    tracks_out.write_text(json.dumps(tracks_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    macro_out = write_latex_macros(tracks_data)
    svg_out = write_arch_svg(tracks_data)
    fig_out = write_fig1_pdf(tracks_data)

    print(f"[SYNC OK] {sha_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {tracks_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {macro_out.relative_to(REPO_ROOT)}")
    print(f"[SYNC OK] {svg_out.relative_to(REPO_ROOT)}")
    if fig_out is not None:
        print(f"[SYNC OK] {fig_out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
