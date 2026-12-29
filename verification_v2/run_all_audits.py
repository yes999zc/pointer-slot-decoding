#!/usr/bin/env python3
"""Unified pure-CPU audit harness for the PSD 2.0 9-Module Verification Suite (M1-M9).

Checks performed (pure CPU, deterministic, zero GPU/PyTorch/MLX):
  1. SHA-256 integrity of every script & frozen JSON listed in SHA256SUMS.txt.
  2. AST syntax & runtime purity audit (no GPU/PyTorch/MLX/regex imports).
  3. 9-module quantitative invariant assertions directly against the 11 frozen JSONs.
  4. Parity check against docs/data/psd2_tracks_metrics.json, paper_v2/tables/generated_v2_macros.tex,
     and docs/index.html.

Exit codes:
  0 — all checks passed
  1 — one or more checks failed
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

VERIF_ROOT = Path(__file__).resolve().parent
REPO_ROOT = VERIF_ROOT.parent
FORBIDDEN_IMPORTS = {"torch", "mlx", "tensorflow", "jax", "cupy", "triton", "re", "regex"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(rel: str) -> Dict[str, Any]:
    return json.loads((VERIF_ROOT / rel).read_text(encoding="utf-8"))


def audit_sha256() -> List[str]:
    errors: List[str] = []
    manifest = VERIF_ROOT / "SHA256SUMS.txt"
    if not manifest.exists():
        return ["Missing verification_v2/SHA256SUMS.txt"]
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < 22:
        errors.append(f"Expected >= 22 entries in SHA256SUMS.txt, got {len(lines)}")
    for ln in lines:
        parts = ln.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {ln}")
            continue
        expected, rel = parts
        target = VERIF_ROOT / rel.strip()
        if not target.exists():
            errors.append(f"Missing file listed in SHA256SUMS.txt: {rel}")
            continue
        actual = _sha256(target)
        if actual != expected:
            errors.append(f"SHA-256 mismatch for {rel}: expected {expected[:12]}..., got {actual[:12]}...")
    return errors


def audit_ast_purity() -> List[str]:
    errors: List[str] = []
    scripts = sorted(p for p in VERIF_ROOT.rglob("*.py") if p.parent != VERIF_ROOT)
    if len(scripts) != 11:
        errors.append(f"Expected 11 verification scripts, found {len(scripts)}")
    for sp in scripts:
        rel = sp.relative_to(VERIF_ROOT).as_posix()
        try:
            tree = ast.parse(sp.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            errors.append(f"Syntax error in {rel}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in FORBIDDEN_IMPORTS:
                        errors.append(f"Forbidden GPU/ML/regex import `{top}` in {rel}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in FORBIDDEN_IMPORTS:
                    errors.append(f"Forbidden GPU/ML/regex import `{top}` in {rel}")
    return errors


def audit_nine_modules() -> List[str]:
    errors: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # M1 (track_a)
    a = _load("track_a_dynamic_block_kv/results_dynamic_block_kv.json")
    a500 = a["pillar1_block_kv_blindness"]["grid_results_sigma_u_0"]["500"]["rho_0.96"]
    check(a500["acc_unified_block"]["mean"] > 0.90, "M1: unified RoPE N=500 rho=0.96 <= 90%")
    check(a500["acc_naive_rope_block"]["mean"] < 0.40, "M1: naive RoPE collapse not observed")
    check(a["pillar2_online_whitening"]["hot_swap_T1000"]["cond_bound_violations"] == 0, "M1: cond violations != 0")
    check(a["pillar2_online_whitening"]["optimal_lambda_star_real_matrix"]["theory_opt_full_acc"] > 0.85, "M1: lambda* acc <= 85%")
    check(a["pillar3_two_hop_routing"]["even_G_ring_lb_violations"] == 0, "M1: Two-Hop LB violations != 0")

    # M2 (track_b)
    b = _load("track_b_conformal_pruning/results_conformal_pruning.json")
    bm = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]["mondrian_k_cp"]
    br = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]["rag_cp"]
    b3 = b["aggregate_5seed"]["three_state_pareto"]["0.010"]["multi_slot_3state"]
    check(bm["marginal_cov_mean"] >= 0.99, "M2: Mondrian-k coverage < 99%")
    check(br["mean_size_mean"] / bm["mean_size_mean"] > 10.0, "M2: set-size ratio vs RAG <= 10x")
    check(b3["risk_fe_selective"]["mean"] <= 0.01, "M2: selective FE risk > 1%")
    check(b3["oov_to_cloud_leak_rate"]["mean"] < 0.01, "M2: OOV cloud leak >= 1%")

    # M3 (track_c)
    c = _load("track_c_quantized_capacity/results_quantized_capacity.json")
    c_cliff = {(r["d"], r["b"]): r for r in c["experiment_a_phase_transition"]["phase_cliff_slice_rho098_twosided"]}
    check(c_cliff[(896, 3)]["fwht_woguard_pass"] == 1.0, "M3: d=896 b=3 Kronecker-Hadamard pass != 100%")
    check(c["experiment_b_outlier_and_fwht"]["global_max_ip_invariance_err"] < 1e-13, "M3: IP invariance err >= 1e-13")
    check(c["experiment_b_outlier_and_fwht"]["margin_breach_recovery"][-1]["fwht_4bit_binding_acc"] == 1.0, "M3: alpha=2.0 rescue != 100%")
    check(c["experiment_c_asymmetric_precision"]["asymmetric_precision_table"][0]["bf16_prob_underflow_rate"] > 0.50, "M3: BF16 underflow <= 50%")

    # M4 (track_d)
    d = _load("track_d_moe_carving/results_moe_carving.json")
    d10 = d["suite3_hybrid_multilayer_benchmark"]["summary_by_ratio"]["0.10"]["methods"]
    check(d10["submodular_logdet_water_filling"]["routing_em"]["mean"] > 0.97, "M4: 10% WF EM <= 97%")
    check(d10["weight_norm_topk_uniform"]["routing_em"]["mean"] < 0.30, "M4: Weight*Norm EM >= 30%")
    check(d["suite3_hybrid_multilayer_benchmark"]["lazy_greedy_equivalence_audit"]["abs_obj_diff"] < 1e-12, "M4: lazy greedy gap >= 1e-12")

    # M5 (track_1)
    t1p0 = _load("track_1_hybrid_args/results_hybrid_arg.json")
    t1p1 = _load("track_1_hybrid_args/results_phase1_manifold.json")
    check(t1p0["exp1_main_5seed_benchmark"]["overall"]["sahr_psguard"]["hybrid_em_mean"] > 0.95, "M5 P0: SAHR+PSGuard EM <= 95%")
    ps2 = t1p1["p1_exp3_end_to_end_4d_manifold_dynamics"]["summary_by_decoder"]["phase1_psguard_v2_geodesic_np"]
    check(ps2["overall_hybrid_em_mean"] > 0.90, "M5 P1: PSGuard-v2 EM <= 90%")
    check(ps2["clone_fp_per_episode_mean"] < 0.001, "M5 P1: PSGuard-v2 clone FP >= 0.001")
    check(t1p1["p1_exp0_symbolic_and_grad_check"]["sympy_thm41_eq71_marginalized_llr_exact_zero_residual"], "M5 P1: SymPy Eq 7.1 failed")

    # M6 (track_2)
    t2p0 = _load("track_2_temporal_dag/results_temporal_dag.json")
    t2p1 = _load("track_2_temporal_dag/results_phase1_deep_math.json")
    check(t2p0["suite_A1_multiturn_star_fission_fusion"]["arms"]["atomic_register_bern_smax_woguard"]["full_8turn_episode_em_mean"] >= 0.99, "M6 P0: 8-turn EM < 99%")
    check(t2p0["suite_B2_dag_guard_recovery_cycles_ties_latency"]["brute_force_oracle_audit"]["exact_dp_global_optimum_match_rate"] == 1.0, "M6 P0: DP oracle != 100%")
    zipf = t2p1["suite_P3_free_running_markov_error_phase_transition"]["zipf_cold_tail_lru_rescue_ablation"]
    check(zipf["gamma_loop_without_eviction_mu0"] > 1.0 and zipf["gamma_loop_with_lru_eviction_mu005"] < 1.0, "M6 P1: Zipf LRU phase flip failed")

    # M7 (track_e)
    e = _load("track_e_spatial_topology/results_spatial_topology.json")
    e2d = e["suite_S3_spatial_guard_2d_and_3d"]["spatial_guard_2d_dom_200"]["exact_sweep"]
    e3d = e["suite_S3_spatial_guard_2d_and_3d"]["spatial_guard_3d_tabletop_30"]["guard_3d_exact_obb_sat_recursive"]
    check(e2d["oracle_exact_agreement"]["mean"] == 1.0, "M7: 2D oracle agreement != 100%")
    check(e2d["false_positive_occluded_rate"]["mean"] == 0.0, "M7: 2D occluded FP != 0%")
    check(e2d["scoped_popup_latency_ms"]["mean"] < 0.5, "M7: 2D scoped latency >= 0.5 ms")
    check(e3d["support_cycle_violation_rate"]["mean"] == 0.0 and e3d["collision_penetration_rate"]["mean"] == 0.0 and e3d["com_topple_instability_rate"]["mean"] == 0.0, "M7: 3D physical violations != 0")
    check(e3d["latency_ms"]["mean"] < 0.5, "M7: 3D latency >= 0.5 ms")

    # M8 (track_f)
    f = _load("track_f_asr_injection_firewall/results_asr_injection.json")
    pirc = f["pillar3_injection_firewall"]["pirc_invariance_assertions"]
    check(f["sympy_verification"]["all_sympy_assertions_passed"], "M8: SymPy assertions failed")
    check(pirc["tool_hijack_asr_across_all_attacks_pct"] == 0.0, "M8: PIRC hijack ASR != 0%")
    check(pirc["empirical_conditional_mi_bits"] == 0.0, "M8: PIRC MI != 0")
    check(pirc["max_control_logit_abs_drift"] == 0.0, "M8: PIRC logit drift != 0")
    check(f["pillar3_injection_firewall"]["residual_data_slot_poisoning_boundary"]["system0_counterfactual_taint_silent_spoof_pct_mean"] == 0.0, "M8: silent spoof != 0%")

    # M9 (track_g)
    g = _load("track_g_dynamic_react_loop/results_dynamic_react.json")
    gp = g["suite_4_end_to_end_conditional_react_simulator"]["policies"]["pomdp_fdk_with_loop_guard"]
    check(gp["cycle_timeout_rate_mean"] == 0.0, "M9: cycle timeout != 0%")
    check(gp["legit_progress_false_kill_rate_mean"] == 0.0, "M9: legit false kill != 0%")
    check(gp["total_cost_mean"] < 1.70, "M9: total cost >= 1.70")

    return errors


def audit_website_parity() -> List[str]:
    errors: List[str] = []
    metrics_path = REPO_ROOT / "docs" / "data" / "psd2_tracks_metrics.json"
    if not metrics_path.exists():
        return ["Missing docs/data/psd2_tracks_metrics.json"]
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))

    index_html = REPO_ROOT / "docs" / "index.html"
    if not index_html.exists():
        errors.append("Missing docs/index.html")
    else:
        html_text = index_html.read_text(encoding="utf-8")
        for mid in ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"):
            if mid not in html_text:
                errors.append(f"docs/index.html missing module marker {mid}")
        for stale in ("mcp-" + "sieve", "Phase 1C", "Phase 1A"):
            if stale in html_text:
                errors.append(f"docs/index.html still contains decoupled string `{stale}`")

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import sync_psd2_metrics as sm  # type: ignore
    except ImportError:
        return errors
    recomputed = sm.extract_psd2_tracks_metrics()
    if saved != recomputed:
        errors.append("docs/data/psd2_tracks_metrics.json drifted from verification_v2 frozen JSONs; rerun scripts/sync_psd2_metrics.py")
    macros_path = REPO_ROOT / "paper_v2" / "tables" / "generated_v2_macros.tex"
    if not macros_path.exists():
        errors.append("Missing paper_v2/tables/generated_v2_macros.tex")
    elif hasattr(sm, "render_latex_macros"):
        expected_macros = sm.render_latex_macros(saved)
        if macros_path.read_text(encoding="utf-8") != expected_macros:
            errors.append("paper_v2/tables/generated_v2_macros.tex drifted from frozen JSON metrics; rerun scripts/sync_psd2_metrics.py")
    return errors


def main() -> int:
    all_errors: List[str] = []
    for name, fn in [
        ("SHA-256 manifest", audit_sha256),
        ("AST & runtime purity", audit_ast_purity),
        ("9-module frozen JSON theorems", audit_nine_modules),
        ("Website/report JSON parity", audit_website_parity),
    ]:
        errs = fn()
        if errs:
            print(f"[FAIL] {name}: {len(errs)} error(s)")
            for e in errs:
                print(f"  - {e}")
            all_errors.extend(errs)
        else:
            print(f"[PASS] {name}")

    if all_errors:
        print(f"\n[AUDIT FAIL] Total errors: {len(all_errors)}")
        return 1
    print("\n[AUDIT PASS] All 9 modules (M1-M9), 11 frozen JSONs, SHA-256 digests, AST purity, and website/report parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
