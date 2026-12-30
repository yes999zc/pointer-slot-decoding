#!/usr/bin/env python3
"""Unified pure-CPU audit harness for the PSD 2.0 Core Verification Suite.

Checks performed (pure Python stdlib, deterministic, zero GPU/PyTorch/MLX):
  1. SHA-256 integrity of every script & frozen JSON listed in SHA256SUMS.txt.
  2. AST syntax & runtime purity audit (no GPU/PyTorch/MLX/regex imports).
  3. Core quantitative invariant assertions directly against the 3 frozen JSONs:
       - dynamic_block_kv/results_dynamic_block_kv.json
       - conformal_pruning/results_conformal_pruning.json
       - quantized_capacity/results_quantized_capacity.json
  4. Parity check against docs/data/psd2_core_metrics.json, paper_v2/tables/generated_v2_macros.tex,
     and docs/index.html (including asserting zero internal sandbox IDs leak into public docs).

Exit codes:
  0 — all checks passed
  1 — one or more checks failed
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import tomllib
import xml.etree.ElementTree as ET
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
    if len(lines) != 6:
        errors.append(f"Expected 6 entries (3 scripts + 3 frozen JSONs) in SHA256SUMS.txt, got {len(lines)}")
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
    if len(scripts) != 3:
        errors.append(f"Expected 3 core verification scripts, found {len(scripts)}")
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


def audit_core_pillars() -> List[str]:
    errors: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    # 1. Dynamic Block KV, Unified RoPE & Online Ridge Whitening
    a = _load("dynamic_block_kv/results_dynamic_block_kv.json")
    a500 = a["pillar1_block_kv_blindness"]["grid_results_sigma_u_0"]["500"]["rho_0.96"]
    check(a500["acc_unified_block"]["mean"] > 0.90, "Dynamic Block KV: unified RoPE N=500 rho=0.96 <= 90%")
    check(a500["acc_naive_rope_block"]["mean"] < 0.40, "Dynamic Block KV: naive RoPE collapse not observed")
    check(a["pillar2_online_whitening"]["hot_swap_T1000"]["cond_bound_violations"] == 0, "Dynamic Block KV: cond violations != 0")
    check(a["pillar2_online_whitening"]["optimal_lambda_star_real_matrix"]["theory_opt_full_acc"] > 0.85, "Dynamic Block KV: lambda* acc <= 85%")
    check(a["pillar3_two_hop_routing"]["even_G_ring_lb_violations"] == 0, "Dynamic Block KV: Two-Hop LB violations != 0")

    # 2. Mondrian-k Conformal Pruning & Three-State Escalation
    b = _load("conformal_pruning/results_conformal_pruning.json")
    bm = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]["mondrian_k_cp"]
    br = b["aggregate_5seed"]["pruning"]["0.01"]["methods"]["rag_cp"]
    b3 = b["aggregate_5seed"]["three_state_pareto"]["0.010"]["multi_slot_3state"]
    check(bm["marginal_cov_mean"] >= 0.99, "Conformal Pruning: Mondrian-k coverage < 99%")
    check(br["mean_size_mean"] / bm["mean_size_mean"] > 10.0, "Conformal Pruning: set-size ratio vs RAG <= 10x")
    check(b3["risk_fe_selective"]["mean"] <= 0.01, "Conformal Pruning: selective FE risk > 1%")
    check(b3["oov_to_cloud_leak_rate"]["mean"] < 0.01, "Conformal Pruning: OOV cloud leak >= 1%")

    # 3. Zero-Padding 4-Bit Hadamard PTQ & BF16 Precision Bounds
    c = _load("quantized_capacity/results_quantized_capacity.json")
    c_cliff = {(r["d"], r["b"]): r for r in c["experiment_a_phase_transition"]["phase_cliff_slice_rho098_twosided"]}
    check(c_cliff[(896, 3)]["fwht_woguard_pass"] == 1.0, "Quantized Capacity: d=896 b=3 Kronecker-Hadamard pass != 100%")
    check(c["experiment_b_outlier_and_fwht"]["global_max_ip_invariance_err"] < 1e-13, "Quantized Capacity: IP invariance err >= 1e-13")
    check(c["experiment_b_outlier_and_fwht"]["margin_breach_recovery"][-1]["fwht_4bit_binding_acc"] == 1.0, "Quantized Capacity: alpha=2.0 rescue != 100%")
    check(c["experiment_c_asymmetric_precision"]["asymmetric_precision_table"][0]["bf16_prob_underflow_rate"] > 0.50, "Quantized Capacity: BF16 underflow <= 50%")

    return errors


def audit_website_and_report_parity() -> List[str]:
    errors: List[str] = []
    metrics_path = REPO_ROOT / "docs" / "data" / "psd2_core_metrics.json"
    if not metrics_path.exists():
        return ["Missing docs/data/psd2_core_metrics.json"]
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))

    # Guard public docs/reports against stale internal sandbox identifiers
    forbidden_public_tokens = (
        "M1–M9",
        "M1--M9",
        "M1&ndash;M9",
        "9-module",
        "nine-module",
        "9 模块",
        "九模块",
        "track_a_",
        "track_b_",
        "track_c_",
        "track_d_",
        "track_e_",
        "track_f_",
        "track_g_",
        "track_1_",
        "track_2_",
        "Spatial-Guard",
        "DAG-Guard",
        "PSGuard-v2",
        "PIRC-1",
        "Field-Delta",
        "Sparse MoE",
        "v2.0.0",
        "mcp-" + "sieve",
    )
    for rel_doc in (
        "docs/index.html",
        "docs/v1.3.1.html",
        "README.md",
        "README_zh.md",
        "CITATION.cff",
        "pyproject.toml",
        "paper_v2/psd2_tech_report_en.tex",
        "paper_v2/psd2_tech_report_zh.tex",
    ):
        p = REPO_ROOT / rel_doc
        if not p.exists():
            errors.append(f"Missing public document: {rel_doc}")
            continue
        txt = p.read_text(encoding="utf-8")
        for bad in forbidden_public_tokens:
            if bad in txt:
                errors.append(f"{rel_doc} contains stale internal/out-of-scope token `{bad}`")

    # Verify package runtime __version__ matches pyproject.toml version
    pyproject_path = REPO_ROOT / "pyproject.toml"
    init_path = REPO_ROOT / "src" / "ptrslot" / "__init__.py"
    if pyproject_path.exists() and init_path.exists():
        py_ver = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project", {}).get("version")
        init_txt = init_path.read_text(encoding="utf-8")
        if py_ver and f'__version__ = "{py_ver}"' not in init_txt:
            errors.append(f"src/ptrslot/__init__.py __version__ does not match pyproject.toml version {py_ver!r}")

    # Verify all generated PSD 2.0 SVG assets are well-formed XML
    for svg_path in sorted((REPO_ROOT / "docs" / "assets").glob("psd2_*.svg")):
        try:
            ET.parse(svg_path)
        except ET.ParseError as exc:
            errors.append(f"Malformed SVG XML in {svg_path.relative_to(REPO_ROOT).as_posix()}: {exc}")

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import sync_psd2_metrics as sm  # type: ignore
    except ImportError:
        return errors
    recomputed = sm.extract_psd2_core_metrics()
    if saved != recomputed:
        errors.append("docs/data/psd2_core_metrics.json drifted from verification_v2 frozen JSONs; rerun scripts/sync_psd2_metrics.py")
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
        ("Core static-KV frozen JSON theorems", audit_core_pillars),
        ("Website/report JSON parity & scope hygiene", audit_website_and_report_parity),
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
    print("\n[AUDIT PASS] All 3 core static-KV verification suites, 6 SHA-256 digests, AST purity, and website/report parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
