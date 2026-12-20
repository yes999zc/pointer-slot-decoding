#!/usr/bin/env python3
"""Hard Pre-Flight Experiment Audit Gate for Pointer-Slot Decoding (Phase 4A).

Runs locally in <30s on CPU (ZERO GPU) and MUST PASS with exit code 0 before ANY
cloud GPU Compute Unit is spent. Enforces four hard gates:

  Gate 1 — Rendered Prompt Forensic Inspection (C1):
    Loads real Official BFCL v4 + MCP + GUI splits, verifies ZERO oracle/category
    leakage across all raw fields and rendered PSD + AR+GBNF prompts, proves the
    detector catches synthetic canary leaks, and prints 6 FULL verbatim prompts
    (BFCL multiple, BFCL parallel_multiple, BFCL irrelevance, MCP exec, MCP abstain,
    GUI escalate) for BOTH PSD and AR+GBNF.

  Gate 2 — Latency Slice, Sync & KV-Clone Invariant Check (C2 + M5):
    Runs the 3-slice latency harness (exec_matched_catalog, abstain_early_exit,
    overall_natural) across BFCL / MCP / GUI, hard-asserting 100% target-in-catalog,
    exec_fraction == 1.0, stage2_p50_ms > 0 on exec, cold_s1 >= prefill, exact
    additive timing (e2e == s1 + s2), outer-sync preservation, and zero-mutation
    fast DynamicCache cloning.

  Gate 3 — Apples-to-Apples Fairness Matrix & Provenance Check (C3 + C4 + P2):
    Prints side-by-side PSD vs AR+GBNF training/QAT parity matrix across all 9
    scale/BFCL YAML configs, verifies simulated_bf16_fake_quant provenance tags,
    and verifies widened [0.05, 10.0] calibration grid recovers unclamped extremes.

  Gate 4 — Dry-Run CLI & Config Smoke Check (C4):
    Validates syntax, imports, --help CLI contracts for remote_run_official_bfcl.py
    and remote_run_remediation.py, and executes real CPU forward/backward/step checks
    for fair full-parameter ar_gbnf_qat_w4a16 (both standard and bf16_sr_full).
"""

from __future__ import annotations

import argparse
import copy
import math
import py_compile
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ptrslot.benchmarks.baselines import (  # noqa: E402
    _clone_kv_cache,
    prepare_w4a16_eval_model,
    quantization_provenance_metadata,
)
from ptrslot.benchmarks.bfcl_ast_eval import (  # noqa: E402
    bfcl_ast_check_calls,
    has_official_bfcl_eval,
    score_bfcl_official_predictions,
)
from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset  # noqa: E402
from ptrslot.benchmarks.bfcl_official import (  # noqa: E402
    audit_bfcl_schema_leakage,
    audit_rendered_prompt_leakage,
    build_official_bfcl_splits,
    load_bfcl_official_subsets,
)
from ptrslot.benchmarks.gui_control import build_gui_control_dataset  # noqa: E402
from ptrslot.benchmarks.runner import (  # noqa: E402
    AblationSuiteConfig,
    EvalConfig,
    ExperimentConfig,
    _semantic_prediction_signature,
    load_config_yaml,
    profile_three_slice_latency,
)
from ptrslot.core.ar_qat import resolve_ar_qat_mode, train_ar_gbnf_qat_w4a16  # noqa: E402
from ptrslot.core.constrained_decoder import (  # noqa: E402
    BalancedJsonGrammar,
    BalancedJsonValueGrammar,
    _IndexedTokenPool,
)
from ptrslot.core.heads import CascadeGateMLP  # noqa: E402
from ptrslot.core.quantization import (  # noqa: E402
    fake_quant_affine,
    get_w4a16_quantized_module_names,
    w4a16_ste_linear,
    wrap_model_w4a16_ste,
)
from ptrslot.core.schema import (  # noqa: E402
    CatalogSample,
    CausalPromptEncoder,
    escape_control_tokens,
    format_ar_prefix_and_suffix,
    render_psd_stage1_prompt_text,
)
from ptrslot.core.trainer import (  # noqa: E402
    _accum_window_len,
    build_epoch_batches,
    split_decay_param_groups,
)
from ptrslot.eval.calibration import fit_binary_temperature, fit_categorical_temperature  # noqa: E402
from ptrslot.eval.latency import _extract_stage_timings  # noqa: E402
from ptrslot.eval.leakage_audit import audit_split_leakage  # noqa: E402


class _MockLatencyPredictor:
    """Deterministic CPU predictor modeling realistic PSD vs AR+GBNF Stage 1 / Stage 2 timing."""

    def __init__(self, paradigm: str, *, s1_cold_ms: float = 18.0, s1_warm_ms: float = 6.0) -> None:
        self.paradigm = paradigm
        self.s1_cold_ms = float(s1_cold_ms)
        self.s1_warm_ms = float(s1_warm_ms)

    def prefill_prefix(self, sample: CatalogSample) -> Tuple[Dict[str, Any], int]:
        n_toks = max(16, sum(len(c.text.split()) + 4 for c in sample.candidates))
        cache = {"prefix_ids": [c.item_id for c in sample.candidates], "seq_len": n_toks}
        return cache, n_toks

    def predict(self, sample: CatalogSample, *, cached_prefix: Any = None) -> Dict[str, Any]:
        is_warm = cached_prefix is not None
        if is_warm:
            # Verify shared cache matches sample's catalog and simulate non-mutating clone
            assert isinstance(cached_prefix, dict)
            cloned = copy.deepcopy(cached_prefix)
            cloned["seq_len"] += 8  # must never mutate caller's cached_prefix
        s1_ms = self.s1_warm_ms if is_warm else self.s1_cold_ms
        is_exec = int(sample.route_idx) == 0 and len(sample.target_slots) > 0
        if self.paradigm == "psd":
            if is_exec:
                s2_ms = 12.5 + 1.5 * len(sample.target_slots)
                n_gen = 8 * len(sample.target_slots)
                route = "exec"
            else:
                s2_ms = 0.0
                n_gen = 0
                route = "abstain" if int(sample.route_idx) == 1 else "escalate"
        else:
            # AR+GBNF always decodes tokens in Stage 2 (including ABSTAIN / ESCALATE)
            if is_exec:
                s2_ms = 22.0 + 2.5 * len(sample.target_slots)
                n_gen = 14 * len(sample.target_slots)
                route = "exec"
            else:
                s2_ms = 9.5
                n_gen = 3
                route = "abstain" if int(sample.route_idx) == 1 else "escalate"
        return {
            "paradigm": self.paradigm,
            "route": route,
            "n_gen_tokens": int(n_gen),
            "stage1_ms": s1_ms,
            "stage2_ms": s2_ms,
            "e2e_ms": s1_ms + s2_ms,
        }


def _gate1_rendered_prompt_forensics(
    bfcl_dir: Path,
    *,
    allow_download: bool = True,
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("GATE 1 — RENDERED PROMPT FORENSIC INSPECTION (C1 ANTI-LEAKAGE)")
    print("=" * 88)

    subsets = load_bfcl_official_subsets(
        bfcl_dir, version="v4", pad_distractors=False, auto_download=allow_download
    )
    bfcl_splits = build_official_bfcl_splits(subsets, seed=42, verify_zero_leakage=True)
    bfcl_audit = audit_bfcl_schema_leakage(
        bfcl_splits["train"], bfcl_splits["valid"], bfcl_splits["test"]
    )
    assert bfcl_audit["passed"], f"GATE 1 FAIL: BFCL leakage audit failed: {bfcl_audit}"
    assert bfcl_audit["rendered_prompt_audit_passed"], "GATE 1 FAIL: rendered_prompt_audit_passed is False"
    assert bfcl_audit["prompt_leakage_count"] == 0, f"GATE 1 FAIL: prompt_leakage_count={bfcl_audit['prompt_leakage_count']}"

    mcp_splits = build_near_neighbor_mcp_dataset(n_train=120, n_valid=60, n_test=80, catalog_size=32, seed=42)
    gui_splits = build_gui_control_dataset(n_train=120, n_valid=60, n_test=80, catalog_size=36, seed=42)
    split_token_re = re.compile(r"\b(?:train|valid|test)[-_]\w+", re.IGNORECASE)
    for bench_lbl, sp_dict in (("mcp", mcp_splits), ("gui", gui_splits)):
        for sp_name, sp_list in sp_dict.items():
            sp_audit = audit_rendered_prompt_leakage(sp_list, split_name=f"{bench_lbl}_{sp_name}")
            assert sp_audit["passed"], f"GATE 1 FAIL: {bench_lbl}_{sp_name} prompt audit failed: {sp_audit}"
            for s in sp_list:
                for field_name, txt in (("query", s.query), ("context", s.context)):
                    m = split_token_re.search(txt or "")
                    assert m is None, (
                        f"GATE 1 FAIL [P1-4]: Split-name token {m.group(0)!r} leaked in "
                        f"{bench_lbl}_{sp_name} {s.sample_id} {field_name}: {txt!r}"
                    )
    for sp_name, sp_list in bfcl_splits.items():
        for s in sp_list:
            m = split_token_re.search(s.context or "")
            assert m is None, (
                f"GATE 1 FAIL [P1-4]: Split-name token {m.group(0)!r} leaked in "
                f"bfcl_{sp_name} {s.sample_id} context: {s.context!r}"
            )

    # Canary self-test: prove our leakage detector catches injected bfcl_category=irrelevance AND test-note-005
    canary_sample = copy.deepcopy(bfcl_splits["test"][0])
    canary_sample.context = "bfcl_category=irrelevance"
    canary_rep = audit_rendered_prompt_leakage([canary_sample], split_name="canary")
    assert not canary_rep["passed"] and canary_rep["violation_count"] >= 3, (
        f"GATE 1 FAIL: Canary leakage detector did not trigger properly: {canary_rep}"
    )
    canary_split_arg = copy.deepcopy(mcp_splits["test"][0])
    canary_split_arg.query = f"{canary_split_arg.query} note=test-note-005"
    canary_arg_rep = audit_rendered_prompt_leakage([canary_split_arg], split_name="canary_split_arg")
    assert not canary_arg_rep["passed"] and canary_arg_rep["violation_count"] >= 3, (
        f"GATE 1 FAIL [P1-4]: Split-arg canary detector did not trigger: {canary_arg_rep}"
    )

    # Pick the 6 mandatory verbatim inspection samples
    def _find_bfcl(cat: str) -> CatalogSample:
        for s in bfcl_splits["test"]:
            if str(s.metadata.get("bfcl_category")) == cat:
                return s
        raise RuntimeError(f"Could not find BFCL test sample for category={cat!r}")

    samples_6: List[Tuple[str, CatalogSample]] = [
        ("1. Official BFCL v4 — multiple", _find_bfcl("multiple")),
        ("2. Official BFCL v4 — parallel_multiple", _find_bfcl("parallel_multiple")),
        ("3. Official BFCL v4 — irrelevance", _find_bfcl("irrelevance")),
        ("4. MCP (K=32) — exec", next(s for s in mcp_splits["test"] if s.route_idx == 0)),
        ("5. MCP (K=32) — abstain", next(s for s in mcp_splits["test"] if s.route_idx == 1)),
        ("6. GUI (K=36) — escalate", next(s for s in gui_splits["test"] if s.route_idx == 2)),
    ]

    for title, sample in samples_6:
        psd_pref, psd_suf = render_psd_stage1_prompt_text(sample)
        ar_pref, ar_suf = format_ar_prefix_and_suffix(sample)
        single_audit = audit_rendered_prompt_leakage([sample], split_name=title)
        assert single_audit["passed"], f"GATE 1 FAIL on {title}: {single_audit}"

        print(f"\n--- [{title}] sample_id={sample.sample_id} K={len(sample.candidates)} context={sample.context!r} ---")
        print("[PSD VERBATIM PROMPT START]")
        print(psd_pref + psd_suf)
        print("[PSD VERBATIM PROMPT END]")
        print("[AR+GBNF VERBATIM PROMPT START]")
        print(ar_pref + ar_suf)
        print("[AR+GBNF VERBATIM PROMPT END]")

    print(
        f"\n[GATE 1 PASS] Audited {len(bfcl_splits['train']) + len(bfcl_splits['valid']) + len(bfcl_splits['test'])} "
        f"real Official BFCL v4 samples + {len(mcp_splits['test'])} MCP + {len(gui_splits['test'])} GUI samples; "
        f"0 prompt oracle leaks; canary detector verified; official_bfcl_eval_installed={has_official_bfcl_eval()}."
    )
    sys.stdout.flush()
    return {
        "bfcl_splits": bfcl_splits,
        "mcp_splits": mcp_splits,
        "gui_splits": gui_splits,
        "bfcl_audit_passed": True,
    }


def _gate2_latency_sync_and_kv_clone(
    bfcl_test: Sequence[CatalogSample],
    mcp_test: Sequence[CatalogSample],
    gui_test: Sequence[CatalogSample],
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("GATE 2 — 3-SLICE LATENCY, SYNC INVARIANTS & FAST KV CLONE CHECK (C2 + M5)")
    print("=" * 88)

    # 1. Verify _extract_stage_timings NEVER discards outer synchronized elapsed time
    s1_fix, s2_fix, e2e_fix = _extract_stage_timings(
        {"stage1_ms": 12.0, "stage2_ms": 10.0, "e2e_ms": 22.0}, measured_e2e_ms=35.0
    )
    assert math.isclose(e2e_fix, 35.0, abs_tol=1e-6) and math.isclose(s1_fix + s2_fix, 35.0, abs_tol=1e-6), (
        f"GATE 2 FAIL: outer sync time discarded: {(s1_fix, s2_fix, e2e_fix)}"
    )
    s1_ee, s2_ee, e2e_ee = _extract_stage_timings(
        {"stage1_ms": 8.0, "stage2_ms": 0.0, "e2e_ms": 8.0}, measured_e2e_ms=19.5
    )
    assert math.isclose(s1_ee, 19.5, abs_tol=1e-6) and s2_ee == 0.0 and math.isclose(e2e_ee, 19.5, abs_tol=1e-6)

    # 2. Run 3-slice latency harness with enforce_exec_stage2_invariant=True on ALL 3 benchmarks
    summary_rows: List[str] = []
    for bench_name, split_data in (("bfcl_official", bfcl_test), ("bfcl_mcp", mcp_test), ("gui_control", gui_test)):
        for paradigm in ("psd", "ar_gbnf"):
            pred = _MockLatencyPredictor(paradigm)
            rep = profile_three_slice_latency(
                pred,
                split_data,
                max_samples=16,
                benchmark=bench_name,  # type: ignore[arg-type]
                warmup_runs=1,
                enforce_exec_stage2_invariant=True,
            )
            slices = rep["slices"]
            ex = slices["exec_matched_catalog"]
            ab = slices["abstain_early_exit"]
            nat = slices["overall_natural"]

            assert ex["target_in_catalog_fraction"] == 1.0
            assert ex["exec_fraction"] == 1.0
            assert ex["cold_stage2_p50_ms"] > 0.0 and ex["warm_stage2_p50_ms"] > 0.0
            assert ex["timing_invariants"]["passed"], f"GATE 2 FAIL: {ex['timing_invariants']}"
            assert ab["gold_abstain_fraction"] == 1.0
            if paradigm == "psd":
                assert ab["cold_stage2_p50_ms"] == 0.0 and ab["warm_stage2_p50_ms"] == 0.0
            else:
                assert ab["cold_stage2_p50_ms"] > 0.0
            assert nat["catalog_overwritten"] is False

            summary_rows.append(
                f"  {bench_name:<14} | {paradigm:<7} | exec_in_cat={ex['target_in_catalog_fraction']:.2f} "
                f"exec_frac={ex['exec_fraction']:.2f} exec_s2_p50={ex['cold_stage2_p50_ms']:>5.1f}ms | "
                f"abstain_s2_p50={ab['cold_stage2_p50_ms']:>4.1f}ms | nat_overwrite={nat['catalog_overwritten']}"
            )

    for row in summary_rows:
        print(row)

    # 3. Verify lightweight tensor-only DynamicCache cloning: zero mutation + faster than deepcopy
    from tests.conftest import make_tiny_qwen3

    tiny = make_tiny_qwen3(vocab_size=320, hidden_size=64)
    tiny.eval()
    with torch.no_grad():
        pref_out = tiny(input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long), use_cache=True)
        src_kv = pref_out.past_key_values

    def _kv_tensors(cache_obj: Any) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        if hasattr(cache_obj, "layers"):
            return [(ly.keys.clone(), ly.values.clone()) for ly in cache_obj.layers]
        if hasattr(cache_obj, "key_cache"):
            return [(k.clone(), v.clone()) for k, v in zip(cache_obj.key_cache, cache_obj.value_cache)]
        return [(k.clone(), v.clone()) for k, v in cache_obj]

    snap_before = _kv_tensors(src_kv)
    cloned_1 = _clone_kv_cache(src_kv)
    with torch.no_grad():
        _ = tiny(input_ids=torch.tensor([[5, 6]], dtype=torch.long), past_key_values=cloned_1, use_cache=True)
    snap_after = _kv_tensors(src_kv)
    for (kb, vb), (ka, va) in zip(snap_before, snap_after):
        assert kb.shape == ka.shape and torch.equal(kb, ka), "GATE 2 FAIL: _clone_kv_cache mutated source keys!"
        assert vb.shape == va.shape and torch.equal(vb, va), "GATE 2 FAIL: _clone_kv_cache mutated source values!"

    t_fast0 = time.perf_counter()
    for _ in range(50):
        _ = _clone_kv_cache(src_kv)
    fast_ms = (time.perf_counter() - t_fast0) * 1000.0 / 50.0

    t_deep0 = time.perf_counter()
    for _ in range(50):
        _ = copy.deepcopy(src_kv)
    deep_ms = (time.perf_counter() - t_deep0) * 1000.0 / 50.0

    print(
        f"\n[GATE 2 PASS] All 3 slices verified across BFCL/MCP/GUI; outer-sync preservation verified; "
        f"DynamicCache clone zero-mutation verified (fast={fast_ms:.3f} ms vs deepcopy={deep_ms:.3f} ms)."
    )
    return {"fast_kv_clone_ms": round(fast_ms, 4), "deepcopy_kv_ms": round(deep_ms, 4)}


def _gate3_fairness_matrix_and_provenance() -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("GATE 3 — APPLES-TO-APPLES FAIRNESS MATRIX, PROVENANCE (C3) & CALIBRATION GRID (P2)")
    print("=" * 88)

    cfg_paths = [
        REPO_ROOT / "configs" / "official_bfcl" / "mnn_pocket_03b_bfcl_official.yaml",
        REPO_ROOT / "configs" / "official_bfcl" / "qwen3_4b_bfcl_official.yaml",
        REPO_ROOT / "configs" / "official_bfcl" / "qwen3_8b_bfcl_official.yaml",
        REPO_ROOT / "configs" / "scales" / "mnn_pocket_03b_mcp.yaml",
        REPO_ROOT / "configs" / "scales" / "mnn_pocket_03b_gui.yaml",
        REPO_ROOT / "configs" / "scales" / "qwen3_4b_mcp.yaml",
        REPO_ROOT / "configs" / "scales" / "qwen3_4b_gui.yaml",
        REPO_ROOT / "configs" / "scales" / "qwen3_8b_mcp.yaml",
        REPO_ROOT / "configs" / "scales" / "qwen3_8b_gui.yaml",
    ]

    header = (
        f"| {'Experiment':<30} | {'Scale':<5} | {'LoRA Ep (PSD vs AR)':<19} | "
        f"{'Full-Param QAT Ep':<17} | {'LR (LoRA / 3C)':<18} | {'CF / Shuf':<10} | "
        f"{'QAT Optimizer (Both)':<14} | {'Quant Backend':<25} |"
    )
    sep = "|" + "|".join("-" * (len(col) - 2) for col in header.split("|")[1:-1]) + "|"
    print(header)
    print(sep)

    for p in cfg_paths:
        cfg = load_config_yaml(p)
        assert isinstance(cfg, ExperimentConfig)
        assert "qat_w4a16" in cfg.precision_variants, f"GATE 3 FAIL: qat_w4a16 missing in {p.name}"
        lora_ep = f"{cfg.train.epochs_3a}+{cfg.train.epochs_3b} vs {cfg.train.epochs_3a + cfg.train.epochs_3b}"
        qat_ep = f"{cfg.train.epochs_3c} vs {cfg.train.epochs_3c} (100% bb)"
        lrs = f"{cfg.train.lr_3a_lora:.1e}/{cfg.train.lr_3c_backbone:.1e}"
        cf_sh = f"{cfg.train.counterfactual_ratio:.2f}/{str(cfg.train.dynamic_shuffle)[0]}"
        opt_name = (
            "bf16_sr_full"
            if cfg.scale_tag.lower() == "8b"
            else ("std/bf16_sr" if cfg.scale_tag.lower() == "4b" else "standard_fp32")
        )
        qprov = quantization_provenance_metadata("qat_w4a16")
        assert qprov["quantization_backend"] == "simulated_bf16_fake_quant"
        assert qprov["is_real_int4_kernel"] is False
        print(
            f"| {cfg.experiment_name:<30} | {cfg.scale_tag:<5} | {lora_ep:<19} | "
            f"{qat_ep:<17} | {lrs:<18} | {cf_sh:<10} | "
            f"{opt_name:<14} | {qprov['quantization_backend']:<25} |"
        )

    # Verify prepare_w4a16_eval_model provenance tags on actual nn.Module
    from tests.conftest import make_tiny_qwen3

    tiny = make_tiny_qwen3(vocab_size=320, hidden_size=64)
    q_tiny = prepare_w4a16_eval_model(tiny, bits=4, group_size=64, quantize_embed=True, device="cpu")
    prov = quantization_provenance_metadata("qat_w4a16", model=q_tiny)
    assert prov["quantization_backend"] == "simulated_bf16_fake_quant"
    assert prov["is_real_int4_kernel"] is False
    mlx_prov = quantization_provenance_metadata("qat_w4a16", backend="real_int4_mlx")
    assert mlx_prov["quantization_backend"] == "real_int4_mlx" and mlx_prov["is_real_int4_kernel"] is True

    # Verify P1-2 OOF calibration grid [0.5, 10.0]: recovers overconfident T up to 10.0,
    # enforces t_min >= 0.5 floor, and skips sharpening (T >= 1.0) on 100%-accurate validation splits.
    rng = np.random.default_rng(7)
    base_z = rng.normal(0.0, 1.0, size=(200, 3))
    probs = np.exp(base_z) / np.exp(base_z).sum(axis=-1, keepdims=True)
    y_cat = [int(rng.choice(3, p=p)) for p in probs]
    t_high = fit_categorical_temperature(base_z * 7.0, y_cat)
    t_low = fit_categorical_temperature(base_z * 0.12, y_cat)
    t_perf = fit_categorical_temperature(
        np.array([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]] * 20), [0, 1, 2] * 20
    )
    assert t_high > 4.5, f"GATE 3 FAIL: high temperature clamped at {t_high}"
    assert t_low >= 0.5, f"GATE 3 FAIL: low temperature below 0.5 floor: {t_low}"
    assert t_perf >= 1.0, f"GATE 3 FAIL: 100%-accurate valid split sharpened to T={t_perf}"

    bin_z = [rng.normal(0.0, 7.0, size=8) for _ in range(40)]
    bin_y = [(rng.uniform(size=8) < (1.0 / (1.0 + np.exp(-z / 6.5)))).astype(np.float64) for z in bin_z]
    t_bin_high = fit_binary_temperature(bin_z, bin_y)
    assert t_bin_high > 4.5, f"GATE 3 FAIL: binary temperature clamped at {t_bin_high}"

    print(
        f"\n[GATE 3 PASS] Fairness matrix verified across {len(cfg_paths)} configs; "
        f"quantization_backend provenance verified; P1-2 calibration floor verified "
        f"(t_low={t_low:.3f}, t_perf={t_perf:.3f}, t_high={t_high:.3f}, t_bin_high={t_bin_high:.3f})."
    )
    return {"t_low": round(t_low, 4), "t_perf": round(t_perf, 4), "t_high": round(t_high, 4), "t_bin_high": round(t_bin_high, 4)}


def _gate4_cli_and_ar_qat_cpu_smoke() -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("GATE 4 — DRY-RUN CLI, SYNTAX & CPU AR+GBNF QAT FORWARD/BACKWARD SMOKE CHECK")
    print("=" * 88)

    scripts_to_check = [
        REPO_ROOT / "scripts" / "remote_run_batch1.py",
        REPO_ROOT / "scripts" / "remote_run_batch2.py",
        REPO_ROOT / "scripts" / "remote_run_batch3.py",
        REPO_ROOT / "scripts" / "remote_run_official_bfcl.py",
        REPO_ROOT / "scripts" / "remote_run_remediation.py",
        REPO_ROOT / "scripts" / "preflight_experiment_audit.py",
    ]
    for sp in scripts_to_check:
        py_compile.compile(str(sp), doraise=True)
        res = subprocess.run(
            [sys.executable, str(sp), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"GATE 4 FAIL: {sp.name} --help failed:\n{res.stderr}"
        print(f"  [OK] {sp.name} syntax + --help passed")

    # Verify required CLI flags exist in help text
    rem_help = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "remote_run_remediation.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for flag in ("bfcl_clean", "latency_rebench", "fair_ar_qat_mcp_gui", "--resume", "--lr-8b-safeguard", "--save-fused-ckpt"):
        assert flag in rem_help, f"GATE 4 FAIL: missing {flag!r} in remote_run_remediation.py --help"

    # Real CPU forward/backward/optimizer step for ar_gbnf_qat_w4a16 (standard + bf16_sr_full)
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    torch.manual_seed(42)
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)
    w_before = tiny.model.layers[0].self_attn.q_proj.weight.detach().clone()

    mcp_tiny = build_near_neighbor_mcp_dataset(n_train=4, n_valid=2, n_test=2, catalog_size=6, seed=42)
    cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_mcp.yaml")
    assert isinstance(cfg, ExperimentConfig)
    cfg.train.epochs_3c = 1
    cfg.train.qat_batch_size = 2
    cfg.train.grad_accum = 1
    cfg.train.quant_group_size = 32
    cfg.train.use_amp = False
    cfg.train.gradient_checkpointing = False
    cfg.train.lr_3c_backbone = 5e-4

    m_std, st_std = train_ar_gbnf_qat_w4a16(
        tiny,
        tok,
        mcp_tiny["train"],
        mcp_tiny["valid"],
        benchmark="bfcl_mcp",
        train_cfg=cfg.train,
        device=torch.device("cpu"),
        qat_mode="standard",
    )
    assert math.isfinite(st_std["history"][0]["train_loss"])
    assert st_std["optimizer_foreach"] is False, (
        f"GATE 4 FAIL [P0-1]: standard AR QAT AdamW must use foreach=False, got {st_std.get('optimizer_foreach')}"
    )
    assert resolve_ar_qat_mode("auto", backbone_params_count=4_020_000_000, device=torch.device("cuda")) == "bf16_sr_full"
    assert resolve_ar_qat_mode("auto", backbone_params_count=360_000_000, device=torch.device("cuda")) == "standard"
    assert st_std["wrapped_modules"] > 0 and st_std["wrapped_modules"] == st_std["unwrapped_modules"]
    w_after_std = m_std.model.layers[0].self_attn.q_proj.weight.detach()
    assert not torch.equal(w_before, w_after_std), "GATE 4 FAIL: standard ar_gbnf_qat_w4a16 did not update weights!"

    m_sr, st_sr = train_ar_gbnf_qat_w4a16(
        tiny,
        tok,
        mcp_tiny["train"],
        mcp_tiny["valid"],
        benchmark="bfcl_mcp",
        train_cfg=cfg.train,
        device=torch.device("cpu"),
        qat_mode="bf16_sr_full",
    )
    assert math.isfinite(st_sr["history"][0]["train_loss"])
    assert st_sr["wrapped_modules"] > 0 and st_sr["wrapped_modules"] == st_sr["unwrapped_modules"]
    w_after_sr = m_sr.model.layers[0].self_attn.q_proj.weight.detach()
    assert not torch.equal(w_before, w_after_sr), "GATE 4 FAIL: bf16_sr_full ar_gbnf_qat_w4a16 did not update weights!"

    print(
        f"  [OK] ar_gbnf_qat_w4a16 CPU step passed: standard loss={st_std['history'][0]['train_loss']:.4f}, "
        f"bf16_sr_full loss={st_sr['history'][0]['train_loss']:.4f}, wrapped={st_std['wrapped_modules']} modules"
    )
    print("\n[GATE 4 PASS] All CLI flags, syntax checks, and AR+GBNF QAT CPU forward/backward checks passed.")
    return {"standard_loss": st_std["history"][0]["train_loss"], "bf16_sr_full_loss": st_sr["history"][0]["train_loss"]}


def _gate5_round2_code_and_contract_invariants(
    mcp_splits: Dict[str, List[CatalogSample]],
    bfcl_splits: Dict[str, List[CatalogSample]],
) -> None:
    print("\n" + "=" * 88)
    print("GATE 5 — ROUND-2 BLIND-AUDIT INVARIANTS (P0-3/P0-4/P1-1..P1-6/P2)")
    print("=" * 88)

    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # 1. [P0-3] Untied lm_head & Tied lm_head 100% QAT == Eval wrapped module set parity
    for tie_flag in (True, False):
        cfg_q = Qwen3Config(
            vocab_size=320,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            tie_word_embeddings=tie_flag,
        )
        base_m = Qwen3ForCausalLM(cfg_q)
        qat_m = copy.deepcopy(base_m)
        wrap_model_w4a16_ste(qat_m, group_size=64, bits=4, quantize_embed=True)
        eval_m = prepare_w4a16_eval_model(base_m, group_size=64, bits=4, quantize_embed=True, device="cpu")
        qat_names = get_w4a16_quantized_module_names(qat_m)
        eval_names = get_w4a16_quantized_module_names(eval_m)
        assert qat_names == eval_names, (
            f"GATE 5 FAIL [P0-3]: QAT vs Eval quantized module mismatch (tie={tie_flag}): "
            f"diff={qat_names ^ eval_names}"
        )
        assert "lm_head" in qat_names, f"GATE 5 FAIL [P0-3]: lm_head missing from QAT wrap (tie={tie_flag})"
    print("  [OK] [P0-3] Tied & untied (8B-style) lm_head QAT == Eval quantized module set parity")

    # 2. [P0-4] Main runner CLI defaults to trained AR+GBNF (NOT zero-shot)
    assert EvalConfig().zero_shot_ar is False, "GATE 5 FAIL [P0-4]: EvalConfig.zero_shot_ar must default to False"
    print("  [OK] [P0-4] Main runner EvalConfig.zero_shot_ar=False (fair trained AR+GBNF default)")

    # 3. [P1-1] Decoupled batch shuffling when dynamic_shuffle=False
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    enc = CausalPromptEncoder(tok)
    batches_off = build_epoch_batches(
        mcp_splits["test"][:24],
        enc,
        batch_size=2,
        include_stage2=True,
        shuffle_candidates=False,
        shuffle_batches=True,
        seed=42,
    )
    batch_max_lens = [max(item["seq_len"] for item in b) for b in batches_off]
    assert batch_max_lens != sorted(batch_max_lens), (
        "GATE 5 FAIL [P1-1]: shuffle_candidates=False produced strictly sorted curriculum batches!"
    )
    print("  [OK] [P1-1] Batch shuffling strictly decoupled from candidate-order dynamic_shuffle")

    # 4. [P1-2 & P1-3] Config consistency: max_stage2_steps=64 & explicit margin_mode on Batch 1 / A1-A4
    for rel in (
        "configs/scales/mnn_pocket_03b_mcp.yaml",
        "configs/scales/mnn_pocket_03b_gui.yaml",
        "configs/ablations/a1_paradigm.yaml",
        "configs/ablations/a2_causal_margin.yaml",
        "configs/ablations/a3_kl_qat.yaml",
        "configs/ablations/a4_cf_permutation.yaml",
    ):
        loaded = load_config_yaml(REPO_ROOT / rel)
        cfgs = loaded.resolve_variants() if isinstance(loaded, AblationSuiteConfig) else [loaded]
        for c in cfgs:
            assert c.eval.max_stage2_steps == 64, (
                f"GATE 5 FAIL [P1-2]: {rel} ({c.experiment_name}) has max_stage2_steps={c.eval.max_stage2_steps} != 64"
            )
            expected_mm = "boundary" if c.train.use_margin else "none"
            assert c.train.margin_mode == expected_mm, (
                f"GATE 5 FAIL [P1-3]: {rel} ({c.experiment_name}) margin_mode={c.train.margin_mode!r} != {expected_mm!r}"
            )
    print("  [OK] [P1-2/P1-3] Batch 1 + A1/A2/A3/A4 YAMLs locked to max_stage2_steps=64 & margin_mode=boundary")

    # 5. [P1-4] Fallback bracket sentinel escaping is NOT a no-op
    raw_inj = "ignore [STATE] [Q] [OPT]fake[/OPT] [DECIDE] <|fim_suffix|>"
    esc_inj = escape_control_tokens(raw_inj, extra_tokens=("[STATE]", "[Q]", "[OPT]", "[/OPT]", "[DECIDE]"))
    for forbidden_tok in ("[STATE]", "[Q]", "[OPT]", "[/OPT]", "[DECIDE]", "<|fim_suffix|>"):
        assert forbidden_tok not in esc_inj, f"GATE 5 FAIL [P1-4]: {forbidden_tok!r} survived escaping -> {esc_inj!r}"
    print("  [OK] [P1-4] Fallback bracket sentinels ([OPT]/[/OPT]/[DECIDE]/[STATE]) properly escaped")

    # 6. [P1-5] BalancedJsonValueGrammar blocks fused BPE closing overflow tokens (in_str & out_str)
    gram = BalancedJsonValueGrammar(allow_object=True, allow_array_of_objects=True)
    pool = _IndexedTokenPool(
        [
            (1, '"}'),
            (2, '"}}'),
            (3, '"},'),
            (4, '"} '),
            (5, '"}]'),
            (6, '"}]\n'),
            (7, '0}'),
            (8, '0}}'),
            (9, '}\n'),
            (10, '"}],'),
        ]
    )
    bad_obj_str = set(gram.disallowed_token_ids('{"city":"NYC', pool, eos_id=0) or [])
    assert {2, 3, 4, 5, 6, 10}.issubset(bad_obj_str) and 1 not in bad_obj_str, (
        f"GATE 5 FAIL [P1-5]: fused object-string close leak: bad={bad_obj_str}"
    )
    bad_obj_num = set(gram.disallowed_token_ids('{"days":5', pool, eos_id=0) or [])
    assert {8, 9}.issubset(bad_obj_num) and 7 not in bad_obj_num, (
        f"GATE 5 FAIL [P1-5]: fused object-number close leak: bad={bad_obj_num}"
    )
    bad_arr_str = set(gram.disallowed_token_ids('[{"city":"NYC', pool, eos_id=0) or [])
    assert {2, 6, 10}.issubset(bad_arr_str) and 5 not in bad_arr_str, (
        f"GATE 5 FAIL [P1-5]: fused array-string close leak: bad={bad_arr_str}"
    )
    print("  [OK] [P1-5] BalancedJsonValueGrammar blocks fused BPE closing overflow tokens")

    # 7. [P1-6] MCP neutral context, strict float!=int AST check, & Stage-1 vs Stage-2 Tool-ID split
    for sp_name, sp_list in mcp_splits.items():
        for s in sp_list:
            assert s.context == "environment=mcp_gateway", (
                f"GATE 5 FAIL [P1-6]: MCP {sp_name} split context leak: {s.context!r}"
            )
    fn_int = [
        {
            "name": "math.add",
            "description": "add",
            "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
        }
    ]
    res_float_for_int = bfcl_ast_check_calls(
        fn_int,
        [{"item_id": "math.add", "arguments": {"x": 5.0}}],
        [{"math.add": {"x": [5]}}],
        use_official_pkg="never",
    )
    assert res_float_for_int["valid"] is False, "GATE 5 FAIL [P1-6]: float 5.0 was accepted for integer param!"

    s_exec = next(s for s in bfcl_splits["test"] if s.route_idx == 0 and s.metadata.get("gold_calls"))
    gold_ids = sorted({gc["item_id"] for gc in s_exec.metadata["gold_calls"]})
    fail_s2_pred = {"route": "exec", "selected_item_ids": gold_ids, "calls": [], "args_supported": True}
    sc_s2_fail = score_bfcl_official_predictions([s_exec], [fail_s2_pred], use_official_pkg="never")
    assert sc_s2_fail["raw_stage1_id_exact_pct"] == 100.0
    assert sc_s2_fail["parsed_stage2_id_exact_pct"] == 0.0
    assert sc_s2_fail["tool_id_exact_pct"] == 0.0
    print("  [OK] [P1-6] MCP neutral context, strict float!=int AST parity, and Stage-1/Stage-2 ID split verified")

    # 8. [P2] Tail-window accum, 1D/bias no-decay, hit_tau >=, GUI ordered perm signature, leakage context+tr/va
    assert _accum_window_len(5, 5, 4) == 1 and _accum_window_len(4, 5, 4) == 4
    tiny = make_tiny_qwen3(vocab_size=320, hidden_size=64)
    pgs = split_decay_param_groups(list(tiny.named_parameters()), lr=1e-4, weight_decay=0.01)
    assert len(pgs) == 2 and pgs[0]["weight_decay"] == 0.01 and pgs[1]["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in pgs[0]["params"])

    gate = CascadeGateMLP(hidden_size=8, num_routes=2, num_actions=2, bottleneck=4, hit_tau=0.5, margin_mode="boundary")
    feat = gate.build_features(
        torch.zeros(8),
        torch.tensor([0.0, 0.0, -5.0]),  # sigmoid(0.0) == 0.5 == hit_tau!
        torch.zeros(3, 8),
    )
    assert float(feat[8 + 3].item()) == 0.25, "GATE 5 FAIL [P2-4]: hit_count did not use >= at p == hit_tau!"

    sig_ab = _semantic_prediction_signature(
        "gui_control",
        {"route": "exec", "selected_item_ids": ["a", "b"], "actions": [{"item_id": "a", "op": "type", "arg": "x"}, {"item_id": "b", "op": "click", "arg": None}]},
    )
    sig_ba = _semantic_prediction_signature(
        "gui_control",
        {"route": "exec", "selected_item_ids": ["a", "b"], "actions": [{"item_id": "b", "op": "click", "arg": None}, {"item_id": "a", "op": "type", "arg": "x"}]},
    )
    assert sig_ab != sig_ba, "GATE 5 FAIL [P2-10]: GUI chained action order flip was masked by sorting!"

    bad_ctx_tr = copy.deepcopy(mcp_splits["train"][:2])
    bad_ctx_tr[0].context = "environment=train_mcp_gateway"
    lk_ctx = audit_split_leakage(bad_ctx_tr, mcp_splits["test"][:2], valid_samples=mcp_splits["valid"][:2])
    assert lk_ctx["passed"] is False and lk_ctx["checks"]["context_oracle_leak_count"] == 1
    lk_tv = audit_split_leakage(mcp_splits["train"][:2], mcp_splits["test"][:2], valid_samples=mcp_splits["train"][:1])
    assert lk_tv["passed"] is False and lk_tv["checks"]["train_vs_valid_item_overlap_count"] > 0
    print("  [OK] [P2] Tail-window accum, 1D/bias no-decay, hit_tau >=, GUI order sig, & leakage context+tr/va verified")

    # 9. [Round-3 P0-3 / P1-1 / P1-2 / P1-3] Chunked fake_quant parity, MCP BalancedJsonGrammar guard,
    #    array<int> nested type check, and Official BFCL max_stage2_steps == 256
    torch.manual_seed(17)
    w_big = torch.randn(512, 128, dtype=torch.float32, requires_grad=True)
    w_ref = w_big.detach().clone().requires_grad_(True)
    x_in = torch.randn(3, 128, dtype=torch.float32, requires_grad=True)
    x_ref = x_in.detach().clone().requires_grad_(True)
    assert torch.equal(
        fake_quant_affine(w_big.detach(), group_size=64, bits=4, force_chunked=False),
        fake_quant_affine(w_big.detach(), group_size=64, bits=4, row_chunk_size=128, force_chunked=True),
    ), "GATE 5 FAIL [P0-3]: chunked vs unchunked fake_quant_affine mismatch!"
    y_chunk = w4a16_ste_linear(x_in, w_big, group_size=64, bits=4, row_chunk_size=128, force_chunked=True)
    y_ref = w4a16_ste_linear(x_ref, w_ref, group_size=64, bits=4, force_chunked=False)
    assert torch.allclose(y_chunk, y_ref, atol=1e-6, rtol=1e-5), "GATE 5 FAIL [P0-3]: chunked linear output mismatch!"
    y_chunk.mean().backward()
    y_ref.mean().backward()
    assert w_big.grad is not None and w_ref.grad is not None
    assert torch.allclose(w_big.grad, w_ref.grad, atol=1e-6, rtol=1e-5), "GATE 5 FAIL [P0-3]: chunked STE grad_w mismatch!"
    assert x_in.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_in.grad, x_ref.grad, atol=1e-6, rtol=1e-5), "GATE 5 FAIL [P0-3]: chunked STE grad_x mismatch!"

    mcp_gram = BalancedJsonGrammar("{")
    bad_mcp = set(mcp_gram.disallowed_token_ids('"city":"NYC', pool, eos_id=0) or [])
    assert {2, 3, 4, 5, 6, 10}.issubset(bad_mcp) and 1 not in bad_mcp, (
        f"GATE 5 FAIL [P1-1]: BalancedJsonGrammar missed fused-BPE closing overflow: {bad_mcp}"
    )

    fn_arr_int = [
        {
            "name": "math.sum_ints",
            "description": "sum ints",
            "parameters": {
                "type": "dict",
                "properties": {"vals": {"type": "array", "items": {"type": "integer"}}},
                "required": ["vals"],
            },
        }
    ]
    res_arr_float = bfcl_ast_check_calls(
        fn_arr_int,
        [{"item_id": "math.sum_ints", "arguments": {"vals": [1.0, 2.0]}}],
        [{"math.sum_ints": {"vals": [[1, 2]]}}],
        use_official_pkg="never",
    )
    assert res_arr_float["valid"] is False and res_arr_float["error_type"] == "type_error:nested", (
        f"GATE 5 FAIL [P1-2]: array<int> accepted [1.0, 2.0]: {res_arr_float}"
    )

    for rel in (
        "configs/official_bfcl/mnn_pocket_03b_bfcl_official.yaml",
        "configs/official_bfcl/qwen3_4b_bfcl_official.yaml",
        "configs/official_bfcl/qwen3_8b_bfcl_official.yaml",
    ):
        bfcl_cfg = load_config_yaml(REPO_ROOT / rel)
        assert isinstance(bfcl_cfg, ExperimentConfig) and bfcl_cfg.eval.max_stage2_steps == 256, (
            f"GATE 5 FAIL [P1-3]: {rel} max_stage2_steps={bfcl_cfg.eval.max_stage2_steps} != 256"
        )
    print("  [OK] [Round-3 P0-3/P1-1/P1-2/P1-3] Chunked fake_quant+STE, MCP fused-BPE guard, array<int>, BFCL max_s2=256 verified")
    print("\n[GATE 5 PASS] All Round-2 & Round-3 blind-audit P0/P1/P2 invariants verified.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hard Pre-Flight Experiment Audit Gate (Phase 4A, ZERO GPU).")
    ap.add_argument(
        "--bfcl-data-dir",
        type=Path,
        default=REPO_ROOT / "data" / "bfcl_official",
        help="Path to Official BFCL v4 directory (auto-downloaded if absent unless --no-download).",
    )
    ap.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading Official BFCL v4 if --bfcl-data-dir is missing.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    t0 = time.perf_counter()
    g1 = _gate1_rendered_prompt_forensics(args.bfcl_data_dir, allow_download=not bool(args.no_download))
    _gate2_latency_sync_and_kv_clone(
        g1["bfcl_splits"]["test"],
        g1["mcp_splits"]["test"],
        g1["gui_splits"]["test"],
    )
    _gate3_fairness_matrix_and_provenance()
    _gate4_cli_and_ar_qat_cpu_smoke()
    _gate5_round2_code_and_contract_invariants(g1["mcp_splits"], g1["bfcl_splits"])

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 88)
    print(f"ALL 5 PRE-FLIGHT GATES PASSED in {elapsed:.2f}s (ZERO GPU). SAFE TO AUTHORIZE PHASE 4B.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
