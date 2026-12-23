"""Unit tests for ablation task configs, compiled-grammar benchmarking, Stage-2 joint confidence, and OOM retry guards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from ptrslot.benchmarks.runner import ExperimentConfig, load_config_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ablation_deferred_tasks_subset_resolution() -> None:
    from scripts.remote_run_batch1 import BATCH1_TASKS, resolve_batch1_task_config

    deferred_7 = (
        "a4_cf000_shuffle_off",
        "a2_route_first",
        "a2_no_margin",
        "a2_no_rms",
        "a2_lower_bound",
        "a3_freeze_stage1",
        "a3_no_kl_anchor",
    )
    for t in deferred_7:
        assert t in BATCH1_TASKS
        cfg = resolve_batch1_task_config(t)
        assert cfg.scale_tag == "0.3B"
        assert cfg.train.labeled_sentinels is True
        if t in ("a2_no_margin", "a2_lower_bound"):
            assert cfg.train.margin_mode == "none"
        else:
            assert cfg.train.margin_mode == "boundary"
        if t.startswith("a3_"):
            assert cfg.train.epochs_3c == 1
            assert abs(float(cfg.train.lr_3c_backbone) - 5.0e-6) < 1e-12
            assert abs(float(cfg.train.opd_temperature) - 2.0) < 1e-12


def test_bfcl_v12_s2_aligned_config_parity() -> None:
    base_cfg = load_config_yaml(REPO_ROOT / "configs" / "official_bfcl" / "mnn_pocket_03b_bfcl_official.yaml")
    v12_cfg = load_config_yaml(REPO_ROOT / "configs" / "official_bfcl" / "mnn_pocket_03b_bfcl_v12_s2_aligned.yaml")
    assert isinstance(base_cfg, ExperimentConfig) and isinstance(v12_cfg, ExperimentConfig)

    # Exact dataset split parity
    assert v12_cfg.benchmark == "bfcl_official"
    assert v12_cfg.dataset.bfcl_version == base_cfg.dataset.bfcl_version == "v4"
    assert v12_cfg.dataset.bfcl_categories == base_cfg.dataset.bfcl_categories
    assert v12_cfg.dataset.bfcl_split_mode == base_cfg.dataset.bfcl_split_mode == "schema_disjoint"
    assert v12_cfg.dataset.seed == base_cfg.dataset.seed == 42
    assert v12_cfg.dataset.pad_distractors is False

    # Stage-2 gradient-budget alignment verified
    assert v12_cfg.train.epochs_3b == 5
    assert abs(float(v12_cfg.train.lambda_ar) - 1.0) < 1e-12
    assert abs(float(v12_cfg.train.lambda_kl) - 0.50) < 1e-12
    assert abs(float(v12_cfg.train.opd_temperature) - 2.0) < 1e-12
    assert "psd" in v12_cfg.paradigms
    assert "qat_w4a16" in v12_cfg.precision_variants


def test_ar_qat_baselines_cli_flags_help() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "remote_run_ar_qat_baselines.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "--lr-3c-backbone" in res.stdout
    assert "--opd-temperature" in res.stdout
    assert "--epochs-3c" in res.stdout


def test_compiled_grammar_dry_run_and_break_even(tmp_path: Path, monkeypatch) -> None:
    import importlib.metadata
    import types

    from scripts.benchmark_compiled_grammar import probe_xgrammar_backend, run_dry_run_smoke

    payload = run_dry_run_smoke(tmp_path)
    assert payload["mode"] == "dry_run"
    assert "xgrammar_version" in payload
    assert payload["xgrammar_version"] == payload["xgrammar_probe"].get("version")

    # Verify importlib.metadata fallback when xgrammar module lacks __version__
    fake_xgr = types.ModuleType("xgrammar")
    monkeypatch.setitem(sys.modules, "xgrammar", fake_xgr)
    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: "0.2.9" if pkg == "xgrammar" else "0.0.0")
    probe = probe_xgrammar_backend()
    assert probe["available"] is True
    assert probe["version"] == "0.2.9"

    for wkey in ("4b_mcp_exec", "4b_gui_exec", "4b_abstain"):
        assert wkey in payload["workloads"]
        py_b = payload["workloads"][wkey]["backends"]["python_pool"]
        assert py_b["ar_gbnf"]["timing_invariant_passed"] is True
        assert py_b["psd"]["timing_invariant_passed"] is True
        assert py_b["ar_gbnf"]["n_samples"] == 2
        if wkey == "4b_abstain":
            assert py_b["psd"]["stage2_total_p50_ms"] == 0.0
            assert py_b["psd"]["gen_tokens_mean"] == 0.0
            assert py_b["ar_gbnf"]["gen_tokens_mean"] > 0.0
        assert wkey in payload["break_even_analysis"]
        assert "python_pool" in payload["break_even_analysis"][wkey]


def test_break_even_separates_fixed_kv_injection_from_token_slope() -> None:
    from scripts.benchmark_compiled_grammar import compute_break_even_summary

    # Simulate short untrained PSD decode (1.25 tokens) with ~150ms fixed KV injection
    # so naive sum(s2)/toks = 175 ms/tok would blow up projection to >3000ms if not separated.
    workloads = {
        "4b_mcp_exec": {
            "backends": {
                "xgrammar_compiled": {
                    "ar_gbnf": {
                        "stage1_warm_p50_ms": 62.0,
                        "stage1_suffix_tokens_mean": 48.0,
                        "stage2_inject_p50_ms": 0.0,
                        "e2e_warm_p50_ms": 1211.6,
                        "gen_tokens_mean": 20.78,
                        "ms_per_gen_token_total": 55.9,
                        "ms_per_gen_token_decode_total": 55.9,
                        "ms_per_gen_token_fwd": 55.4,
                        "ms_per_gen_token_decode_fwd": 55.4,
                        "ms_per_gen_token_mask": 0.5,
                    },
                    "psd": {
                        "stage1_warm_p50_ms": 88.0,
                        "stage1_suffix_tokens_mean": 176.0,
                        "stage2_inject_p50_ms": 150.0,
                        "e2e_warm_p50_ms": 271.3,
                        "gen_tokens_mean": 1.25,
                        "ms_per_gen_token_total": 175.0,
                        "ms_per_gen_token_decode_total": 55.8,
                        "ms_per_gen_token_fwd": 174.6,
                        "ms_per_gen_token_decode_fwd": 55.4,
                        "ms_per_gen_token_mask": 0.4,
                    },
                }
            }
        }
    }
    be = compute_break_even_summary(workloads)["4b_mcp_exec"]["xgrammar_compiled"]
    assert be["delta_stage1_warm_ms"] == 26.0
    assert be["delta_stage2_inject_ms"] == 150.0
    assert be["fixed_overhead_ms"] == 176.0
    assert be["psd_ms_per_token_decode_slope"] == 55.8
    proj = be["canonical_4b_projection"]
    assert proj is not None
    # 88 + 150 + 18.34 * 55.8 ~= 1261 ms (NOT 3202 ms!)
    assert 1200.0 < proj["projected_psd_e2e_ms"] < 1350.0
    assert proj["projected_speedup_x"] > 1.10
    assert proj["beats_break_even"] is True


def test_default_max_arg_steps_at_least_128() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "benchmark_compiled_grammar.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "default: 128" in res.stdout


def test_canonical_4b_gui_tokens_match_paper_table() -> None:
    from scripts.benchmark_compiled_grammar import CANONICAL_4B_STAGE2_TOKENS

    assert CANONICAL_4B_STAGE2_TOKENS["4b_gui_exec"] == {"psd_tokens": 2.97, "ar_tokens": 11.88}
    assert CANONICAL_4B_STAGE2_TOKENS["4b_mcp_exec"] == {"psd_tokens": 18.34, "ar_tokens": 25.56}


def test_stage2_joint_confidence_backward_compat_and_modes() -> None:
    import math

    import numpy as np

    from ptrslot.benchmarks.baselines import _joint_pointer_confidence

    ptr_probs = np.array([0.01, 0.95, 0.02], dtype=np.float64)
    c_default = _joint_pointer_confidence(ptr_probs, [0], 0.98, "exec")
    c_none = _joint_pointer_confidence(ptr_probs, [0], 0.98, "exec", stage2_logprobs=[-0.5, -0.5], stage2_mode="none")
    assert abs(c_default - c_none) < 1e-12
    assert abs(c_default - 0.98 * 0.95) < 1e-9

    # seq_prod multiplies exact sequence likelihood exp(-1.0)
    c_seq = _joint_pointer_confidence(ptr_probs, [0], 0.98, "exec", stage2_logprobs=[-0.5, -0.5], stage2_mode="seq_prod")
    assert abs(c_seq - (0.98 * 0.95 * math.exp(-1.0))) < 1e-9

    # geom_mean multiplies length-normalized geometric mean exp(-0.5)
    c_gm = _joint_pointer_confidence(ptr_probs, [0], 0.98, "exec", stage2_logprobs=[-0.5, -0.5], stage2_mode="geom_mean")
    assert abs(c_gm - (0.98 * 0.95 * math.exp(-0.5))) < 1e-9

    # Non-exec routes ignore stage2_logprobs completely
    c_abs = _joint_pointer_confidence(ptr_probs, [], 0.90, "abstain", stage2_logprobs=[-2.0], stage2_mode="seq_prod")
    assert abs(c_abs - (0.90 * 0.01)) < 1e-9

    # Guaranteed-wrong empty exec ("exec", []) MUST yield 0.0 confidence (not escalate 1 - max_p!)
    ptr_low = np.array([0.05, 0.02, 0.03], dtype=np.float64)
    c_empty_exec = _joint_pointer_confidence(ptr_low, [], 0.95, "exec")
    assert c_empty_exec == 0.0
    c_empty_exec_gm = _joint_pointer_confidence(ptr_low, [], 0.95, "exec", stage2_logprobs=[-0.1], stage2_mode="geom_mean")
    assert c_empty_exec_gm == 0.0


def test_experiment_sha256_manifest_matches_disk() -> None:
    import hashlib
    import re

    report = REPO_ROOT / "experiments" / "phase13_v12" / "PHASE13_V12_REPORT.md"
    if not report.exists():
        return
    txt = report.read_text(encoding="utf-8")
    matches = re.findall(r"\|\s*`(experiments/phase13_v12/[^`]+\.json)`\s*\|\s*\d+\s*\|\s*`([0-9a-f]{64})`\s*\|", txt)
    assert len(matches) >= 9, f"Expected >=9 SHA-256 manifest rows in {report}, found {len(matches)}"
    manifest_paths = {rel_path for rel_path, _ in matches}
    disk_paths = {p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "experiments" / "phase13_v12").rglob("*.json")}
    assert manifest_paths == disk_paths, (
        f"Bidirectional SHA-256 manifest mismatch! "
        f"Missing from report: {sorted(disk_paths - manifest_paths)}; "
        f"Extra in report: {sorted(manifest_paths - disk_paths)}"
    )
    for rel_path, expected_sha in matches:
        fp = REPO_ROOT / rel_path
        assert fp.is_file(), f"Manifest path missing on disk: {rel_path}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel_path}: report={expected_sha} disk={actual_sha}"


def test_bfcl_stage3c_bf16_sr_and_lora_ste_floor_parity(tmp_path: Path) -> None:
    import inspect

    import torch
    from scripts.remote_run_official_bfcl import (
        build_synthetic_bfcl_official_fixture,
        run_stage_3c_qat_bf16_sr,
        run_stage_3c_qat_lora_ste,
    )

    from ptrslot.benchmarks.bfcl_official import (
        BFCL_ACTION_LABELS,
        BFCL_ROUTE_LABELS,
        build_official_bfcl_splits,
        load_bfcl_official_subsets,
    )
    from ptrslot.core.trainer import PSDTrainConfig, PSDTrainer
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    # Verify both functions pass temperature=opd_temp to topk_reverse_kl
    for fn in (run_stage_3c_qat_bf16_sr, run_stage_3c_qat_lora_ste):
        src = inspect.getsource(fn)
        assert "temperature=opd_temp" in src
        assert "ptq_valid_floor" in src
        assert "fell_back_to_ptq_valid" in src

    fixture_dir = tmp_path / "bfcl_fix"
    build_synthetic_bfcl_official_fixture(fixture_dir)
    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    splits = build_official_bfcl_splits(subsets, seed=42)

    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)
    cfg = PSDTrainConfig(
        proj_dim=24,
        bottleneck=12,
        dropout=0.0,
        lora_r=4,
        lora_alpha=8,
        epochs_3a=1,
        epochs_3b=1,
        epochs_3c=1,
        opd_temperature=2.0,
        batch_size=2,
        qat_batch_size=2,
        grad_accum=1,
        quant_group_size=32,
        opd_topk=16,
        use_amp=False,
    )
    enc = PSDTrainer.build_encoder(cfg, tok)
    trainer = PSDTrainer(cfg, enc, pad_id=0, device=torch.device("cpu"))
    heads = trainer.build_heads(
        hidden_size=64, num_routes=len(BFCL_ROUTE_LABELS), num_actions=len(BFCL_ACTION_LABELS)
    )
    _m, _h, stats = run_stage_3c_qat_bf16_sr(
        trainer, tiny, heads, splits["train"][:4], splits["valid"][:2]
    )
    assert abs(float(stats["opd_temperature"]) - 2.0) < 1e-9
    assert stats["selected_checkpoint"] in ("ptq_valid_floor", "epoch_1_mid", "epoch_1_end")
    assert isinstance(stats["fell_back_to_ptq_valid"], bool)
    assert any(h.get("epoch") == 0.5 for h in stats["history"]), "Mid-epoch (0.5 ep) eval missing!"


def test_runner_dual_mode_stage2_calibration_and_oom_halving_guards() -> None:
    import inspect

    import torch
    from scripts.remote_run_official_bfcl import run_official_bfcl_experiment, run_stage_3c_qat_bf16_sr

    from ptrslot.benchmarks.baselines import PSDPredictor
    from ptrslot.benchmarks.bfcl_mcp import (
        MCP_ACTION_LABELS,
        MCP_ROUTE_LABELS,
        build_near_neighbor_mcp_dataset,
    )
    from ptrslot.benchmarks.runner import EvalConfig, evaluate_predictor_suite
    from ptrslot.core.trainer import PSDTrainConfig, PSDTrainer
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    # 1. Verify runner emits e2e_after_valid_T (backward-compat) + geom_mean + seq_prod + per_sample_e2e_ok
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)
    cfg = PSDTrainConfig(proj_dim=24, bottleneck=12, dropout=0.0, use_amp=False)
    enc = PSDTrainer.build_encoder(cfg, tok)
    tr = PSDTrainer(cfg, enc, pad_id=0, device=torch.device("cpu"))
    heads = tr.build_heads(hidden_size=64, num_routes=len(MCP_ROUTE_LABELS), num_actions=len(MCP_ACTION_LABELS))
    ds = build_near_neighbor_mcp_dataset(n_train=4, n_valid=4, n_test=4, catalog_size=8, seed=42)
    pred = PSDPredictor(tiny, heads, enc, tok, benchmark="bfcl_mcp", max_stage2_steps=8, device=torch.device("cpu"))
    ev = evaluate_predictor_suite(
        "bfcl_mcp",
        pred,
        ds["test"],
        EvalConfig(run_permutation=False, run_latency=False),
        precision="bf16",
    )
    cal = ev["calibration"]
    assert "e2e_after_valid_T" in cal
    assert "e2e_after_valid_T_s2_geom_mean" in cal
    assert "e2e_after_valid_T_s2_seq_prod" in cal
    assert len(ev["per_sample_e2e_ok"]) == 4

    # 2. Verify symmetric OOM micro-batch halving & None opd_temperature guard
    src_exp = inspect.getsource(run_official_bfcl_experiment)
    assert "retrying bf16_sr_full" in src_exp
    src_bf16 = inspect.getsource(run_stage_3c_qat_bf16_sr)
    assert "if cfg.opd_temperature is not None else 1.0" in src_bf16

    # 3. Verify --skip-latency on batch1 & AR QAT baseline scripts
    for script_name in ("remote_run_batch1.py", "remote_run_ar_qat_baselines.py"):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0
        assert "--skip-latency" in res.stdout


def test_oom_except_blocks_clear_frames_outside_retry_and_atomic_resume(tmp_path: Path) -> None:
    import ast

    from scripts.remote_run_batch1 import _is_valid_results_json, _save_json

    # 1. AST check: no `except torch.cuda.OutOfMemoryError` handler calls cleanup_cuda() inside the except body,
    #    and every OOM handler clears traceback frames via traceback.clear_frames(...)
    for script_rel in ("scripts/remote_run_official_bfcl.py", "scripts/remote_run_ar_qat_baselines.py"):
        tree = ast.parse((REPO_ROOT / script_rel).read_text(encoding="utf-8"))
        oom_handlers = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.ExceptHandler)
            and node.type is not None
            and "OutOfMemoryError" in ast.unparse(node.type)
        ]
        assert oom_handlers, f"Expected OutOfMemoryError handlers in {script_rel}"
        for h in oom_handlers:
            body_src = "\n".join(ast.unparse(stmt) for stmt in h.body)
            assert "traceback.clear_frames" in body_src, f"Missing clear_frames in {script_rel}: {body_src}"
            assert "cleanup_cuda(" not in body_src, f"cleanup_cuda() still inside except block in {script_rel}: {body_src}"

    # 2. Verify atomic _save_json & _is_valid_results_json reject empty/corrupt/incomplete files
    missing = tmp_path / "missing.json"
    assert _is_valid_results_json(missing) is False

    empty = tmp_path / "empty.json"
    empty.write_text("", encoding="utf-8")
    assert _is_valid_results_json(empty) is False

    trunc = tmp_path / "trunc.json"
    trunc.write_text('{"schema_version": "1.0", "paradigms": {', encoding="utf-8")
    assert _is_valid_results_json(trunc) is False

    no_par = tmp_path / "no_par.json"
    _save_json(no_par, {"schema_version": "1.0", "paradigms": {}})
    assert _is_valid_results_json(no_par) is False

    valid = tmp_path / "valid.json"
    _save_json(valid, {"schema_version": "1.0", "paradigms": {"psd_bf16": {"metrics": {}}}})
    assert _is_valid_results_json(valid) is True
    assert not valid.with_suffix(".json.tmp").exists()


def test_apply_l4_microbatch_tuning_non_divisible() -> None:
    from scripts.remote_run_batch1 import apply_l4_microbatch_tuning

    from ptrslot.core.trainer import PSDTrainConfig

    # Non-divisible eff_qat (3*2=6) with new_accum=4 must NOT expand eff_qat to 3*4=12
    cfg = PSDTrainConfig(batch_size=4, qat_batch_size=3, grad_accum=2)
    tuned = apply_l4_microbatch_tuning(cfg, micro_batch_size=2)
    assert tuned.batch_size == 2
    assert tuned.grad_accum == 4
    assert tuned.qat_batch_size == 1
    assert tuned.qat_batch_size * tuned.grad_accum <= cfg.qat_batch_size * cfg.grad_accum


def test_production_bfcl_psd_oom_halving_lora_fallback_and_non_divisible_guard(
    tmp_path: Path, monkeypatch
) -> None:
    import scripts.remote_run_official_bfcl as bfcl_mod
    import torch

    from ptrslot.benchmarks.bfcl_official import build_official_bfcl_splits, load_bfcl_official_subsets
    from ptrslot.benchmarks.runner import DatasetConfig, EvalConfig, ExperimentConfig
    from ptrslot.core.trainer import PSDTrainConfig
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    fixture_dir = tmp_path / "bfcl_fix"
    bfcl_mod.build_synthetic_bfcl_official_fixture(fixture_dir)
    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    splits = build_official_bfcl_splits(subsets, seed=42)
    tiny_splits = {
        "train": splits["train"][:4],
        "valid": splits["valid"][:2],
        "test": splits["test"][:2],
    }

    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)

    def _stub_eval(*_args, **_kwargs):
        return {
            "metrics": {
                "ast_acc_pct": 50.0,
                "e2e_exact_pct": 50.0,
                "tool_id_exact_pct": 50.0,
                "subset_ast_acc_pct": {},
            },
            "calibration": {"e2e_after_valid_T": {"ece": 0.1, "coverage_at_5pct_error_pct": 0.0}},
            "per_sample_e2e_ok": [1, 0],
        }

    def _stub_s3a(self, _m, _h, _tr, _va):
        return {"wall_sec": 0.01, "best_score": 1.0}

    def _stub_s3b(self, _m, _h, _tm, _th, _tr, _va):
        return {"wall_sec": 0.01, "best_score": 1.0}

    monkeypatch.setattr(bfcl_mod, "evaluate_predictor_suite", _stub_eval)
    monkeypatch.setattr(bfcl_mod, "prepare_w4a16_eval_model", lambda m, **_kw: m)
    monkeypatch.setattr(bfcl_mod.PSDTrainer, "run_stage_3a", _stub_s3a)
    monkeypatch.setattr(bfcl_mod.PSDTrainer, "run_stage_3b", _stub_s3b)

    def _make_cfg(name: str, qat_bs: int, grad_accum: int) -> ExperimentConfig:
        return ExperimentConfig(
            experiment_name=name,
            benchmark="bfcl_official",
            scale_tag="0.3B",
            model_name_or_path="tiny-stub",
            paradigms=("psd",),
            precision_variants=("bf16", "qat_w4a16"),
            dataset=DatasetConfig(bfcl_version="v4", pad_distractors=False, seed=42),
            train=PSDTrainConfig(
                proj_dim=24,
                bottleneck=12,
                dropout=0.0,
                lora_r=4,
                lora_alpha=8,
                epochs_3a=1,
                epochs_3b=1,
                epochs_3c=1,
                batch_size=2,
                qat_batch_size=qat_bs,
                grad_accum=grad_accum,
                quant_group_size=32,
                opd_topk=16,
                use_amp=False,
            ),
            eval=EvalConfig(run_permutation=False, run_latency=False),
        )

    # Case 1: Single OOM at qat_bs=2, grad_accum=4 -> halves to qat_bs=1, grad_accum=8 and retries bf16_sr_full
    calls_1: list[tuple[str, int, int, bool]] = []

    def _bf16_fail_once(trainer, model_cpu, heads_cpu, _tr, _va):
        calls_1.append(("bf16_sr_full", trainer.cfg.qat_batch_size, trainer.cfg.grad_accum, trainer.cfg.gradient_checkpointing))
        if len(calls_1) == 1:
            raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM #1")
        return model_cpu, heads_cpu, {
            "wall_sec": 0.01,
            "ptq_valid": 0.5,
            "qat_valid": 0.6,
            "selected_checkpoint": "epoch_1_end",
        }

    def _lora_should_not_run(*_args, **_kwargs):
        raise AssertionError("lora_ste should not be called when halved bf16_sr_full succeeds")

    monkeypatch.setattr(bfcl_mod, "run_stage_3c_qat_bf16_sr", _bf16_fail_once)
    monkeypatch.setattr(bfcl_mod, "run_stage_3c_qat_lora_ste", _lora_should_not_run)

    res_1 = bfcl_mod.run_official_bfcl_experiment(
        _make_cfg("case1_halve", qat_bs=2, grad_accum=4),
        out_dir=tmp_path / "out1",
        ckpt_dir=tmp_path / "ckpt1",
        device=torch.device("cpu"),
        splits=tiny_splits,
        base_model_cpu=tiny,
        tokenizer=tok,
        qat_mode="bf16_sr_full",
        run_training=True,
        run_ar_qat=False,
    )
    assert calls_1 == [("bf16_sr_full", 2, 4, True), ("bf16_sr_full", 1, 8, True)]
    assert res_1["training_summary"]["stage_3c"]["oom_fallback"] is True

    # Case 2: Two OOMs -> halves bf16_sr_full once, then cleanly falls back to lora_ste
    calls_2: list[tuple[str, int, int]] = []

    def _bf16_always_oom(trainer, _m, _h, _tr, _va):
        calls_2.append(("bf16_sr_full", trainer.cfg.qat_batch_size, trainer.cfg.grad_accum))
        raise torch.cuda.OutOfMemoryError("Simulated CUDA OOM")

    def _lora_succeeds(trainer, model_cpu, heads_cpu, _tr, _va):
        calls_2.append(("lora_ste", trainer.cfg.qat_batch_size, trainer.cfg.grad_accum))
        return model_cpu, heads_cpu, {
            "wall_sec": 0.01,
            "ptq_valid": 0.5,
            "qat_valid": 0.6,
            "selected_checkpoint": "epoch_1_end",
        }

    monkeypatch.setattr(bfcl_mod, "run_stage_3c_qat_bf16_sr", _bf16_always_oom)
    monkeypatch.setattr(bfcl_mod, "run_stage_3c_qat_lora_ste", _lora_succeeds)

    res_2 = bfcl_mod.run_official_bfcl_experiment(
        _make_cfg("case2_lora", qat_bs=2, grad_accum=4),
        out_dir=tmp_path / "out2",
        ckpt_dir=tmp_path / "ckpt2",
        device=torch.device("cpu"),
        splits=tiny_splits,
        base_model_cpu=tiny,
        tokenizer=tok,
        qat_mode="bf16_sr_full",
        run_training=True,
        run_ar_qat=False,
    )
    assert calls_2 == [("bf16_sr_full", 2, 4), ("bf16_sr_full", 1, 8), ("lora_ste", 1, 8)]
    assert res_2["training_summary"]["stage_3c"]["oom_fallback"] is True

    # Case 3: Non-divisible qat_micro_batch_size (eff_qat=3*3=9, qat_micro_batch_size=2 -> floor-div grad_accum=4, eff=8<=9)
    seen_nondiv: list[tuple[int, int]] = []

    def _bf16_capture(trainer, model_cpu, heads_cpu, _tr, _va):
        seen_nondiv.append((trainer.cfg.qat_batch_size, trainer.cfg.grad_accum))
        return model_cpu, heads_cpu, {
            "wall_sec": 0.01,
            "ptq_valid": 0.5,
            "qat_valid": 0.6,
            "selected_checkpoint": "epoch_1_end",
        }

    monkeypatch.setattr(bfcl_mod, "run_stage_3c_qat_bf16_sr", _bf16_capture)
    bfcl_mod.run_official_bfcl_experiment(
        _make_cfg("case3_nondiv", qat_bs=3, grad_accum=3),
        out_dir=tmp_path / "out3",
        ckpt_dir=tmp_path / "ckpt3",
        device=torch.device("cpu"),
        splits=tiny_splits,
        base_model_cpu=tiny,
        tokenizer=tok,
        qat_micro_batch_size=2,
        qat_mode="bf16_sr_full",
        run_training=True,
        run_ar_qat=False,
    )
    assert seen_nondiv == [(2, 4)]


def test_production_ar_qat_oom_halving_and_min_config_refusal(
    tmp_path: Path, monkeypatch
) -> None:
    import pytest
    import scripts.remote_run_ar_qat_baselines as rem_mod
    import torch

    from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    ds = build_near_neighbor_mcp_dataset(n_train=4, n_valid=4, n_test=4, catalog_size=8, seed=42)
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)

    def _stub_eval(*_args, **_kwargs):
        return {
            "metrics": {"e2e_exact_pct": 50.0, "tool_id_exact_pct": 50.0},
            "calibration": {"e2e_after_valid_T": {"ece": 0.1, "coverage_at_5pct_error_pct": 0.0}},
            "per_sample_e2e_ok": [1, 0, 1, 0],
        }

    monkeypatch.setattr(rem_mod, "train_ar_gbnf_lora", lambda m, *_a, **_kw: (m, {"wall_sec": 0.01}))
    monkeypatch.setattr(rem_mod, "prepare_w4a16_eval_model", lambda m, **_kw: m)
    monkeypatch.setattr(rem_mod, "evaluate_predictor_suite", _stub_eval)
    monkeypatch.setattr(rem_mod, "_run_leakage_audit", lambda *_a, **_kw: {"passed": True})

    # Case 1: non-divisible qat_micro_batch_size=3 (eff_qat=8 -> floor-div grad_accum=2, eff=6) + OOM -> halve to qat_bs=1, grad_accum=6, bf16_sr_full
    seen: list[tuple[str, int, int, bool]] = []

    def _ar_qat_fail_once(model_cpu, *_a, train_cfg, qat_mode, **_kw):
        seen.append((qat_mode, train_cfg.qat_batch_size, train_cfg.grad_accum, train_cfg.gradient_checkpointing))
        if len(seen) == 1:
            raise torch.cuda.OutOfMemoryError("Simulated AR QAT OOM")
        return model_cpu, {"wall_sec": 0.01, "selected_checkpoint": "epoch_1_end"}

    monkeypatch.setattr(rem_mod, "train_ar_gbnf_qat_w4a16", _ar_qat_fail_once)
    res = rem_mod.run_fair_ar_qat_mcp_gui_task(
        "mnn_pocket_03b_mcp_ar_qat",
        out_dir=tmp_path / "rem1",
        device=torch.device("cpu"),
        splits=ds,
        base_model_cpu=tiny,
        tokenizer=tok,
        qat_micro_batch_size=3,
        gradient_checkpointing=False,
        gc_3c_only=False,
        qat_mode="standard",
        run_training=True,
        skip_latency=True,
    )
    assert seen == [("standard", 3, 2, False), ("bf16_sr_full", 1, 6, True)]
    assert res["training_summary"]["ar_qat"]["oom_fallback"] is True

    # Case 2: Already at minimum config (bf16_sr_full, qat_bs=1, grad_ckpt=True) -> refuses identical retry
    def _ar_qat_always_oom(*_a, **_kw):
        raise torch.cuda.OutOfMemoryError("Simulated AR QAT min-config OOM")

    monkeypatch.setattr(rem_mod, "train_ar_gbnf_qat_w4a16", _ar_qat_always_oom)
    with pytest.raises(RuntimeError, match="refusing identical retry"):
        rem_mod.run_fair_ar_qat_mcp_gui_task(
            "mnn_pocket_03b_mcp_ar_qat",
            out_dir=tmp_path / "rem2",
            device=torch.device("cpu"),
            splits=ds,
            base_model_cpu=tiny,
            tokenizer=tok,
            qat_micro_batch_size=1,
            qat_mode="bf16_sr_full",
            run_training=True,
            skip_latency=True,
        )


def test_batch1_mode_task_resume_skips_valid_and_reruns_corrupt(tmp_path: Path, monkeypatch) -> None:
    import scripts.remote_run_batch1 as b1_mod

    called: list[str] = []
    monkeypatch.setattr(b1_mod, "run_batch1_task", lambda task_name, **_kw: called.append(task_name) or {})

    task_dir = tmp_path / "a2_no_rms"
    out_json = task_dir / "results_summary.json"
    b1_mod._save_json(out_json, {"schema_version": "1.0", "paradigms": {"psd_bf16": {"metrics": {}}}})

    rc_valid = b1_mod.main(
        ["--mode", "task", "--task", "a2_no_rms", "--out-dir", str(tmp_path), "--resume", "--device", "cpu"]
    )
    assert rc_valid == 0
    assert called == [], "Valid results_summary.json should be skipped on --mode task --resume"

    # Truncated/corrupt JSON must NOT be skipped
    out_json.write_text('{"schema_version": "1.0", "paradigms": {', encoding="utf-8")
    rc_corrupt = b1_mod.main(
        ["--mode", "task", "--task", "a2_no_rms", "--out-dir", str(tmp_path), "--resume", "--device", "cpu"]
    )
    assert rc_corrupt == 0
    assert called == ["a2_no_rms"], "Truncated results_summary.json must be re-run on --mode task --resume"
