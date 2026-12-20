"""Config validation & tiny-model end-to-end 3-paradigm smoke tests for Phase 2A."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from ptrslot.benchmarks.baselines import prepare_w4a16_eval_model
from ptrslot.benchmarks.runner import (
    RESULTS_SCHEMA_VERSION,
    AblationSuiteConfig,
    DatasetConfig,
    EvalConfig,
    ExperimentConfig,
    load_benchmark_splits,
    load_config_yaml,
    run_experiment,
)
from ptrslot.benchmarks.runner import main as runner_main
from ptrslot.core.quantization import W4A16STEEmbedding, W4A16STELinear
from ptrslot.core.trainer import PSDTrainConfig
from tests.conftest import make_tiny_qwen3

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"


def test_all_yaml_configs_load_and_validate_cleanly() -> None:
    scale_files = sorted((CONFIGS_DIR / "scales").glob("*.yaml"))
    ablation_files = sorted((CONFIGS_DIR / "ablations").glob("*.yaml"))

    expected_scales = {
        "mnn_pocket_03b_mcp.yaml",
        "mnn_pocket_03b_gui.yaml",
        "qwen3_4b_mcp.yaml",
        "qwen3_4b_gui.yaml",
        "qwen3_8b_mcp.yaml",
        "qwen3_8b_gui.yaml",
    }
    expected_ablations = {
        "a1_paradigm.yaml",
        "a2_causal_margin.yaml",
        "a3_kl_qat.yaml",
        "a4_cf_permutation.yaml",
    }
    assert {p.name for p in scale_files} == expected_scales
    assert {p.name for p in ablation_files} == expected_ablations

    for yml in scale_files:
        cfg = load_config_yaml(yml)
        assert isinstance(cfg, ExperimentConfig)
        assert isinstance(cfg.train, PSDTrainConfig)
        assert set(cfg.paradigms) == {"ar_gbnf", "pointer_only", "psd"}
        assert set(cfg.precision_variants) == {"bf16", "ptq_w4a16", "qat_w4a16"}
        assert runner_main(["--config", str(yml), "--validate-only"]) == 0

    axes_seen = set()
    for yml in ablation_files:
        suite = load_config_yaml(yml)
        assert isinstance(suite, AblationSuiteConfig)
        axes_seen.add(suite.ablation_axis)
        resolved = suite.resolve_variants()
        assert len(resolved) >= 4
        for vcfg in resolved:
            assert isinstance(vcfg, ExperimentConfig)
            assert isinstance(vcfg.train, PSDTrainConfig)
        assert runner_main(["--config", str(yml), "--validate-only"]) == 0

    assert axes_seen == {"A1", "A2", "A3", "A4"}

    # Verify specific ablation toggles are covered in A2, A3, A4
    a2 = load_config_yaml(CONFIGS_DIR / "ablations" / "a2_causal_margin.yaml")
    assert isinstance(a2, AblationSuiteConfig)
    a2_vars = a2.resolve_variants()
    assert {"entity_first", "route_first"} == {v.train.causal_order for v in a2_vars}
    assert {True, False} == {v.train.use_margin for v in a2_vars}
    assert {True, False} == {v.train.use_rms_norm for v in a2_vars}

    a3 = load_config_yaml(CONFIGS_DIR / "ablations" / "a3_kl_qat.yaml")
    assert isinstance(a3, AblationSuiteConfig)
    a3_vars = a3.resolve_variants()
    assert {0.5, 0.0} == {v.train.lambda_kl for v in a3_vars}
    assert {True, False} == {v.train.freeze_stage1_in_3c for v in a3_vars}

    a4 = load_config_yaml(CONFIGS_DIR / "ablations" / "a4_cf_permutation.yaml")
    assert isinstance(a4, AblationSuiteConfig)
    a4_vars = a4.resolve_variants()
    assert {0.25, 0.0} == {v.train.counterfactual_ratio for v in a4_vars}
    assert {True, False} == {v.train.dynamic_shuffle for v in a4_vars}


@pytest.mark.parametrize("benchmark", ["bfcl_mcp", "gui_control"])
def test_end_to_end_3stage_and_3paradigm_smoke_cpu(
    benchmark: str,
    qwen_tokenizer,
    tmp_path: Path,
) -> None:
    torch.manual_seed(42)
    out_json = tmp_path / f"{benchmark}_results_summary.json"

    cfg = ExperimentConfig(
        experiment_name=f"smoke_{benchmark}",
        benchmark=benchmark,  # type: ignore[arg-type]
        model_name_or_path="synthetic_tiny_qwen3",
        scale_tag="tiny_smoke",
        paradigms=("ar_gbnf", "pointer_only", "psd"),
        precision_variants=("bf16", "ptq_w4a16", "qat_w4a16"),
        dataset=DatasetConfig(
            source="synthetic_stress",
            n_train=8,
            n_valid=4,
            n_test=8,
            catalog_size=8,
            counterfactual_ratio=0.25,
            seed=42,
        ),
        train=PSDTrainConfig(
            proj_dim=24,
            bottleneck=12,
            dropout=0.0,
            lora_r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            dynamic_shuffle=True,
            counterfactual_ratio=0.25,
            abstain_route_idx=1,
            abstain_action_idx=0,
            epochs_3a=1,
            epochs_3b=1,
            epochs_3c=1,
            lr_3a_lora=3e-3,
            lr_3a_heads=5e-3,
            lr_3b_lora=1e-3,
            lr_3b_heads=2e-3,
            lr_3c_backbone=5e-4,
            lr_3c_heads=5e-4,
            opd_topk=16,
            freeze_stage1_in_3c=False,
            quant_bits=4,
            quant_group_size=64,
            quantize_embed=True,
            batch_size=4,
            qat_batch_size=4,
            grad_accum=1,
            use_amp=False,
        ),
        eval=EvalConfig(
            permutation_seeds=(101, 202, 303),
            run_permutation=True,
            permutation_max_samples=3,
            run_latency=True,
            latency_samples=2,
            fit_calibration=True,
            fit_policy=True,
            max_stage2_steps=10,
            max_ar_id_steps=12,
        ),
    )

    model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=64)
    summary = run_experiment(
        cfg,
        model=model,
        tokenizer=qwen_tokenizer,
        out_path=out_json,
        device="cpu",
        run_training=True,
    )

    assert out_json.exists()
    reloaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert reloaded["schema_version"] == RESULTS_SCHEMA_VERSION
    assert reloaded["benchmark"] == benchmark
    assert reloaded["leakage_audit"]["passed"] is True

    # Verify full Stage 3A -> 3B -> 3C executed with finite training losses
    for stage_key in ("stage_3a", "stage_3b", "stage_3c"):
        assert stage_key in reloaded["training_summary"]
        hist = reloaded["training_summary"][stage_key]["history"]
        assert len(hist) >= 1 and all(math.isfinite(h["train_loss"]) for h in hist)

    # Verify all 3 paradigms + fair AR BF16/PTQ/QAT + 3 PSD precision regimes emitted cleanly
    expected_keys = {
        "ar_gbnf",
        "ar_gbnf_ptq_w4a16",
        "ar_gbnf_qat_w4a16",
        "pointer_only",
        "psd_bf16",
        "psd_ptq_w4a16",
        "psd_qat_w4a16",
    }
    assert set(reloaded["paradigms"].keys()) == expected_keys
    assert reloaded["paradigms"]["ar_gbnf"]["eval_mode"] == "lora_finetuned_constrained"
    assert reloaded["paradigms"]["ar_gbnf_qat_w4a16"]["eval_mode"] == "full_param_self_opd_qat_constrained"

    # Pointer-only must explicitly mark arg_em=null / "N/A" and emit 0 Stage-2 tokens
    ptr_entry = reloaded["paradigms"]["pointer_only"]
    assert ptr_entry["arg_em"] is None
    assert ptr_entry["arg_em_display"] == "N/A"
    assert ptr_entry["mean_stage2_tokens"] == 0.0

    # AR+GBNF and PSD entries must have numeric arg_em, calibration, 3-seed permutation, and latency
    for key in expected_keys:
        entry = reloaded["paradigms"][key]
        assert "metrics" in entry
        assert "e2e_before_T1" in entry["calibration"]
        assert "e2e_after_valid_T" in entry["calibration"]
        assert entry["permutation"]["seeds"] == [101, 202, 303]
        assert entry["latency"]["cached_prefix_tokens"] > 0
        assert entry["latency"]["peak_rss_mb"] > 0.0
        if key != "pointer_only":
            assert entry["arg_em"] is not None
            assert isinstance(entry["arg_em"], (int, float))

    assert summary["schema_version"] == RESULTS_SCHEMA_VERSION


def test_a4_eval_split_invariance_and_no_double_cf_inflation() -> None:
    a4 = load_config_yaml(CONFIGS_DIR / "ablations" / "a4_cf_permutation.yaml")
    assert isinstance(a4, AblationSuiteConfig)
    variants = a4.resolve_variants()

    # Every A4 variant must evaluate on byte-identical valid & test splits with 25% CFs,
    # while train starts at 0 static CFs so PSDTrainer adds exact train.counterfactual_ratio.
    test_fingerprints = []
    valid_fingerprints = []
    for var in variants:
        assert var.dataset.counterfactual_ratio == 0.25
        assert var.dataset.train_counterfactual_ratio == 0.0
        small_ds_cfg = DatasetConfig(
            source="synthetic_stress",
            n_train=20,
            n_valid=16,
            n_test=20,
            catalog_size=16,
            counterfactual_ratio=var.dataset.counterfactual_ratio,
            train_counterfactual_ratio=var.dataset.train_counterfactual_ratio,
            seed=var.dataset.seed,
        )
        splits = load_benchmark_splits(var.benchmark, small_ds_cfg)
        assert sum(1 for s in splits["train"] if s.is_counterfactual) == 0
        assert sum(1 for s in splits["valid"] if s.is_counterfactual) == 4
        assert sum(1 for s in splits["test"] if s.is_counterfactual) == 5
        valid_fingerprints.append([(s.sample_id, s.query, s.target_slots, s.is_counterfactual) for s in splits["valid"]])
        test_fingerprints.append([(s.sample_id, s.query, s.target_slots, s.is_counterfactual) for s in splits["test"]])

    for fp in valid_fingerprints[1:]:
        assert fp == valid_fingerprints[0]
    for fp in test_fingerprints[1:]:
        assert fp == test_fingerprints[0]


def test_w4a16_eval_lm_head_matches_stage3c_as_linear_bit_for_bit() -> None:
    torch.manual_seed(7)
    base = make_tiny_qwen3(vocab_size=320, hidden_size=64)
    q_eval = prepare_w4a16_eval_model(base, bits=4, group_size=64, quantize_embed=True, device="cpu")

    assert isinstance(q_eval.model.embed_tokens, W4A16STEEmbedding)
    assert isinstance(q_eval.lm_head, W4A16STELinear)
    assert q_eval.lm_head.weight is q_eval.model.embed_tokens.weight

    x = torch.tensor([[1, 5, 9, 13]], dtype=torch.long)
    with torch.no_grad():
        h = q_eval.model(input_ids=x, use_cache=False).last_hidden_state
        logits_stage3c = q_eval.model.embed_tokens.as_linear(h)
        logits_eval = q_eval(input_ids=x, use_cache=False).logits
    assert torch.allclose(logits_eval, logits_stage3c, atol=1e-6), (
        f"Max diff between eval lm_head and Stage 3C as_linear: {(logits_eval - logits_stage3c).abs().max().item()}"
    )

