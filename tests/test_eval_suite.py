"""Tests for calibration, 3-seed permutation, leakage auditor, latency profiler, and Benchmark #1 importer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ptrslot.benchmarks.home_control_readonly import (
    assert_no_private_leak,
    build_benchmark1_summary,
)
from ptrslot.core.schema import Candidate, CatalogSample
from ptrslot.eval.calibration import (
    binary_nll,
    categorical_nll,
    confident_error_rate,
    coverage_at_error,
    evaluate_binary_calibration,
    evaluate_categorical_calibration,
    expected_calibration_error,
    fit_binary_temperature,
    fit_categorical_temperature,
)
from ptrslot.eval.latency import profile_cold_vs_warm_latency
from ptrslot.eval.leakage_audit import audit_split_leakage
from ptrslot.eval.permutation import evaluate_catalog_permutation


def test_calibration_temperature_scaling_and_selective_metrics() -> None:
    rng = np.random.default_rng(0)
    # Overconfident logits (scaled by 3x) -> optimal T > 1.0 should reduce NLL
    true_z = rng.normal(0.0, 1.5, size=(100, 3))
    probs = np.exp(true_z) / np.exp(true_z).sum(axis=-1, keepdims=True)
    labels = [int(rng.choice(3, p=p)) for p in probs]
    overconf_logits = true_z * 3.0

    t_cat = fit_categorical_temperature(overconf_logits, labels)
    assert t_cat > 1.5
    assert categorical_nll(overconf_logits, labels, temperature=t_cat) < categorical_nll(
        overconf_logits, labels, temperature=1.0
    )
    cat_rep = evaluate_categorical_calibration(overconf_logits, labels, temperature=t_cat)
    assert 0.0 <= cat_rep["ece"] <= 1.0
    assert 0.0 <= cat_rep["coverage_at_5pct_error_pct"] <= 100.0
    assert 0.0 <= cat_rep["coverage_at_3pct_error_pct"] <= 100.0

    # Binary temperature scaling
    bin_z = [rng.normal(0.0, 4.0, size=6) for _ in range(40)]
    bin_y = [(rng.uniform(size=6) < (1.0 / (1.0 + np.exp(-z / 2.5)))).astype(np.float64) for z in bin_z]
    t_bin = fit_binary_temperature(bin_z, bin_y)
    assert t_bin > 1.2
    z_flat = np.concatenate(bin_z)
    y_flat = np.concatenate(bin_y)
    assert binary_nll(z_flat, y_flat, temperature=t_bin) < binary_nll(z_flat, y_flat, temperature=1.0)

    # Exact coverage_at_error & confident_error_rate edge verification
    confs = np.array([0.99, 0.96, 0.92, 0.85, 0.60, 0.40])
    corrs = np.array([True, True, False, True, True, False])
    assert coverage_at_error(confs, corrs, max_error=0.05) == pytest.approx(2 / 6)
    assert coverage_at_error(confs, corrs, max_error=0.03) == pytest.approx(2 / 6)
    cer = confident_error_rate(confs, corrs, threshold=0.9)
    assert cer["n_high_conf"] == 3
    assert cer["n_high_conf_errors"] == 1
    assert cer["confident_error_rate_all"] == pytest.approx(1 / 6)
    assert expected_calibration_error(confs, corrs, num_bins=10) > 0.0
    bin_rep = evaluate_binary_calibration(confs, corrs)
    assert bin_rep["n_high_conf_09_errors"] == 1


def test_three_seed_permutation_evaluator() -> None:
    samples = [
        CatalogSample(
            sample_id=f"p_{i}",
            candidates=[
                Candidate(slot_id=j, item_id=f"item_{i}_{j}", text=f"Desc {j}")
                for j in range(5)
            ],
            query=f"Select item_{i}_2",
            target_slots=[2],
        )
        for i in range(10)
    ]

    # Order-invariant predictor selects by item_id -> 0% flip
    def invariant_pred(s: CatalogSample) -> list[str]:
        return [c.item_id for c in s.candidates if c.item_id.endswith("_2")]

    res_inv = evaluate_catalog_permutation(
        samples,
        invariant_pred,
        score_fn=lambda s, p: p == [s.candidates[t].item_id for t in s.target_slots],
    )
    assert res_inv["seeds"] == [101, 202, 303]
    assert res_inv["pairwise_flip_rate_pct"] == 0.0
    assert res_inv["any_flip_rate_pct"] == 0.0
    assert res_inv["baseline_acc_pct"] == 100.0

    # Position-biased predictor always picks slot 0 -> high flip rate
    res_bias = evaluate_catalog_permutation(samples, lambda s: [s.candidates[0].item_id])
    assert res_bias["pairwise_flip_rate_pct"] > 50.0
    assert res_bias["any_flip_rate_pct"] > 50.0


def test_leakage_auditor_clean_and_leaky(tmp_path: Path) -> None:
    train = [
        CatalogSample(
            sample_id="tr_1",
            candidates=[Candidate(0, "api.train.a", "Train API A"), Candidate(1, "api.train.b", "Train API B")],
            query="Create weekly sprint report for engineering",
            metadata={"template_id": "tpl_train_1"},
        )
    ]
    eval_clean = [
        CatalogSample(
            sample_id="ev_1",
            candidates=[Candidate(0, "api.eval.x", "Eval API X"), Candidate(1, "api.eval.y", "Eval API Y")],
            query="Archive quarterly billing invoices now",
            metadata={"template_id": "tpl_eval_1"},
        )
    ]
    out_json = tmp_path / "leakage_report.json"
    clean_rep = audit_split_leakage(train, eval_clean, out_json=out_json)
    assert clean_rep["passed"] is True
    assert out_json.exists()
    assert json.loads(out_json.read_text(encoding="utf-8"))["passed"] is True

    # Introduce item_id, template_id, and near-duplicate query leakage
    eval_leaky = [
        CatalogSample(
            sample_id="ev_bad",
            candidates=[Candidate(0, "api.train.a", "Leaked item")],
            query="Create weekly sprint report for engineering!",
            metadata={"template_id": "tpl_train_1"},
        )
    ]
    leaky_rep = audit_split_leakage(train, eval_leaky)
    assert leaky_rep["passed"] is False
    assert leaky_rep["checks"]["item_id_overlap_count"] == 1
    assert leaky_rep["checks"]["template_id_overlap_count"] == 1
    assert leaky_rep["checks"]["normalized_query_overlap_count"] == 1


def test_latency_profiler() -> None:
    samples = list(range(10))
    # Varying latencies to verify p50 vs p95 calculation
    prof = profile_cold_vs_warm_latency(
        samples,
        prefill_prefix_fn=lambda _s: ("kv_cache", 512),
        run_cold_fn=lambda i: {"stage1_ms": 60.0 + i * 5.0, "stage2_ms": 20.0 + i, "e2e_ms": 80.0 + i * 6.0},
        run_warm_fn=lambda i, _kv: {"stage1_ms": 20.0 + i * 2.0, "stage2_ms": 20.0 + i, "e2e_ms": 40.0 + i * 3.0},
        warmup_runs=1,
    )
    assert prof["cached_prefix_tokens"] == 512
    assert prof["cold_e2e_p95_ms"] > prof["cold_e2e_p50_ms"]
    assert prof["warm_e2e_p95_ms"] > prof["warm_e2e_p50_ms"]
    assert prof["warm_e2e_speedup"] > 1.5
    assert prof["peak_rss_mb"] > 0.0

    # Non-dict callbacks exercise real wall-clock measurement path
    wall_prof = profile_cold_vs_warm_latency(
        list(range(4)),
        prefill_prefix_fn=lambda _s: ("kv_cache", 128),
        run_cold_fn=lambda _s: sum(range(2000)),
        run_warm_fn=lambda _s, _kv: sum(range(500)),
        warmup_runs=1,
    )
    assert wall_prof["n_samples"] == 4
    assert wall_prof["cold_e2e_p50_ms"] >= 0.0
    assert wall_prof["warm_e2e_p50_ms"] >= 0.0
    assert wall_prof["prefix_prefill_ms"] >= 0.0


def test_benchmark1_readonly_importer_and_privacy_guard(tmp_path: Path) -> None:
    # 1. Verify committed baseline_summary.json exists, is provisional, and passes privacy guard
    repo_root = Path(__file__).resolve().parents[1]
    summary_path = repo_root / "experiments" / "benchmark1_home_control" / "baseline_summary.json"
    assert summary_path.exists()
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert_no_private_leak(data)
    assert data["round2_empirical_diagnosis"]["quantization_asymmetry"]["ar_mnn03b_4bit_free"]["entity_hallucination_pct"] == 10.0
    assert data["round2_empirical_diagnosis"]["quantization_asymmetry"]["pointer_mnn03b_4bit"]["target_entity_acc_pct"] == 96.7
    assert data["round2_empirical_diagnosis"]["near_neighbor_and_permutation_diagnosis"]["qwen3_06b_4bit_trie"]["near_neighbor_share_of_ha_err_pct"] == 84.6
    assert data["round3_eval120_10tool"]["variants"]["qat_4bit"]["e2e_decoder_fixed"]["pct"] == 98.33
    assert data["v3_commercial_eval500_17tool"]["version_tag"] == "v3.8_clean"
    assert data["v3_commercial_eval500_17tool"]["status"] == "provisional"

    # 2. Verify privacy guard rejects leaked personal paths and private entity IDs
    with pytest.raises(ValueError):
        assert_no_private_leak({"path": "/" + "Users/" + "alice/secret.json"})
    with pytest.raises(ValueError):
        assert_no_private_leak({"entity_id": "light." + "ke_ting_zhu_deng"})

    # 3. Verify single-command refresh workflow (--version-tag v3.10 --status final) on synthetic vesta root
    fake_vesta = tmp_path / "vesta_ro"
    (fake_vesta / "docs" / "reports").mkdir(parents=True)
    (fake_vesta / "build" / "v3_10" / "eval").mkdir(parents=True)
    (fake_vesta / "docs" / "reports" / "round2-mnn03b-kev-trie-2026-12-14.md").write_text("# R2\n", encoding="utf-8")
    (fake_vesta / "docs" / "reports" / "round3-colab-cuda-2026-12-14.md").write_text("# R3\n", encoding="utf-8")
    (fake_vesta / "build" / "v3_10" / "eval" / "v3_10_qat_4bit_eval500.json").write_text(
        json.dumps(
            {
                "schema_version": "v3",
                "model_dir": "/" + "Users/private_user/should_be_stripped",
                "disk_mb": 169.1,
                "torch_imported": False,
                "eval_500": {"total": 500, "correct": 496, "e2e_accuracy_pct": 99.2, "modules": {}},
                "failures": [{"user": "should_never_be_copied"}],
            }
        ),
        encoding="utf-8",
    )
    refreshed = build_benchmark1_summary(fake_vesta, version_tag="v3.10", status="final")
    assert refreshed["v3_commercial_eval500_17tool"]["version_tag"] == "v3.10"
    assert refreshed["v3_commercial_eval500_17tool"]["status"] == "final"
    assert refreshed["v3_commercial_eval500_17tool"]["variants"]["qat_4bit"]["eval_500"]["correct"] == 496
    assert "should_never_be_copied" not in json.dumps(refreshed)
    assert "private_user" not in json.dumps(refreshed)
