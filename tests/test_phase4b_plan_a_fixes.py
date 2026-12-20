"""Unit tests for Phase 4B Plan-A surgical fixes (P0-1, P1-1, P1-2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset
from ptrslot.benchmarks.runner import AblationSuiteConfig, load_config_yaml
from ptrslot.core.ar_qat import _is_better_ar_valid, train_ar_gbnf_qat_w4a16
from ptrslot.core.losses import topk_reverse_kl
from ptrslot.core.schema import CausalPromptEncoder
from ptrslot.core.trainer import PSDTrainConfig, PSDTrainer
from ptrslot.eval.calibration import fit_binary_temperature, fit_categorical_temperature
from tests.conftest import SyntheticByteTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=320,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def test_fix1_topk_reverse_kl_temperature_smoothing_sharp_logits() -> None:
    """P0-1: Temperature-smoothed topk_reverse_kl (T=2.0) is smooth, finite, and zero at identity."""
    t_sharp = torch.tensor([[18.0, -5.0, -6.0, -7.0, -8.0, -9.0]], dtype=torch.float32)
    s_near = torch.tensor([[12.0, 2.0, -1.0, -4.0, -5.0, -6.0]], dtype=torch.float32, requires_grad=True)

    loss_t1 = topk_reverse_kl(s_near, t_sharp, k=6, temperature=1.0)
    loss_t2 = topk_reverse_kl(s_near, t_sharp, k=6, temperature=2.0)
    assert torch.isfinite(loss_t1) and float(loss_t1.detach()) > 0.0
    assert torch.isfinite(loss_t2) and float(loss_t2.detach()) > 0.0
    assert abs(float(loss_t2.detach()) - float(loss_t1.detach())) > 1e-3

    # Identity logits -> exact 0.0 at any temperature
    assert float(topk_reverse_kl(t_sharp, t_sharp, k=6, temperature=2.0)) == pytest.approx(0.0, abs=1e-6)

    # Smooth finite gradients under T=2.0 on extreme Dirac-like teacher logits
    loss_t2.backward()
    assert s_near.grad is not None
    assert torch.isfinite(s_near.grad).all()


def test_fix1_ar_valid_tie_break_and_ptq_floor_helper() -> None:
    """P0-1: Near-ties in seq_exact (<= 0.005) break by lower loss_ar; strict PTQ floor blocks regression."""
    ptq = {"seq_exact": 0.800, "loss_ar": 0.120, "tok_acc": 0.92}

    # Worse than PTQ floor -> rejected even with lower loss
    regressed = {"seq_exact": 0.790, "loss_ar": 0.050, "tok_acc": 0.91}
    assert not _is_better_ar_valid(regressed, ptq, tie_eps=0.005, strict_floor_seq_exact=ptq["seq_exact"])

    # Tiny +0.002 seq_exact gain with much worse loss_ar (overfitted Dirac teacher) -> rejected
    overfit_tie = {"seq_exact": 0.802, "loss_ar": 0.350, "tok_acc": 0.92}
    assert not _is_better_ar_valid(overfit_tie, ptq, tie_eps=0.005)

    # Same seq_exact with lower loss_ar -> accepted
    cleaner_tie = {"seq_exact": 0.800, "loss_ar": 0.090, "tok_acc": 0.93}
    assert _is_better_ar_valid(cleaner_tie, ptq, tie_eps=0.005, strict_floor_seq_exact=ptq["seq_exact"])

    # Clear improvement > 0.005 -> accepted
    clear_win = {"seq_exact": 0.820, "loss_ar": 0.130, "tok_acc": 0.94}
    assert _is_better_ar_valid(clear_win, ptq, tie_eps=0.005, strict_floor_seq_exact=ptq["seq_exact"])


def test_fix1_stage3c_ptq_floor_and_mid_epoch_checkpoint_psd_and_ar() -> None:
    """P0-1: Both PSD Stage-3C and AR QAT evaluate mid-epoch (0.5 ep) and never regress below ptq_valid."""
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    enc = CausalPromptEncoder(tok)
    ds = build_near_neighbor_mcp_dataset(n_train=12, n_valid=6, n_test=4, catalog_size=6, seed=42)
    base = _make_tiny_qwen3()

    # Deliberately huge LR to force QAT regression during the epoch -> PTQ valid floor must rescue it!
    cfg = PSDTrainConfig(
        epochs_3a=1,
        epochs_3b=1,
        epochs_3c=1,
        lr_3c_backbone=5e-2,
        lr_3c_heads=5e-2,
        opd_temperature=2.0,
        batch_size=2,
        qat_batch_size=2,
        grad_accum=2,
        counterfactual_ratio=0.0,
        use_amp=False,
        margin_mode="boundary",
    )

    trainer = PSDTrainer(cfg, enc, pad_id=int(tok.pad_token_id or 0), device=torch.device("cpu"))
    heads = trainer.build_heads(hidden_size=48, num_routes=3, num_actions=10)
    _, _, s3c = trainer.run_stage_3c_qat(base, heads, ds["train"], ds["valid"])

    assert s3c["opd_temperature"] == pytest.approx(2.0)
    assert s3c["qat_valid_score"] >= s3c["ptq_valid_score"] - 1e-6
    assert any(h["epoch"] == 0.5 for h in s3c["history"]), f"Expected mid-epoch 0.5 eval in {s3c['history']}"
    assert any(h["epoch"] == 1 for h in s3c["history"])
    assert "selected_checkpoint" in s3c and "fell_back_to_ptq_valid" in s3c

    # AR QAT with epochs_3c=1 and huge LR -> mid-epoch check runs and qat_valid.seq_exact >= ptq_valid.seq_exact
    _, ar_stats = train_ar_gbnf_qat_w4a16(
        base,
        tok,
        ds["train"],
        ds["valid"],
        benchmark="bfcl_mcp",
        train_cfg=cfg,
        device=torch.device("cpu"),
        qat_mode="standard",
    )
    assert ar_stats["opd_temperature"] == pytest.approx(2.0)
    assert ar_stats["qat_valid"]["seq_exact"] >= ar_stats["ptq_valid"]["seq_exact"] - 1e-6
    assert any(h["epoch"] == 0.5 for h in ar_stats["history"]), (
        f"Expected mid-epoch 0.5 eval in {ar_stats['history']}"
    )
    assert any(h["epoch"] == 1 for h in ar_stats["history"])
    assert "selected_checkpoint" in ar_stats and "fell_back_to_ptq_valid" in ar_stats


def test_fix1_and_fix2_yaml_configs_unified_boundary_and_03b_qat_budget() -> None:
    """P0-1 & P1-1: All 5+1 0.3B/ablation YAMLs use margin_mode=boundary; 0.3B QAT uses ep=1, lr=5e-6."""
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
            expected_mm = "boundary" if c.train.use_margin else "none"
            assert c.train.margin_mode == expected_mm, f"{rel}: {c.train.margin_mode} != {expected_mm}"

    for rel in (
        "configs/scales/mnn_pocket_03b_mcp.yaml",
        "configs/scales/mnn_pocket_03b_gui.yaml",
        "configs/ablations/a3_kl_qat.yaml",
    ):
        loaded = load_config_yaml(REPO_ROOT / rel)
        cfgs = loaded.resolve_variants() if isinstance(loaded, AblationSuiteConfig) else [loaded]
        for c in cfgs:
            assert c.train.epochs_3c == 1, f"{rel}: epochs_3c={c.train.epochs_3c}"
            assert c.train.lr_3c_backbone == pytest.approx(5e-6), f"{rel}: lr={c.train.lr_3c_backbone}"

    # Verify 4B & BFCL official configs remain untouched
    cfg_4b_mcp = load_config_yaml(REPO_ROOT / "configs/scales/qwen3_4b_mcp.yaml")
    assert cfg_4b_mcp.train.lr_3c_backbone == pytest.approx(1.5e-5)
    cfg_bfcl_03b = load_config_yaml(REPO_ROOT / "configs/official_bfcl/mnn_pocket_03b_bfcl_official.yaml")
    assert cfg_bfcl_03b.train.epochs_3c == 2


def test_fix3_calibration_t_min_floor_and_100pct_valid_no_sharpening() -> None:
    """P1-2: calibration enforces t_min >= 0.5 even on explicit override, and T >= 1.0 at 100% valid acc."""
    # Even if caller explicitly passes t_min=0.05 on underconfident non-perfect logits, floor is >= 0.5
    z_cat = np.array([[0.15, 0.05, 0.0], [0.0, 0.15, 0.05], [0.05, 0.15, 0.0]] * 20, dtype=np.float64)
    y_cat = [0, 1, 2] * 20  # 66.7% accuracy (not 100%)
    t_cat = fit_categorical_temperature(z_cat, y_cat, t_min=0.05)
    assert t_cat >= 0.5

    z_bin = [np.array([0.1, -0.1, 0.1, -0.1], dtype=np.float64)] * 20
    y_bin = [np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)] * 20  # 50% accuracy
    t_bin = fit_binary_temperature(z_bin, y_bin, t_min=0.05)
    assert t_bin >= 0.5

    # 100% valid accuracy -> MUST skip sharpening (T >= 1.0) so ECE never degrades!
    z_cat_perfect = np.array([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]] * 30, dtype=np.float64)
    y_cat_perfect = [0, 1, 2] * 30
    t_cat_perf = fit_categorical_temperature(z_cat_perfect, y_cat_perfect)
    assert t_cat_perf >= 1.0

    z_bin_perfect = [np.array([1.5, -1.5, 2.0, -2.0], dtype=np.float64)] * 30
    y_bin_perfect = [np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float64)] * 30
    t_bin_perf = fit_binary_temperature(z_bin_perfect, y_bin_perfect)
    assert t_bin_perf >= 1.0
