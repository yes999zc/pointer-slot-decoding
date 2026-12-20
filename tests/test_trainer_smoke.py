"""End-to-end CPU smoke test for Stage 3A -> 3B -> LoRA merge -> 3C W4A16 Self-OPD QAT."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pytest
import torch

from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.losses import (
    binary_bce_sum,
    binary_kl_sum,
    categorical_kl,
    multi_positive_contrastive_loss,
    topk_reverse_kl,
)
from ptrslot.core.quantization import W4A16STEEmbedding, W4A16STELinear
from ptrslot.core.schema import Candidate, CatalogSample, CausalPromptEncoder
from ptrslot.core.trainer import (
    PSDTrainConfig,
    PSDTrainer,
    apply_counterfactual_augmentation,
)
from tests.conftest import make_tiny_qwen3


def test_losses_forward_reverse_and_contrastive() -> None:
    t_z = torch.tensor([2.0, -1.5, 0.5, -2.0])
    s_z = torch.tensor([1.0, 0.2, -0.5, -1.0], requires_grad=True)
    y = torch.tensor([0.0, 0.0, 1.0, 0.0])

    bce = binary_bce_sum(s_z, y)
    kl_fwd = binary_kl_sum(t_z, s_z, mode="forward")
    kl_rev = binary_kl_sum(t_z, s_z, mode="reverse")
    cat_fwd = categorical_kl(t_z, s_z, mode="forward")
    cat_rev = categorical_kl(t_z, s_z, mode="reverse")
    con = multi_positive_contrastive_loss(s_z, y)

    for val in (bce, kl_fwd, kl_rev, cat_fwd, cat_rev, con):
        assert torch.isfinite(val) and float(val.item()) > 0.0
    # Zero KL when distributions match identically
    assert float(binary_kl_sum(t_z, t_z, mode="forward").item()) == pytest.approx(0.0, abs=1e-6)
    assert float(binary_kl_sum(t_z, t_z, mode="reverse").item()) == pytest.approx(0.0, abs=1e-6)
    assert float(categorical_kl(t_z, t_z, mode="reverse").item()) == pytest.approx(0.0, abs=1e-6)
    # Forward vs reverse KL differ on asymmetric distributions
    assert not torch.isclose(kl_fwd, kl_rev, atol=1e-4)
    assert not torch.isclose(cat_fwd, cat_rev, atol=1e-4)

    # Top-K reverse KL equals full reverse KL when k >= vocab_size
    s_ar = torch.randn(4, 12, requires_grad=True)
    t_ar = torch.randn(4, 12)
    rkl_full = topk_reverse_kl(s_ar, t_ar, k=12)
    assert float(rkl_full.item()) == pytest.approx(float(categorical_kl(t_ar, s_ar, mode="reverse").item()), rel=1e-5)
    (bce + kl_fwd + kl_rev + cat_fwd + cat_rev + con + rkl_full).backward()
    assert s_z.grad is not None and torch.isfinite(s_z.grad).all()
    assert s_ar.grad is not None and torch.isfinite(s_ar.grad).all()


def _build_synthetic_samples(n: int = 8) -> list[CatalogSample]:
    samples: list[CatalogSample] = []
    for i in range(n):
        cands = [
            Candidate(slot_id=0, item_id=f"svc_alpha_{i}", text="Alpha service control", group_id="g0"),
            Candidate(slot_id=1, item_id=f"svc_beta_{i}", text="Beta service query", group_id="g1"),
            Candidate(slot_id=2, item_id=f"svc_gamma_{i}", text="Gamma archive tool", group_id="g2"),
        ]
        if i % 3 == 0:
            # Abstain / NONE sample
            samples.append(
                CatalogSample(
                    sample_id=f"s_{i}",
                    candidates=cands,
                    query=f"Run nonexistent delta service {i}",
                    target_slots=[],
                    route_idx=1,
                    action_idx=2,
                    stage2_segments=[],
                )
            )
        else:
            tgt = i % 2
            verb = "run" if tgt == 0 else "query"
            samples.append(
                CatalogSample(
                    sample_id=f"s_{i}",
                    candidates=cands,
                    query=f"Execute {verb} on target {tgt} case {i}",
                    target_slots=[tgt],
                    route_idx=0,
                    action_idx=tgt,
                    stage2_segments=[(f"\n<s2>ex:#{tgt:02d}=", False), (verb, True)],
                )
            )
    return samples


def test_config_yaml_roundtrip_and_counterfactual_augmentation(tmp_path: Path) -> None:
    cfg = PSDTrainConfig(
        proj_dim=32,
        bottleneck=12,
        lora_r=4,
        lora_alpha=8,
        causal_order="route_first",
        counterfactual_ratio=0.5,
        freeze_stage1_in_3c=True,
    )
    yml = tmp_path / "psd_cfg.yaml"
    cfg.to_yaml(yml)
    loaded = PSDTrainConfig.from_yaml(yml)
    assert loaded == cfg

    samples = _build_synthetic_samples(6)  # 4 positives, 2 abstains
    aug = apply_counterfactual_augmentation(samples, ratio=0.5, rng=random.Random(0), abstain_route_idx=1, abstain_action_idx=2)
    cf_only = [s for s in aug if s.is_counterfactual]
    assert len(cf_only) == 2
    by_id = {s.sample_id: s for s in samples}
    for cf in cf_only:
        parent = by_id[cf.metadata["counterfactual_of"]]
        parent_tgt_ids = {parent.candidates[t].item_id for t in parent.target_slots}
        assert cf.target_slots == []
        assert cf.route_idx == 1
        assert cf.stage2_segments == []
        # Default preserve_catalog_size=True backfills from same-split pool to eliminate length shortcuts
        assert len(cf.candidates) == len(parent.candidates)
        assert parent_tgt_ids.isdisjoint({c.item_id for c in cf.candidates})

    aug_no_pad = apply_counterfactual_augmentation(
        samples, ratio=0.5, rng=random.Random(0), abstain_route_idx=1, abstain_action_idx=2, preserve_catalog_size=False
    )
    for cf in [s for s in aug_no_pad if s.is_counterfactual]:
        assert len(cf.candidates) == 2


def test_full_three_stage_trainer_smoke_cpu(qwen_tokenizer) -> None:
    torch.manual_seed(42)
    train_samples = _build_synthetic_samples(6)
    valid_samples = _build_synthetic_samples(3)

    cfg = PSDTrainConfig(
        proj_dim=32,
        bottleneck=16,
        dropout=0.0,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        dynamic_shuffle=True,
        counterfactual_ratio=0.25,
        abstain_route_idx=1,
        abstain_action_idx=2,
        epochs_3a=2,
        epochs_3b=1,
        epochs_3c=1,
        lr_3a_lora=5e-3,
        lr_3a_heads=5e-3,
        lr_3b_lora=2e-3,
        lr_3b_heads=2e-3,
        lr_3c_backbone=5e-4,
        lr_3c_heads=5e-4,
        lambda_contrast=0.15,
        lambda_ar=0.25,
        lambda_kl=0.5,
        opd_topk=16,
        freeze_stage1_in_3c=True,
        quant_bits=4,
        quant_group_size=64,
        quantize_embed=True,
        batch_size=3,
        qat_batch_size=3,
        grad_accum=1,
        use_amp=False,
    )

    encoder = PSDTrainer.build_encoder(cfg, qwen_tokenizer)
    base_model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=128)
    trainer = PSDTrainer(cfg, encoder, pad_id=qwen_tokenizer.pad_token_id, device="cpu")
    heads = trainer.build_heads(hidden_size=128, num_routes=3, num_actions=3)
    result = trainer.fit_full_pipeline(base_model, heads, train_samples, valid_samples)

    # Check Stage 3A finite loss and loss reduction across epochs
    hist_3a = result.metrics["stage_3a"]["history"]
    assert len(hist_3a) == 2
    assert math.isfinite(hist_3a[0]["train_loss"]) and math.isfinite(hist_3a[1]["train_loss"])
    assert hist_3a[1]["train_loss"] < hist_3a[0]["train_loss"]

    # Check Stage 3B & 3C finite metrics
    assert math.isfinite(result.metrics["stage_3b"]["history"][0]["train_loss"])
    assert math.isfinite(result.metrics["stage_3c"]["history"][0]["train_loss"])
    assert result.metrics["stage_3c"]["wrapped_modules"] == 16
    assert result.metrics["stage_3c"]["unwrapped_modules"] == 16

    # Because freeze_stage1_in_3c=True, QAT heads must equal fused heads bit-for-bit,
    # while QAT backbone weights MUST have been updated from fused backbone.
    for k, v in result.fused_heads.state_dict().items():
        assert torch.allclose(v, result.qat_heads.state_dict()[k], atol=0.0)
    backbone_changed = any(
        not torch.allclose(v.float(), result.qat_model.state_dict()[k].float(), atol=1e-7)
        for k, v in result.fused_model.state_dict().items()
    )
    assert backbone_changed, "Expected Stage 3C QAT to update backbone weights"

    # Verify QAT model has zero lingering STE wrapper modules
    for mod in result.qat_model.modules():
        assert not isinstance(mod, (W4A16STELinear, W4A16STEEmbedding))


def test_trainer_config_validation_and_ablation_modes(qwen_tokenizer) -> None:
    torch.manual_seed(99)
    cfg = PSDTrainConfig(
        proj_dim=24,
        bottleneck=12,
        dropout=0.0,
        use_margin=False,
        use_weighted_hidden=False,
        causal_order="route_first",
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        epochs_3a=1,
        epochs_3b=1,
        epochs_3c=1,
        lambda_kl=0.0,
        freeze_stage1_in_3c=False,
        batch_size=3,
        qat_batch_size=3,
        use_amp=False,
    )
    # Mismatched encoder causal_order raises ValueError
    wrong_enc = CausalPromptEncoder(qwen_tokenizer, causal_order="entity_first")
    with pytest.raises(ValueError, match="causal_order"):
        PSDTrainer(cfg, wrong_enc, pad_id=qwen_tokenizer.pad_token_id, device="cpu")

    enc = PSDTrainer.build_encoder(cfg, qwen_tokenizer)
    trainer = PSDTrainer(cfg, enc, pad_id=qwen_tokenizer.pad_token_id, device="cpu")

    # Mismatched heads raise ValueError
    wrong_heads = DualExternalHeads(hidden_size=128, num_routes=3, num_actions=3, proj_dim=24, bottleneck=12, dropout=0.0, use_margin=True)
    with pytest.raises(ValueError, match="use_margin"):
        trainer.run_stage_3a(
            trainer.attach_single_lora(make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=128)),
            wrong_heads,
            _build_synthetic_samples(3),
            _build_synthetic_samples(2),
        )

    # Auto-built heads via heads=None run route_first + lambda_kl=0.0 + unfrozen 3C cleanly
    res = trainer.fit_full_pipeline(
        make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=128),
        heads=None,
        train_samples=_build_synthetic_samples(3),
        valid_samples=_build_synthetic_samples(2),
        num_routes=3,
        num_actions=3,
    )
    assert res.qat_heads.use_margin is False
    assert res.qat_heads.use_weighted_hidden is False
    heads_changed = any(
        not torch.allclose(v, res.qat_heads.state_dict()[k], atol=1e-7)
        for k, v in res.fused_heads.state_dict().items()
    )
    assert heads_changed, "Expected Stage 3C with freeze_stage1_in_3c=False to update heads"
