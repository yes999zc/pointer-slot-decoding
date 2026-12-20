"""Tests for MultiLabelPointerHead, CascadeGateMLP, DualExternalHeads, MLX parity, and PointerSelectionPolicy."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from ptrslot.backends.mlx_parity import MLX_AVAILABLE, verify_pytorch_mlx_head_parity
from ptrslot.core.heads import CascadeGateMLP, DualExternalHeads, MultiLabelPointerHead
from ptrslot.core.policy import (
    PointerSelectionPolicy,
    fit_pointer_selection_policy,
    select_pointer_slots,
)


def test_pointer_and_cascade_shapes_and_ablation_toggles() -> None:
    torch.manual_seed(42)
    d = 128
    k = 6

    ptr = MultiLabelPointerHead(hidden_size=d, proj_dim=32, use_rms_norm=True)
    h_dec = torch.randn(d)
    h_opts = torch.randn(k + 1, d)
    logits = ptr(h_dec, h_opts)
    assert logits.shape == (k + 1,)

    # Batched forward
    logits_b = ptr(torch.randn(3, d), torch.randn(3, k + 1, d))
    assert logits_b.shape == (3, k + 1)

    # All Ablation A2 feature combinations
    combos = [
        (True, True, True, d * 2 + 4),
        (False, True, True, d * 2 + 3),
        (False, False, True, d * 2),
        (True, True, False, d + 4),
        (False, False, False, d),
    ]
    h_rt = torch.randn(d)
    for use_margin, use_ptr_stats, use_weighted, expected_in_dim in combos:
        cas = CascadeGateMLP(
            hidden_size=d,
            num_routes=3,
            num_actions=8,
            bottleneck=16,
            dropout=0.0,
            use_margin=use_margin,
            use_ptr_stats=use_ptr_stats,
            use_weighted_hidden=use_weighted,
        )
        assert cas.in_dim == expected_in_dim
        rt_z, act_z = cas(h_rt, logits, h_opts, detach_ptr_stats=True)
        assert rt_z.shape == (3,)
        assert act_z.shape == (8,)

        # Edge cases: K=0 (NONE only) and K=1
        for k_edge in (0, 1):
            rt_e, act_e = cas(h_rt, torch.randn(k_edge + 1), torch.randn(k_edge + 1, d))
            assert rt_e.shape == (3,) and torch.isfinite(rt_e).all()
            assert act_e.shape == (8,) and torch.isfinite(act_e).all()


def test_dual_external_heads_safetensors_roundtrip_and_key_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    heads = DualExternalHeads(
        hidden_size=896,
        num_routes=3,
        num_actions=17,
        proj_dim=256,
        bottleneck=28,
        dropout=0.0,
        use_rms_norm=True,
    )
    report = heads.param_bytes_report()
    assert 1.8 < report["pointer_fp32_mb"] < 1.9
    assert 0.19 < report["cascade_fp32_mb"] < 0.22
    assert 2.0 < report["total_fp32_mb"] < 2.1

    h_dec = torch.randn(896)
    h_opts = torch.randn(10, 896)
    h_rt = torch.randn(896)
    heads.eval()
    p0 = heads.pointer(h_dec, h_opts)
    r0, a0 = heads.cascade(h_rt, p0, h_opts)

    # Save in vesta key style (cascade.fc_tool.*) and canonical style (cascade.fc_action.*)
    for style, expected_key in (("vesta", "cascade.fc_tool.weight"), ("canonical", "cascade.fc_action.weight")):
        out = tmp_path / f"heads_{style}.safetensors"
        heads.save_safetensors(out, key_style=style)
        with safe_open(str(out), framework="pt") as f:
            keys = set(f.keys())
            assert expected_key in keys
            assert "pointer.q.weight" in keys
            assert "cascade.fc_route.weight" in keys

        reloaded = DualExternalHeads.load_safetensors(out)
        p1 = reloaded.pointer(h_dec, h_opts)
        r1, a1 = reloaded.cascade(h_rt, p1, h_opts)
        assert torch.allclose(p0, p1, atol=0.0)
        assert torch.allclose(r0, r1, atol=0.0)
        assert torch.allclose(a0, a1, atol=0.0)

    # Ablated heads roundtrip preserves flags & shapes
    ablated = DualExternalHeads(
        hidden_size=64,
        num_routes=3,
        num_actions=5,
        proj_dim=16,
        bottleneck=12,
        dropout=0.0,
        use_margin=False,
        use_weighted_hidden=False,
    ).eval()
    abl_path = tmp_path / "heads_ablated.safetensors"
    ablated.save_safetensors(abl_path)
    abl_loaded = DualExternalHeads.load_safetensors(abl_path)
    assert abl_loaded.use_margin is False
    assert abl_loaded.use_weighted_hidden is False
    assert abl_loaded.cascade.in_dim == 64 + 3


@pytest.mark.skipif(not MLX_AVAILABLE, reason="mlx not installed")
def test_pytorch_mlx_heads_numerical_parity() -> None:
    torch.manual_seed(123)
    heads = DualExternalHeads(
        hidden_size=128,
        num_routes=3,
        num_actions=10,
        proj_dim=32,
        bottleneck=16,
        dropout=0.0,
        use_rms_norm=True,
    ).eval()
    res = verify_pytorch_mlx_head_parity(
        heads,
        h_decide=torch.randn(128),
        h_opts=torch.randn(8, 128),
        h_route=torch.randn(128),
        atol=1e-5,
    )
    assert res["passed"], f"MLX parity failed: {res}"
    assert res["max_abs_diff"] < 1e-5


def test_pointer_selection_policy_group_protection_and_valid_fit() -> None:
    # Group A has primary (0.95) and noisy sibling (0.60); Group B has valid target (0.72)
    probs = [0.95, 0.60, 0.72, 0.10]
    groups = ["grp_a", "grp_a", "grp_b", "grp_c"]

    pol_protect = PointerSelectionPolicy(probability_gap=0.15, protect_distinct_groups=True)
    # Within grp_a: 0.60 < 0.95 - 0.15 => trimmed; grp_b: 0.72 is top of grp_b => protected!
    assert select_pointer_slots(probs, tau=0.5, policy=pol_protect, slot_groups=groups) == [0, 2]

    pol_global = PointerSelectionPolicy(probability_gap=0.15, protect_distinct_groups=False)
    # Without group protection, 0.72 < 0.95 - 0.15 => trimmed too
    assert select_pointer_slots(probs, tau=0.5, policy=pol_global, slot_groups=groups) == [0]

    # Action cap & fill_floor
    pol_cap = PointerSelectionPolicy(max_slots={"pick_one": 1}, fill_floor=0.40)
    assert select_pointer_slots(probs, tau=0.5, action="pick_one", policy=pol_cap) == [0]
    assert select_pointer_slots([0.45, 0.20], tau=0.5, action="pick_one", policy=pol_cap) == [0]

    # Legacy vesta key compatibility
    legacy = PointerSelectionPolicy.from_dict(
        {"tool_tau_offset": {"act_x": 0.05}, "protect_distinct_room_groups": False}
    )
    assert legacy.action_tau_offset == {"act_x": 0.05}
    assert legacy.protect_distinct_groups is False

    # Valid-only policy fitting improves exact-match on noisy sibling valid records
    valid_records = [
        {"real_probs": [0.94, 0.62, 0.10], "target_slots": [0], "action": "exec", "slot_groups": ["g1", "g1", "g2"]}
        for _ in range(12)
    ] + [
        {"real_probs": [0.92, 0.74, 0.05], "target_slots": [0, 1], "action": "exec", "slot_groups": ["g1", "g2", "g3"]}
        for _ in range(8)
    ]
    diag = fit_pointer_selection_policy(valid_records, base_tau=0.5, min_action_count=5)
    assert diag["valid_slot_exact_after"] > diag["valid_slot_exact_before"]
    assert diag["valid_multi_slot_exact_after"] == 8
    assert diag["probability_gap"] > 0.0

    # Regression test: count_tau_deltas fitting must NEVER append duplicate entries for the same bucket
    large_catalog_records = []
    for _ in range(15):
        probs_lg = [0.05] * 35
        probs_lg[0] = 0.90
        probs_lg[1] = 0.55  # false positive at tau=0.50 and tau=0.52, eliminated at tau=0.56
        large_catalog_records.append(
            {"real_probs": probs_lg, "target_slots": [0], "action": "exec", "slot_groups": [f"g{j}" for j in range(35)]}
        )
    diag_lg = fit_pointer_selection_policy(
        large_catalog_records,
        base_tau=0.5,
        gap_grid=(0.0,),
        count_buckets=(30,),
        count_delta_grid=(0.0, 0.02, 0.04, 0.06),
        min_bucket_count=10,
        min_action_count=999,
    )
    bucket_ids = [b[0] for b in diag_lg["count_tau_deltas"]]
    assert len(bucket_ids) == len(set(bucket_ids)), f"Duplicate count buckets: {diag_lg['count_tau_deltas']}"
    assert diag_lg["count_tau_deltas"] == [[30, 0.06]]
    assert diag_lg["valid_slot_exact_after"] == 15


def _logits_from_probs(probs: list[float]) -> torch.Tensor:
    p = torch.tensor(probs, dtype=torch.float32)
    return torch.log(p / (1.0 - p))


def test_boundary_margin_parallel_vs_ambiguous_and_safetensors_roundtrip(tmp_path: Path) -> None:
    d = 16
    h_rt = torch.zeros(d)
    h_opts_3 = torch.zeros(4, d)

    cas_boundary = CascadeGateMLP(
        hidden_size=d,
        num_routes=3,
        num_actions=4,
        bottleneck=8,
        dropout=0.0,
        hit_tau=0.5,
        use_rms_norm=False,
        margin_mode="boundary",
    ).eval()
    cas_top12 = CascadeGateMLP(
        hidden_size=d,
        num_routes=3,
        num_actions=4,
        bottleneck=8,
        dropout=0.0,
        hit_tau=0.5,
        use_rms_norm=False,
        margin_mode="top1_top2",
    ).eval()

    # Parallel confident 2-tool call: [p_none=0.01, 0.99, 0.98, 0.02]
    # Feature layout: [h_rt (d), p_none (d), max_p (d+1), margin (d+2), hit_count (d+3), h_weighted (...)]
    logits_parallel = _logits_from_probs([0.01, 0.99, 0.98, 0.02])
    feat_b_par = cas_boundary.build_features(h_rt, logits_parallel, h_opts_3)
    feat_t_par = cas_top12.build_features(h_rt, logits_parallel, h_opts_3)
    assert float(feat_b_par[d + 2].item()) == pytest.approx(0.96, abs=1e-4)
    assert float(feat_t_par[d + 2].item()) == pytest.approx(0.01, abs=1e-4)

    # Ambiguous sub-threshold tie: [p_none=0.10, 0.45, 0.43, 0.05] -> fallback to top1 - top2 = 0.02
    logits_tie = _logits_from_probs([0.10, 0.45, 0.43, 0.05])
    feat_b_tie = cas_boundary.build_features(h_rt, logits_tie, h_opts_3)
    assert float(feat_b_tie[d + 2].item()) == pytest.approx(0.02, abs=1e-4)

    # All-hit edge case: [p_none=0.01, 0.95, 0.85] -> hits.min() = 0.85
    logits_all_hit = _logits_from_probs([0.01, 0.95, 0.85])
    feat_b_all = cas_boundary.build_features(h_rt, logits_all_hit, torch.zeros(3, d))
    assert float(feat_b_all[d + 2].item()) == pytest.approx(0.85, abs=1e-4)

    # Safetensors save/load roundtrip preserves margin_mode for all modes
    for mode, expected_use_margin in (("boundary", True), ("top1_top2", True), ("none", False)):
        heads = DualExternalHeads(
            hidden_size=d,
            num_routes=3,
            num_actions=4,
            proj_dim=8,
            bottleneck=8,
            dropout=0.0,
            margin_mode=mode,  # type: ignore[arg-type]
        ).eval()
        assert heads.margin_mode == mode
        assert heads.use_margin is expected_use_margin
        sf = tmp_path / f"heads_{mode}.safetensors"
        heads.save_safetensors(sf)
        with safe_open(str(sf), framework="pt") as f:
            assert (f.metadata() or {}).get("margin_mode") == mode
        reloaded = DualExternalHeads.load_safetensors(sf)
        assert reloaded.margin_mode == mode
        assert reloaded.cascade.margin_mode == mode
        assert reloaded.use_margin is expected_use_margin

    # Backward compatibility: legacy checkpoint without `margin_mode` metadata loads as `top1_top2`
    from safetensors.torch import save_file as save_sf

    legacy_heads = DualExternalHeads(
        hidden_size=d, num_routes=3, num_actions=4, proj_dim=8, bottleneck=8, dropout=0.0, margin_mode="top1_top2"
    ).eval()
    legacy_path = tmp_path / "heads_legacy_no_margin_mode.safetensors"
    tensors = {k: v.detach().cpu().float().contiguous() for k, v in legacy_heads.state_dict().items()}
    save_sf(
        tensors,
        str(legacy_path),
        metadata={
            "head_rms_norm": "true",
            "use_margin": "true",
            "use_ptr_stats": "true",
            "use_weighted_hidden": "true",
            "hit_tau": "0.5",
        },
    )
    loaded_legacy = DualExternalHeads.load_safetensors(legacy_path)
    assert loaded_legacy.use_margin is True
    assert loaded_legacy.margin_mode == "top1_top2"
    assert loaded_legacy.cascade.margin_mode == "top1_top2"
