"""Unit tests for the pure-MLX PSD runtime and 4-bit export utilities."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from ptrslot.backends.mlx_runtime import (
    MLX_CORE_AVAILABLE,
    MLXCandidate,
    MLXDualExternalHeads,
    MLXSelectionPolicy,
    PureIndexedTokenPool,
    _joint_pointer_confidence,
    build_pure_mcp_slot_grammar,
    json_balanced_complete_pure,
    parse_mcp_stage2_pure,
    select_pointer_slots_pure,
)
from ptrslot.benchmarks.bfcl_mcp import parse_mcp_stage2
from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.policy import PointerSelectionPolicy, select_pointer_slots
from ptrslot.core.schema import Candidate


def test_mlx_runtime_zero_torch_import_subprocess() -> None:
    """Importing ptrslot.backends.mlx_runtime must never import PyTorch."""
    repo_src = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(repo_src)!r}); "
        "import ptrslot.backends.mlx_runtime as m; "
        "assert sys.modules.get('torch') is None; "
        "assert hasattr(m, 'MLXPSDPredictor')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr: {res.stderr}"


def test_pure_balanced_json_grammar_and_close_guard() -> None:
    assert json_balanced_complete_pure('{"a":1,"b":"x}y"}')
    assert not json_balanced_complete_pure('{"a":1}trailing')
    assert not json_balanced_complete_pure('{"a":1')

    cand = MLXCandidate(
        slot_id=0,
        item_id="gcs.presign_url",
        text="Sign URL",
        group_id="gcs",
        metadata={"arg_types": {"bucket": "string", "ttl": "integer"}},
    )
    gram = build_pure_mcp_slot_grammar(cand, json_prefix="{")
    pool = PureIndexedTokenPool(
        [
            (1, "60"),
            (2, "}"),
            (3, "}}"),
            (4, "};"),
            (5, "abc"),
            (6, '"x"'),
        ]
    )
    # Inside integer field "ttl": only numeric tokens (and legal close) allowed
    allowed = gram.allowed_token_ids('"bucket":"b","ttl":', pool, eos_id=99)
    assert allowed is not None
    assert 1 in allowed
    assert 5 not in allowed
    assert 3 not in allowed

    # Outside regex field, fused overflow tokens like "}}" and "};" must be disallowed
    disallowed = gram.disallowed_token_ids('"bucket":"b"', pool, eos_id=99)
    assert disallowed is not None
    assert 3 in disallowed
    assert 4 in disallowed
    assert 2 not in disallowed

    assert gram.should_stop('"bucket":"b","ttl":60}')
    assert gram.allow_eos('"bucket":"b","ttl":60}')


def test_parse_mcp_stage2_pure_matches_canonical() -> None:
    cands = [
        Candidate(0, "gcs.presign_url", "desc", group_id="gcs"),
        Candidate(1, "sentry.notify_oncall", "desc", group_id="sentry"),
    ]
    raw = '\n<s2>mcp:#00={"bucket":"b;1","key":"k"};#01={"message":"hi;ok","team":"sre"}'
    pure = parse_mcp_stage2_pure(raw, cands)
    canon = parse_mcp_stage2(raw, cands)
    assert pure == canon
    assert pure["valid_syntax"] is True
    assert len(pure["calls"]) == 2

    # Hallucinated out-of-range slot
    bad = parse_mcp_stage2_pure('\n<s2>mcp:#99={"x":1}', cands)
    assert bad["hallucinated_ids"] == ["__invalid_slot_99"]


def test_select_pointer_slots_pure_matches_canonical() -> None:
    pol_dict = {
        "action_tau_offset": {"read": -0.05, "parallel": -0.05},
        "count_tau_deltas": [[30, 0.02]],
        "probability_gap": 0.05,
        "max_slots": {"read": 2},
        "fill_floor": 0.10,
        "protect_distinct_groups": True,
    }
    p_canon = PointerSelectionPolicy.from_dict(pol_dict)
    p_pure = MLXSelectionPolicy.from_dict(pol_dict)
    probs = np.array([0.82, 0.79, 0.70, 0.48, 0.91, 0.88], dtype=np.float64)
    groups = ["gcs", "gcs", "gcs", "s3", "sentry", "sentry"]

    for action in ("read", "parallel", "update"):
        got_canon = select_pointer_slots(probs, tau=0.5, action=action, policy=p_canon, slot_groups=groups)
        got_pure = select_pointer_slots_pure(probs, tau=0.5, action=action, policy=p_pure, slot_groups=groups)
        assert got_pure == got_canon


@pytest.mark.skipif(not MLX_CORE_AVAILABLE, reason="mlx not installed")
def test_mlx_dual_external_heads_numerical_parity(tmp_path: Path) -> None:
    import mlx.core as mx

    torch.manual_seed(7)
    heads = DualExternalHeads(
        hidden_size=64,
        num_routes=3,
        num_actions=9,
        proj_dim=32,
        bottleneck=16,
        dropout=0.0,
        margin_mode="boundary",
    ).eval()
    sf_path = tmp_path / "dual_heads.safetensors"
    heads.save_safetensors(sf_path, key_style="vesta")

    h_dec = torch.randn(64)
    h_opts = torch.randn(9, 64)
    h_rt = torch.randn(64)
    with torch.no_grad():
        pt_ptr = heads.pointer(h_dec, h_opts)
        pt_rt, pt_act = heads.cascade(h_rt, pt_ptr, h_opts, detach_ptr_stats=True)

    mlx_heads = MLXDualExternalHeads(sf_path)
    mx_ptr, mx_rt, mx_act = mlx_heads(
        mx.array(h_dec.numpy()),
        mx.array(h_opts.numpy()),
        mx.array(h_rt.numpy()),
    )

    assert float(np.max(np.abs(pt_ptr.numpy() - mx_ptr))) < 1e-5
    assert float(np.max(np.abs(pt_rt.numpy() - mx_rt))) < 1e-5
    assert float(np.max(np.abs(pt_act.numpy() - mx_act))) < 1e-5


def test_export_mlx_4bit_sha256_and_quant_meta(tmp_path: Path) -> None:
    repo_scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(repo_scripts))
    try:
        import export_mlx_4bit as exp
    finally:
        sys.path.pop(0)

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (tmp_path / "heads_meta.json").write_text(json.dumps({"dtype": "float32"}), encoding="utf-8")
    n = exp.write_sha256sums(tmp_path)
    assert n == 2
    checked, errs = exp.verify_sha256sums(tmp_path)
    assert checked == 2
    assert errs == []

    # Tampering must be detected
    (tmp_path / "config.json").write_text('{"tampered": true}', encoding="utf-8")
    _, errs2 = exp.verify_sha256sums(tmp_path)
    assert len(errs2) == 1

    qmeta = exp.build_quant_meta(
        src_quant_meta={"experiment_name": "mnn_pocket_03b_mcp", "max_abs_diff_vs_bf16_backbone": 0.0},
        packed_info={"total_tensors": 704, "packed_uint32_tensors": 197, "embed_tokens_quantized": True, "file_bytes": 170498294},
        heads_bytes=2041224,
        bits=4,
        group_size=64,
        mode="affine",
    )
    assert qmeta["eval_quantization_provenance"]["quantization_backend"] == "real_int4_mlx"
    assert qmeta["eval_quantization_provenance"]["is_real_int4_kernel"] is True
    assert qmeta["heads_quantized"] is False


def test_joint_pointer_confidence_exec_empty_and_escalate_and_stage2_modes() -> None:
    ptr_probs = np.array([0.85, 0.20, 0.90, 0.10], dtype=np.float32)

    # Empty exec ("exec", []) must return 0.0 even with high p_none & route_prob
    assert _joint_pointer_confidence(ptr_probs, [], 0.95, "exec") == 0.0
    assert (
        _joint_pointer_confidence(
            ptr_probs,
            [],
            0.95,
            "exec",
            stage2_logprobs=[-0.1, -0.2],
            stage2_confidence_mode="geom_mean",
        )
        == 0.0
    )

    # Abstain uses route_prob * p_none
    assert _joint_pointer_confidence(ptr_probs, [], 0.80, "abstain") == pytest.approx(0.80 * 0.85, abs=1e-6)

    # Escalate uses route_prob * max(p_none, 1.0 - max(ptr_probs[1:]))
    # Case A: p_none (0.85) > 1 - 0.90 (0.10)
    assert _joint_pointer_confidence(ptr_probs, [], 0.80, "escalate") == pytest.approx(0.80 * 0.85, abs=1e-6)
    # Case B: 1 - max(ptr_probs[1:]) (0.90) > p_none (0.30)
    ptr_low = np.array([0.30, 0.10, 0.05], dtype=np.float32)
    assert _joint_pointer_confidence(ptr_low, [], 0.80, "escalate") == pytest.approx(0.80 * 0.90, abs=1e-6)

    # Exec with selected slots + optional stage2_confidence_mode ("none", "geom_mean", "seq_prod")
    s1_exec = _joint_pointer_confidence(ptr_probs, [1], 0.80, "exec")
    assert s1_exec == pytest.approx(0.80 * 0.90, abs=1e-6)

    lps = [math.log(0.5), math.log(0.25)]
    assert _joint_pointer_confidence(
        ptr_probs, [1], 0.80, "exec", stage2_logprobs=lps, stage2_confidence_mode="none"
    ) == pytest.approx(s1_exec, abs=1e-6)
    assert _joint_pointer_confidence(
        ptr_probs, [1], 0.80, "exec", stage2_logprobs=lps, stage2_confidence_mode="seq_prod"
    ) == pytest.approx(s1_exec * (0.5 * 0.25), abs=1e-6)
    assert _joint_pointer_confidence(
        ptr_probs, [1], 0.80, "exec", stage2_logprobs=lps, stage2_confidence_mode="geom_mean"
    ) == pytest.approx(s1_exec * math.sqrt(0.5 * 0.25), abs=1e-6)

    with pytest.raises(ValueError, match="Unsupported stage2_confidence_mode"):
        _joint_pointer_confidence(
            ptr_probs,
            [1],
            0.80,
            "exec",
            stage2_logprobs=lps,
            stage2_confidence_mode="bad_mode",  # type: ignore[arg-type]
        )


def test_demo_mlx_4bit_cli_aliases_and_selection_policy_parity() -> None:
    import importlib.util

    demo_path = Path(__file__).resolve().parents[1] / "examples" / "demo_mlx_4bit.py"
    spec = importlib.util.spec_from_file_location("demo_mlx_4bit_mod", demo_path)
    assert spec is not None and spec.loader is not None
    demo = importlib.util.module_from_spec(spec)
    sys.modules["demo_mlx_4bit_mod"] = demo
    try:
        spec.loader.exec_module(demo)
    finally:
        sys.modules.pop("demo_mlx_4bit_mod", None)

    parser = demo._build_arg_parser()
    parsed_model = parser.parse_args(["--model-dir", "/tmp/mlx_bundle_a"])
    parsed_bundle = parser.parse_args(["--bundle-dir", "/tmp/mlx_bundle_b", "--bench-runs", "0"])
    assert parsed_model.model_dir == Path("/tmp/mlx_bundle_a")
    assert parsed_bundle.model_dir == Path("/tmp/mlx_bundle_b")
    assert parsed_bundle.bench_runs == 0

    policies = [
        {
            "action_tau_offset": {"read": -0.05, "parallel": -0.04},
            "count_tau_deltas": [[4, 0.03], [10, 0.10]],
            "probability_gap": 0.06,
            "max_slots": {"read": 2, "update": 1},
            "fill_floor": 0.15,
            "protect_distinct_groups": True,
        },
        {
            "tool_tau_offset": {"read": -0.02},
            "count_tau_deltas": [[3, 0.05]],
            "probability_gap": 0.08,
            "max_slots": {"parallel": 2},
            "fill_floor": 0.25,
            "protect_distinct_groups": False,
        },
        {
            "action_tau_offset": {"search": 0.05},
            "probability_gap": 0.05,
            "fill_floor": 0.20,
            "protect_distinct_room_groups": False,
        },
    ]
    prob_vectors = [
        np.array([0.84, 0.80, 0.71, 0.49, 0.92, 0.89], dtype=np.float64),
        np.array([0.30, 0.28, 0.12, 0.26, 0.19, 0.22], dtype=np.float64),
        np.array([0.08, 0.05, 0.09, 0.04, 0.03, 0.07], dtype=np.float64),
        np.array([0.51, 0.50, 0.49, 0.48, 0.47, 0.46], dtype=np.float64),
    ]
    groups = ["gcs", "gcs", "gcs", "s3", "sentry", "sentry"]

    stub = object.__new__(demo.StandaloneMLXPSD)
    stub.tau = 0.50

    for pol_dict in policies:
        stub.policy = dict(pol_dict)
        p_pure = MLXSelectionPolicy.from_dict(pol_dict)
        p_canon = PointerSelectionPolicy.from_dict(pol_dict)
        for probs in prob_vectors:
            for action in ("read", "parallel", "update", "search"):
                for grp_arg in (groups, []):
                    got_demo = stub._select_slots(probs, action, grp_arg)
                    got_pure = select_pointer_slots_pure(
                        probs,
                        tau=0.50,
                        action=action,
                        policy=p_pure,
                        slot_groups=grp_arg if grp_arg else None,
                    )
                    got_canon = select_pointer_slots(
                        probs,
                        tau=0.50,
                        action=action,
                        policy=p_canon,
                        slot_groups=grp_arg if grp_arg else None,
                    )
                    assert got_demo == got_pure == got_canon

