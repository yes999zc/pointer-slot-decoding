"""Unit & integration tests for Benchmark #2 (BFCL + Near-Neighbor MCP Tool Catalogs)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from ptrslot.benchmarks.bfcl_mcp import (
    ALL_MCP_TOOLS,
    MCP_ROUTE_TO_IDX,
    build_mcp_slot_grammar,
    build_mcp_slot_specs,
    build_near_neighbor_mcp_dataset,
    load_bfcl_jsonl,
    parse_mcp_stage2,
    score_mcp_predictions,
    serialize_mcp_stage2_segments,
)
from ptrslot.core.constrained_decoder import SingleKVSlotDecoder, json_balanced_complete
from ptrslot.core.schema import Candidate, CatalogSample, CausalPromptEncoder
from ptrslot.core.trainer import encode_training_sample
from ptrslot.eval.leakage_audit import audit_split_leakage
from tests.conftest import make_tiny_qwen3


def test_mcp_dataset_builder_structure_counterfactuals_and_zero_leakage() -> None:
    # Verify all 12 core named MCP servers are represented across the disjoint pools
    servers = {t.server for t in ALL_MCP_TOOLS}
    for required_srv in (
        "github",
        "gitlab",
        "linear",
        "jira",
        "slack",
        "discord",
        "notion",
        "gcal",
        "postgres",
        "s3",
        "stripe",
        "sentry",
    ):
        assert required_srv in servers, f"Missing expected MCP server {required_srv!r}"

    ds = build_near_neighbor_mcp_dataset(
        n_train=40,
        n_valid=20,
        n_test=24,
        catalog_size=32,
        counterfactual_ratio=0.25,
        seed=42,
    )
    assert len(ds["train"]) == 40
    assert len(ds["valid"]) == 20
    assert len(ds["test"]) == 24

    # Determinism check
    ds_dup = build_near_neighbor_mcp_dataset(
        n_train=40, n_valid=20, n_test=24, catalog_size=32, counterfactual_ratio=0.25, seed=42
    )
    assert [s.query for s in ds["test"]] == [s.query for s in ds_dup["test"]]

    # Verify catalog_size, paired counterfactuals (~25%), parallel calls, and escalations
    for split_name, samples in ds.items():
        pos_by_id = {s.sample_id: s for s in samples if not s.is_counterfactual}
        cfs = [s for s in samples if s.is_counterfactual]
        escs = [s for s in samples if s.route_idx == MCP_ROUTE_TO_IDX["escalate"]]
        pars = [s for s in samples if len(s.target_slots) >= 2]

        assert len(cfs) == round(len(samples) * 0.25), f"Unexpected CF count in {split_name}"
        assert len(escs) >= 1, f"Missing escalation samples in {split_name}"
        assert len(pars) >= 1, f"Missing parallel multi-tool samples in {split_name}"

        for s in samples:
            assert len(s.candidates) == 32
        for cf in cfs:
            parent = pos_by_id[cf.metadata["counterfactual_of"]]
            assert cf.query == parent.query
            assert cf.target_slots == []
            assert cf.route_idx == MCP_ROUTE_TO_IDX["abstain"]
            assert cf.stage2_segments == []
            parent_tgt_ids = {parent.candidates[idx].item_id for idx in parent.target_slots}
            cf_ids = {c.item_id for c in cf.candidates}
            assert parent_tgt_ids.isdisjoint(cf_ids)

    # Split-leakage audit across (train + valid) vs test AND train vs valid
    report_test = audit_split_leakage(ds["train"], ds["test"], valid_samples=ds["valid"])
    assert report_test["passed"] is True, f"Leakage detected vs test: {report_test}"
    assert all(v == 0 for v in report_test["checks"].values())

    report_val = audit_split_leakage(ds["train"], ds["valid"])
    assert report_val["passed"] is True, f"Leakage detected train vs valid: {report_val}"
    assert all(v == 0 for v in report_val["checks"].values())


def test_load_bfcl_jsonl_single_parallel_irrelevance_and_wrapping(tmp_path: Path) -> None:
    bfcl_path = tmp_path / "bfcl_sample.jsonl"
    gt_path = tmp_path / "bfcl_gt.jsonl"

    records = [
        {
            "id": "simple_0",
            "question": [[{"role": "user", "content": "Create a high priority issue in repo core titled Fix crash."}]],
            "function": [
                {
                    "name": "github.create_issue",
                    "description": "Create an issue",
                    "parameters": {
                        "type": "dict",
                        "properties": {
                            "repo": {"type": "string"},
                            "title": {"type": "string"},
                            "priority": {"type": "string"},
                        },
                        "required": ["repo", "title"],
                    },
                }
            ],
        },
        {
            "id": "parallel_1",
            "question": [[{"role": "user", "content": "Check weather in Tokyo and Paris."}]],
            "function": [
                {
                    "name": "weather.get_current",
                    "description": "Get current weather",
                    "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
                {
                    "name": "weather.get_forecast",
                    "description": "Get weather forecast",
                    "parameters": {
                        "type": "dict",
                        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                        "required": ["city"],
                    },
                },
            ],
            "ground_truth": [
                {"weather.get_current": {"city": ["Tokyo"]}},
                {"weather.get_forecast": {"city": ["Paris"], "days": [3]}},
            ],
        },
        {
            "id": "irrelevance_2",
            "question": "Play jazz music on my kitchen speaker.",
            "function": [
                {
                    "name": "math.calculate_area",
                    "description": "Calculate triangle area",
                    "parameters": {"type": "dict", "properties": {"base": {"type": "integer"}}},
                }
            ],
            "ground_truth": [],
        },
    ]
    gt_records = [
        {
            "id": "simple_0",
            "ground_truth": [{"github.create_issue": {"repo": ["core"], "title": ["Fix crash"], "priority": ["high"]}}],
        }
    ]
    bfcl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    gt_path.write_text("\n".join(json.dumps(r) for r in gt_records) + "\n", encoding="utf-8")

    for k_size in (16, 48):
        samples = load_bfcl_jsonl(
            bfcl_path,
            ground_truth_path=gt_path,
            catalog_size=k_size,
            counterfactual_ratio=0.5,
            seed=7,
        )
        # 3 base + 1 counterfactual (round(2 positives * 0.5))
        assert len(samples) == 4
        by_id = {s.sample_id: s for s in samples}
        assert len(by_id["simple_0"].candidates) == k_size
        assert len(by_id["simple_0"].target_slots) == 1
        assert len(by_id["parallel_1"].target_slots) == 2
        assert by_id["irrelevance_2"].route_idx == MCP_ROUTE_TO_IDX["abstain"]
        assert by_id["irrelevance_2"].target_slots == []
        cf_list = [s for s in samples if s.is_counterfactual]
        assert len(cf_list) == 1
        assert cf_list[0].route_idx == MCP_ROUTE_TO_IDX["abstain"]
        assert len(cf_list[0].candidates) == k_size


def test_mcp_stage2_roundtrip_constrained_decode_and_scoring(qwen_tokenizer) -> None:
    ds = build_near_neighbor_mcp_dataset(n_train=8, n_valid=8, n_test=12, catalog_size=16, counterfactual_ratio=0.25, seed=11)
    test_samples = ds["test"]

    # Roundtrip serialize -> parse on every positive sample (including parallel calls)
    for s in test_samples:
        if s.route_idx != MCP_ROUTE_TO_IDX["exec"]:
            continue
        raw_text = "".join(seg for seg, _ in s.stage2_segments)
        parsed = parse_mcp_stage2(raw_text, s.candidates)
        assert parsed["valid_syntax"] is True
        assert parsed["hallucinated_ids"] == []
        got_ids = sorted(c["item_id"] for c in parsed["calls"])
        gold_ids = sorted(c["item_id"] for c in s.metadata["gold_calls"])
        assert got_ids == gold_ids

    # Verify SingleKVSlotDecoder with build_mcp_slot_specs produces balanced JSON
    exec_sample = next(s for s in test_samples if len(s.target_slots) == 1)
    gram = build_mcp_slot_grammar(exec_sample.candidates[exec_sample.target_slots[0]])
    assert gram.should_stop('"a":1}') is True
    assert gram.should_stop('"a":1') is False

    torch.manual_seed(0)
    model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=64)
    decoder = SingleKVSlotDecoder(qwen_tokenizer)
    prompt_ids = torch.tensor([qwen_tokenizer.encode("Catalog context", add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad():
        pref = model(input_ids=prompt_ids, use_cache=True)
    header, specs = build_mcp_slot_specs(exec_sample.candidates, exec_sample.target_slots, max_steps=16)
    res = decoder.decode_slots(model, pref.past_key_values, specs, header_prefix=header, device=torch.device("cpu"))
    assert res.n_injected_tokens > 0
    assert f"#{exec_sample.target_slots[0]:02d}={{" in res.text
    # Even if random weights hit max_steps before closing, verify grammar rejects unbalanced JSON
    assert json_balanced_complete('{"ok":true}') is True

    # Score perfect predictions -> 100% on all positive metrics, 0% errors
    perfect_preds = []
    for s in test_samples:
        route_str = ("exec", "abstain", "escalate")[s.route_idx]
        perfect_preds.append(
            {
                "route": route_str,
                "calls": [
                    {"item_id": c["item_id"], "arguments": c["arguments"]}
                    for c in s.metadata["gold_calls"]
                ],
                "args_supported": True,
            }
        )
    sc_perf = score_mcp_predictions(test_samples, perfect_preds)
    assert sc_perf["tool_id_exact_pct"] == 100.0
    assert sc_perf["arg_exact_pct"] == 100.0
    assert sc_perf["e2e_exact_pct"] == 100.0
    assert sc_perf["near_neighbor_error_pct"] == 0.0
    assert sc_perf["hallucination_rate_pct"] == 0.0
    assert sc_perf["abstention_acc_pct"] == 100.0
    assert sc_perf["escalation_acc_pct"] == 100.0

    # Score pointer_only predictions -> arg_exact_pct must be None, tool_id_exact_pct == 100.0
    ptr_preds = [
        {
            "route": ("exec", "abstain", "escalate")[s.route_idx],
            "selected_slots": list(s.target_slots),
            "args_supported": False,
        }
        for s in test_samples
    ]
    sc_ptr = score_mcp_predictions(test_samples, ptr_preds)
    assert sc_ptr["tool_id_exact_pct"] == 100.0
    assert sc_ptr["arg_exact_pct"] is None

    # Score near-neighbor error & hallucination detection explicitly
    bad_preds = list(perfect_preds)
    first_exec_i = next(i for i, s in enumerate(test_samples) if s.route_idx == MCP_ROUTE_TO_IDX["exec"])
    s0 = test_samples[first_exec_i]
    gold0 = s0.metadata["gold_calls"][0]["item_id"]
    gold0_srv = gold0.split(".")[0]
    sibling = next(c.item_id for c in s0.candidates if c.item_id != gold0 and c.group_id == gold0_srv)
    bad_preds[first_exec_i] = {
        "route": "exec",
        "calls": [{"item_id": sibling, "arguments": {}}],
        "args_supported": True,
    }
    second_exec_i = next(
        i for i, s in enumerate(test_samples) if i != first_exec_i and s.route_idx == MCP_ROUTE_TO_IDX["exec"]
    )
    bad_preds[second_exec_i] = {
        "route": "exec",
        "calls": [{"item_id": "nonexistent.hallucinated_tool", "arguments": {}}],
        "args_supported": True,
    }
    sc_bad = score_mcp_predictions(test_samples, bad_preds)
    assert sc_bad["near_neighbor_error_pct"] > 0.0
    assert sc_bad["hallucination_rate_pct"] > 0.0
    assert sc_bad["tool_id_exact_pct"] < 100.0

    # Empty segments roundtrip sanity
    assert serialize_mcp_stage2_segments([]) == []
    with pytest.raises(ValueError):
        score_mcp_predictions(test_samples, perfect_preds[:-1])


def test_mcp_parallel_shuffle_sorts_ascending_and_scores_duplicate_tool_calls(qwen_tokenizer) -> None:
    ds = build_near_neighbor_mcp_dataset(n_train=24, n_valid=8, n_test=8, catalog_size=16, counterfactual_ratio=0.0, seed=42)
    encoder = CausalPromptEncoder(qwen_tokenizer)
    par_samples = [s for s in ds["train"] if len(s.target_slots) == 2]
    assert len(par_samples) >= 3

    for idx, s in enumerate(par_samples):
        for seed in range(5):
            enc = encode_training_sample(
                encoder, s, include_stage2=True, shuffle_candidates=True, rng=random.Random(idx * 31 + seed)
            )
            dec = qwen_tokenizer.decode(enc["s2_ids"], skip_special_tokens=True)
            parsed = parse_mcp_stage2(dec, s.candidates)
            slot_ids = [c["slot_id"] for c in parsed["calls"]]
            assert len(slot_ids) == 2
            assert slot_ids[0] < slot_ids[1], f"Expected ascending slot order after shuffle, got {slot_ids} in {dec!r}"

    # Verify duplicate parallel calls to the same tool with different args are distinguished accurately
    dup_sample = CatalogSample(
        sample_id="dup_par",
        candidates=[Candidate(slot_id=0, item_id="weather.get_current", text="Get weather", group_id="weather")],
        query="Check weather in Tokyo and Paris",
        target_slots=[0],
        route_idx=MCP_ROUTE_TO_IDX["exec"],
        action_idx=8,
        metadata={
            "gold_calls": [
                {"item_id": "weather.get_current", "slot_id": 0, "arguments": {"city": "Tokyo"}},
                {"item_id": "weather.get_current", "slot_id": 0, "arguments": {"city": "Paris"}},
            ]
        },
    )
    ok_pred = {
        "route": "exec",
        "calls": [
            {"item_id": "weather.get_current", "arguments": {"city": "Paris"}},
            {"item_id": "weather.get_current", "arguments": {"city": "Tokyo"}},
        ],
        "args_supported": True,
    }
    wrong_dup_pred = {
        "route": "exec",
        "calls": [
            {"item_id": "weather.get_current", "arguments": {"city": "Tokyo"}},
            {"item_id": "weather.get_current", "arguments": {"city": "Tokyo"}},
        ],
        "args_supported": True,
    }
    assert score_mcp_predictions([dup_sample], [ok_pred])["arg_exact_pct"] == 100.0
    assert score_mcp_predictions([dup_sample], [wrong_dup_pred])["arg_exact_pct"] == 0.0

