"""Comprehensive tests for Phase 2C: Official BFCL Adapter, AST Checker, Configs, and CPU Dry-Run."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch
from scripts.remote_run_official_bfcl import (
    build_synthetic_bfcl_official_fixture,
    run_dry_run_cpu_smoke,
    run_official_bfcl_experiment,
)

from ptrslot.benchmarks.bfcl_ast_eval import (
    bfcl_ast_check_calls,
    bfcl_ast_check_sample,
    compute_bfcl_quantization_drop,
    score_bfcl_official_predictions,
    standardize_bfcl_string,
)
from ptrslot.benchmarks.bfcl_official import (
    BFCL_OFFICIAL_DEFAULT_CATEGORIES,
    BFCL_OFFICIAL_GITHUB_BASE_URL,
    BFCL_OFFICIAL_HF_BASE_URL,
    BFCL_OFFICIAL_HF_VERIFIED_REVISION,
    BFCL_ROUTE_TO_IDX,
    audit_bfcl_schema_leakage,
    bfcl_category_filename,
    build_bfcl_slot_specs,
    build_official_bfcl_splits,
    canonical_schema_fingerprint,
    load_bfcl_official_subsets,
    parse_bfcl_stage2,
    serialize_bfcl_stage2_segments,
)
from ptrslot.benchmarks.runner import ExperimentConfig, load_config_yaml
from ptrslot.core.constrained_decoder import (
    BalancedJsonValueGrammar,
    SingleKVSlotDecoder,
    json_value_balanced_complete,
)
from ptrslot.core.schema import Candidate, CatalogSample
from ptrslot.core.trainer import _remap_stage2_slot_tags
from tests.conftest import SyntheticByteTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


class _ScriptedCausalLM(torch.nn.Module):
    """Minimal deterministic CausalLM emitting scripted token IDs per injected slot prefix."""

    def __init__(self, vocab_size: int, slot_scripts: List[List[int]]) -> None:
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.vocab_size = int(vocab_size)
        self.slot_scripts = [list(s) for s in slot_scripts]
        self.slot_idx = -1
        self.tok_idx = 0

    def forward(self, input_ids: torch.Tensor, past_key_values: Any = None, use_cache: bool = True) -> Any:
        del use_cache
        prev_len = int(past_key_values[0][0].shape[-2]) if past_key_values is not None else 0
        seq_len = int(input_ids.shape[1])
        logits = torch.full((1, seq_len, self.vocab_size), -10.0, dtype=torch.float32)
        last_tok = int(input_ids[0, -1].item())
        if seq_len > 1 and last_tok == ord("="):
            self.slot_idx += 1
            self.tok_idx = 0
        if 0 <= self.slot_idx < len(self.slot_scripts):
            cur_script = self.slot_scripts[self.slot_idx]
            if self.tok_idx < len(cur_script):
                logits[0, -1, cur_script[self.tok_idx]] = 10.0
                self.tok_idx += 1
        new_kv_len = prev_len + seq_len
        kv = ((torch.zeros(1, 1, new_kv_len, 1), torch.zeros(1, 1, new_kv_len, 1)),)
        return type("Out", (), {"logits": logits, "past_key_values": kv})()


def _make_func(name: str, props: Dict[str, Any], required: List[str], desc: str = "desc") -> Dict[str, Any]:
    return {
        "name": name,
        "description": desc,
        "parameters": {"type": "dict", "properties": props, "required": required},
    }


def test_official_bfcl_loader_all_5_categories_and_dynamic_k(tmp_path: Path) -> None:
    """Verify official BFCL v4 + v3 loading across all 5 categories with native dynamic K (2, 5, 18, 40)."""
    assert BFCL_OFFICIAL_GITHUB_BASE_URL.startswith("https://raw.githubusercontent.com/ShishirPatil/gorilla/")
    assert BFCL_OFFICIAL_HF_BASE_URL.startswith("https://huggingface.co/datasets/gorilla-llm/")
    assert len(BFCL_OFFICIAL_HF_VERIFIED_REVISION) == 40
    assert bfcl_category_filename("parallel_multiple", "v4") == "BFCL_v4_parallel_multiple.json"
    assert bfcl_category_filename("live_multiple", "v3") == "BFCL_v3_live_multiple.json"

    pa_dir = tmp_path / "possible_answer"
    pa_dir.mkdir(parents=True, exist_ok=True)

    # K=2 (multiple)
    f_w = _make_func(
        "weather.get",
        {"city": {"type": "string"}, "unit": {"type": "string"}},
        ["city"],
    )
    f_t = _make_func("time.get", {"city": {"type": "string"}}, ["city"])
    (tmp_path / "BFCL_v4_multiple.json").write_text(
        json.dumps(
            {
                "id": "multiple_0",
                "question": [[{"role": "user", "content": "Weather in New York?"}]],
                "function": [f_w, f_t],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (pa_dir / "BFCL_v4_multiple.json").write_text(
        json.dumps(
            {
                "id": "multiple_0",
                "ground_truth": [{"weather.get": {"city": ["New York", "NYC"], "unit": ["celsius", ""]}}],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # K=18 and K=40 (live_multiple)
    live_rows = []
    live_pa = []
    for idx, k_size in enumerate((5, 18, 40)):
        fns = [
            _make_func(f"live_k{k_size}.fn_{j}", {"q": {"type": "string"}}, ["q"])
            for j in range(k_size)
        ]
        live_rows.append(
            {
                "id": f"live_multiple_{idx}",
                "question": [
                    [
                        {"role": "system", "content": "Use available APIs."},
                        {"role": "user", "content": f"Call fn_0 for size {k_size}."},
                    ]
                ],
                "function": fns,
            }
        )
        live_pa.append(
            {
                "id": f"live_multiple_{idx}",
                "ground_truth": [{f"live_k{k_size}.fn_0": {"q": [f"val_{k_size}"]}}],
            }
        )
    (tmp_path / "BFCL_v4_live_multiple.json").write_text(
        "\n".join(json.dumps(r) for r in live_rows) + "\n", encoding="utf-8"
    )
    (pa_dir / "BFCL_v4_live_multiple.json").write_text(
        "\n".join(json.dumps(r) for r in live_pa) + "\n", encoding="utf-8"
    )

    # K=1 repeated 3x (parallel)
    f_par = _make_func("spotify.play", {"artist": {"type": "string"}, "duration": {"type": "integer"}}, ["artist", "duration"])
    (tmp_path / "BFCL_v4_parallel.json").write_text(
        json.dumps(
            {
                "id": "parallel_0",
                "question": [[{"role": "user", "content": "Play Taylor Swift 20m, Maroon 5 15m, Adele 10m."}]],
                "function": [f_par],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (pa_dir / "BFCL_v4_parallel.json").write_text(
        json.dumps(
            {
                "id": "parallel_0",
                "ground_truth": [
                    {"spotify.play": {"artist": ["Taylor Swift"], "duration": [20]}},
                    {"spotify.play": {"artist": ["Maroon 5"], "duration": [15]}},
                    {"spotify.play": {"artist": ["Adele"], "duration": [10]}},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # K=4 with 4 calls across 3 distinct tools (1 repeated) (parallel_multiple)
    pm_fns = [
        _make_func("pm.a", {"x": {"type": "string"}}, ["x"]),
        _make_func("pm.b", {"y": {"type": "integer"}}, ["y"]),
        _make_func("pm.c", {"meta": {"type": "dict"}}, ["meta"]),
        _make_func("pm.unused", {"z": {"type": "boolean"}}, ["z"]),
    ]
    (tmp_path / "BFCL_v4_parallel_multiple.json").write_text(
        json.dumps(
            {
                "id": "parallel_multiple_0",
                "question": [[{"role": "user", "content": "Run a twice, b once, c once."}]],
                "function": pm_fns,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (pa_dir / "BFCL_v4_parallel_multiple.json").write_text(
        json.dumps(
            {
                "id": "parallel_multiple_0",
                "ground_truth": [
                    {"pm.a": {"x": ["one"]}},
                    {"pm.a": {"x": ["two"]}},
                    {"pm.b": {"y": [7]}},
                    {"pm.c": {"meta": [{"k": ["v1", "v2"]}]}},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # K=2 and K=0 (irrelevance)
    (tmp_path / "BFCL_v4_irrelevance.json").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "irrelevance_0",
                        "question": [[{"role": "user", "content": "Write a poem."}]],
                        "function": [f_w, f_t],
                    }
                ),
                json.dumps(
                    {
                        "id": "irrelevance_empty_k",
                        "question": [[{"role": "user", "content": "No tools provided."}]],
                        "function": [],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    subsets = load_bfcl_official_subsets(tmp_path, categories=BFCL_OFFICIAL_DEFAULT_CATEGORIES, pad_distractors=False)
    assert set(subsets.keys()) == set(BFCL_OFFICIAL_DEFAULT_CATEGORIES)

    # Native dynamic K preserved authentically
    assert [len(s.candidates) for s in subsets["multiple"]] == [2]
    assert [len(s.candidates) for s in subsets["live_multiple"]] == [5, 18, 40]
    assert [len(s.candidates) for s in subsets["parallel"]] == [1]
    assert [len(s.candidates) for s in subsets["parallel_multiple"]] == [4]
    assert [len(s.candidates) for s in subsets["irrelevance"]] == [2, 0]

    # System context captured on live_multiple
    assert "Use available APIs." in subsets["live_multiple"][0].context

    # Parallel & parallel_multiple Stage 1 unique slots vs Stage 2 repeated invocations
    par_s = subsets["parallel"][0]
    assert par_s.target_slots == [0]
    assert par_s.metadata["has_repeated_tool"] is True
    assert par_s.metadata["n_gold_calls"] == 3

    pm_s = subsets["parallel_multiple"][0]
    assert pm_s.target_slots == [0, 1, 2]
    assert pm_s.metadata["has_repeated_tool"] is True
    assert pm_s.metadata["n_gold_calls"] == 4
    # Nested dict possible_answer unwrapped cleanly to concrete dict
    pm_gold_c = [gc for gc in pm_s.metadata["gold_calls"] if gc["item_id"] == "pm.c"][0]
    assert pm_gold_c["arguments"] == {"meta": {"k": "v1"}}

    # Irrelevance route = abstain
    for ir_s in subsets["irrelevance"]:
        assert ir_s.route_idx == BFCL_ROUTE_TO_IDX["abstain"]
        assert ir_s.target_slots == []
        assert ir_s.stage2_segments == []

    # Optional pad_distractors=True pads small catalogs up to pad_catalog_size
    padded = load_bfcl_official_subsets(
        tmp_path, categories=("multiple", "live_multiple"), pad_distractors=True, pad_catalog_size=12
    )
    assert len(padded["multiple"][0].candidates) == 12
    assert len(padded["live_multiple"][2].candidates) == 40  # Never truncates K > pad_catalog_size


def test_stage2_dynamic_k_parallel_and_repeated_same_tool_roundtrip_and_decoding(
    qwen_tokenizer: SyntheticByteTokenizer,
) -> None:
    """Test single, repeated (#05=[{...},{...}]), and 3-4 parallel Stage 2 serialization, shuffle, grammar & decode."""
    cands = [
        Candidate(slot_id=i, item_id=f"svc.tool_{i:02d}", text=f"Tool {i}")
        for i in range(20)
    ]

    # 3 distinct slots, 4 total calls (#05 called twice, nested lists/dicts/bool/float/null/UTF-8/semicolon/#05)
    calls = [
        (2, {"active": True, "ratio": 0.75, "tags": ["a", "b"], "nested": {"k": None, "v": [1, 2]}}),
        (5, {"city": "New York;NY", "note": "literal #05 tag"}),
        (5, {"city": "Los Angeles", "note": "中文UTF8城市"}),
        (11, {"count": 42}),
    ]
    segs = serialize_bfcl_stage2_segments(calls, slot_width=2)
    wire = "".join(t for t, _ in segs)
    assert wire.startswith("\n<s2>bfcl:#02={")
    assert ';#05=[{"city":"New York;NY"' in wire
    assert '{"city":"Los Angeles","note":"中文UTF8城市"}]' in wire
    assert ';#11={"count":42}' in wire

    parsed = parse_bfcl_stage2(wire, cands)
    assert parsed["valid_syntax"] is True
    assert parsed["hallucinated_ids"] == []
    assert len(parsed["calls"]) == 4
    assert [c["slot_id"] for c in parsed["calls"]] == [2, 5, 5, 11]
    assert parsed["calls"][0]["arguments"]["nested"] == {"k": None, "v": [1, 2]}
    assert parsed["calls"][1]["arguments"]["note"] == "literal #05 tag"
    assert parsed["calls"][2]["arguments"]["note"] == "中文UTF8城市"

    # Dynamic candidate shuffle remaps prefixes & sorts ascending WITHOUT corrupting literal "#05" in payload
    old_to_new = {2: 14, 5: 1, 11: 7}
    remapped = _remap_stage2_slot_tags(segs, old_to_new, slot_width=2)
    remapped_wire = "".join(t for t, _ in remapped)
    assert remapped_wire.startswith("\n<s2>bfcl:#01=[")
    assert ";#07={" in remapped_wire
    assert ";#14={" in remapped_wire
    assert "literal #05 tag" in remapped_wire

    # Grammar balance checks
    assert json_value_balanced_complete('{"city":"NYC"}') is True
    assert json_value_balanced_complete('[{"city":"NYC"},{"city":"LA"}]') is True
    assert json_value_balanced_complete('[{"city":"NYC"}];') is False
    assert json_value_balanced_complete('["not_a_dict"]') is False
    assert json_value_balanced_complete("[]") is False

    # End-to-end SingleKVSlotDecoder test over 2 locked slots: slot #02 single obj + slot #05 repeated array (with CJK)
    gram = BalancedJsonValueGrammar(allow_object=True, allow_array_of_objects=True)
    decoder = SingleKVSlotDecoder(qwen_tokenizer)
    start_allowed = gram.allowed_token_ids("", decoder.filtered_tokens, decoder.eos_id)
    assert start_allowed is not None
    allowed_strs = {qwen_tokenizer.decode([tid]) for tid in start_allowed}
    assert "{" in allowed_strs and "[" in allowed_strs
    assert "a" not in allowed_strs

    s1_body = '{"a":1}'
    s2_body = '[{"city":"NYC"},{"city":"北京"}]'
    lm = _ScriptedCausalLM(
        vocab_size=len(qwen_tokenizer),
        slot_scripts=[qwen_tokenizer.encode(s1_body), qwen_tokenizer.encode(s2_body)],
    )

    header, specs = build_bfcl_slot_specs(cands, [2, 5], max_steps=64)
    init_kv = ((torch.zeros(1, 1, 10, 1), torch.zeros(1, 1, 10, 1)),)
    res = decoder.decode_slots(lm, init_kv, specs, header_prefix=header, device=torch.device("cpu"))
    assert res.slot_outputs[2] == s1_body
    assert res.slot_outputs[5] == s2_body
    assert res.kv_seq_len is not None and res.kv_seq_len > 10

    decoded_parsed = parse_bfcl_stage2(res.text, cands)
    assert decoded_parsed["valid_syntax"] is True
    assert len(decoded_parsed["calls"]) == 3
    assert decoded_parsed["calls"][0] == {"slot_id": 2, "item_id": "svc.tool_02", "arguments": {"a": 1}}
    assert decoded_parsed["calls"][1] == {"slot_id": 5, "item_id": "svc.tool_05", "arguments": {"city": "NYC"}}
    assert decoded_parsed["calls"][2] == {"slot_id": 5, "item_id": "svc.tool_05", "arguments": {"city": "北京"}}


def test_normalized_schema_disjoint_split_and_zero_leakage_audit(tmp_path: Path) -> None:
    """Verify canonical schema fingerprinting, disjoint train/valid/test splits, and 0-overlap leakage audit."""
    f1 = _make_func("Get_Weather ", {"unit": {"type": "str"}, "city": {"type": "string"}}, ["city"])
    f2 = _make_func("get_weather", {"city": {"type": "string"}, "unit": {"type": "string"}}, ["city"])
    f3 = _make_func("get_weather", {"city": {"type": "string"}, "lat": {"type": "number"}}, ["city"])
    f4 = _make_func("get_weather", {"city": {"type": "string"}, "lat": {"type": "float"}}, ["city"])
    assert canonical_schema_fingerprint(f1) == canonical_schema_fingerprint(f2)
    assert canonical_schema_fingerprint(f3) == canonical_schema_fingerprint(f4)
    assert canonical_schema_fingerprint(f1) != canonical_schema_fingerprint(f3)

    fixture_dir = build_synthetic_bfcl_official_fixture(tmp_path / "bfcl_fix")
    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    splits = build_official_bfcl_splits(subsets, seed=42, mode="schema_disjoint")

    assert len(splits["train"]) > 0
    assert len(splits["valid"]) > 0
    assert len(splits["test"]) > 0
    assert len(splits["train"]) + len(splits["valid"]) + len(splits["test"]) == sum(len(v) for v in subsets.values())

    # Every category present in test
    test_cats = {s.metadata["bfcl_category"] for s in splits["test"]}
    assert test_cats == set(BFCL_OFFICIAL_DEFAULT_CATEGORIES)

    audit = audit_bfcl_schema_leakage(splits["train"], splits["valid"], splits["test"])
    assert audit["passed"] is True
    assert audit["schema_fingerprint_overlap_tv_vs_test"] == 0
    assert audit["schema_fingerprint_overlap_train_vs_valid"] == 0
    assert all(v == 0 for v in audit["train_valid_vs_test"]["checks"].values())
    assert all(v == 0 for v in audit["train_vs_valid"]["checks"].values())

    # Held-out official test mode keeps ALL official test samples untouched and filters overlapping external train
    all_official = [s for v in subsets.values() for s in v]
    held = build_official_bfcl_splits(
        subsets,
        mode="held_out_official_test",
        external_train_samples=all_official[:3],
    )
    assert len(held["test"]) == len(all_official)
    assert held["train"] == []  # All 3 overlapped with test schemas/queries and were filtered out


def test_bfcl_ast_checker_edge_cases_and_metrics() -> None:
    """Test official BFCL AST checker rules: acceptable lists, optional params, numeric tol, parallel, irrelevance."""
    assert standardize_bfcl_string("April 1, 2024") == standardize_bfcl_string("april 1,2024")
    assert standardize_bfcl_string("O'Hare_Airport") == standardize_bfcl_string('o"hare airport')

    f_weather = _make_func(
        "get_weather",
        {
            "city": {"type": "string"},
            "unit": {"type": "string"},
            "temp": {"type": "float"},
            "days": {"type": "integer"},
            "alerts": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "filters": {"type": "dict"},
        },
        ["city"],
    )
    pa = [
        {
            "get_weather": {
                "city": ["New York", "NYC"],
                "unit": ["celsius", ""],
                "temp": [21.5],
                "days": [3],
                "alerts": [True, ""],
                "tags": [["Rain, Heavy", "Wind"], ""],
                "filters": [{"mode": ["strict", "fast"], "opt": ["x", ""]}, ""],
            }
        }
    ]

    # 1. Alternative acceptable value + case/punct normalization + omitted optional params + strict int->float (NEVER float->int)
    ok_res = bfcl_ast_check_calls(
        [f_weather],
        [{"item_id": "get_weather", "arguments": {"city": "nyc", "temp": 21.5000001, "days": 3}}],
        pa,
        category="multiple",
        use_official_pkg="never",
    )
    assert ok_res["valid"] is True

    # Strict official bfcl_eval parity: float 3.0 MUST be rejected for integer parameter `days`
    bad_float_int = bfcl_ast_check_calls(
        [f_weather],
        [{"item_id": "get_weather", "arguments": {"city": "nyc", "temp": 21.5, "days": 3.0}}],
        pa,
        category="multiple",
        use_official_pkg="never",
    )
    assert bad_float_int["valid"] is False

    # 2. Nested list & dict standardization pass
    ok_nested = bfcl_ast_check_calls(
        [f_weather],
        [
            {
                "item_id": "get_weather",
                "arguments": {
                    "city": "New_York",
                    "unit": "Celsius",
                    "temp": 21.5,
                    "days": 3,
                    "alerts": True,
                    "tags": ["rain heavy", "wind"],
                    "filters": {"mode": "FAST"},
                },
            }
        ],
        pa,
        category="multiple",
        use_official_pkg="never",
    )
    assert ok_nested["valid"] is True

    # 3. Missing non-optional parameter fails (`temp` does NOT contain "")
    miss_non_opt = bfcl_ast_check_calls(
        [f_weather],
        [{"item_id": "get_weather", "arguments": {"city": "NYC", "days": 3}}],
        pa,
        category="multiple",
        use_official_pkg="never",
    )
    assert miss_non_opt["valid"] is False
    assert miss_non_opt["error_type"] == "simple_function_checker:missing_optional"

    # 4. Boolean MUST NOT match integer/float (`True` != `1`)
    f_num = _make_func("num_fn", {"n": {"type": "integer"}}, ["n"])
    bool_as_int = bfcl_ast_check_calls(
        [f_num],
        [{"item_id": "num_fn", "arguments": {"n": True}}],
        [{"num_fn": {"n": [1]}}],
        category="multiple",
        use_official_pkg="never",
    )
    assert bool_as_int["valid"] is False

    # 5. Order-insensitive parallel + repeated same-tool calls (shuffled 3 calls)
    f_res = _make_func(
        "calc_res",
        {"length": {"type": "float"}, "material": {"type": "string"}},
        ["length"],
    )
    par_pa = [
        {"calc_res": {"length": [5], "material": ["copper", ""]}},
        {"calc_res": {"length": [5], "material": ["aluminum"]}},
        {"calc_res": {"length": [10], "material": ["gold"]}},
    ]
    # Reversed order with int->float promotion & optional omission on copper call
    par_ok = bfcl_ast_check_calls(
        [f_res],
        [
            {"item_id": "calc_res", "arguments": {"length": 10.0, "material": "Gold"}},
            {"item_id": "calc_res", "arguments": {"length": 5, "material": "aluminum"}},
            {"item_id": "calc_res", "arguments": {"length": 5.0}},
        ],
        par_pa,
        category="parallel",
        use_official_pkg="never",
    )
    assert par_ok["valid"] is True

    # Wrong call count fails
    par_bad_cnt = bfcl_ast_check_calls(
        [f_res],
        [{"item_id": "calc_res", "arguments": {"length": 5, "material": "aluminum"}}],
        par_pa,
        category="parallel",
        use_official_pkg="never",
    )
    assert par_bad_cnt["valid"] is False

    # 6. Irrelevance abstention exact scoring
    irrel_ok = bfcl_ast_check_calls([f_weather], [], [], category="irrelevance", use_official_pkg="never")
    irrel_fail = bfcl_ast_check_calls(
        [f_weather],
        [{"item_id": "get_weather", "arguments": {"city": "NYC"}}],
        [],
        category="irrelevance",
        use_official_pkg="never",
    )
    assert irrel_ok["valid"] is True
    assert irrel_fail["valid"] is False

    # 7. Aggregated metrics + quantization drop helper
    s_exec = CatalogSample(
        sample_id="m0",
        candidates=[Candidate(0, "get_weather", "weather", metadata={"func_description": f_weather})],
        query="weather",
        target_slots=[0],
        route_idx=0,
        action_idx=1,
        metadata={"bfcl_category": "multiple", "func_descriptions": [f_weather], "possible_answer": pa},
    )
    s_irrel = CatalogSample(
        sample_id="i0",
        candidates=[Candidate(0, "get_weather", "weather", metadata={"func_description": f_weather})],
        query="poem",
        target_slots=[],
        route_idx=1,
        action_idx=0,
        metadata={"bfcl_category": "irrelevance", "func_descriptions": [f_weather], "possible_answer": []},
    )
    preds_full = [
        {"route": "exec", "calls": [{"item_id": "get_weather", "arguments": {"city": "NYC", "temp": 21.5, "days": 3}}], "args_supported": True},
        {"route": "abstain", "calls": [], "args_supported": True},
    ]
    res_full = score_bfcl_official_predictions([s_exec, s_irrel], preds_full, use_official_pkg="never")
    assert res_full["ast_acc_pct"] == 100.0
    assert res_full["tool_id_exact_pct"] == 100.0
    assert res_full["hallucination_rate_pct"] == 0.0
    assert res_full["subset_ast_acc_pct"] == {"irrelevance": 100.0, "multiple": 100.0}

    preds_ptr_only = [
        {"route": "exec", "selected_item_ids": ["get_weather"], "calls": [], "args_supported": False},
        {"route": "abstain", "selected_item_ids": [], "calls": [], "args_supported": False},
    ]
    res_ptr = score_bfcl_official_predictions([s_exec, s_irrel], preds_ptr_only, use_official_pkg="never")
    assert res_ptr["tool_id_exact_pct"] == 100.0
    assert res_ptr["arg_exact_pct"] is None
    assert bfcl_ast_check_sample(s_exec, preds_ptr_only[0], use_official_pkg="never")["valid"] is False

    qdrop = compute_bfcl_quantization_drop(
        {"metrics": {"ast_acc_pct": 92.5}},
        {"metrics": {"ast_acc_pct": 88.0}},
        {"metrics": {"ast_acc_pct": 91.8}},
    )
    assert qdrop["ptq_4bit_drop_pp"] == 4.5
    assert qdrop["qat_4bit_drop_pp"] == 0.7
    assert qdrop["qat_recovery_pp"] == 3.8


@pytest.mark.parametrize(
    "cfg_name,expected_scale,expected_gc",
    [
        ("qwen3_4b_bfcl_official.yaml", "4B", False),
        ("mnn_pocket_03b_bfcl_official.yaml", "0.3B", False),
        ("qwen3_8b_bfcl_official.yaml", "8B", True),
    ],
)
def test_all_official_bfcl_yaml_configs_load_and_validate(
    cfg_name: str, expected_scale: str, expected_gc: bool
) -> None:
    """Confirm all 3 official BFCL YAML configs validate cleanly against ExperimentConfig + PSDTrainConfig."""
    cfg_path = REPO_ROOT / "configs" / "official_bfcl" / cfg_name
    assert cfg_path.exists()
    cfg = load_config_yaml(cfg_path)
    assert isinstance(cfg, ExperimentConfig)
    assert cfg.benchmark == "bfcl_official"
    assert cfg.scale_tag == expected_scale
    assert cfg.dataset.source == "bfcl_official"
    assert cfg.dataset.pad_distractors is False
    assert cfg.dataset.bfcl_split_mode == "schema_disjoint"
    assert tuple(cfg.dataset.bfcl_categories) == BFCL_OFFICIAL_DEFAULT_CATEGORIES
    assert cfg.train.labeled_sentinels is True
    assert cfg.train.margin_mode == "boundary"
    assert cfg.train.gradient_checkpointing is expected_gc
    assert cfg.paradigms == ("ar_gbnf", "pointer_only", "psd")
    assert cfg.precision_variants == ("bf16", "ptq_w4a16", "qat_w4a16")


def test_remote_run_official_bfcl_dry_run_end_to_end_cpu_smoke(tmp_path: Path) -> None:
    """End-to-end CPU smoke test: AR+GBNF, Pointer-Only, and PSD BF16/PTQ/QAT through official BFCL AST eval."""
    random.seed(42)
    torch.manual_seed(42)
    out_dir = tmp_path / "bfcl_dry"
    pull_dir = tmp_path / "local_pull"

    summary = run_dry_run_cpu_smoke(out_dir, scale="4b")
    assert summary["benchmark"] == "bfcl_official"
    assert summary["leakage_audit"]["passed"] is True
    assert summary["leakage_audit"]["schema_fingerprint_overlap_tv_vs_test"] == 0
    assert summary["leakage_audit"]["schema_fingerprint_overlap_train_vs_valid"] == 0

    expected_keys = {
        "ar_gbnf",
        "ar_gbnf_ptq_w4a16",
        "ar_gbnf_qat_w4a16",
        "pointer_only",
        "psd_bf16",
        "psd_ptq_w4a16",
        "psd_qat_w4a16",
    }
    assert set(summary["paradigms"].keys()) == expected_keys

    for pname, pentry in summary["paradigms"].items():
        m = pentry["metrics"]
        assert "ast_acc_pct" in m
        assert "subset_ast_acc_pct" in m
        assert set(m["subset_ast_acc_pct"].keys()) == set(BFCL_OFFICIAL_DEFAULT_CATEGORIES)
        assert "tool_id_exact_pct" in m
        assert "hallucination_rate_pct" in m
        assert pentry["permutation"] is not None
        assert pentry["calibration"] is not None
        assert pentry["latency"] is not None
        if pname == "pointer_only":
            assert pentry["arg_em"] is None
            assert pentry["arg_em_display"] == "N/A"

    assert "quantization_drop" in summary
    assert "psd" in summary["quantization_drop"]
    assert "ar_gbnf" in summary["quantization_drop"]

    # Verify --resume + --local-pull-dir reuses completed results_summary.json cleanly
    cfg = load_config_yaml(REPO_ROOT / "configs" / "official_bfcl" / "qwen3_4b_bfcl_official.yaml")
    assert isinstance(cfg, ExperimentConfig)
    cfg.experiment_name = summary["experiment_name"]
    resumed = run_official_bfcl_experiment(
        cfg,
        out_dir=out_dir,
        ckpt_dir=out_dir / "checkpoints",
        device=torch.device("cpu"),
        resume=True,
        local_pull_dir=pull_dir,
    )
    assert resumed["experiment_name"] == summary["experiment_name"]
    pulled_file = pull_dir / summary["experiment_name"] / "results_summary.json"
    assert pulled_file.exists()
    assert json.loads(pulled_file.read_text(encoding="utf-8"))["benchmark"] == "bfcl_official"


def test_bfcl_official_predict_and_predict_batch_parity(tmp_path: Path) -> None:
    """Verify ARConstrainedBaseline and PSDPredictor predict() vs predict_batch() parity on official BFCL."""
    from ptrslot.benchmarks.baselines import ARConstrainedBaseline, PSDPredictor
    from ptrslot.benchmarks.bfcl_official import BFCL_ACTION_LABELS, BFCL_ROUTE_LABELS
    from ptrslot.core.heads import DualExternalHeads
    from ptrslot.core.schema import CausalPromptEncoder
    from tests.conftest import make_tiny_qwen3

    torch.manual_seed(7)
    fixture_dir = build_synthetic_bfcl_official_fixture(tmp_path / "bfcl_par")
    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    samples = [subsets[c][0] for c in BFCL_OFFICIAL_DEFAULT_CATEGORIES]

    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    model = make_tiny_qwen3(vocab_size=len(tok), hidden_size=128)
    enc = CausalPromptEncoder(tok)
    heads = DualExternalHeads(
        hidden_size=128,
        num_routes=len(BFCL_ROUTE_LABELS),
        num_actions=len(BFCL_ACTION_LABELS),
        proj_dim=32,
        bottleneck=16,
        dropout=0.0,
    )
    heads.eval()

    psd = PSDPredictor(
        model, heads, enc, tok, benchmark="bfcl_official", max_stage2_steps=16, device=torch.device("cpu")
    )
    single_psd = [psd.predict(s) for s in samples]
    batch_psd = psd.predict_batch(samples, batch_size=3)
    for sp, bp in zip(single_psd, batch_psd):
        assert sp["route"] == bp["route"]
        assert sp["selected_slots"] == bp["selected_slots"]
        assert sp["calls"] == bp["calls"]

    ar = ARConstrainedBaseline(
        model, tok, benchmark="bfcl_official", max_id_steps=16, max_arg_steps=16, max_calls=4, device=torch.device("cpu")
    )
    single_ar = [ar.predict(s) for s in samples]
    batch_ar = ar.predict_batch(samples, batch_size=3)
    for sa, ba in zip(single_ar, batch_ar):
        assert sa["route"] == ba["route"]
        assert sa["calls"] == ba["calls"]


def test_remote_run_official_bfcl_bf16_sr_full_and_gc_3c_only(tmp_path: Path) -> None:
    """Verify bf16_sr_full QAT mode, gc_3c_only flag, and g4_cu runtime reporting end-to-end on CPU."""
    from tests.conftest import make_tiny_qwen3

    random.seed(42)
    torch.manual_seed(42)
    fixture_dir = build_synthetic_bfcl_official_fixture(tmp_path / "bfcl_sr_fix")
    cfg = load_config_yaml(REPO_ROOT / "configs" / "official_bfcl" / "qwen3_8b_bfcl_official.yaml")
    assert isinstance(cfg, ExperimentConfig)
    cfg.dataset.bfcl_data_dir = str(fixture_dir)
    cfg.dataset.auto_download = False
    cfg.train.proj_dim = 32
    cfg.train.bottleneck = 16
    cfg.train.lora_r = 4
    cfg.train.lora_alpha = 8
    cfg.train.epochs_3a = 1
    cfg.train.epochs_3b = 1
    cfg.train.epochs_3c = 1
    cfg.train.batch_size = 2
    cfg.train.qat_batch_size = 2
    cfg.train.grad_accum = 1
    cfg.train.quant_group_size = 32
    cfg.train.use_amp = False
    cfg.eval.run_permutation = False
    cfg.eval.run_latency = False
    cfg.eval.max_stage2_steps = 12
    cfg.eval.max_ar_id_steps = 12

    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    splits = build_official_bfcl_splits(subsets, seed=42)
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny_model = make_tiny_qwen3(vocab_size=len(tok), hidden_size=128)

    summary = run_official_bfcl_experiment(
        cfg,
        out_dir=tmp_path / "out",
        ckpt_dir=tmp_path / "ckpt",
        device=torch.device("cpu"),
        splits=splits,
        base_model_cpu=tiny_model,
        tokenizer=tok,
        gc_3c_only=True,
        qat_mode="bf16_sr_full",
    )
    assert summary["training_summary"]["stage_3c"]["qat_mode"] == "bf16_sr_full"
    assert summary["meta"]["qat_mode"] == "bf16_sr_full"
    assert summary["meta"]["gc_3c_only"] is True
    assert "g4_cu" in summary["runtime"] and summary["runtime"]["g4_cu"] >= 0.0
    assert set(summary["paradigms"].keys()) == {
        "ar_gbnf",
        "ar_gbnf_ptq_w4a16",
        "ar_gbnf_qat_w4a16",
        "pointer_only",
        "psd_bf16",
        "psd_ptq_w4a16",
        "psd_qat_w4a16",
    }
