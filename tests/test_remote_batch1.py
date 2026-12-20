"""Unit & CPU pre-flight tests for Batch 1 CUDA runner and fast grammar decoding."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from scripts.remote_run_batch1 import (
    BATCH1_TASKS,
    _format_ar_prompt_and_target_ids,
    resolve_batch1_task_config,
    run_local_cpu_smoke,
)

from ptrslot.benchmarks.bfcl_mcp import build_mcp_slot_grammar
from ptrslot.benchmarks.gui_control import GuiActionSlotGrammar
from ptrslot.core.constrained_decoder import ExactStringTrie, SingleKVSlotDecoder
from ptrslot.core.schema import Candidate


def test_all_batch1_tasks_resolve_cleanly() -> None:
    assert len(BATCH1_TASKS) == 13
    for t in BATCH1_TASKS:
        cfg = resolve_batch1_task_config(t)
        assert cfg.scale_tag == "0.3B"
        assert cfg.model_name_or_path == "taobao-mnn/MNN-Pocket-0.3B"
        assert cfg.dataset.n_train == 2400
        assert cfg.dataset.n_valid == 480
        assert cfg.dataset.n_test == 600


def test_mcp_integer_and_boolean_grammar_allows_termination(qwen_tokenizer) -> None:
    cand = Candidate(
        slot_id=0,
        item_id="linear.search_issues",
        text="Search issues | args(limit:integer, private:boolean, query:string)",
        group_id="linear",
        metadata={
            "arg_types": {"limit": "integer", "private": "boolean", "query": "string"},
            "required_args": ["query"],
        },
    )
    gram = build_mcp_slot_grammar(cand, json_prefix="{")
    decoder = SingleKVSlotDecoder(qwen_tokenizer, eos_id=qwen_tokenizer.eos_token_id)
    comma_id = qwen_tokenizer.encode(",", add_special_tokens=False)[0]
    close_id = qwen_tokenizer.encode("}", add_special_tokens=False)[0]
    digit_id = qwen_tokenizer.encode("5", add_special_tokens=False)[0]

    # Before any digits: comma/close must be blocked, digits allowed
    allowed_empty = gram.allowed_token_ids('"limit":', decoder.all_tokens, decoder.eos_id)
    assert allowed_empty is not None
    assert digit_id in allowed_empty
    assert comma_id not in allowed_empty
    assert close_id not in allowed_empty

    # After digits ("25"): comma AND closing brace MUST be allowed so decoder never traps
    allowed_after_int = gram.allowed_token_ids('"limit":25', decoder.all_tokens, decoder.eos_id)
    assert allowed_after_int is not None
    assert comma_id in allowed_after_int
    assert close_id in allowed_after_int

    # After complete boolean ("true"): comma AND closing brace MUST be allowed
    allowed_after_bool = gram.allowed_token_ids('"private":true', decoder.all_tokens, decoder.eos_id)
    assert allowed_after_bool is not None
    assert comma_id in allowed_after_bool
    assert close_id in allowed_after_bool


def test_indexed_token_pool_matches_linear_scan(qwen_tokenizer) -> None:
    decoder = SingleKVSlotDecoder(qwen_tokenizer, eos_id=qwen_tokenizer.eos_token_id)
    plain_pool = list(decoder.all_tokens)

    trie = ExactStringTrie(["ABSTAIN", "ESCALATE", "linear.create_issue=", "linear.update_issue="])
    for pref in ("", "A", "linear.", "linear.create_"):
        fast_ids = set(trie.legal_token_ids(pref, decoder.all_tokens, eos_id=decoder.eos_id))
        slow_ids = set(trie.legal_token_ids(pref, plain_pool, eos_id=decoder.eos_id))
        assert fast_ids == slow_ids

    gui_gram = GuiActionSlotGrammar(role="input")
    disallowed = gui_gram.disallowed_token_ids('type("hello', decoder.all_tokens, decoder.eos_id)
    allowed = set(gui_gram.allowed_token_ids('type("hello', plain_pool, decoder.eos_id) or [])
    all_ids = {tid for tid, _ in plain_pool}
    assert disallowed is not None
    assert all_ids - set(disallowed) == allowed


def test_remote_batch1_local_cpu_smoke(tmp_path: Path, qwen_tokenizer) -> None:
    torch.manual_seed(42)
    res = run_local_cpu_smoke(tmp_path)
    smoke_file = tmp_path / "smoke_report.json"
    assert smoke_file.exists()
    reloaded = json.loads(smoke_file.read_text(encoding="utf-8"))
    assert len(reloaded["resolved_tasks"]) == len(BATCH1_TASKS)
    for bm in ("bfcl_mcp", "gui_control"):
        assert bm in reloaded["benchmarks"]
        assert reloaded["benchmarks"][bm]["psd_keys"] == [
            "pointer_only",
            "psd_bf16",
            "psd_ptq_w4a16",
            "psd_qat_w4a16",
        ]
    assert res["resolved_tasks"] == reloaded["resolved_tasks"]

    # Also spot-check AR prompt/target formatter on a synthetic sample
    from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset

    ds = build_near_neighbor_mcp_dataset(n_train=4, n_valid=2, n_test=2, catalog_size=8, seed=7)
    enc = _format_ar_prompt_and_target_ids(
        ds["train"][0],
        qwen_tokenizer,
        "bfcl_mcp",
        shuffle_candidates=True,
        rng=random.Random(7),
        eos_id=qwen_tokenizer.eos_token_id,
    )
    assert enc["prompt_len"] > 0
    assert enc["target_ids"][-1] == qwen_tokenizer.eos_token_id
    assert sum(enc["target_mask"]) >= 1


def test_batched_predictors_match_single_sample_parity(qwen_tokenizer) -> None:
    from ptrslot.benchmarks.baselines import ARConstrainedBaseline, PSDPredictor
    from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset
    from ptrslot.benchmarks.gui_control import build_gui_control_dataset
    from ptrslot.core.heads import DualExternalHeads
    from ptrslot.core.schema import CausalPromptEncoder
    from tests.conftest import make_tiny_qwen3

    torch.manual_seed(11)
    model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=64)
    model.eval()
    encoder = CausalPromptEncoder(qwen_tokenizer)

    for bm, ds in (
        ("bfcl_mcp", build_near_neighbor_mcp_dataset(n_train=6, n_valid=2, n_test=6, catalog_size=6, seed=9)),
        ("gui_control", build_gui_control_dataset(n_train=6, n_valid=2, n_test=6, catalog_size=6, seed=9)),
    ):
        samples = ds["test"][:5]
        # 1. ARConstrainedBaseline parity
        ar = ARConstrainedBaseline(model, qwen_tokenizer, benchmark=bm, max_id_steps=12, max_arg_steps=10)
        seq_ar = [ar.predict(s) for s in samples]
        bat_ar = ar.predict_batch(samples, batch_size=3)
        assert len(seq_ar) == len(bat_ar)
        for a, b in zip(seq_ar, bat_ar):
            assert a["route"] == b["route"]
            assert a["selected_item_ids"] == b["selected_item_ids"]
            assert a["raw_text"] == b["raw_text"]
            if bm == "bfcl_mcp":
                assert a["calls"] == b["calls"]
            else:
                assert a["actions"] == b["actions"]

        # 2. PSDPredictor parity
        heads = DualExternalHeads(hidden_size=64, num_routes=3, num_actions=(8 if bm == "bfcl_mcp" else 9))
        heads.eval()
        psd = PSDPredictor(model, heads, encoder, qwen_tokenizer, benchmark=bm, max_stage2_steps=10)
        seq_psd = [psd.predict(s) for s in samples]
        bat_psd = psd.predict_batch(samples, batch_size=3)
        assert len(seq_psd) == len(bat_psd)
        for a, b in zip(seq_psd, bat_psd):
            assert a["route"] == b["route"]
            assert a["selected_slots"] == b["selected_slots"]
            assert a["selected_item_ids"] == b["selected_item_ids"]
            assert a["raw_stage2"] == b["raw_stage2"]
            if bm == "bfcl_mcp":
                assert a["calls"] == b["calls"]
            else:
                assert a["actions"] == b["actions"]

