"""Unit & integration tests for Benchmark #3 (GUI / UI Element Control extending GUI-JEV)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from ptrslot.benchmarks.gui_control import (
    GUI_ROUTE_TO_IDX,
    SPLIT_GUI_SCREENS,
    GuiActionSlotGrammar,
    build_gui_control_dataset,
    build_gui_slot_grammar,
    build_gui_slot_specs,
    load_gui_tree_jsonl,
    parse_gui_stage2,
    score_gui_predictions,
    serialize_gui_stage2_segments,
)
from ptrslot.core.constrained_decoder import SingleKVSlotDecoder
from ptrslot.core.schema import CausalPromptEncoder
from ptrslot.core.trainer import encode_training_sample
from ptrslot.eval.leakage_audit import audit_split_leakage
from ptrslot.eval.permutation import permute_sample_candidates
from tests.conftest import make_tiny_qwen3


def test_gui_dataset_builder_slices_siblings_counterfactuals_and_zero_leakage() -> None:
    all_apps = {app for split_apps in SPLIT_GUI_SCREENS.values() for app in split_apps}
    for req_app in (
        "ecommerce_checkout",
        "cloud_console",
        "crm_dashboard",
        "settings_panel",
        "calendar_email",
        "document_editor",
    ):
        assert req_app in all_apps, f"Missing expected GUI app {req_app!r}"

    ds = build_gui_control_dataset(
        n_train=48,
        n_valid=24,
        n_test=32,
        catalog_size=36,
        counterfactual_ratio=0.25,
        seed=42,
    )
    assert len(ds["train"]) == 48
    assert len(ds["valid"]) == 24
    assert len(ds["test"]) == 32

    # Determinism check
    ds_dup = build_gui_control_dataset(
        n_train=48, n_valid=24, n_test=32, catalog_size=36, counterfactual_ratio=0.25, seed=42
    )
    assert [s.query for s in ds["test"]] == [s.query for s in ds_dup["test"]]

    # Verify sibling stress, click-only vs free-arg slices, chained 2-element screens, and 25% counterfactuals
    for split_name, samples in ds.items():
        pos_by_id = {s.sample_id: s for s in samples if not s.is_counterfactual}
        cfs = [s for s in samples if s.is_counterfactual]
        escs = [s for s in samples if s.route_idx == GUI_ROUTE_TO_IDX["escalate"]]
        click_slice = [s for s in samples if s.metadata.get("slice") == "pointer_only_compatible"]
        free_slice = [s for s in samples if s.metadata.get("slice") == "free_arg"]
        chained = [s for s in samples if s.metadata.get("is_chained")]

        assert len(cfs) == round(len(samples) * 0.25), f"Unexpected CF count in {split_name}"
        assert len(escs) >= 1
        assert len(click_slice) >= 3
        assert len(free_slice) >= 3
        assert len(chained) >= 2

        for s in samples:
            assert len(s.candidates) == 36
            # Verify dense near-neighbor identical-label sibling controls across distinct group_id cards
            labels = [c.metadata.get("label") for c in s.candidates]
            assert labels.count("Save") >= 2 or labels.count("Edit") >= 2 or labels.count("Delete") >= 2

        for cf in cfs:
            parent = pos_by_id[cf.metadata["counterfactual_of"]]
            assert cf.query == parent.query
            assert cf.target_slots == []
            assert cf.route_idx == GUI_ROUTE_TO_IDX["abstain"]
            assert cf.stage2_segments == []
            parent_tgt_ids = {parent.candidates[i].item_id for i in parent.target_slots}
            cf_ids = {c.item_id for c in cf.candidates}
            assert parent_tgt_ids.isdisjoint(cf_ids)

    # Split-leakage audit across (train + valid) vs test AND train vs valid
    rep_test = audit_split_leakage(ds["train"], ds["test"], valid_samples=ds["valid"])
    assert rep_test["passed"] is True, f"GUI leakage vs test: {rep_test}"
    assert all(v == 0 for v in rep_test["checks"].values())

    rep_val = audit_split_leakage(ds["train"], ds["valid"])
    assert rep_val["passed"] is True, f"GUI leakage train vs valid: {rep_val}"
    assert all(v == 0 for v in rep_val["checks"].values())


def test_load_gui_tree_jsonl_and_distractor_wrapping(tmp_path: Path) -> None:
    tree_path = tmp_path / "mind2web_sample.jsonl"
    rows = [
        {
            "id": "m2w_0",
            "app": "checkout",
            "instruction": "Enter '42 Oak St' into shipping address and click Save.",
            "elements": [
                {"id": "el_addr", "role": "input", "label": "Address", "section": "shipping"},
                {"id": "el_save", "role": "button", "label": "Save", "section": "shipping"},
                {"id": "el_bill_save", "role": "button", "label": "Save", "section": "billing"},
            ],
            "target_actions": [
                {"element_id": "el_addr", "op": "type", "value": "42 Oak St"},
                {"element_id": "el_save", "op": "click"},
            ],
        },
        {
            "id": "m2w_1",
            "app": "checkout",
            "instruction": "Click the shipping Edit button.",
            "elements": [
                {"id": "el_edit", "role": "button", "label": "Edit", "section": "shipping"},
                {"id": "el_bill_edit", "role": "button", "label": "Edit", "section": "billing"},
            ],
            "target_actions": [{"element_id": "el_edit", "op": "click"}],
        },
        {
            "id": "m2w_2",
            "app": "checkout",
            "instruction": "Click Export PDF (not visible on page).",
            "elements": [{"id": "el_save", "role": "button", "label": "Save", "section": "shipping"}],
            "target_actions": [],
        },
    ]
    tree_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    samples = load_gui_tree_jsonl(tree_path, catalog_size=24, counterfactual_ratio=0.5, seed=9)
    assert len(samples) == 4  # 3 base + 1 paired counterfactual
    by_id = {s.sample_id: s for s in samples}
    assert len(by_id["m2w_0"].candidates) == 24
    assert by_id["m2w_0"].metadata["slice"] == "free_arg"
    assert by_id["m2w_0"].metadata["is_chained"] is True
    assert by_id["m2w_1"].metadata["slice"] == "pointer_only_compatible"
    assert by_id["m2w_2"].route_idx == GUI_ROUTE_TO_IDX["abstain"]


def test_gui_stage2_grammar_roundtrip_and_pointer_only_vs_psd_scoring(qwen_tokenizer) -> None:
    ds = build_gui_control_dataset(n_train=16, n_valid=16, n_test=24, catalog_size=24, counterfactual_ratio=0.25, seed=17)
    test_samples = ds["test"]

    # Roundtrip serialize -> parse on all executable samples (click, toggle, clear, type, select, scroll, chained)
    for s in test_samples:
        if s.route_idx != GUI_ROUTE_TO_IDX["exec"]:
            continue
        raw = "".join(seg for seg, _ in s.stage2_segments)
        parsed = parse_gui_stage2(raw, s.candidates)
        assert parsed["valid_syntax"] is True, f"Failed parsing {raw!r}"
        assert parsed["hallucinated_ids"] == []
        got = sorted((a["item_id"], a["op"], a["arg"]) for a in parsed["actions"])
        gold = sorted((a["item_id"], a["op"], a["arg"]) for a in s.metadata["gold_actions"])
        assert got == gold

    # Grammar unit assertions across roles
    g_btn = GuiActionSlotGrammar(role="button")
    assert g_btn.should_stop("click") is True
    assert g_btn.should_stop("cli") is False

    g_inp = GuiActionSlotGrammar(role="input")
    assert g_inp.should_stop("clear") is True
    assert g_inp.should_stop('type("hello world")') is True
    assert g_inp.should_stop('type("hello') is False
    assert g_inp.allow_eos('type("hello') is False
    assert g_inp.allow_eos('type("hello")') is True

    g_sel = GuiActionSlotGrammar(role="select", options=("Portrait", "Landscape"))
    assert g_sel.should_stop('select("Portrait")') is True
    assert g_sel.should_stop('select("Other")') is False

    g_scr = GuiActionSlotGrammar(role="scrollable")
    assert g_scr.should_stop("scroll:down") is True
    assert g_scr.should_stop("scroll:diag") is False

    # Chained slot ordering puts input/select before Save button regardless of slot_id order
    chained_s = next(s for s in test_samples if s.metadata.get("is_chained"))
    header, specs = build_gui_slot_specs(chained_s.candidates, chained_s.target_slots)
    assert header == "\n<s2>gui:"
    assert len(specs) == 2
    first_role = chained_s.candidates[specs[0].slot_id].metadata["role"]
    second_role = chained_s.candidates[specs[1].slot_id].metadata["role"]
    assert first_role in ("input", "select") and second_role == "button"
    assert isinstance(build_gui_slot_grammar(chained_s.candidates[specs[0].slot_id]), GuiActionSlotGrammar)

    # Compare Pointer-Only (GUI-JEV style) vs Full PSD on identical test set
    ptr_only_preds = []
    psd_perfect_preds = []
    for s in test_samples:
        route_str = ("exec", "abstain", "escalate")[s.route_idx]
        gold_acts = s.metadata["gold_actions"]
        psd_perfect_preds.append({"route": route_str, "actions": gold_acts, "args_supported": True})

        if s.metadata.get("slice") == "pointer_only_compatible" and len(gold_acts) == 1:
            ptr_only_preds.append(
                {
                    "route": route_str,
                    "action": gold_acts[0]["op"],
                    "selected_slots": list(s.target_slots),
                    "actions": [{"item_id": gold_acts[0]["item_id"], "op": gold_acts[0]["op"], "arg": None}],
                    "args_supported": False,
                }
            )
        else:
            ptr_only_preds.append(
                {
                    "route": route_str,
                    "action": "none",
                    "selected_slots": list(s.target_slots),
                    "actions": [],
                    "args_supported": False,
                }
            )

    sc_ptr = score_gui_predictions(test_samples, ptr_only_preds)
    assert sc_ptr["element_id_exact_pct"] == 100.0
    assert sc_ptr["click_only_acc_pct"] == 100.0
    assert sc_ptr["free_arg_em_pct"] is None
    assert sc_ptr["e2e_exact_pct"] < 100.0  # Pure-pointer fails free-arg slice!

    sc_psd = score_gui_predictions(test_samples, psd_perfect_preds)
    assert sc_psd["element_id_exact_pct"] == 100.0
    assert sc_psd["click_only_acc_pct"] == 100.0
    assert sc_psd["free_arg_em_pct"] == 100.0
    assert sc_psd["e2e_exact_pct"] == 100.0
    assert sc_psd["near_neighbor_sibling_err_pct"] == 0.0
    assert sc_psd["hallucination_rate_pct"] == 0.0
    assert sc_psd["abstention_acc_pct"] == 100.0

    # Sibling confusion & hallucination checks
    bad_preds = list(psd_perfect_preds)
    idx_exec = next(i for i, s in enumerate(test_samples) if s.route_idx == GUI_ROUTE_TO_IDX["exec"])
    s_ex = test_samples[idx_exec]
    g_id = s_ex.metadata["gold_actions"][0]["item_id"]
    g_grp = next(c.group_id for c in s_ex.candidates if c.item_id == g_id)
    sib_id = next(c.item_id for c in s_ex.candidates if c.item_id != g_id and c.group_id == g_grp)
    bad_preds[idx_exec] = {
        "route": "exec",
        "actions": [{"item_id": sib_id, "op": "click", "arg": None}],
        "args_supported": True,
    }
    sc_bad = score_gui_predictions(test_samples, bad_preds)
    assert sc_bad["near_neighbor_sibling_err_pct"] > 0.0
    assert serialize_gui_stage2_segments([]) == []
    with pytest.raises(ValueError):
        score_gui_predictions(test_samples, psd_perfect_preds[:-1])


def test_gui_payload_survives_dynamic_shuffle_and_permutation_intact(qwen_tokenizer) -> None:
    ds = build_gui_control_dataset(n_train=32, n_valid=8, n_test=8, catalog_size=24, counterfactual_ratio=0.0, seed=42)
    encoder = CausalPromptEncoder(qwen_tokenizer)

    # Specifically inspect type(...) samples whose literal payload contains `#NN` (e.g. `#13`, `#18`)
    type_samples = [
        s
        for s in ds["train"]
        if any(a["op"] == "type" and a["arg"] and "#" in a["arg"] for a in s.metadata["gold_actions"])
    ]
    assert len(type_samples) >= 4

    for idx, sample in enumerate(type_samples):
        gold_text = next(a["arg"] for a in sample.metadata["gold_actions"] if a["op"] == "type")
        # 1. Dynamic shuffle in trainer.encode_training_sample must NOT mutate target payload text
        enc = encode_training_sample(
            encoder, sample, include_stage2=True, shuffle_candidates=True, rng=random.Random(100 + idx)
        )
        decoded_s2 = qwen_tokenizer.decode(enc["s2_ids"], skip_special_tokens=True)
        assert f'type("{gold_text}")' in decoded_s2, f"Payload corrupted by shuffle: {decoded_s2!r} vs {gold_text!r}"

        # 2. Permutation evaluator must NOT mutate target payload text either
        perm = permute_sample_candidates(sample, seed=200 + idx)
        perm_raw = "".join(seg for seg, _ in perm.stage2_segments)
        assert f'type("{gold_text}")' in perm_raw, f"Payload corrupted by permutation: {perm_raw!r}"
        parsed = parse_gui_stage2(perm_raw, perm.candidates)
        assert parsed["valid_syntax"] is True
        assert any(a["arg"] == gold_text for a in parsed["actions"])


def test_gui_grammar_blocks_fused_bpe_closing_tokens_and_decodes_with_single_kv(qwen_tokenizer) -> None:
    gram = GuiActionSlotGrammar(role="input")
    synthetic_pool = [
        (1, "hello"),
        (2, '"'),
        (3, ")"),
        (4, '")'),
        (5, '");'),
        (6, '") '),
        (7, '""'),
    ]
    allowed_in_str = gram.allowed_token_ids('type("abc', synthetic_pool, eos_id=999)
    assert allowed_in_str is not None
    # Legal continuations: plain text, exact closing quote `"`, exact closing `")`
    assert 1 in allowed_in_str and 2 in allowed_in_str and 4 in allowed_in_str
    # Fused tokens overshooting `")` MUST be blocked
    assert 5 not in allowed_in_str
    assert 6 not in allowed_in_str
    assert 7 not in allowed_in_str

    # Once closing `"` is emitted, ONLY `)` is allowed
    allowed_after_q = gram.allowed_token_ids('type("abc"', synthetic_pool, eos_id=999)
    assert allowed_after_q == [3]

    # Exercise GuiActionSlotGrammar directly through SingleKVSlotDecoder.decode_slots
    ds = build_gui_control_dataset(n_train=8, n_valid=8, n_test=16, catalog_size=16, counterfactual_ratio=0.0, seed=5)
    click_sample = next(s for s in ds["test"] if s.metadata["slice"] == "pointer_only_compatible" and s.metadata["gold_actions"][0]["op"] == "click")
    torch.manual_seed(0)
    model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=64)
    decoder = SingleKVSlotDecoder(qwen_tokenizer)
    prompt_ids = torch.tensor([qwen_tokenizer.encode("UI screen", add_special_tokens=False)], dtype=torch.long)
    with torch.no_grad():
        pref = model(input_ids=prompt_ids, use_cache=True)
    header, specs = build_gui_slot_specs(click_sample.candidates, click_sample.target_slots, max_steps=12)
    res = decoder.decode_slots(model, pref.past_key_values, specs, header_prefix=header, device=torch.device("cpu"))
    parsed = parse_gui_stage2(res.text, click_sample.candidates)
    assert parsed["valid_syntax"] is True
    assert parsed["actions"][0]["op"] == "click"

