"""Tests for ExactStringTrie, SlotGrammar, SingleKVSlotDecoder, and UTF-8 JSON safety."""

from __future__ import annotations

import json
import re

import torch
import torch.nn as nn

from ptrslot.core.constrained_decoder import (
    BalancedJsonGrammar,
    ExactStringTrie,
    FiniteTrieGrammar,
    SingleKVSlotDecoder,
    SlotDecodeSpec,
    json_balanced_complete,
)
from tests.conftest import make_tiny_qwen3


def test_exact_string_trie_and_json_balance() -> None:
    trie = ExactStringTrie(["open", "close", "set:10", "set:100"])
    assert trie.walk("op") is not None
    assert trie.walk("xyz") is None
    assert trie.is_complete("open")
    assert not trie.is_complete("ope")
    assert trie.can_extend(trie.walk("set:"), "10")
    assert not trie.can_extend(trie.walk("set:"), "99")

    assert json_balanced_complete('{"k":"v"}')
    assert json_balanced_complete('{"nested":{"a":1},"s":"}not_close"}')
    assert not json_balanced_complete('{"k":"v"')
    assert not json_balanced_complete('{"k":"v"}}')


def test_single_kv_multi_slot_injection_and_grammar_enforcement(qwen_tokenizer) -> None:
    torch.manual_seed(11)
    model = make_tiny_qwen3(vocab_size=qwen_tokenizer.vocab_size, hidden_size=128)
    decoder = SingleKVSlotDecoder(
        qwen_tokenizer,
        eos_id=qwen_tokenizer.eos_token_id,
        token_pool_filter_re=re.compile(r"^[a-z0-9_:;=#]+$"),
    )

    # Simulate Stage 1 prefill producing a shared KV cache
    stage1_ids = qwen_tokenizer.encode("Catalog #00 alpha #01 beta Query: run both", add_special_tokens=False)
    with torch.no_grad():
        s1_out = model(input_ids=torch.tensor([stage1_ids], dtype=torch.long), use_cache=True)
    stage1_len = len(stage1_ids)
    assert s1_out.past_key_values.get_seq_length() == stage1_len

    # Slot 0 must pick from {"run;", "stop;"} (stops on ';'), Slot 1 from {"open", "close"} (stops on EOS)
    specs = [
        SlotDecodeSpec(
            slot_id=0,
            prefix="#00=",
            grammar=FiniteTrieGrammar(["run;", "stop;"], stop_suffix=";", allow_eos_on_end=False),
            max_steps=8,
        ),
        SlotDecodeSpec(
            slot_id=1,
            prefix="#01=",
            grammar=FiniteTrieGrammar(["open", "close"], allow_eos_on_end=True),
            max_steps=8,
        ),
    ]
    res = decoder.decode_slots(
        model,
        s1_out.past_key_values,
        specs,
        header_prefix="\n<s2>exec:",
    )

    assert res.slot_outputs[0] in {"run;", "stop;"}
    assert res.slot_outputs[1] in {"open", "close"}
    assert res.text == f"\n<s2>exec:#00={res.slot_outputs[0]}#01={res.slot_outputs[1]}"
    # Verify ZERO Stage 1 re-prefill: KV cache grew strictly by injected prefixes + non-EOS generated tokens
    assert res.kv_seq_len is not None
    assert res.kv_seq_len > stage1_len
    assert res.kv_seq_len <= stage1_len + res.n_injected_tokens + res.n_gen_tokens


class _ScriptedLogitsModel(nn.Module):
    """Minimal causal model that emits scripted token IDs in sequence while advancing a tuple KV cache."""

    def __init__(self, vocab_size: int, scripted_ids: list[int]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.scripted_ids = list(scripted_ids)
        self.cursor = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = True):
        bsz, seq_len = input_ids.shape
        prev_len = past_key_values[0][0].shape[-2] if past_key_values is not None else 0
        new_len = prev_len + seq_len

        logits = torch.full((bsz, seq_len, self.vocab_size), -10.0)
        if self.cursor < len(self.scripted_ids):
            target_id = self.scripted_ids[self.cursor]
            self.cursor += 1
        else:
            target_id = 0
        logits[0, -1, target_id] = 10.0

        # Minimal tuple KV cache tracking exact sequence length
        kv = ((torch.zeros(1, 1, new_len, 1), torch.zeros(1, 1, new_len, 1)),)
        return type("Out", (), {"logits": logits, "past_key_values": kv})()


def test_balanced_json_utf8_multibyte_safety(qwen_tokenizer) -> None:
    # '窖' is 3 UTF-8 bytes (0xE7, 0xAA, 0x96); SyntheticByteTokenizer splits it across 3 token IDs!
    target_payload = '"酒窖","n":3}'
    scripted_ids = qwen_tokenizer.encode(target_payload, add_special_tokens=False) + [qwen_tokenizer.eos_token_id]
    assert len(qwen_tokenizer.encode("窖", add_special_tokens=False)) == 3

    model = _ScriptedLogitsModel(qwen_tokenizer.vocab_size, scripted_ids)
    decoder = SingleKVSlotDecoder(qwen_tokenizer, eos_id=qwen_tokenizer.eos_token_id)

    # Seed an initial Stage 1 KV cache of length 10
    init_kv = ((torch.zeros(1, 1, 10, 1), torch.zeros(1, 1, 10, 1)),)
    prefix = '\n<s2>note:{"text":'
    res = decoder.decode_json(
        model,
        init_kv,
        prefix,
        grammar=BalancedJsonGrammar(prefix),
        max_tokens=40,
    )

    assert "\ufffd" not in res.text
    json_str = res.text[res.text.index("{") :]
    parsed = json.loads(json_str)
    assert parsed == {"text": "酒窖", "n": 3}
    assert res.kv_seq_len == 10 + res.n_injected_tokens + len(scripted_ids) - 1


def test_decode_json_lead_enum_works_with_restrictive_slot_filter(qwen_tokenizer) -> None:
    # Restrictive slot filter intentionally excludes '"' and '}' — decode_json must use all_tokens!
    decoder = SingleKVSlotDecoder(
        qwen_tokenizer,
        eos_id=qwen_tokenizer.eos_token_id,
        token_pool_filter_re=re.compile(r"^[a-z0-9_:;=#]+$"),
    )
    # Model tries to emit illegal token 'z', so grammar MUST intervene and guide it to valid enum 'save"}'
    model = _ScriptedLogitsModel(qwen_tokenizer.vocab_size, [ord("z")] * 20)
    init_kv = ((torch.zeros(1, 1, 5, 1), torch.zeros(1, 1, 5, 1)),)
    prefix = '\n<s2>mem:{"action":"'
    gram = BalancedJsonGrammar(
        prefix,
        lead_enum_trie=ExactStringTrie(['save"}']),
    )
    res = decoder.decode_json(model, init_kv, prefix, grammar=gram, max_tokens=16)
    parsed = json.loads(res.text[res.text.index("{") :])
    assert parsed == {"action": "save"}
    assert res.grammar_interventions > 0
