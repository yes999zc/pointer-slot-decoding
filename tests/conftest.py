"""Shared deterministic fixtures for Pointer-Slot Decoding unit tests."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import pytest
from transformers import Qwen3Config, Qwen3ForCausalLM


class SyntheticByteTokenizer:
    """Deterministic byte-level tokenizer with optional Qwen3 FIM/Box sentinel tokens.

    IDs 0..255 represent raw UTF-8 bytes so multi-byte characters (e.g. CJK '窖') split
    naturally across 3 consecutive token IDs — exercising real BPE UTF-8 boundary handling.
    IDs 256+ hold optional special sentinel tokens and a few multi-character ASCII chunks.
    """

    def __init__(self, include_qwen_sentinels: bool = True) -> None:
        self._id_to_bytes: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self._str_to_id: Dict[str, int] = {}
        self._id_to_special: Dict[int, str] = {}
        self.all_special_ids: List[int] = []

        next_id = 256
        # Reserve pad & unk
        self.pad_token = "<pad>"
        self.pad_token_id = next_id
        self._str_to_id[self.pad_token] = next_id
        self._id_to_special[next_id] = self.pad_token
        self.all_special_ids.append(next_id)
        next_id += 1

        self.unk_token = "<unk>"
        self.unk_token_id = next_id
        self._str_to_id[self.unk_token] = next_id
        self._id_to_special[next_id] = self.unk_token
        self.all_special_ids.append(next_id)
        next_id += 1

        if include_qwen_sentinels:
            specials = (
                "<|fim_prefix|>",
                "<|fim_middle|>",
                "<|fim_suffix|>",
                "<|box_start|>",
                "<|box_end|>",
                "<|im_end|>",
            )
            for sp in specials:
                self._str_to_id[sp] = next_id
                self._id_to_special[next_id] = sp
                self.all_special_ids.append(next_id)
                next_id += 1
            self.eos_token = "<|im_end|>"
            self.eos_token_id = self._str_to_id["<|im_end|>"]
        else:
            self.eos_token = "</s>"
            self.eos_token_id = next_id
            self._str_to_id[self.eos_token] = next_id
            self._id_to_special[next_id] = self.eos_token
            self.all_special_ids.append(next_id)
            next_id += 1

        # Add a few multi-char ASCII BPE-like tokens for Trie merge testing
        self._multi_tokens: Dict[str, int] = {}
        for chunk in ("run", "stop", "open", "close", '","', '"}'):
            self._multi_tokens[chunk] = next_id
            self._id_to_bytes[next_id] = chunk.encode("utf-8")
            next_id += 1

        self.vocab_size = next_id

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> Dict[str, int]:
        vocab = dict(self._str_to_id)
        vocab.update(self._multi_tokens)
        for i in range(32, 127):
            vocab.setdefault(chr(i), i)
        return vocab

    def convert_tokens_to_ids(self, token: str) -> Optional[int]:
        if token in self._str_to_id:
            return self._str_to_id[token]
        if token in self._multi_tokens:
            return self._multi_tokens[token]
        if len(token) == 1 and ord(token) < 128:
            return ord(token)
        return self.unk_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        ids: List[int] = []
        i = 0
        n = len(text)
        specials_sorted = sorted(self._str_to_id.keys(), key=len, reverse=True)
        while i < n:
            matched_sp = None
            for sp in specials_sorted:
                if text.startswith(sp, i):
                    matched_sp = sp
                    break
            if matched_sp is not None:
                ids.append(self._str_to_id[matched_sp])
                i += len(matched_sp)
                continue
            ch_bytes = text[i].encode("utf-8")
            ids.extend(ch_bytes)
            i += 1
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out_chunks: List[str] = []
        byte_buf = bytearray()
        for tid in token_ids:
            tid_i = int(tid)
            if tid_i in self._id_to_special:
                if byte_buf:
                    out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                if not skip_special_tokens:
                    out_chunks.append(self._id_to_special[tid_i])
            elif tid_i in self._id_to_bytes:
                byte_buf.extend(self._id_to_bytes[tid_i])
        if byte_buf:
            out_chunks.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(out_chunks)


@pytest.fixture
def qwen_tokenizer() -> SyntheticByteTokenizer:
    return SyntheticByteTokenizer(include_qwen_sentinels=True)


@pytest.fixture
def generic_tokenizer() -> SyntheticByteTokenizer:
    return SyntheticByteTokenizer(include_qwen_sentinels=False)


def make_tiny_qwen3(vocab_size: int = 320, hidden_size: int = 128) -> Qwen3ForCausalLM:
    """Create a fast, deterministic 2-layer Qwen3ForCausalLM for CPU tests."""
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        tie_word_embeddings=True,
        use_cache=True,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model
