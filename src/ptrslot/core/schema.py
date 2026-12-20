"""Domain-agnostic causal schema and prompt encoder for Pointer-Slot Decoding (PSD).

Supports:
  - Generic Candidate / CatalogSample dataclasses with zero domain hardcoding.
  - Configurable SentinelConfig per backbone family (defaulting to Qwen3/MNN-Pocket
    zero-vocab-expansion FIM/Box tokens with safe fallback for any tokenizer).
  - Exact bit-identity between Cold Prefill and Warm Prefix Cache:
        encoded.prefix_ids + encoded.suffix_ids == encoded.full_ids
  - Configurable causal ordering for Ablation A2:
        "entity_first" (default PSD: candidate sentinels precede route/action decision)
        "route_first"  (ablation: route/action decision precedes candidate sentinels)
  - Built-in control-token escaping to neutralize prompt-injection attacks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

CONTROL_TOKEN_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def escape_control_tokens(text: str, extra_tokens: Sequence[str] = ()) -> str:
    """Neutralize prompt-injection control tokens like ``<|fim_suffix|>`` and fallback ``[OPT]``/``[DECIDE]``."""
    escaped = CONTROL_TOKEN_RE.sub(r"<¦\1¦>", str(text))
    for tok in extra_tokens:
        if tok and tok in escaped:
            if "<" in tok or ">" in tok:
                safe_tok = tok.replace("<", "<¦").replace(">", "¦>")
            elif "[" in tok or "]" in tok:
                safe_tok = tok.replace("[", "[¦").replace("]", "¦]")
            else:
                safe_tok = f"{tok[0]}¦{tok[1:]}"
            escaped = escaped.replace(tok, safe_tok)
    return escaped


@dataclass
class Candidate:
    """A single candidate item in a dynamic catalog (API tool, device, doc span, etc.)."""

    slot_id: int
    item_id: str
    text: str
    group_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CatalogSample:
    """Domain-agnostic training/evaluation record for Pointer-Slot Decoding."""

    sample_id: str
    candidates: List[Candidate]
    query: str
    context: str = ""
    target_slots: List[int] = field(default_factory=list)
    route_idx: int = 0
    action_idx: int = 0
    stage2_segments: List[Tuple[str, bool]] = field(default_factory=list)
    system_header: str = ""
    is_counterfactual: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SentinelConfig:
    """Backbone-family sentinel tokens for zero-vocab-expansion Stage 1 layout."""

    state_token: str = "<|fim_prefix|>"
    query_token: str = "<|fim_middle|>"
    opt_start_token: str = "<|box_start|>"
    opt_end_token: str = "<|box_end|>"
    decide_token: str = "<|fim_suffix|>"
    eos_token: str = "<|im_end|>"
    none_label: str = "NONE"
    candidate_prompt: str = "Select target candidates"
    route_prompt: str = "Select route and action"
    # Safe ASCII fallback delimiters if a backbone lacks native FIM/Box special tokens
    fallback_state_text: str = "[STATE]\n"
    fallback_query_text: str = "\n[Q]"
    fallback_opt_start_text: str = "[OPT]"
    fallback_opt_end_text: str = "[/OPT]"
    fallback_decide_text: str = "[DECIDE]"

    @classmethod
    def qwen3_default(cls) -> "SentinelConfig":
        """Default zero-vocab-expansion Qwen3 / MNN-Pocket sentinel configuration."""
        return cls()

    @classmethod
    def llama3_default(cls) -> "SentinelConfig":
        """Sentinel configuration using Llama-3 reserved special tokens."""
        return cls(
            state_token="<|reserved_special_token_0|>",
            query_token="<|reserved_special_token_1|>",
            opt_start_token="<|reserved_special_token_2|>",
            opt_end_token="<|reserved_special_token_3|>",
            decide_token="<|reserved_special_token_4|>",
            eos_token="<|eot_id|>",
        )

    @classmethod
    def for_tokenizer(cls, tokenizer: Any) -> "SentinelConfig":
        """Select the best matching sentinel config for ``tokenizer`` without vocab expansion."""
        qwen = cls.qwen3_default()
        if all(_resolve_single_token_id(tokenizer, t) is not None for t in qwen.special_tokens):
            return qwen
        llama = cls.llama3_default()
        if all(_resolve_single_token_id(tokenizer, t) is not None for t in llama.special_tokens):
            return llama
        # Generic fallback: use tokenizer's own EOS token if available, and safe text delimiters
        eos_tok = getattr(tokenizer, "eos_token", None) or "</s>"
        return cls(eos_token=str(eos_tok))

    @property
    def special_tokens(self) -> Tuple[str, ...]:
        return (
            self.state_token,
            self.query_token,
            self.opt_start_token,
            self.opt_end_token,
            self.decide_token,
            self.eos_token,
        )


def _resolve_single_token_id(tokenizer: Any, token: str) -> Optional[int]:
    """Return integer token ID iff ``token`` maps to a valid non-UNK single token in ``tokenizer``."""
    if not token:
        return None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if hasattr(tokenizer, "get_vocab"):
        vocab = tokenizer.get_vocab()
        if token in vocab:
            tid = int(vocab[token])
            if unk_id is None or tid != int(unk_id):
                return tid
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        tid = tokenizer.convert_tokens_to_ids(token)
        if isinstance(tid, int) and tid >= 0 and (unk_id is None or tid != int(unk_id)):
            return tid
    return None


@dataclass
class EncodedStage1:
    """Tokenized Stage 1 representation split cleanly into cacheable prefix + dynamic suffix."""

    prefix_ids: List[int]
    suffix_ids: List[int]
    full_ids: List[int]
    opt_end_positions: List[int]
    opt_end_positions_in_suffix: List[int]
    decide_cand_pos: int
    decide_cand_pos_in_suffix: int
    decide_route_pos: int
    decide_route_pos_in_suffix: int
    causal_order: Literal["entity_first", "route_first"]
    num_candidates: int


class CausalPromptEncoder:
    """Domain-agnostic causal prompt encoder guaranteeing prefix+suffix bit-identity.

    Layout when ``causal_order="entity_first"`` (PSD default):
        [prefix_ids]  STATE + system_header + formatted candidate catalog
        [suffix_ids]  context/query
                      + Q + candidate_prompt + OPT(NONE)..OPT(#K-1) + DECIDE_CAND
                      + Q + route_prompt + DECIDE_ROUTE

    Layout when ``causal_order="route_first"`` (Ablation A2):
        [prefix_ids]  STATE + system_header + formatted candidate catalog
        [suffix_ids]  context/query
                      + Q + route_prompt + DECIDE_ROUTE
                      + Q + candidate_prompt + OPT(NONE)..OPT(#K-1) + DECIDE_CAND
    """

    def __init__(
        self,
        tokenizer: Any,
        sentinels: Optional[SentinelConfig] = None,
        causal_order: Literal["entity_first", "route_first"] = "entity_first",
        slot_width: int = 2,
        labeled_sentinels: bool = True,
    ) -> None:
        if causal_order not in ("entity_first", "route_first"):
            raise ValueError(f"Unsupported causal_order={causal_order!r}; expected 'entity_first' or 'route_first'")
        self.tok = tokenizer
        self.sentinels = sentinels if sentinels is not None else SentinelConfig.for_tokenizer(tokenizer)
        self.causal_order: Literal["entity_first", "route_first"] = causal_order
        self.slot_width = max(1, int(slot_width))
        self.labeled_sentinels = bool(labeled_sentinels)

        self._state_ids = self._resolve_sentinel_ids(self.sentinels.state_token, self.sentinels.fallback_state_text)
        self._query_ids = self._resolve_sentinel_ids(self.sentinels.query_token, self.sentinels.fallback_query_text)
        self._opt_start_ids = self._resolve_sentinel_ids(
            self.sentinels.opt_start_token, self.sentinels.fallback_opt_start_text
        )
        self._opt_end_ids = self._resolve_sentinel_ids(
            self.sentinels.opt_end_token, self.sentinels.fallback_opt_end_text
        )
        self._decide_ids = self._resolve_sentinel_ids(
            self.sentinels.decide_token, self.sentinels.fallback_decide_text
        )
        eos_single = _resolve_single_token_id(self.tok, self.sentinels.eos_token)
        if eos_single is None:
            eos_attr = getattr(self.tok, "eos_token_id", None)
            eos_single = int(eos_attr) if eos_attr is not None else self._encode_plain(self.sentinels.eos_token)[-1]
        self.eos_id: int = int(eos_single)

        # Extra non-angle sentinel literals to escape when using fallback delimiters
        self._extra_escape_tokens: Tuple[str, ...] = tuple(
            t
            for t in (
                self.sentinels.fallback_state_text.strip(),
                self.sentinels.fallback_query_text.strip(),
                self.sentinels.fallback_opt_start_text,
                self.sentinels.fallback_opt_end_text,
                self.sentinels.fallback_decide_text,
            )
            if t
        )

    def _encode_plain(self, text: str) -> List[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def _encode_safe(self, text: str) -> List[int]:
        safe = escape_control_tokens(text, extra_tokens=self._extra_escape_tokens)
        return self._encode_plain(safe)

    def _resolve_sentinel_ids(self, special_token: str, fallback_text: str) -> List[int]:
        tid = _resolve_single_token_id(self.tok, special_token)
        if tid is not None:
            return [tid]
        ids = self._encode_plain(fallback_text)
        if not ids:
            raise ValueError(f"Fallback delimiter {fallback_text!r} encoded to empty token sequence")
        return ids

    def format_slot_tag(self, slot_idx: int) -> str:
        return f"#{slot_idx:0{self.slot_width}d}"

    def format_candidate_line(self, slot_idx: int, cand: Candidate) -> str:
        tag = self.format_slot_tag(slot_idx)
        safe_id = escape_control_tokens(cand.item_id, extra_tokens=self._extra_escape_tokens)
        safe_text = escape_control_tokens(cand.text, extra_tokens=self._extra_escape_tokens)
        if cand.group_id:
            safe_grp = escape_control_tokens(cand.group_id, extra_tokens=self._extra_escape_tokens)
            return f"{tag} [{safe_grp}] {safe_id} | {safe_text}"
        return f"{tag} {safe_id} | {safe_text}"

    def format_static_prefix(
        self,
        candidates: Sequence[Candidate],
        system_header: str = "",
    ) -> str:
        lines: List[str] = []
        if system_header:
            lines.append(escape_control_tokens(system_header.rstrip("\n"), extra_tokens=self._extra_escape_tokens))
        for idx, cand in enumerate(candidates):
            lines.append(self.format_candidate_line(idx, cand))
        return "\n".join(lines) + "\n"

    def format_option_sentinel(self, slot_idx: int, cand: Candidate) -> str:
        """Format the inner text of an option sentinel ``OPT(...)``.

        When ``labeled_sentinels=True`` (default), appends the escaped ``cand.item_id``
        (and short ``cand.metadata["label"]`` when present, e.g., UI control labels) so
        each option sentinel carries direct lexical identity alongside its slot tag while
        preserving Warm Prefix KV-Cache bit-identity, zero vocabulary expansion, and exact
        ``entity_first`` / ``route_first`` causal ordering.
        """
        tag = self.format_slot_tag(slot_idx)
        if not self.labeled_sentinels:
            return tag
        safe_id = escape_control_tokens(cand.item_id, extra_tokens=self._extra_escape_tokens)
        label = cand.metadata.get("label") if isinstance(cand.metadata, dict) else None
        if label:
            safe_label = escape_control_tokens(str(label), extra_tokens=self._extra_escape_tokens)
            return f"{tag} {safe_id} {safe_label}"
        return f"{tag} {safe_id}"

    def _append_candidate_branch(
        self,
        suffix_ids: List[int],
        candidates: Sequence[Candidate],
    ) -> Tuple[List[int], int]:
        suffix_ids.extend(self._query_ids)
        suffix_ids.extend(self._encode_plain(self.sentinels.candidate_prompt))

        opt_end_positions_in_suffix: List[int] = []
        # Option 0: NONE sentinel
        suffix_ids.extend(self._opt_start_ids)
        suffix_ids.extend(self._encode_plain(self.sentinels.none_label))
        suffix_ids.extend(self._opt_end_ids)
        opt_end_positions_in_suffix.append(len(suffix_ids) - 1)

        # Options 1..K: #00 .. #(K-1) (with optional lexical sentinel label)
        for i, cand in enumerate(candidates):
            suffix_ids.extend(self._opt_start_ids)
            suffix_ids.extend(self._encode_plain(self.format_option_sentinel(i, cand)))
            suffix_ids.extend(self._opt_end_ids)
            opt_end_positions_in_suffix.append(len(suffix_ids) - 1)

        suffix_ids.extend(self._decide_ids)
        decide_cand_pos_in_suffix = len(suffix_ids) - 1
        return opt_end_positions_in_suffix, decide_cand_pos_in_suffix

    def _append_route_branch(self, suffix_ids: List[int]) -> int:
        suffix_ids.extend(self._query_ids)
        suffix_ids.extend(self._encode_plain(self.sentinels.route_prompt))
        suffix_ids.extend(self._decide_ids)
        return len(suffix_ids) - 1

    def render_stage1_text(
        self,
        candidates: Sequence[Candidate],
        query: str,
        context: str = "",
        system_header: str = "",
    ) -> Tuple[str, str]:
        """Render the exact human-readable ``(prefix_text, suffix_text)`` encoded by ``encode_stage1``."""
        prefix_body = self.format_static_prefix(candidates, system_header=system_header)
        prefix_text = f"{self.sentinels.state_token}{prefix_body}"

        header_parts: List[str] = []
        if context:
            header_parts.append(f"Context: {escape_control_tokens(context, extra_tokens=self._extra_escape_tokens)}")
        header_parts.append(f"Query: {escape_control_tokens(query, extra_tokens=self._extra_escape_tokens)}")
        suf_chunks: List[str] = ["\n".join(header_parts) + "\n"]

        cand_chunks: List[str] = [
            self.sentinels.query_token,
            self.sentinels.candidate_prompt,
            self.sentinels.opt_start_token,
            self.sentinels.none_label,
            self.sentinels.opt_end_token,
        ]
        for i, cand in enumerate(candidates):
            cand_chunks.append(self.sentinels.opt_start_token)
            cand_chunks.append(self.format_option_sentinel(i, cand))
            cand_chunks.append(self.sentinels.opt_end_token)
        cand_chunks.append(self.sentinels.decide_token)

        route_chunks: List[str] = [
            self.sentinels.query_token,
            self.sentinels.route_prompt,
            self.sentinels.decide_token,
        ]
        if self.causal_order == "entity_first":
            suf_chunks.extend(cand_chunks)
            suf_chunks.extend(route_chunks)
        else:
            suf_chunks.extend(route_chunks)
            suf_chunks.extend(cand_chunks)
        return prefix_text, "".join(suf_chunks)

    def encode_stage1(
        self,
        candidates: Sequence[Candidate],
        query: str,
        context: str = "",
        system_header: str = "",
    ) -> EncodedStage1:
        """Encode Stage 1 into exact cacheable ``prefix_ids`` + dynamic ``suffix_ids``.

        Guarantees ``prefix_ids + suffix_ids == full_ids`` bit-identically so Cold Prefill
        and Warm Prefix KV-Cache produce identical hidden states.
        """
        prefix_text = self.format_static_prefix(candidates, system_header=system_header)
        prefix_ids: List[int] = list(self._state_ids) + self._encode_plain(prefix_text)

        header_parts: List[str] = []
        if context:
            header_parts.append(f"Context: {escape_control_tokens(context, extra_tokens=self._extra_escape_tokens)}")
        header_parts.append(f"Query: {escape_control_tokens(query, extra_tokens=self._extra_escape_tokens)}")
        suffix_ids: List[int] = self._encode_plain("\n".join(header_parts) + "\n")

        num_candidates = len(candidates)
        if self.causal_order == "entity_first":
            opt_end_in_suffix, dec_cand_in_suffix = self._append_candidate_branch(suffix_ids, candidates)
            dec_route_in_suffix = self._append_route_branch(suffix_ids)
        else:
            dec_route_in_suffix = self._append_route_branch(suffix_ids)
            opt_end_in_suffix, dec_cand_in_suffix = self._append_candidate_branch(suffix_ids, candidates)

        plen = len(prefix_ids)
        full_ids = prefix_ids + suffix_ids
        return EncodedStage1(
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            full_ids=full_ids,
            opt_end_positions=[plen + p for p in opt_end_in_suffix],
            opt_end_positions_in_suffix=opt_end_in_suffix,
            decide_cand_pos=plen + dec_cand_in_suffix,
            decide_cand_pos_in_suffix=dec_cand_in_suffix,
            decide_route_pos=plen + dec_route_in_suffix,
            decide_route_pos_in_suffix=dec_route_in_suffix,
            causal_order=self.causal_order,
            num_candidates=num_candidates,
        )

    def encode_stage2(
        self,
        segments: Sequence[Tuple[str, bool]],
        append_eos: bool = True,
    ) -> Tuple[List[int], List[int]]:
        """Encode Stage 2 continuation segments ``(text, train_loss_flag)`` into ``(ids, loss_mask)``."""
        if not segments:
            return [], []
        ids: List[int] = []
        mask: List[int] = []
        for text, is_target in segments:
            seg_ids = self._encode_safe(text)
            ids.extend(seg_ids)
            mask.extend([1 if is_target else 0] * len(seg_ids))
        if append_eos:
            ids.append(self.eos_id)
            mask.append(1)
        return ids, mask


def render_psd_stage1_prompt_text(
    sample: CatalogSample,
    *,
    sentinels: Optional[SentinelConfig] = None,
    causal_order: Literal["entity_first", "route_first"] = "entity_first",
    slot_width: int = 2,
    labeled_sentinels: bool = True,
) -> Tuple[str, str]:
    """Render exact PSD Stage-1 ``(prefix_text, suffix_text)`` without requiring a tokenizer."""
    sc = sentinels if sentinels is not None else SentinelConfig.qwen3_default()
    extra_escape = tuple(
        t
        for t in (
            sc.fallback_state_text.strip(),
            sc.fallback_query_text.strip(),
            sc.fallback_opt_start_text,
            sc.fallback_opt_end_text,
            sc.fallback_decide_text,
        )
        if t
    )
    lines: List[str] = []
    if sample.system_header:
        lines.append(escape_control_tokens(sample.system_header.rstrip("\n"), extra_tokens=extra_escape))
    for idx, cand in enumerate(sample.candidates):
        tag = f"#{idx:0{max(1, int(slot_width))}d}"
        safe_id = escape_control_tokens(cand.item_id, extra_tokens=extra_escape)
        safe_text = escape_control_tokens(cand.text, extra_tokens=extra_escape)
        if cand.group_id:
            safe_grp = escape_control_tokens(cand.group_id, extra_tokens=extra_escape)
            lines.append(f"{tag} [{safe_grp}] {safe_id} | {safe_text}")
        else:
            lines.append(f"{tag} {safe_id} | {safe_text}")
    prefix_text = f"{sc.state_token}" + "\n".join(lines) + "\n"

    header_parts: List[str] = []
    if sample.context:
        header_parts.append(f"Context: {escape_control_tokens(sample.context, extra_tokens=extra_escape)}")
    header_parts.append(f"Query: {escape_control_tokens(sample.query, extra_tokens=extra_escape)}")
    suf_chunks: List[str] = ["\n".join(header_parts) + "\n"]

    cand_chunks: List[str] = [
        sc.query_token,
        sc.candidate_prompt,
        sc.opt_start_token,
        sc.none_label,
        sc.opt_end_token,
    ]
    for idx, cand in enumerate(sample.candidates):
        tag = f"#{idx:0{max(1, int(slot_width))}d}"
        if labeled_sentinels:
            safe_id = escape_control_tokens(cand.item_id, extra_tokens=extra_escape)
            label = cand.metadata.get("label") if isinstance(cand.metadata, dict) else None
            opt_inner = (
                f"{tag} {safe_id} {escape_control_tokens(str(label), extra_tokens=extra_escape)}"
                if label
                else f"{tag} {safe_id}"
            )
        else:
            opt_inner = tag
        cand_chunks.extend((sc.opt_start_token, opt_inner, sc.opt_end_token))
    cand_chunks.append(sc.decide_token)

    route_chunks: List[str] = [sc.query_token, sc.route_prompt, sc.decide_token]
    if causal_order == "entity_first":
        suf_chunks.extend(cand_chunks)
        suf_chunks.extend(route_chunks)
    else:
        suf_chunks.extend(route_chunks)
        suf_chunks.extend(cand_chunks)
    return prefix_text, "".join(suf_chunks)


def format_ar_prefix_and_suffix(sample: CatalogSample) -> Tuple[str, str]:
    """Render exact AR+GBNF ``(prefix_text, suffix_text)`` (single source of truth for eval & auditing)."""
    lines: List[str] = []
    if sample.system_header:
        lines.append(escape_control_tokens(sample.system_header.rstrip("\n")))
    for c in sample.candidates:
        grp = f" [{escape_control_tokens(c.group_id)}]" if c.group_id else ""
        lines.append(f"-{grp} {escape_control_tokens(c.item_id)} | {escape_control_tokens(c.text)}")
    prefix_text = "\n".join(lines) + "\n"

    suf_parts: List[str] = []
    if sample.context:
        suf_parts.append(f"Context: {escape_control_tokens(sample.context)}")
    suf_parts.append(f"Query: {escape_control_tokens(sample.query)}")
    suf_parts.append("Decision:")
    suffix_text = "\n".join(suf_parts)
    return prefix_text, suffix_text
