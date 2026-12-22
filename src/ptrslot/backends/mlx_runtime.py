"""Pure Apple Silicon MLX inference runtime for Pointer-Slot Decoding (PSD).

Runs the packed 4-bit (or BF16/FP16) MLX causal backbone together with the exact
unquantized FP32 ``dual_heads.safetensors`` external pointer + cascade heads on
Metal GPU with **zero PyTorch dependency** at inference time.

Key guarantees:
  - Zero ``torch`` imports (works in minimal Apple Silicon environments with only
    ``mlx``, ``mlx-lm``, ``safetensors``, and ``numpy``).
  - Single-Backbone, Single-KV execution: Stage 1 prefill populates the MLX
    ``KVCache``; Stage 2 injects immutable slot prefixes (``#06={``) and decodes
    constrained JSON arguments on the exact same KV cache with zero re-prefill.
  - Zero-token early exit: ``abstain`` and ``escalate`` routes terminate in
    Stage 1 with ``n_gen_tokens == 0`` and ``stage2_ms == 0.0``.
  - Warm Prefix KV-Cache: caches the static catalog prefix ``prefix_ids`` once
    and clones immutable ``(k, v)`` snapshots per query without mutating the cache.
  - Graceful optional imports: importing this module never fails when ``mlx`` or
    ``mlx_lm`` is absent (e.g., on Linux/CUDA CI).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from safetensors import safe_open

try:
    import mlx.core as mx
    import mlx.nn as mx_nn

    MLX_CORE_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    mx = None  # type: ignore[assignment]
    mx_nn = None  # type: ignore[assignment]
    MLX_CORE_AVAILABLE = False

try:
    import mlx_lm
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    MLX_LM_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    mlx_lm = None  # type: ignore[assignment]
    KVCache = None  # type: ignore[assignment]
    make_prompt_cache = None  # type: ignore[assignment]
    MLX_LM_AVAILABLE = False

MCP_ROUTE_LABELS: Tuple[str, ...] = ("exec", "abstain", "escalate")
MCP_ACTION_LABELS: Tuple[str, ...] = (
    "none",
    "escalate",
    "create",
    "read",
    "update",
    "delete",
    "search",
    "send",
    "parallel",
)
MCP_STAGE2_HEADER = "\n<s2>mcp:"
MCP_SYSTEM_HEADER = (
    "MCP Tool Catalog. Select 0..N exact tool slots for the request; "
    "abstain (NONE) if no matching tool exists, or escalate if ambiguous/high-risk."
)
_CONTROL_TOKEN_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")
_SLOT_CALL_RE = re.compile(r"^#(\d+)\s*=\s*(\{.*\})$", re.DOTALL)


def _require_mlx_core() -> None:
    if not MLX_CORE_AVAILABLE:
        raise ImportError(
            "Apple MLX is not installed. Install with `pip install mlx mlx-lm` on Apple Silicon."
        )


def _require_mlx_lm() -> None:
    _require_mlx_core()
    if not MLX_LM_AVAILABLE:
        raise ImportError(
            "mlx-lm is not installed. Install with `pip install mlx-lm` on Apple Silicon."
        )


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))


def _softmax_np(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = max(float(temperature), 1e-6)
    z = (arr - np.max(arr, axis=-1, keepdims=True)) / t
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _escape_control_tokens(text: str, extra_tokens: Sequence[str] = ()) -> str:
    escaped = _CONTROL_TOKEN_RE.sub(r"<¦\1¦>", str(text))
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


def _mlx_rms_norm(x: Any, eps: float = 1e-6) -> Any:
    rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


@dataclass
class MLXCandidate:
    """Lightweight PyTorch-free candidate representation (duck-type compatible with ``Candidate``)."""

    slot_id: int
    item_id: str
    text: str
    group_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MLXCatalogSample:
    """Lightweight PyTorch-free catalog sample (duck-type compatible with ``CatalogSample``)."""

    sample_id: str
    candidates: List[Any]
    query: str
    context: str = ""
    system_header: str = MCP_SYSTEM_HEADER
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MLXSelectionPolicy:
    """Pure-NumPy mirror of ``PointerSelectionPolicy``."""

    action_tau_offset: Dict[str, float] = field(default_factory=dict)
    count_tau_deltas: List[List[float]] = field(default_factory=list)
    probability_gap: float = 0.0
    max_slots: Dict[str, int] = field(default_factory=dict)
    fill_floor: float = 0.0
    protect_distinct_groups: bool = True

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MLXSelectionPolicy":
        offsets = d.get("action_tau_offset")
        if offsets is None:
            offsets = d.get("tool_tau_offset") or {}
        protect = d.get("protect_distinct_groups")
        if protect is None:
            protect = d.get("protect_distinct_room_groups", True)
        return cls(
            action_tau_offset={str(k): float(v) for k, v in offsets.items()},
            count_tau_deltas=[[int(b[0]), float(b[1])] for b in (d.get("count_tau_deltas") or [])],
            probability_gap=float(d.get("probability_gap", 0.0)),
            max_slots={str(k): int(v) for k, v in (d.get("max_slots") or {}).items()},
            fill_floor=float(d.get("fill_floor", 0.0)),
            protect_distinct_groups=bool(protect),
        )

    def threshold_for(self, base_tau: float, action: str = "", n_real_slots: int = 0) -> float:
        eff = float(base_tau) + float(self.action_tau_offset.get(str(action), 0.0))
        for min_slots, delta in self.count_tau_deltas:
            if n_real_slots >= min_slots:
                eff += delta
        return eff


def select_pointer_slots_pure(
    real_probs: Any,
    *,
    tau: float,
    action: str = "",
    policy: Optional[MLXSelectionPolicy] = None,
    slot_groups: Optional[Sequence[Optional[str]]] = None,
) -> List[int]:
    """Pure-NumPy multi-label pointer slot selection matching ``select_pointer_slots`` exactly."""
    probs = np.asarray(real_probs, dtype=np.float64).reshape(-1)
    cand = list(range(len(probs)))
    if not cand:
        return []
    if policy is None:
        return sorted(i for i in cand if float(probs[i]) >= float(tau))

    eff_tau = policy.threshold_for(float(tau), action=action, n_real_slots=len(probs))
    sel = [i for i in cand if float(probs[i]) >= eff_tau]

    if policy.probability_gap > 0.0 and sel:
        if (
            policy.protect_distinct_groups
            and slot_groups is not None
            and len(slot_groups) >= len(probs)
        ):
            by_group: Dict[str, List[int]] = {}
            for i in sel:
                grp = str(slot_groups[i]) if slot_groups[i] is not None else f"__ungrouped_{i}"
                by_group.setdefault(grp, []).append(i)
            kept: List[int] = []
            for idxs in by_group.values():
                top = max(float(probs[i]) for i in idxs)
                kept.extend(i for i in idxs if float(probs[i]) >= top - policy.probability_gap)
            sel = sorted(kept)
        else:
            top = max(float(probs[i]) for i in sel)
            sel = [i for i in sel if float(probs[i]) >= top - policy.probability_gap]

    cap = policy.max_slots.get(str(action))
    if cap is not None and len(sel) > cap:
        sel = sorted(sorted(sel, key=lambda i: (-float(probs[i]), i))[:cap])

    if not sel and policy.fill_floor > 0.0:
        best = max(cand, key=lambda i: (float(probs[i]), -i))
        if float(probs[best]) >= policy.fill_floor:
            sel = [best]

    return sorted(sel)


@dataclass
class _EncodedStage1Pure:
    prefix_ids: List[int]
    suffix_ids: List[int]
    full_ids: List[int]
    opt_end_positions: List[int]
    opt_end_positions_in_suffix: List[int]
    decide_cand_pos: int
    decide_cand_pos_in_suffix: int
    decide_route_pos: int
    decide_route_pos_in_suffix: int


def _resolve_single_token_id(tokenizer: Any, token: str) -> Optional[int]:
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


class PureCausalPromptEncoder:
    """PyTorch-free Stage-1 encoder bit-identical to ``CausalPromptEncoder``."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        causal_order: Literal["entity_first", "route_first"] = "entity_first",
        slot_width: int = 2,
        labeled_sentinels: bool = True,
    ) -> None:
        self.tok = tokenizer
        self.causal_order = causal_order
        self.slot_width = max(1, int(slot_width))
        self.labeled_sentinels = bool(labeled_sentinels)
        self.none_label = "NONE"
        self.candidate_prompt = "Select target candidates"
        self.route_prompt = "Select route and action"

        self._state_ids = self._resolve("<|fim_prefix|>", "[STATE]\n")
        self._query_ids = self._resolve("<|fim_middle|>", "\n[Q]")
        self._opt_start_ids = self._resolve("<|box_start|>", "[OPT]")
        self._opt_end_ids = self._resolve("<|box_end|>", "[/OPT]")
        self._decide_ids = self._resolve("<|fim_suffix|>", "[DECIDE]")
        eos_single = _resolve_single_token_id(self.tok, "<|im_end|>")
        if eos_single is None:
            eos_attr = getattr(self.tok, "eos_token_id", None)
            eos_single = int(eos_attr) if eos_attr is not None else self._encode_plain("<|im_end|>")[-1]
        self.eos_id = int(eos_single)
        self._extra_escape_tokens = ("[STATE]", "[Q]", "[OPT]", "[/OPT]", "[DECIDE]")

    def _encode_plain(self, text: str) -> List[int]:
        return _encode_ids(self.tok, text)

    def _resolve(self, special_token: str, fallback_text: str) -> List[int]:
        tid = _resolve_single_token_id(self.tok, special_token)
        if tid is not None:
            return [tid]
        return self._encode_plain(fallback_text)

    def format_slot_tag(self, slot_idx: int) -> str:
        return f"#{slot_idx:0{self.slot_width}d}"

    def format_candidate_line(self, slot_idx: int, cand: Any) -> str:
        tag = self.format_slot_tag(slot_idx)
        safe_id = _escape_control_tokens(cand.item_id, extra_tokens=self._extra_escape_tokens)
        safe_text = _escape_control_tokens(cand.text, extra_tokens=self._extra_escape_tokens)
        if getattr(cand, "group_id", None):
            safe_grp = _escape_control_tokens(cand.group_id, extra_tokens=self._extra_escape_tokens)
            return f"{tag} [{safe_grp}] {safe_id} | {safe_text}"
        return f"{tag} {safe_id} | {safe_text}"

    def format_option_sentinel(self, slot_idx: int, cand: Any) -> str:
        tag = self.format_slot_tag(slot_idx)
        if not self.labeled_sentinels:
            return tag
        safe_id = _escape_control_tokens(cand.item_id, extra_tokens=self._extra_escape_tokens)
        meta = getattr(cand, "metadata", None)
        label = meta.get("label") if isinstance(meta, dict) else None
        if label:
            safe_label = _escape_control_tokens(str(label), extra_tokens=self._extra_escape_tokens)
            return f"{tag} {safe_id} {safe_label}"
        return f"{tag} {safe_id}"

    def _append_candidate_branch(
        self,
        suffix_ids: List[int],
        candidates: Sequence[Any],
    ) -> Tuple[List[int], int]:
        suffix_ids.extend(self._query_ids)
        suffix_ids.extend(self._encode_plain(self.candidate_prompt))

        opt_end_in_suffix: List[int] = []
        suffix_ids.extend(self._opt_start_ids)
        suffix_ids.extend(self._encode_plain(self.none_label))
        suffix_ids.extend(self._opt_end_ids)
        opt_end_in_suffix.append(len(suffix_ids) - 1)

        for i, cand in enumerate(candidates):
            suffix_ids.extend(self._opt_start_ids)
            suffix_ids.extend(self._encode_plain(self.format_option_sentinel(i, cand)))
            suffix_ids.extend(self._opt_end_ids)
            opt_end_in_suffix.append(len(suffix_ids) - 1)

        suffix_ids.extend(self._decide_ids)
        return opt_end_in_suffix, len(suffix_ids) - 1

    def _append_route_branch(self, suffix_ids: List[int]) -> int:
        suffix_ids.extend(self._query_ids)
        suffix_ids.extend(self._encode_plain(self.route_prompt))
        suffix_ids.extend(self._decide_ids)
        return len(suffix_ids) - 1

    def encode_stage1(
        self,
        candidates: Sequence[Any],
        query: str,
        context: str = "",
        system_header: str = "",
    ) -> _EncodedStage1Pure:
        lines: List[str] = []
        if system_header:
            lines.append(_escape_control_tokens(system_header.rstrip("\n"), extra_tokens=self._extra_escape_tokens))
        for idx, cand in enumerate(candidates):
            lines.append(self.format_candidate_line(idx, cand))
        prefix_text = "\n".join(lines) + "\n"
        prefix_ids = list(self._state_ids) + self._encode_plain(prefix_text)

        header_parts: List[str] = []
        if context:
            header_parts.append(f"Context: {_escape_control_tokens(context, extra_tokens=self._extra_escape_tokens)}")
        header_parts.append(f"Query: {_escape_control_tokens(query, extra_tokens=self._extra_escape_tokens)}")
        suffix_ids = self._encode_plain("\n".join(header_parts) + "\n")

        if self.causal_order == "entity_first":
            opt_end_in_suffix, dec_cand_in_suffix = self._append_candidate_branch(suffix_ids, candidates)
            dec_route_in_suffix = self._append_route_branch(suffix_ids)
        else:
            dec_route_in_suffix = self._append_route_branch(suffix_ids)
            opt_end_in_suffix, dec_cand_in_suffix = self._append_candidate_branch(suffix_ids, candidates)

        plen = len(prefix_ids)
        return _EncodedStage1Pure(
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            full_ids=prefix_ids + suffix_ids,
            opt_end_positions=[plen + p for p in opt_end_in_suffix],
            opt_end_positions_in_suffix=opt_end_in_suffix,
            decide_cand_pos=plen + dec_cand_in_suffix,
            decide_cand_pos_in_suffix=dec_cand_in_suffix,
            decide_route_pos=plen + dec_route_in_suffix,
            decide_route_pos_in_suffix=dec_route_in_suffix,
        )


def json_balanced_complete_pure(s: str) -> bool:
    """Return True iff ``s`` (starting with ``{``) is a complete, balanced JSON object."""
    if not s.startswith("{"):
        return False
    in_str = False
    esc = False
    depth = 0
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                if i == len(s) - 1:
                    try:
                        return isinstance(json.loads(s), dict)
                    except Exception:
                        return False
                return False
    return False


def _scan_json_obj_state(s: str) -> Tuple[int, int, bool, bool, bool]:
    if not s or s[0] != "{":
        return 0, 0, False, False, True
    in_str = False
    esc = False
    brace_d = 0
    bracket_d = 0
    for i, ch in enumerate(s):
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            brace_d += 1
        elif ch == "}":
            brace_d -= 1
            if brace_d <= 0 and i < len(s) - 1:
                return brace_d, bracket_d, False, False, True
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
    return brace_d, bracket_d, in_str, esc, False


def _token_violates_json_obj_close(
    cur_json: str,
    state: Tuple[int, int, bool, bool, bool],
    tok_str: str,
) -> bool:
    brace_d, bracket_d, in_str, esc, closed_early = state
    if closed_early:
        return True
    n = len(tok_str)
    for i, ch in enumerate(tok_str):
        if esc:
            esc = False
            continue
        if in_str:
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            brace_d += 1
        elif ch == "}":
            brace_d -= 1
            if brace_d < 0:
                return True
            if brace_d == 0:
                if i < n - 1:
                    return True
                return not json_balanced_complete_pure(cur_json + tok_str)
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
            if bracket_d < 0:
                return True
    return False


class PureIndexedTokenPool(list):
    """Pure-Python indexed BPE token pool for O(1) character & close-brace lookup."""

    def __init__(self, items: Sequence[Tuple[int, str]]) -> None:
        super().__init__(items)
        by_first_char: Dict[str, List[Tuple[int, str]]] = {}
        with_json_close: List[Tuple[int, str]] = []
        for tid, tstr in self:
            if not tstr:
                continue
            by_first_char.setdefault(tstr[0], []).append((tid, tstr))
            if "}" in tstr or "]" in tstr:
                with_json_close.append((tid, tstr))
        self.by_first_char = by_first_char
        self.with_json_close = with_json_close


class PureBalancedJsonGrammar:
    """PyTorch-free streaming balanced-JSON grammar matching ``BalancedJsonGrammar`` exactly."""

    def __init__(
        self,
        json_prefix: str = "{",
        *,
        field_prefix_regex: Optional[Dict[str, re.Pattern[str]]] = None,
    ) -> None:
        if "{" not in json_prefix:
            raise ValueError(f"json_prefix must contain '{{', got {json_prefix!r}")
        self.json_prefix = json_prefix[json_prefix.index("{") :]
        self.field_prefix_regex = dict(field_prefix_regex or {})

    def should_stop(self, cur_text: str) -> bool:
        return json_balanced_complete_pure(self.json_prefix + cur_text)

    def allow_eos(self, cur_text: str) -> bool:
        return self.should_stop(cur_text)

    def disallowed_token_ids(
        self,
        cur_text: str,
        token_pool: PureIndexedTokenPool,
        eos_id: int,
    ) -> Optional[List[int]]:
        del eos_id
        if self.should_stop(cur_text):
            return None
        cur_json = self.json_prefix + cur_text
        for marker in self.field_prefix_regex:
            if marker in cur_json:
                after = cur_json.split(marker, 1)[1]
                if "," not in after and "}" not in after:
                    return None
        state = _scan_json_obj_state(cur_json)
        if state[4]:
            return None
        bad = [
            tid
            for tid, tstr in token_pool.with_json_close
            if _token_violates_json_obj_close(cur_json, state, tstr)
        ]
        return bad or None

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: PureIndexedTokenPool,
        eos_id: int,
    ) -> Optional[List[int]]:
        if self.should_stop(cur_text):
            return [eos_id]
        cur_json = self.json_prefix + cur_text
        state = _scan_json_obj_state(cur_json)
        for marker, pattern in self.field_prefix_regex.items():
            if marker in cur_json:
                after = cur_json.split(marker, 1)[1]
                if "," not in after and "}" not in after:
                    pat_src = pattern.pattern
                    cand_chars = (
                        " \ttruefalsnul,}]"
                        if ("true" in pat_src or "false" in pat_src)
                        else " \t-+0123456789.eEnul,}]"
                    )
                    allowed: List[int] = []
                    by_ch = token_pool.by_first_char
                    for ch in cand_chars:
                        for tid, tstr in by_ch.get(ch, ()):
                            if pattern.fullmatch(after + tstr) and not (
                                ("}" in tstr or "]" in tstr)
                                and _token_violates_json_obj_close(cur_json, state, tstr)
                            ):
                                allowed.append(tid)
                    if allowed:
                        return allowed
        return None


def build_pure_mcp_slot_grammar(candidate: Any, json_prefix: str = "{") -> PureBalancedJsonGrammar:
    """Build schema-aware pure-Python ``PureBalancedJsonGrammar`` for an MCP tool candidate."""
    meta = getattr(candidate, "metadata", None) or {}
    arg_types: Dict[str, str] = dict(meta.get("arg_types") or {})
    field_regex: Dict[str, re.Pattern[str]] = {}
    for field_name, ftype in arg_types.items():
        marker = f'"{field_name}":'
        if ftype == "integer":
            field_regex[marker] = re.compile(r"-?(?:[0-9]+(?:,.*|\})?)?")
        elif ftype == "number":
            field_regex[marker] = re.compile(r"-?(?:[0-9]+(?:\.(?:[0-9]+(?:,.*|\})?)?|(?:,.*|\}))?)?")
        elif ftype == "boolean":
            field_regex[marker] = re.compile(
                r"(?:t|tr|tru|true(?:,.*|\})?|f|fa|fal|fals|false(?:,.*|\})?)?"
            )
    return PureBalancedJsonGrammar(json_prefix=json_prefix, field_prefix_regex=field_regex or None)


def _split_top_level_calls_pure(body: str) -> List[str]:
    parts: List[str] = []
    cur: List[str] = []
    in_str = False
    esc = False
    depth = 0
    for ch in body:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if in_str:
            cur.append(ch)
            if ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch == "{":
            depth += 1
            cur.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ";" and depth == 0:
            seg = "".join(cur).strip()
            if seg:
                parts.append(seg)
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_mcp_stage2_pure(text: str, candidates: Sequence[Any]) -> Dict[str, Any]:
    """Parse Stage-2 MCP slot string (``#04={...};#19={...}``) without importing torch."""
    raw = str(text or "").strip()
    if raw.startswith("<s2>mcp:"):
        raw = raw[len("<s2>mcp:") :].strip()
    elif "<s2>mcp:" in raw:
        raw = raw.split("<s2>mcp:", 1)[1].strip()
    if not raw:
        return {"calls": [], "valid_syntax": True, "hallucinated_ids": []}
    segments = _split_top_level_calls_pure(raw)
    calls: List[Dict[str, Any]] = []
    hallucinated: List[str] = []
    valid_syntax = True
    for seg in segments:
        m = _SLOT_CALL_RE.match(seg)
        if not m:
            valid_syntax = False
            continue
        slot_id = int(m.group(1))
        try:
            args_obj = json.loads(m.group(2))
            if not isinstance(args_obj, dict):
                valid_syntax = False
                continue
        except Exception:
            valid_syntax = False
            continue
        if 0 <= slot_id < len(candidates):
            item_id = candidates[slot_id].item_id
        else:
            item_id = f"__invalid_slot_{slot_id}"
            hallucinated.append(item_id)
        calls.append({"slot_id": slot_id, "item_id": item_id, "arguments": args_obj})
    return {
        "calls": calls,
        "valid_syntax": valid_syntax and len(calls) == len(segments),
        "hallucinated_ids": hallucinated,
    }


@dataclass
class MLXCalibrationConfig:
    """Validation-fitted temperatures and pointer selection policy."""

    t_ptr: float = 1.0
    t_route: float = 1.0
    t_action: float = 1.0
    tau: float = 0.5
    policy: Optional[MLXSelectionPolicy] = None

    @classmethod
    def from_heads_meta(cls, meta: Mapping[str, Any]) -> "MLXCalibrationConfig":
        cal = meta.get("calibration_policy") or {}
        if not isinstance(cal, Mapping):
            return cls()
        pol_raw = cal.get("policy")
        policy = MLXSelectionPolicy.from_dict(pol_raw) if isinstance(pol_raw, Mapping) else None
        return cls(
            t_ptr=float(cal.get("t_ptr", 1.0)),
            t_route=float(cal.get("t_route", 1.0)),
            t_action=float(cal.get("t_action", 1.0)),
            tau=float(cal.get("tau", 0.5)),
            policy=policy,
        )


class MLXDualExternalHeads:
    """Persistent FP32 MLX dual external pointer + cascade heads loaded from ``dual_heads.safetensors``."""

    def __init__(self, safetensors_path: Path | str) -> None:
        _require_mlx_core()
        self.path = Path(safetensors_path)
        self.weights: Dict[str, Any] = {}
        self.metadata: Dict[str, str] = {}
        with safe_open(str(self.path), framework="numpy") as f:
            self.metadata = dict(f.metadata() or {})
            for k in f.keys():
                self.weights[k] = mx.array(f.get_tensor(k).astype(np.float32))
        mx.eval(*self.weights.values())

        self.use_rms = self.metadata.get("head_rms_norm", "true").lower() == "true"
        self.use_ptr_stats = self.metadata.get("use_ptr_stats", "true").lower() == "true"
        raw_margin = self.metadata.get("use_margin", "true").lower() == "true" and self.use_ptr_stats
        raw_margin_mode = self.metadata.get("margin_mode")
        if raw_margin_mode is not None:
            self.margin_mode = raw_margin_mode if self.use_ptr_stats else "none"
            self.use_margin = raw_margin and (self.margin_mode != "none")
        else:
            self.margin_mode = "top1_top2" if raw_margin else "none"
            self.use_margin = raw_margin
        self.use_weighted = self.metadata.get("use_weighted_hidden", "true").lower() == "true"
        self.hit_tau = float(self.metadata.get("hit_tau", 0.5))

        self._q_w_t = self.weights["pointer.q.weight"].T
        self._q_b = self.weights["pointer.q.bias"]
        self._k_w_t = self.weights["pointer.k.weight"].T
        self._k_b = self.weights["pointer.k.bias"]
        self._scale = 1.0 / math.sqrt(int(self.weights["pointer.q.weight"].shape[0]))

        self._fc1_w_t = self.weights["cascade.fc1.weight"].T
        self._fc1_b = self.weights["cascade.fc1.bias"]
        self._norm_w = self.weights["cascade.norm.weight"]
        self._norm_b = self.weights["cascade.norm.bias"]
        self._rt_w_t = self.weights["cascade.fc_route.weight"].T
        self._rt_b = self.weights["cascade.fc_route.bias"]

        act_w_key = (
            "cascade.fc_tool.weight"
            if "cascade.fc_tool.weight" in self.weights
            else "cascade.fc_action.weight"
        )
        act_b_key = (
            "cascade.fc_tool.bias"
            if "cascade.fc_tool.bias" in self.weights
            else "cascade.fc_action.bias"
        )
        self._act_w_t = self.weights[act_w_key].T
        self._act_b = self.weights[act_b_key]
        mx.eval(
            self._q_w_t,
            self._k_w_t,
            self._fc1_w_t,
            self._rt_w_t,
            self._act_w_t,
        )

    def __call__(
        self,
        h_decide: Any,
        h_opts: Any,
        h_route: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate pointer + cascade heads on MLX hidden vectors, returning FP32 numpy logits."""
        hd = h_decide.astype(mx.float32)
        ho = h_opts.astype(mx.float32)
        hr = h_route.astype(mx.float32)
        if self.use_rms:
            hd = _mlx_rms_norm(hd)
            ho = _mlx_rms_norm(ho)
            hr = _mlx_rms_norm(hr)

        q_vec = hd @ self._q_w_t + self._q_b
        k_mat = ho @ self._k_w_t + self._k_b
        ptr_logits = (k_mat @ q_vec) * self._scale

        parts = [hr]
        if self.use_ptr_stats or self.use_weighted:
            probs = mx.sigmoid(ptr_logits)
            p_none = probs[0:1]
            p_real = probs[1:]
            h_real = ho[1:]
            n_real = int(p_real.shape[0])
            if n_real == 0:
                z1 = mx.zeros((1,), dtype=mx.float32)
                max_p = margin = hit_count = z1
                h_weighted = mx.zeros((int(hr.shape[0]),), dtype=mx.float32)
            else:
                sorted_p = mx.sort(p_real)
                top1 = sorted_p[-1:]
                top2 = sorted_p[-2:-1] if n_real >= 2 else mx.zeros((1,), dtype=mx.float32)
                max_p = top1
                if self.margin_mode == "boundary":
                    mx.eval(p_real)
                    p_np = np.asarray(p_real, dtype=np.float32)
                    hits = p_np[p_np >= self.hit_tau]
                    misses = p_np[p_np < self.hit_tau]
                    if hits.size >= 1 and misses.size >= 1:
                        margin = mx.array([float(hits.min() - misses.max())], dtype=mx.float32)
                    elif hits.size == n_real:
                        margin = mx.array([float(hits.min())], dtype=mx.float32)
                    else:
                        margin = top1 - top2
                else:
                    margin = top1 - top2
                hit_count = (p_real >= self.hit_tau).astype(mx.float32).sum(keepdims=True) / 4.0
                denom = mx.maximum(p_real.sum(), mx.array(1.0, dtype=mx.float32))
                h_weighted = (p_real[:, None] * h_real).sum(axis=0) / denom

            if self.use_ptr_stats:
                parts.extend([p_none, max_p])
                if self.use_margin:
                    parts.append(margin)
                parts.append(hit_count)
            if self.use_weighted:
                parts.append(h_weighted)

        feat = mx.concatenate(parts, axis=0)
        x = feat @ self._fc1_w_t + self._fc1_b
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mean) * (x - mean), axis=-1, keepdims=True)
        x = (x - mean) / mx.sqrt(var + 1e-5) * self._norm_w + self._norm_b
        x = mx_nn.gelu(x)
        route_logits = x @ self._rt_w_t + self._rt_b
        action_logits = x @ self._act_w_t + self._act_b
        mx.eval(ptr_logits, route_logits, action_logits)
        return (
            np.asarray(ptr_logits, dtype=np.float32),
            np.asarray(route_logits, dtype=np.float32),
            np.asarray(action_logits, dtype=np.float32),
        )


@dataclass
class MLXPrefixSnapshot:
    """Immutable KV snapshot of a prefilled static catalog prefix."""

    states: List[Tuple[Any, Any]]
    prefix_len: int


def _clone_mlx_prefix_cache(snapshot: MLXPrefixSnapshot) -> List[Any]:
    """Create a fresh ``List[KVCache]`` initialized from ``snapshot`` without mutating it."""
    caches: List[Any] = []
    for k, v in snapshot.states:
        c = KVCache()
        step = c.step
        seq_len = int(k.shape[2])
        cap = ((seq_len + step - 1) // step) * step
        if cap == seq_len:
            cap += step
        buf_k = mx.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype)
        buf_v = mx.zeros((v.shape[0], v.shape[1], cap, v.shape[3]), dtype=v.dtype)
        buf_k[..., :seq_len, :] = k
        buf_v[..., :seq_len, :] = v
        c.keys = buf_k
        c.values = buf_v
        c.offset = seq_len
        caches.append(c)
    return caches


def _encode_ids(tok: Any, text: str) -> List[int]:
    out = tok.encode(text, add_special_tokens=False)
    if hasattr(out, "ids"):
        return list(out.ids)
    return list(out)


def _unwrap_hf_tokenizer(tok: Any) -> Any:
    """Return a tokenizer with standard ``encode() -> List[int]`` and ``decode()`` methods."""
    inner = getattr(tok, "_tokenizer", None)
    if inner is not None and type(tok).__name__ == "TokenizerWrapper":
        return inner
    return tok


Stage2ConfidenceMode = Literal["none", "geom_mean", "seq_prod"]


def _combine_stage1_stage2_confidence(
    stage1_conf: float,
    stage2_logprobs: Optional[Sequence[float]],
    *,
    route_name: str,
    selected_slots: Sequence[int],
    mode: Stage2ConfidenceMode = "none",
) -> float:
    """Combine Stage-1 joint pointer/route probability with Stage-2 sequence likelihood.

    Backward-compatible: when ``mode == "none"``, ``route_name != "exec"``,
    ``not selected_slots``, or ``not stage2_logprobs``, returns ``stage1_conf`` unchanged.
    """
    base = float(np.clip(stage1_conf, 0.0, 1.0))
    if mode not in ("none", "geom_mean", "seq_prod"):
        raise ValueError(
            f"Unsupported stage2_confidence_mode={mode!r}; expected 'none', 'geom_mean', or 'seq_prod'"
        )
    if mode == "none" or route_name != "exec" or not selected_slots or not stage2_logprobs:
        return base
    lp_sum = float(sum(float(x) for x in stage2_logprobs))
    if mode == "seq_prod":
        s2_prob = math.exp(lp_sum)
    else:
        s2_prob = math.exp(lp_sum / max(len(stage2_logprobs), 1))
    return float(np.clip(base * s2_prob, 0.0, 1.0))


def _joint_pointer_confidence(
    ptr_probs: np.ndarray,
    selected_slots: Sequence[int],
    route_prob: float,
    route_name: str,
    *,
    stage2_logprobs: Optional[Sequence[float]] = None,
    stage2_confidence_mode: Stage2ConfidenceMode = "none",
) -> float:
    """Compute calibrated joint E2E confidence combining route, pointer, and optional Stage-2 likelihood."""
    p_none = float(ptr_probs[0]) if len(ptr_probs) > 0 else 0.5
    if route_name == "exec":
        if not selected_slots:
            ptr_conf = 0.0
        else:
            sel_p = [float(ptr_probs[1 + s]) for s in selected_slots if (1 + s) < len(ptr_probs)]
            ptr_conf = float(np.prod(sel_p)) if sel_p else 0.0
    elif route_name == "abstain":
        ptr_conf = p_none
    else:
        ptr_conf = max(p_none, 1.0 - float(np.max(ptr_probs[1:], initial=0.0)))
    s1_conf = float(np.clip(route_prob * ptr_conf, 0.0, 1.0))
    return _combine_stage1_stage2_confidence(
        s1_conf,
        stage2_logprobs,
        route_name=route_name,
        selected_slots=selected_slots,
        mode=stage2_confidence_mode,
    )


@dataclass
class MLXSlotSpec:
    slot_id: int
    prefix: str
    grammar: PureBalancedJsonGrammar
    max_steps: int = 64


@dataclass
class MLXSlotDecodeResult:
    text: str
    slot_outputs: Dict[int, str] = field(default_factory=dict)
    n_gen_tokens: int = 0
    n_injected_tokens: int = 0
    grammar_interventions: int = 0
    latency_ms: float = 0.0
    kv_seq_len: int = 0
    token_logprobs: List[float] = field(default_factory=list)


class MLXSingleKVSlotDecoder:
    """Pure-MLX Stage-2 Single-KV slot decoder with zero re-prefill and zero PyTorch."""

    def __init__(self, tokenizer: Any, *, eos_id: int) -> None:
        self.tok = _unwrap_hf_tokenizer(tokenizer)
        self.eos_id = int(eos_id)

        vocab_size = int(getattr(self.tok, "vocab_size", 0) or 0)
        try:
            vocab_size = max(vocab_size, len(self.tok))
        except Exception:
            pass
        if hasattr(self.tok, "get_vocab"):
            try:
                vocab_size = max(vocab_size, len(self.tok.get_vocab()))
            except Exception:
                pass
        self.vocab_size = max(vocab_size, self.eos_id + 1)

        self.blocked_special_ids: Set[int] = set()
        for sid in getattr(self.tok, "all_special_ids", ()) or ():
            if int(sid) != self.eos_id:
                self.blocked_special_ids.add(int(sid))

        raw_all: List[Tuple[int, str]] = []
        id_to_str: Dict[int, str] = {}
        for tid in range(self.vocab_size):
            if tid in self.blocked_special_ids or tid == self.eos_id:
                continue
            try:
                tstr = self.tok.decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            if not tstr:
                continue
            raw_all.append((tid, tstr))
            id_to_str[tid] = tstr
        self.all_tokens = PureIndexedTokenPool(raw_all)
        self._id_to_str = id_to_str

    def _encode_prefix(self, text: str) -> List[int]:
        return _encode_ids(self.tok, _escape_control_tokens(text))

    def _advance_kv_last_logits_mx(self, model: Any, cache: List[Any], token_ids: Sequence[int]) -> Any:
        """Advance MLX KV cache by ``token_ids`` and project ONLY the last hidden state to logits."""
        x = mx.array([list(token_ids)], dtype=mx.int32)
        h = model.model(x, cache=cache)
        last_h = h[:, -1:, :]
        if getattr(model.args, "tie_word_embeddings", False):
            logits = model.model.embed_tokens.as_linear(last_h)
        else:
            logits = model.lm_head(last_h)
        return logits[0, 0, :]

    def _select_next_token_mx(
        self,
        logits_mx: Any,
        cur_text: str,
        grammar: PureBalancedJsonGrammar,
    ) -> Tuple[int, bool]:
        """Select next token directly on Metal GPU when greedy argmax is legal (100% bit-exact)."""
        raw_top_mx = mx.argmax(logits_mx)
        mx.eval(raw_top_mx)
        raw_top = int(raw_top_mx.item())

        allow_eos = grammar.allow_eos(cur_text)
        # Check if grammar has an active field-regex allowlist
        cur_json = grammar.json_prefix + cur_text
        has_active_regex = False
        for marker in grammar.field_prefix_regex:
            if marker in cur_json:
                after = cur_json.split(marker, 1)[1]
                if "," not in after and "}" not in after:
                    has_active_regex = True
                    break

        if not has_active_regex and not grammar.should_stop(cur_text):
            # O(1) legality check on the single greedy winner without copying 65K logits to CPU
            is_legal = (
                raw_top not in self.blocked_special_ids
                and (allow_eos or raw_top != self.eos_id)
            )
            if is_legal and raw_top != self.eos_id:
                tstr = self._id_to_str.get(raw_top, "")
                if "}" in tstr or "]" in tstr:
                    state = _scan_json_obj_state(cur_json)
                    if state[4] or _token_violates_json_obj_close(cur_json, state, tstr):
                        is_legal = False
            if is_legal:
                return raw_top, False

        # Fallback: exact full-vocab constraint mask (matches PyTorch SingleKVSlotDecoder identically)
        logits_f32 = logits_mx.astype(mx.float32)
        mx.eval(logits_f32)
        logits_np = np.asarray(logits_f32, dtype=np.float32)
        disallowed = grammar.disallowed_token_ids(cur_text, self.all_tokens, self.eos_id)
        allowed = (
            None
            if disallowed is not None
            else grammar.allowed_token_ids(cur_text, self.all_tokens, self.eos_id)
        )
        return self._select_next_token(
            logits_np,
            allowed,
            allow_eos=allow_eos,
            disallowed_ids=disallowed,
        )

    def _select_next_token(
        self,
        logits_np: np.ndarray,
        allowed_ids: Optional[List[int]],
        allow_eos: bool,
        *,
        disallowed_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[int, bool]:
        raw_top = int(np.argmax(logits_np))
        vlen = int(logits_np.shape[0])

        if allowed_ids is not None:
            valid = [tid for tid in allowed_ids if 0 <= tid < vlen]
            if valid:
                sub = logits_np[valid]
                nxt = int(valid[int(np.argmax(sub))])
                return nxt, (nxt != raw_top)

        disallowed_set = set(disallowed_ids) if disallowed_ids else None
        if (
            raw_top not in self.blocked_special_ids
            and (allow_eos or raw_top != self.eos_id)
            and (disallowed_set is None or raw_top not in disallowed_set)
        ):
            return raw_top, False

        masked = logits_np.copy()
        for bid in self.blocked_special_ids:
            if 0 <= bid < vlen:
                masked[bid] = -1e9
        if disallowed_ids:
            for tid in disallowed_ids:
                if 0 <= tid < vlen:
                    masked[tid] = -1e9
        if not allow_eos and 0 <= self.eos_id < vlen:
            masked[self.eos_id] = -1e9
        nxt = int(np.argmax(masked))
        return nxt, (nxt != raw_top)

    def decode_slots(
        self,
        model: Any,
        cache: List[Any],
        slot_specs: Sequence[MLXSlotSpec],
        *,
        header_prefix: str = "",
        record_logprobs: bool = False,
    ) -> MLXSlotDecodeResult:
        t0 = time.perf_counter()
        n_gen = 0
        n_injected = 0
        interventions = 0
        full_parts: List[str] = []
        slot_outputs: Dict[int, str] = {}
        token_logprobs: List[float] = []
        last_logits_mx: Any = None
        pending_ids: List[int] = []

        if header_prefix:
            hdr_ids = self._encode_prefix(header_prefix)
            pending_ids.extend(hdr_ids)
            n_injected += len(hdr_ids)
            full_parts.append(header_prefix)

        for spec in slot_specs:
            pref_ids = self._encode_prefix(spec.prefix)
            n_injected += len(pref_ids)
            combined_ids = pending_ids + pref_ids
            pending_ids = []
            if combined_ids:
                last_logits_mx = self._advance_kv_last_logits_mx(model, cache, combined_ids)
            full_parts.append(spec.prefix)
            assert last_logits_mx is not None

            gen_ids: List[int] = []
            for _step in range(spec.max_steps):
                cur_text = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
                if spec.grammar.should_stop(cur_text):
                    break

                nxt_id, intervened = self._select_next_token_mx(last_logits_mx, cur_text, spec.grammar)
                if intervened:
                    interventions += 1
                n_gen += 1
                if nxt_id == self.eos_id:
                    break
                if record_logprobs:
                    logits_f32 = last_logits_mx.astype(mx.float32)
                    log_p_mx = logits_f32[nxt_id] - mx.logsumexp(logits_f32)
                    mx.eval(log_p_mx)
                    token_logprobs.append(max(float(log_p_mx.item()), math.log(1e-9)))
                gen_ids.append(nxt_id)
                last_logits_mx = self._advance_kv_last_logits_mx(model, cache, [nxt_id])

                new_text = self.tok.decode(gen_ids, skip_special_tokens=False)
                if spec.grammar.should_stop(new_text):
                    break

            decoded_slot = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
            slot_outputs[spec.slot_id] = decoded_slot
            full_parts.append(decoded_slot)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        kv_len = int(cache[0].offset) if cache else 0
        return MLXSlotDecodeResult(
            text="".join(full_parts),
            slot_outputs=slot_outputs,
            n_gen_tokens=n_gen,
            n_injected_tokens=n_injected,
            grammar_interventions=interventions,
            latency_ms=round(latency_ms, 3),
            kv_seq_len=kv_len,
            token_logprobs=token_logprobs,
        )


class MLXPSDPredictor:
    """Turnkey pure-MLX Pointer-Slot Decoding predictor (4-bit packed Metal GPU + FP32 heads)."""

    paradigm: str = "psd"

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        heads: MLXDualExternalHeads,
        *,
        calibration: Optional[MLXCalibrationConfig] = None,
        causal_order: str = "entity_first",
        labeled_sentinels: bool = True,
        max_stage2_steps: int = 64,
        quant_meta: Optional[Dict[str, Any]] = None,
        stage2_confidence_mode: Stage2ConfidenceMode = "none",
    ) -> None:
        _require_mlx_lm()
        if stage2_confidence_mode not in ("none", "geom_mean", "seq_prod"):
            raise ValueError(
                f"Unsupported stage2_confidence_mode={stage2_confidence_mode!r}; "
                "expected 'none', 'geom_mean', or 'seq_prod'"
            )
        self.model = model
        self.tok = _unwrap_hf_tokenizer(tokenizer)
        self.heads = heads
        self.calibration = calibration if calibration is not None else MLXCalibrationConfig()
        self.max_stage2_steps = int(max_stage2_steps)
        self.quant_meta = dict(quant_meta or {})
        self.stage2_confidence_mode: Stage2ConfidenceMode = stage2_confidence_mode
        self.route_labels = MCP_ROUTE_LABELS
        self.action_labels = MCP_ACTION_LABELS
        self.encoder = PureCausalPromptEncoder(
            self.tok,
            causal_order=causal_order,  # type: ignore[arg-type]
            labeled_sentinels=bool(labeled_sentinels),
        )
        self.decoder = MLXSingleKVSlotDecoder(self.tok, eos_id=self.encoder.eos_id)

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        max_stage2_steps: int = 64,
        stage2_confidence_mode: Stage2ConfidenceMode = "none",
    ) -> "MLXPSDPredictor":
        """Load a turnkey packed-4bit MLX PSD bundle directory in one call."""
        _require_mlx_lm()
        bdir = Path(bundle_dir)
        model, tok = mlx_lm.load(str(bdir))

        heads_path = bdir / "dual_heads.safetensors"
        if not heads_path.exists():
            alt = bdir / "qat_fused_heads" / "dual_heads.safetensors"
            if alt.exists():
                heads_path = alt
        heads = MLXDualExternalHeads(heads_path)

        meta_path = bdir / "heads_meta.json"
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        arch = meta.get("architecture") or {}
        calibration = MLXCalibrationConfig.from_heads_meta(meta)

        qmeta_path = bdir / "quant_meta.json"
        qmeta = json.loads(qmeta_path.read_text(encoding="utf-8")) if qmeta_path.exists() else {}

        return cls(
            model=model,
            tokenizer=tok,
            heads=heads,
            calibration=calibration,
            causal_order=str(arch.get("causal_order", "entity_first")),
            labeled_sentinels=bool(arch.get("labeled_sentinels", True)),
            max_stage2_steps=max_stage2_steps,
            quant_meta=qmeta,
            stage2_confidence_mode=stage2_confidence_mode,
        )

    def prefill_prefix(self, sample: Any) -> MLXPrefixSnapshot:
        """Prefill static catalog prefix once and return an immutable KV snapshot."""
        enc1 = self.encoder.encode_stage1(
            candidates=sample.candidates,
            query=sample.query,
            context=getattr(sample, "context", ""),
            system_header=getattr(sample, "system_header", ""),
        )
        cache = make_prompt_cache(self.model)
        x_pref = mx.array([enc1.prefix_ids], dtype=mx.int32)
        h = self.model.model(x_pref, cache=cache)
        states = [(c.state[0], c.state[1]) for c in cache]
        mx.eval(h, *[t for pair in states for t in pair])
        return MLXPrefixSnapshot(states=states, prefix_len=len(enc1.prefix_ids))

    def predict(
        self,
        sample: Any,
        *,
        cached_prefix: Optional[MLXPrefixSnapshot] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end Stage-1 pointer+cascade and Single-KV Stage-2 constrained decoding."""
        t0 = time.perf_counter()
        enc1 = self.encoder.encode_stage1(
            candidates=sample.candidates,
            query=sample.query,
            context=getattr(sample, "context", ""),
            system_header=getattr(sample, "system_header", ""),
        )

        if cached_prefix is not None:
            cache = _clone_mlx_prefix_cache(cached_prefix)
            x_suf = mx.array([enc1.suffix_ids], dtype=mx.int32)
            h = self.model.model(x_suf, cache=cache)[0]
            h_opts = h[mx.array(enc1.opt_end_positions_in_suffix, dtype=mx.int32)]
            h_dec_cand = h[enc1.decide_cand_pos_in_suffix]
            h_dec_rt = h[enc1.decide_route_pos_in_suffix]
        else:
            cache = make_prompt_cache(self.model)
            x_full = mx.array([enc1.full_ids], dtype=mx.int32)
            h = self.model.model(x_full, cache=cache)[0]
            h_opts = h[mx.array(enc1.opt_end_positions, dtype=mx.int32)]
            h_dec_cand = h[enc1.decide_cand_pos]
            h_dec_rt = h[enc1.decide_route_pos]

        ptr_logits, rt_logits, act_logits = self.heads(h_dec_cand, h_opts, h_dec_rt)
        stage1_ms = (time.perf_counter() - t0) * 1000.0

        cal = self.calibration
        ptr_probs_raw = _sigmoid_np(ptr_logits)
        ptr_probs_cal = _sigmoid_np(ptr_logits / max(cal.t_ptr, 1e-6))
        rt_probs_raw = _softmax_np(rt_logits, temperature=1.0)
        rt_probs_cal = _softmax_np(rt_logits, temperature=cal.t_route)
        act_probs_cal = _softmax_np(act_logits, temperature=cal.t_action)

        route_idx = int(np.argmax(rt_probs_cal))
        action_idx = int(np.argmax(act_probs_cal))
        route_name = self.route_labels[route_idx]
        action_name = self.action_labels[action_idx]

        slot_groups = [getattr(c, "group_id", None) for c in sample.candidates]
        if route_name == "exec":
            selected_slots = select_pointer_slots_pure(
                ptr_probs_cal[1:],
                tau=cal.tau,
                action=action_name,
                policy=cal.policy,
                slot_groups=slot_groups,
            )
            selected_slots_raw = select_pointer_slots_pure(ptr_probs_raw[1:], tau=cal.tau)
        else:
            selected_slots = []
            selected_slots_raw = []

        selected_item_ids = [sample.candidates[s].item_id for s in selected_slots]

        stage2_ms = 0.0
        n_gen = 0
        n_inj = 0
        interventions = 0
        kv_seq_len = int(cache[0].offset) if cache else 0
        raw_s2 = ""
        s2_logprobs: List[float] = []
        calls: List[Dict[str, Any]] = []
        hallucinated: List[str] = []

        if route_name == "exec" and selected_slots:
            ordered_slots = sorted({int(s) for s in selected_slots if 0 <= int(s) < len(sample.candidates)})
            specs: List[MLXSlotSpec] = []
            for idx, slot_id in enumerate(ordered_slots):
                sep = "" if idx == 0 else ";"
                prefix = f"{sep}#{slot_id:0{self.encoder.slot_width}d}={{"
                specs.append(
                    MLXSlotSpec(
                        slot_id=slot_id,
                        prefix=prefix,
                        grammar=build_pure_mcp_slot_grammar(sample.candidates[slot_id], json_prefix="{"),
                        max_steps=self.max_stage2_steps,
                    )
                )
            if specs:
                res = self.decoder.decode_slots(
                    self.model,
                    cache,
                    specs,
                    header_prefix=MCP_STAGE2_HEADER,
                    record_logprobs=(self.stage2_confidence_mode != "none"),
                )
                stage2_ms = res.latency_ms
                n_gen = res.n_gen_tokens
                n_inj = res.n_injected_tokens
                interventions = res.grammar_interventions
                kv_seq_len = res.kv_seq_len
                raw_s2 = res.text
                s2_logprobs = list(res.token_logprobs)
                parsed = parse_mcp_stage2_pure(res.text, sample.candidates)
                calls = parsed["calls"]
                hallucinated = parsed["hallucinated_ids"]

        conf_raw = _joint_pointer_confidence(
            ptr_probs_raw,
            selected_slots_raw,
            float(rt_probs_raw[int(np.argmax(rt_probs_raw))]),
            self.route_labels[int(np.argmax(rt_probs_raw))],
            stage2_logprobs=s2_logprobs,
            stage2_confidence_mode=self.stage2_confidence_mode,
        )
        conf_cal = _joint_pointer_confidence(
            ptr_probs_cal,
            selected_slots,
            float(rt_probs_cal[route_idx]),
            route_name,
            stage2_logprobs=s2_logprobs,
            stage2_confidence_mode=self.stage2_confidence_mode,
        )

        e2e_ms = stage1_ms + stage2_ms
        return {
            "paradigm": self.paradigm,
            "precision": "real_int4_mlx",
            "quantization_backend": "real_int4_mlx",
            "is_real_int4_kernel": True,
            "route": route_name,
            "route_idx": route_idx,
            "action": action_name,
            "action_idx": action_idx,
            "selected_slots": selected_slots,
            "selected_item_ids": selected_item_ids,
            "args_supported": True,
            "confidence": conf_cal,
            "conf_raw": conf_raw,
            "ptr_logits": ptr_logits.tolist(),
            "route_logits": rt_logits.tolist(),
            "action_logits": act_logits.tolist(),
            "n_gen_tokens": int(n_gen),
            "n_injected_tokens": int(n_inj),
            "grammar_interventions": int(interventions),
            "kv_seq_len": int(kv_seq_len),
            "hallucinated_ids": hallucinated,
            "raw_stage2": raw_s2,
            "calls": calls,
            "stage1_ms": round(stage1_ms, 3),
            "stage2_ms": round(stage2_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
        }
