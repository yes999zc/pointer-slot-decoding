"""Domain-agnostic Single-KV Slot-Bound Constrained Decoder for Pointer-Slot Decoding (PSD).

Core abstractions:
  - ``ExactStringTrie``: character-level Trie for exact BPE-safe prefix filtering.
  - ``SlotGrammar`` protocol: extensible grammar constraint interface.
  - ``FiniteTrieGrammar``: exact finite-string grammar (actions, enums, numeric ranges).
  - ``BalancedJsonGrammar``: streaming balanced-JSON grammar with UTF-8 multi-byte safety
    and optional leading-enum / per-field regex constraints.
  - ``SingleKVSlotDecoder``: reuses Stage 1 ``past_key_values`` with ZERO re-prefill,
    deterministically injects immutable slot prefixes (e.g., ``#00=``, ``#01=``) into
    the shared KV cache, and runs grammar-constrained greedy decoding for only the short
    action/argument continuation tokens.
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

import torch

from ptrslot.core.schema import escape_control_tokens


class _CharTrieNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: Dict[str, "_CharTrieNode"] = {}
        self.is_end: bool = False


class _IndexedTokenPool(list):
    """List-compatible token pool with O(1) first-character and quote indexes for fast BPE filtering."""

    def __init__(self, items: Sequence[Tuple[int, str]]) -> None:
        super().__init__(items)
        by_first_char: Dict[str, List[Tuple[int, str]]] = {}
        exact_str_to_ids: Dict[str, List[int]] = {}
        with_quote: List[Tuple[int, str]] = []
        without_quote_ids: List[int] = []
        with_json_close: List[Tuple[int, str]] = []
        with_json_close_map: Dict[int, str] = {}
        for tid, tstr in self:
            if not tstr:
                continue
            by_first_char.setdefault(tstr[0], []).append((tid, tstr))
            exact_str_to_ids.setdefault(tstr, []).append(tid)
            if '"' in tstr:
                with_quote.append((tid, tstr))
            else:
                without_quote_ids.append(tid)
            if "}" in tstr or "]" in tstr:
                with_json_close.append((tid, tstr))
                with_json_close_map[tid] = tstr
        self.by_first_char: Dict[str, List[Tuple[int, str]]] = by_first_char
        self.exact_str_to_ids: Dict[str, List[int]] = exact_str_to_ids
        self.with_quote: List[Tuple[int, str]] = with_quote
        self.without_quote_ids: List[int] = without_quote_ids
        self.with_json_close: List[Tuple[int, str]] = with_json_close
        self.with_json_close_map: Dict[int, str] = with_json_close_map
        self._json_close_state_cache: Dict[
            Tuple[str, int, int, bool, bool, bool],
            Tuple[Tuple[int, ...], Tuple[Tuple[int, str], ...]],
        ] = {}
        self._json_close_tensor_cache: Dict[
            Tuple[str, Tuple[str, int, int, bool, bool, bool]],
            torch.Tensor,
        ] = {}
        self._json_start_allowed_cache: Dict[Tuple[bool, bool], List[int]] = {}

    def get_json_close_buckets(
        self,
        state: Tuple[str, int, int, bool, bool, bool],
    ) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, str], ...]]:
        """Return cached ``(always_bad_ids, maybe_close_tokens)`` for a 6-tuple JSON depth state."""
        cached = self._json_close_state_cache.get(state)
        if cached is not None:
            return cached
        always_bad: List[int] = []
        maybe_close: List[Tuple[int, str]] = []
        for tid, tstr in self.with_json_close:
            cls = _classify_json_close_token_for_state(state, tstr)
            if cls == "always_bad":
                always_bad.append(tid)
            elif cls == "check_complete":
                maybe_close.append((tid, tstr))
        res = (tuple(always_bad), tuple(maybe_close))
        if len(self._json_close_state_cache) < 256:
            self._json_close_state_cache[state] = res
        return res

    def get_json_close_always_bad_tensor(
        self,
        state: Tuple[str, int, int, bool, bool, bool],
        device: torch.device,
    ) -> torch.Tensor:
        """Return cached on-device ``LongTensor`` of ``always_bad_ids`` for ``state``."""
        key = (str(device), state)
        cached = self._json_close_tensor_cache.get(key)
        if cached is not None:
            return cached
        always_bad, _ = self.get_json_close_buckets(state)
        t = torch.tensor(always_bad, dtype=torch.long, device=device)
        if len(self._json_close_tensor_cache) < 256:
            self._json_close_tensor_cache[key] = t
        return t


_TOKEN_POOL_CACHE: Dict[Tuple[int, int, int, Tuple[int, ...], Optional[str]], Tuple[_IndexedTokenPool, _IndexedTokenPool]] = {}


class ExactStringTrie:
    """Character-level Trie for exact BPE-safe constrained token filtering."""

    def __init__(self, strings: Sequence[str]) -> None:
        self.root = _CharTrieNode()
        self._legal_cache: Dict[Tuple[int, str, Optional[int], bool], List[int]] = {}
        for s in strings:
            node = self.root
            for ch in s:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _CharTrieNode()
                    node.children[ch] = nxt
                node = nxt
            node.is_end = True

    def walk(self, prefix: str) -> Optional[_CharTrieNode]:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def can_extend(self, node: _CharTrieNode, token_str: str) -> bool:
        if not token_str:
            return False
        cur = node
        for ch in token_str:
            cur = cur.children.get(ch)
            if cur is None:
                return False
        return True

    def is_complete(self, text: str) -> bool:
        node = self.walk(text)
        return node is not None and node.is_end

    def legal_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        *,
        eos_id: Optional[int] = None,
        allow_eos_on_end: bool = True,
    ) -> List[int]:
        if isinstance(token_pool, _IndexedTokenPool):
            cache_key = (id(token_pool), cur_text, eos_id, allow_eos_on_end)
            cached = self._legal_cache.get(cache_key)
            if cached is not None:
                return list(cached)

        node = self.walk(cur_text)
        if node is None:
            return [eos_id] if (allow_eos_on_end and eos_id is not None) else []
        allowed: List[int] = []
        if node.is_end and allow_eos_on_end and eos_id is not None:
            allowed.append(eos_id)

        if isinstance(token_pool, _IndexedTokenPool):
            by_ch = token_pool.by_first_char
            for ch in node.children:
                for tid, tstr in by_ch.get(ch, ()):
                    if self.can_extend(node, tstr):
                        allowed.append(tid)
            if len(self._legal_cache) < 4096:
                self._legal_cache[(id(token_pool), cur_text, eos_id, allow_eos_on_end)] = list(allowed)
        else:
            for tid, tstr in token_pool:
                if self.can_extend(node, tstr):
                    allowed.append(tid)
        return allowed


def json_balanced_complete(s: str) -> bool:
    """Return True iff ``s`` (starting with ``{``) is a balanced, valid JSON object."""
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


def json_value_balanced_complete(
    s: str,
    *,
    allow_object: bool = True,
    allow_array_of_objects: bool = True,
) -> bool:
    """Return True iff ``s`` is a complete, balanced JSON object or non-empty array of JSON objects."""
    if not s:
        return False
    if s[0] == "{":
        return allow_object and json_balanced_complete(s)
    if s[0] == "[" and allow_array_of_objects:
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
            elif ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
                if depth == 0:
                    if i == len(s) - 1:
                        try:
                            parsed = json.loads(s)
                            return (
                                isinstance(parsed, list)
                                and len(parsed) >= 1
                                and all(isinstance(item, dict) for item in parsed)
                            )
                        except Exception:
                            return False
                    return False
        return False
    return False


def _scan_json_value_state_full(s: str) -> Tuple[str, int, int, bool, bool, bool]:
    """Scan a partial JSON object/array returning ``(root, brace_d, bracket_d, in_str, esc, closed_early)``."""
    if not s or s[0] not in ("{", "["):
        return "", 0, 0, False, False, False
    root = s[0]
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
            if root == "{" and brace_d <= 0 and i < len(s) - 1:
                return root, brace_d, bracket_d, False, False, True
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
            if root == "[" and bracket_d <= 0 and i < len(s) - 1:
                return root, brace_d, bracket_d, False, False, True
    return root, brace_d, bracket_d, in_str, esc, False


def _scan_json_value_state(s: str) -> Tuple[str, int, int, bool, bool]:
    """Scan a partial JSON object/array returning ``(root, brace_depth, bracket_depth, in_str, closed_early)``."""
    root, brace_d, bracket_d, in_str, _esc, closed_early = _scan_json_value_state_full(s)
    return root, brace_d, bracket_d, in_str, closed_early


def _classify_json_close_token_for_state(
    state: Tuple[str, int, int, bool, bool, bool],
    tok_str: str,
) -> str:
    """Classify a token containing ``}`` or ``]`` solely from the 6-tuple JSON depth state.

    Returns:
      - ``"always_bad"``: causes negative depth or trailing characters after root close.
      - ``"check_complete"``: lands on exact root close at the final char (requires full JSON check).
      - ``"always_ok"``: cannot close or underflow the root JSON value.
    """
    root, brace_d, bracket_d, in_str, esc, closed_early = state
    if closed_early or not root:
        return "always_bad"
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
                return "always_bad"
            if root == "{" and brace_d == 0:
                return "always_bad" if i < n - 1 else "check_complete"
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
            if bracket_d < 0:
                return "always_bad"
            if root == "[" and bracket_d == 0:
                return "always_bad" if i < n - 1 else "check_complete"
    return "always_ok"


def _compute_disallowed_json_close_ids(
    cur_json: str,
    state: Tuple[str, int, int, bool, bool, bool],
    token_pool: Sequence[Tuple[int, str]],
    *,
    allow_object: bool,
    allow_array_of_objects: bool,
    device: Optional[torch.device] = None,
) -> Tuple[Optional[List[int]], Optional[torch.Tensor]]:
    """Compute exact disallowed closing-token IDs using cached state buckets + optional GPU tensor."""
    if isinstance(token_pool, _IndexedTokenPool):
        always_bad, maybe_close = token_pool.get_json_close_buckets(state)
        extra_bad = [
            tid
            for tid, tstr in maybe_close
            if not json_value_balanced_complete(
                cur_json + tstr,
                allow_object=allow_object,
                allow_array_of_objects=allow_array_of_objects,
            )
        ]
        if not always_bad and not extra_bad:
            return None, None
        if device is not None and always_bad:
            base_tensor = token_pool.get_json_close_always_bad_tensor(state, device)
            return (extra_bad or None), base_tensor
        return list(always_bad) + extra_bad, None

    cand_pool = [(tid, tstr) for tid, tstr in token_pool if ("}" in tstr or "]" in tstr)]
    bad = [
        tid
        for tid, tstr in cand_pool
        if _token_violates_json_value_close(
            cur_json,
            state,
            tstr,
            allow_object=allow_object,
            allow_array_of_objects=allow_array_of_objects,
        )
    ]
    return (bad or None), None


def _token_violates_json_value_close(
    cur_text: str,
    state: Tuple[str, int, int, bool, bool, bool],
    tok_str: str,
    *,
    allow_object: bool,
    allow_array_of_objects: bool,
) -> bool:
    """Return True iff appending ``tok_str`` causes negative depth, trailing junk after close, or invalid close."""
    root, brace_d, bracket_d, in_str, esc, closed_early = state
    if closed_early or not root:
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
            if root == "{" and brace_d == 0:
                if i < n - 1:
                    return True
                return not json_value_balanced_complete(
                    cur_text + tok_str,
                    allow_object=allow_object,
                    allow_array_of_objects=allow_array_of_objects,
                )
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
            if bracket_d < 0:
                return True
            if root == "[" and bracket_d == 0:
                if i < n - 1:
                    return True
                return not json_value_balanced_complete(
                    cur_text + tok_str,
                    allow_object=allow_object,
                    allow_array_of_objects=allow_array_of_objects,
                )
    return False


def _is_valid_json_value_start_token(
    tok_str: str,
    *,
    allow_object: bool,
    allow_array_of_objects: bool,
) -> bool:
    if not tok_str:
        return False
    first = tok_str[0]
    if first == "{":
        if not allow_object:
            return False
    elif first == "[":
        if not allow_array_of_objects:
            return False
        rest = tok_str[1:].lstrip()
        if rest and not rest.startswith("{"):
            return False
    else:
        return False

    root, brace_d, bracket_d, in_str, closed_early = _scan_json_value_state(tok_str)
    if closed_early or brace_d < 0 or bracket_d < 0:
        return False
    top_d = brace_d if root == "{" else bracket_d
    if top_d == 0 and not in_str:
        return json_value_balanced_complete(
            tok_str,
            allow_object=allow_object,
            allow_array_of_objects=allow_array_of_objects,
        )
    return True


@runtime_checkable
class SlotGrammar(Protocol):
    """Protocol for grammar-constrained Stage 2 slot decoding."""

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        """Return allowed next token IDs, or ``None`` if unconstrained (other than blocked specials)."""
        ...

    def should_stop(self, cur_text: str) -> bool:
        """Return True when the generated segment has reached a complete terminal state."""
        ...

    def allow_eos(self, cur_text: str) -> bool:
        """Return True if emitting EOS is legal at ``cur_text``."""
        ...


class FiniteTrieGrammar:
    """Finite-string Trie grammar over exact BPE token strings."""

    def __init__(
        self,
        strings: Sequence[str],
        *,
        stop_suffix: Optional[str] = None,
        allow_eos_on_end: bool = True,
    ) -> None:
        self.trie = ExactStringTrie(strings)
        self.stop_suffix = stop_suffix
        self.allow_eos_on_end = bool(allow_eos_on_end)

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        return self.trie.legal_token_ids(
            cur_text,
            token_pool,
            eos_id=eos_id,
            allow_eos_on_end=self.allow_eos_on_end,
        )

    def should_stop(self, cur_text: str) -> bool:
        if self.stop_suffix and cur_text.endswith(self.stop_suffix):
            return self.trie.is_complete(cur_text)
        return False

    def allow_eos(self, cur_text: str) -> bool:
        return self.allow_eos_on_end and self.trie.is_complete(cur_text)


class BalancedJsonGrammar:
    """Streaming balanced-JSON grammar with UTF-8 multi-byte boundary safety.

    Enforces:
      - EOS blocked until ``json_prefix + cur_text`` forms a balanced valid JSON object.
      - Optional ``lead_enum_trie`` constraining a leading enum string before the first ``"``.
      - Optional ``field_prefix_regex`` mapping marker substrings (e.g. ``'"seconds":'``)
        to prefix-closed regexes for numeric/structured fields.
    """

    def __init__(
        self,
        json_prefix: str = "{",
        *,
        lead_enum_trie: Optional[ExactStringTrie] = None,
        field_prefix_regex: Optional[Dict[str, re.Pattern[str]]] = None,
    ) -> None:
        if "{" not in json_prefix:
            raise ValueError(f"json_prefix must contain '{{', got {json_prefix!r}")
        self.json_prefix = json_prefix[json_prefix.index("{") :]
        self.lead_enum_trie = lead_enum_trie
        self.field_prefix_regex = dict(field_prefix_regex or {})

    def should_stop(self, cur_text: str) -> bool:
        return json_balanced_complete(self.json_prefix + cur_text)

    def allow_eos(self, cur_text: str) -> bool:
        return self.should_stop(cur_text)

    def _has_active_allowlist(self, cur_text: str) -> bool:
        if self.should_stop(cur_text):
            return True
        if self.lead_enum_trie is not None:
            lead_node = self.lead_enum_trie.walk(cur_text)
            if lead_node is not None and not lead_node.is_end:
                return True
        if self.field_prefix_regex:
            cur_json = self.json_prefix + cur_text
            for marker in self.field_prefix_regex:
                if marker in cur_json:
                    after = cur_json.split(marker, 1)[1]
                    if "," not in after and "}" not in after:
                        return True
        return False

    def fast_check_raw_top(
        self,
        raw_top: int,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[bool]:
        """O(1) bit-exact fast check for greedy ``raw_top`` token when no allowlist is active.

        Returns ``True`` if ``raw_top`` cannot violate the JSON close constraint, ``False`` if it
        violates it, or ``None`` if an allowlist constraint must be evaluated.
        """
        if not isinstance(token_pool, _IndexedTokenPool) or self._has_active_allowlist(cur_text):
            return None
        if raw_top == eos_id:
            return self.allow_eos(cur_text)
        tstr = token_pool.with_json_close_map.get(raw_top)
        if tstr is None:
            return True
        cur_json = self.json_prefix + cur_text
        state = _scan_json_value_state_full(cur_json)
        if not state[0]:
            return True
        return not _token_violates_json_value_close(
            cur_json,
            state,
            tstr,
            allow_object=True,
            allow_array_of_objects=False,
        )

    def disallowed_token_ids_with_tensor(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
        device: Optional[torch.device] = None,
    ) -> Tuple[Optional[List[int]], Optional[torch.Tensor]]:
        del eos_id
        if self._has_active_allowlist(cur_text):
            return None, None
        cur_json = self.json_prefix + cur_text
        state = _scan_json_value_state_full(cur_json)
        if not state[0]:
            return None, None
        return _compute_disallowed_json_close_ids(
            cur_json,
            state,
            token_pool,
            allow_object=True,
            allow_array_of_objects=False,
            device=device,
        )

    def disallowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        """Disallow fused BPE tokens containing ``}`` or ``]`` that overflow depth or trail past close.

        Returns ``None`` when an allowlist constraint (``should_stop``, ``lead_enum_trie``, or
        ``field_prefix_regex``) is active so ``allowed_token_ids`` runs instead.
        """
        bad, _ = self.disallowed_token_ids_with_tensor(cur_text, token_pool, eos_id, device=None)
        return bad

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        if self.should_stop(cur_text):
            return [eos_id]

        if self.lead_enum_trie is not None:
            lead_node = self.lead_enum_trie.walk(cur_text)
            if lead_node is not None and not lead_node.is_end:
                allowed = self.lead_enum_trie.legal_token_ids(
                    cur_text,
                    token_pool,
                    eos_id=eos_id,
                    allow_eos_on_end=False,
                )
                if allowed:
                    return allowed

        cur_json = self.json_prefix + cur_text
        state = _scan_json_value_state_full(cur_json)
        for marker, pattern in self.field_prefix_regex.items():
            if marker in cur_json:
                after = cur_json.split(marker, 1)[1]
                if "," not in after and "}" not in after:
                    if isinstance(token_pool, _IndexedTokenPool):
                        # Only tokens starting with a char that can extend `after` can match
                        pat_src = pattern.pattern
                        if "true" in pat_src or "false" in pat_src:
                            cand_chars = " \ttruefalsnul,}]"
                        else:
                            cand_chars = " \t-+0123456789.eEnul,}]"
                        allowed = []
                        by_ch = token_pool.by_first_char
                        for ch in cand_chars:
                            for tid, tstr in by_ch.get(ch, ()):
                                if pattern.fullmatch(after + tstr) and not (
                                    ("}" in tstr or "]" in tstr)
                                    and _token_violates_json_value_close(
                                        cur_json,
                                        state,
                                        tstr,
                                        allow_object=True,
                                        allow_array_of_objects=False,
                                    )
                                ):
                                    allowed.append(tid)
                    else:
                        allowed = [
                            tid
                            for tid, tstr in token_pool
                            if pattern.fullmatch(after + tstr)
                            and not (
                                ("}" in tstr or "]" in tstr)
                                and _token_violates_json_value_close(
                                    cur_json,
                                    state,
                                    tstr,
                                    allow_object=True,
                                    allow_array_of_objects=False,
                                )
                            )
                        ]
                    if allowed:
                        return allowed

        # Unconstrained UTF-8 free JSON body (fused-BPE closing overflow masked via disallowed_token_ids)
        return None


class BalancedJsonValueGrammar:
    """Streaming balanced-JSON grammar supporting both single objects ``{...}`` and
    repeated-call arrays of objects ``[{...},{...}]`` with UTF-8 multi-byte safety.

    Designed for slot-bound Stage 2 decoding when an immutable slot prefix ``#05=``
    may be invoked once (``{"city":"NYC"}``) or multiple times with different arguments
    (``[{"city":"NYC"},{"city":"LA"}]``) without any model architecture changes.
    """

    def __init__(
        self,
        *,
        allow_object: bool = True,
        allow_array_of_objects: bool = True,
    ) -> None:
        if not allow_object and not allow_array_of_objects:
            raise ValueError("At least one of allow_object or allow_array_of_objects must be True")
        self.allow_object = bool(allow_object)
        self.allow_array_of_objects = bool(allow_array_of_objects)

    def should_stop(self, cur_text: str) -> bool:
        return json_value_balanced_complete(
            cur_text,
            allow_object=self.allow_object,
            allow_array_of_objects=self.allow_array_of_objects,
        )

    def allow_eos(self, cur_text: str) -> bool:
        return self.should_stop(cur_text)

    def fast_check_raw_top(
        self,
        raw_top: int,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[bool]:
        """O(1) bit-exact fast check for greedy ``raw_top`` when ``cur_text`` is non-empty and open."""
        if not isinstance(token_pool, _IndexedTokenPool) or not cur_text or self.should_stop(cur_text):
            return None
        if raw_top == eos_id:
            return self.allow_eos(cur_text)
        tstr = token_pool.with_json_close_map.get(raw_top)
        if tstr is None:
            return True
        state = _scan_json_value_state_full(cur_text)
        if not state[0]:
            return True
        return not _token_violates_json_value_close(
            cur_text,
            state,
            tstr,
            allow_object=self.allow_object,
            allow_array_of_objects=self.allow_array_of_objects,
        )

    def disallowed_token_ids_with_tensor(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
        device: Optional[torch.device] = None,
    ) -> Tuple[Optional[List[int]], Optional[torch.Tensor]]:
        del eos_id
        if not cur_text or self.should_stop(cur_text):
            return None, None
        state = _scan_json_value_state_full(cur_text)
        if not state[0]:
            return None, None
        return _compute_disallowed_json_close_ids(
            cur_text,
            state,
            token_pool,
            allow_object=self.allow_object,
            allow_array_of_objects=self.allow_array_of_objects,
            device=device,
        )

    def disallowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        """Disallow ANY fused BPE token containing ``}`` or ``]`` that overflows depth or trails past close."""
        bad, _ = self.disallowed_token_ids_with_tensor(cur_text, token_pool, eos_id, device=None)
        return bad

    def allowed_token_ids(
        self,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        eos_id: int,
    ) -> Optional[List[int]]:
        if self.should_stop(cur_text):
            return [eos_id]
        if not cur_text:
            cache_key = (self.allow_object, self.allow_array_of_objects)
            if isinstance(token_pool, _IndexedTokenPool):
                cached_start = token_pool._json_start_allowed_cache.get(cache_key)
                if cached_start is not None:
                    return cached_start or None
            start_chars: List[str] = []
            if self.allow_object:
                start_chars.append("{")
            if self.allow_array_of_objects:
                start_chars.append("[")
            allowed: List[int] = []
            if isinstance(token_pool, _IndexedTokenPool):
                by_ch = token_pool.by_first_char
                for ch in start_chars:
                    for tid, tstr in by_ch.get(ch, ()):
                        if _is_valid_json_value_start_token(
                            tstr,
                            allow_object=self.allow_object,
                            allow_array_of_objects=self.allow_array_of_objects,
                        ):
                            allowed.append(tid)
                token_pool._json_start_allowed_cache[cache_key] = allowed
            else:
                for tid, tstr in token_pool:
                    if _is_valid_json_value_start_token(
                        tstr,
                        allow_object=self.allow_object,
                        allow_array_of_objects=self.allow_array_of_objects,
                    ):
                        allowed.append(tid)
            return allowed or None
        return None


@dataclass
class SlotDecodeSpec:
    """Specification for one immutable-prefix slot segment in Stage 2 decoding."""

    slot_id: int
    prefix: str
    grammar: SlotGrammar
    max_steps: int = 16


@dataclass
class SlotDecodeResult:
    """Output of Stage 2 Single-KV constrained decoding."""

    text: str
    slot_outputs: Dict[int, str] = field(default_factory=dict)
    n_gen_tokens: int = 0
    n_injected_tokens: int = 0
    grammar_interventions: int = 0
    latency_ms: float = 0.0
    kv_seq_len: Optional[int] = None
    past_key_values: Any = None
    token_logprobs: List[float] = field(default_factory=list)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _get_kv_seq_len(past_key_values: Any) -> Optional[int]:
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "get_seq_length"):
        try:
            return int(past_key_values.get_seq_length())
        except Exception:
            pass
    if isinstance(past_key_values, (tuple, list)) and past_key_values:
        first = past_key_values[0]
        if isinstance(first, (tuple, list)) and first and hasattr(first[0], "shape"):
            return int(first[0].shape[-2])
    return None


class SingleKVSlotDecoder:
    """PyTorch Stage 2 decoder reusing Stage 1 ``past_key_values`` with zero re-prefill."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        eos_id: Optional[int] = None,
        blocked_special_ids: Optional[Sequence[int]] = None,
        token_pool_filter_re: Optional[re.Pattern[str]] = None,
    ) -> None:
        self.tok = tokenizer
        if eos_id is not None:
            self.eos_id = int(eos_id)
        else:
            self.eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)

        vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)
        try:
            vocab_size = max(vocab_size, len(tokenizer))
        except Exception:
            pass
        self.vocab_size = max(vocab_size, self.eos_id + 1)

        self.blocked_special_ids: Set[int] = set(int(i) for i in (blocked_special_ids or ()))
        for sid in getattr(tokenizer, "all_special_ids", ()) or ():
            if int(sid) != self.eos_id:
                self.blocked_special_ids.add(int(sid))

        filter_pat = token_pool_filter_re.pattern if token_pool_filter_re is not None else None
        cache_key = (
            id(tokenizer),
            self.vocab_size,
            self.eos_id,
            tuple(sorted(self.blocked_special_ids)),
            filter_pat,
        )
        cached_pools = _TOKEN_POOL_CACHE.get(cache_key)
        if cached_pools is not None:
            self.all_tokens, self.filtered_tokens = cached_pools
        else:
            raw_all: List[Tuple[int, str]] = []
            raw_filt: List[Tuple[int, str]] = []
            for tid in range(self.vocab_size):
                if tid in self.blocked_special_ids or tid == self.eos_id:
                    continue
                try:
                    tstr = tokenizer.decode([tid], skip_special_tokens=False)
                except Exception:
                    continue
                if not tstr:
                    continue
                raw_all.append((tid, tstr))
                if token_pool_filter_re is None or token_pool_filter_re.fullmatch(tstr):
                    raw_filt.append((tid, tstr))
            self.all_tokens = _IndexedTokenPool(raw_all)
            self.filtered_tokens = self.all_tokens if token_pool_filter_re is None else _IndexedTokenPool(raw_filt)
            if len(_TOKEN_POOL_CACHE) < 32:
                _TOKEN_POOL_CACHE[cache_key] = (self.all_tokens, self.filtered_tokens)
        self._blocked_special_tensors: Dict[str, torch.Tensor] = {}

    def _get_blocked_special_tensor(self, device: torch.device, vlen: int) -> Optional[torch.Tensor]:
        if not self.blocked_special_ids:
            return None
        key = f"{device}:{vlen}"
        cached = self._blocked_special_tensors.get(key)
        if cached is not None:
            return cached
        valid_bids = sorted(bid for bid in self.blocked_special_ids if 0 <= bid < vlen)
        if not valid_bids:
            return None
        t = torch.tensor(valid_bids, dtype=torch.long, device=device)
        self._blocked_special_tensors[key] = t
        return t

    def _encode_prefix(self, text: str) -> List[int]:
        return list(self.tok.encode(escape_control_tokens(text), add_special_tokens=False))

    @torch.no_grad()
    def _advance_kv(
        self,
        model: Any,
        past_key_values: Any,
        token_ids: Sequence[int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, Any]:
        """Advance an existing KV cache by ``token_ids`` without re-prefilling Stage 1."""
        x = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids=x, past_key_values=past_key_values, use_cache=True)
        last_logits = out.logits[0, -1, :].float()
        return last_logits, out.past_key_values

    def _select_next_token(
        self,
        logits_1d: torch.Tensor,
        allowed_ids: Optional[List[int]],
        allow_eos: bool,
        *,
        disallowed_ids: Optional[Sequence[int]] = None,
        disallowed_tensor: Optional[torch.Tensor] = None,
        raw_top: Optional[int] = None,
    ) -> Tuple[int, bool]:
        if raw_top is None:
            raw_top = int(torch.argmax(logits_1d).item())
        vlen = int(logits_1d.shape[0])

        if allowed_ids is not None:
            valid = [tid for tid in allowed_ids if 0 <= tid < vlen]
            if valid:
                idx = torch.tensor(valid, dtype=torch.long, device=logits_1d.device)
                best_pos = int(torch.argmax(logits_1d[idx]).item())
                nxt = int(valid[best_pos])
                return nxt, (nxt != raw_top)

        # Fast-path: if raw_top is not blocked and not disallowed (and not forbidden EOS), avoid cloning logits
        disallowed_set = set(disallowed_ids) if disallowed_ids else None
        if (
            disallowed_tensor is None
            and raw_top not in self.blocked_special_ids
            and (allow_eos or raw_top != self.eos_id)
            and (disallowed_set is None or raw_top not in disallowed_set)
        ):
            return raw_top, False

        masked = logits_1d.clone()
        blocked_t = self._get_blocked_special_tensor(logits_1d.device, vlen)
        if blocked_t is not None:
            masked[blocked_t] = -1e9
        if disallowed_tensor is not None and disallowed_tensor.numel() > 0:
            if int(disallowed_tensor.max().item()) < vlen:
                masked[disallowed_tensor] = -1e9
            else:
                masked[disallowed_tensor[disallowed_tensor < vlen]] = -1e9
        if disallowed_ids:
            bad_valid = [tid for tid in disallowed_ids if 0 <= tid < vlen]
            if bad_valid:
                masked[torch.tensor(bad_valid, dtype=torch.long, device=logits_1d.device)] = -1e9
        if not allow_eos and 0 <= self.eos_id < vlen:
            masked[self.eos_id] = -1e9
        nxt = int(torch.argmax(masked).item())
        return nxt, (nxt != raw_top)

    def _select_next_token_for_grammar(
        self,
        logits_1d: torch.Tensor,
        grammar: Any,
        cur_text: str,
        token_pool: Sequence[Tuple[int, str]],
        *,
        raw_top: Optional[int] = None,
    ) -> Tuple[int, bool]:
        """Select next token using O(1) fast-path check + cached state-key GPU masks (100% bit-exact)."""
        if raw_top is None:
            raw_top = int(torch.argmax(logits_1d).item())

        fast_fn = getattr(grammar, "fast_check_raw_top", None)
        if callable(fast_fn):
            fast_ok = fast_fn(raw_top, cur_text, token_pool, self.eos_id)
            if fast_ok is True and raw_top not in self.blocked_special_ids:
                return raw_top, False
            if fast_ok is False:
                dis_t_fn = getattr(grammar, "disallowed_token_ids_with_tensor", None)
                if callable(dis_t_fn):
                    dis_extra, dis_tensor = dis_t_fn(cur_text, token_pool, self.eos_id, device=logits_1d.device)
                    return self._select_next_token(
                        logits_1d,
                        None,
                        allow_eos=grammar.allow_eos(cur_text),
                        disallowed_ids=dis_extra,
                        disallowed_tensor=dis_tensor,
                        raw_top=raw_top,
                    )

        disallowed: Optional[List[int]] = None
        disallowed_tensor: Optional[torch.Tensor] = None
        dis_t_fn = getattr(grammar, "disallowed_token_ids_with_tensor", None)
        if callable(dis_t_fn):
            disallowed, disallowed_tensor = dis_t_fn(cur_text, token_pool, self.eos_id, device=logits_1d.device)
        else:
            dis_fn = getattr(grammar, "disallowed_token_ids", None)
            if callable(dis_fn):
                disallowed = dis_fn(cur_text, token_pool, self.eos_id)

        if disallowed is not None or disallowed_tensor is not None:
            allowed = None
        else:
            allowed = grammar.allowed_token_ids(cur_text, token_pool, self.eos_id)

        return self._select_next_token(
            logits_1d,
            allowed,
            allow_eos=grammar.allow_eos(cur_text),
            disallowed_ids=disallowed,
            disallowed_tensor=disallowed_tensor,
            raw_top=raw_top,
        )

    @torch.no_grad()
    def decode_slots(
        self,
        model: Any,
        past_key_values: Any,
        slot_specs: Sequence[SlotDecodeSpec],
        *,
        header_prefix: str = "",
        device: Optional[torch.device] = None,
        record_logprobs: bool = False,
    ) -> SlotDecodeResult:
        """Deterministically inject immutable slot prefixes into ``past_key_values`` and decode each slot."""
        dev = device if device is not None else next(model.parameters()).device
        _sync_device(dev)
        t0 = time.perf_counter()

        n_gen = 0
        n_injected = 0
        interventions = 0
        full_parts: List[str] = []
        slot_outputs: Dict[int, str] = {}
        token_logprobs: List[float] = []
        kv = past_key_values
        last_logits: Optional[torch.Tensor] = None

        if header_prefix:
            hdr_ids = self._encode_prefix(header_prefix)
            if hdr_ids:
                last_logits, kv = self._advance_kv(model, kv, hdr_ids, dev)
                n_injected += len(hdr_ids)
            full_parts.append(header_prefix)

        for spec in slot_specs:
            pref_ids = self._encode_prefix(spec.prefix)
            if pref_ids:
                last_logits, kv = self._advance_kv(model, kv, pref_ids, dev)
                n_injected += len(pref_ids)
            full_parts.append(spec.prefix)
            assert last_logits is not None, "Either header_prefix or spec.prefix must produce >=1 token"

            gen_ids: List[int] = []
            cur_text = ""
            for _step in range(spec.max_steps):
                if spec.grammar.should_stop(cur_text):
                    break

                nxt_id, intervened = self._select_next_token_for_grammar(
                    last_logits,
                    spec.grammar,
                    cur_text,
                    self.filtered_tokens,
                )
                if intervened:
                    interventions += 1
                n_gen += 1
                if nxt_id == self.eos_id:
                    break
                if record_logprobs:
                    lp = float(torch.log_softmax(last_logits.float(), dim=-1)[nxt_id].item())
                    token_logprobs.append(max(lp, math.log(1e-9)))
                gen_ids.append(nxt_id)
                last_logits, kv = self._advance_kv(model, kv, [nxt_id], dev)

                cur_text = self.tok.decode(gen_ids, skip_special_tokens=False)
                if spec.grammar.should_stop(cur_text):
                    break

            decoded_slot = cur_text if gen_ids else ""
            slot_outputs[spec.slot_id] = decoded_slot
            full_parts.append(decoded_slot)

        _sync_device(dev)
        return SlotDecodeResult(
            text="".join(full_parts),
            slot_outputs=slot_outputs,
            n_gen_tokens=n_gen,
            n_injected_tokens=n_injected,
            grammar_interventions=interventions,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            kv_seq_len=_get_kv_seq_len(kv),
            past_key_values=kv,
            token_logprobs=token_logprobs,
        )

    @torch.no_grad()
    def decode_json(
        self,
        model: Any,
        past_key_values: Any,
        prefix: str,
        *,
        grammar: Optional[BalancedJsonGrammar] = None,
        max_tokens: int = 64,
        device: Optional[torch.device] = None,
    ) -> SlotDecodeResult:
        """Decode a compact JSON object on an existing Stage 1 KV cache with UTF-8 boundary safety."""
        dev = device if device is not None else next(model.parameters()).device
        _sync_device(dev)
        t0 = time.perf_counter()
        gram = grammar if grammar is not None else BalancedJsonGrammar(prefix)

        pref_ids = self._encode_prefix(prefix)
        last_logits, kv = self._advance_kv(model, past_key_values, pref_ids, dev)

        gen_ids: List[int] = []
        n_gen = 0
        interventions = 0
        for _step in range(max_tokens):
            # Always decode cumulative sequence so multi-byte UTF-8 chars split across BPE tokens stay intact
            cur_text = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
            if gram.should_stop(cur_text):
                raw_top = int(torch.argmax(last_logits).item())
                if raw_top != self.eos_id:
                    interventions += 1
                n_gen += 1
                break

            disallowed: Optional[List[int]] = None
            dis_fn = getattr(gram, "disallowed_token_ids", None)
            if callable(dis_fn):
                disallowed = dis_fn(cur_text, self.all_tokens, self.eos_id)
            if disallowed is not None:
                allowed = None
            else:
                allowed = gram.allowed_token_ids(cur_text, self.all_tokens, self.eos_id)
            nxt_id, intervened = self._select_next_token(
                last_logits,
                allowed,
                allow_eos=gram.allow_eos(cur_text),
                disallowed_ids=disallowed,
            )
            if intervened:
                interventions += 1
            n_gen += 1
            if nxt_id == self.eos_id:
                break
            gen_ids.append(nxt_id)
            last_logits, kv = self._advance_kv(model, kv, [nxt_id], dev)

        _sync_device(dev)
        gen_text = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
        return SlotDecodeResult(
            text=prefix + gen_text,
            slot_outputs={0: gen_text},
            n_gen_tokens=n_gen,
            n_injected_tokens=len(pref_ids),
            grammar_interventions=interventions,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            kv_seq_len=_get_kv_seq_len(kv),
            past_key_values=kv,
        )
