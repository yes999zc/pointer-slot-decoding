"""Native Official BFCL Adapter for Pointer-Slot Decoding (PSD).

Supports official Berkeley Function Calling Leaderboard (BFCL v3 & v4) subsets:
  - ``multiple``          (``BFCL_v4_multiple.json`` / ``BFCL_v3_multiple.json``)
  - ``live_multiple``     (``BFCL_v4_live_multiple.json`` / ``BFCL_v3_live_multiple.json``)
  - ``parallel``          (``BFCL_v4_parallel.json`` / ``BFCL_v3_parallel.json``)
  - ``parallel_multiple`` (``BFCL_v4_parallel_multiple.json`` / ``BFCL_v3_parallel_multiple.json``)
  - ``irrelevance``       (``BFCL_v4_irrelevance.json`` / ``BFCL_v3_irrelevance.json``)
  - ``live_irrelevance``  (``BFCL_v4_live_irrelevance.json`` / ``BFCL_v3_live_irrelevance.json``)

Verified official upstream sources:
  - BFCL v4 (primary, HTTP 200 verified):
      ``https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data``
  - BFCL v3 (HuggingFace mirror, verified revision ``61fc0608cfd831fcfbbaa676ebdfef0ed963eeda``):
      ``https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main``

Key capabilities (with ZERO model backbone or external head architecture changes):
  1. Native dynamic candidate count ``K`` (from ``K=0/1/2`` up to ``K=37+``; optional
     ``pad_distractors=False`` by default so official BFCL prompts remain 100% authentic).
  2. 3–4+ parallel tool calls AND repeated calls to the same function in one turn:
     - Stage 1 ``MultiLabelPointerHead`` selects the set of unique active slot indices ``0..N``.
     - Stage 2 slot-bound wire format supports both single invocation
       (``#05={"city":"NYC"}``) and repeated invocation of the same locked slot
       (``#05=[{"city":"NYC"},{"city":"LA"}]``), as well as 3–4+ distinct locked slots
       (``#02={...};#05=[{...},{...}];#11={...}``).
  3. Normalized-schema disjoint ``train / valid / test`` splitting
     (``build_official_bfcl_splits``) verified by ``audit_split_leakage`` +
     ``canonical_schema_fingerprint`` disjointness, plus ``held_out_official_test`` mode.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

from ptrslot.core.constrained_decoder import BalancedJsonValueGrammar, SlotDecodeSpec
from ptrslot.core.schema import (
    Candidate,
    CatalogSample,
    CausalPromptEncoder,
    format_ar_prefix_and_suffix,
    render_psd_stage1_prompt_text,
)
from ptrslot.eval.leakage_audit import audit_split_leakage, char_ngrams, normalize_query_text

# Verified live official BFCL sources & revisions
BFCL_OFFICIAL_GITHUB_BASE_URL = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/"
    "berkeley-function-call-leaderboard/bfcl_eval/data"
)
BFCL_OFFICIAL_HF_BASE_URL = (
    "https://huggingface.co/datasets/gorilla-llm/"
    "Berkeley-Function-Calling-Leaderboard/resolve/main"
)
BFCL_OFFICIAL_HF_VERIFIED_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"

# Pinned SHA-256 digests for the canonical Official BFCL v4 snapshot (N=1,893: 1177/240/476)
BFCL_V4_PINNED_SHA256: Dict[str, str] = {
    "BFCL_v4_irrelevance.json": "2b6ed4c2e992cdcf5f1678a701851f944bef7550ee026ed1ddb89efed5be01a6",
    "BFCL_v4_live_multiple.json": "fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8",
    "BFCL_v4_multiple.json": "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    "BFCL_v4_parallel.json": "19f51a82eff42e5d62541aa500115a056eb78f437c2ba1f10415fd7c8e5dda84",
    "BFCL_v4_parallel_multiple.json": "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579",
    "possible_answer/BFCL_v4_live_multiple.json": "97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084",
    "possible_answer/BFCL_v4_multiple.json": "244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    "possible_answer/BFCL_v4_parallel.json": "8a6aa19c1adddc6a5a2f7e40f9dbf30cc7e95815e7b830c90589ab318229e0f0",
    "possible_answer/BFCL_v4_parallel_multiple.json": "5ebf24f458c1f16300c05505d83d6f0a1b68b79be273a033febd0d4f840507e3",
}
BFCL_V4_CANONICAL_SPLIT_COUNTS: Tuple[int, int, int] = (1177, 240, 476)


def verify_bfcl_official_sha256(
    data_dir: Path | str,
    *,
    expected_digests: Mapping[str, str] = BFCL_V4_PINNED_SHA256,
) -> Dict[str, Any]:
    """Verify local Official BFCL v4 JSON files against pinned SHA-256 digests."""
    base = Path(data_dir)
    mismatches: List[Dict[str, str]] = []
    missing: List[str] = []
    checked = 0
    for rel, expected in expected_digests.items():
        fpath = base / rel
        if not fpath.is_file():
            missing.append(rel)
            continue
        h = hashlib.sha256()
        with fpath.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        actual = h.hexdigest()
        checked += 1
        if actual != expected:
            mismatches.append({"file": rel, "expected": expected, "actual": actual})
    return {
        "passed": (len(missing) == 0 and len(mismatches) == 0 and checked == len(expected_digests)),
        "checked": checked,
        "expected_total": len(expected_digests),
        "missing": missing,
        "mismatches": mismatches,
    }

BFCL_OFFICIAL_DEFAULT_CATEGORIES: Tuple[str, ...] = (
    "multiple",
    "live_multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
)
BFCL_OFFICIAL_ALL_CATEGORIES: Tuple[str, ...] = (
    "multiple",
    "live_multiple",
    "parallel",
    "parallel_multiple",
    "irrelevance",
    "live_irrelevance",
)
BFCL_IRRELEVANCE_CATEGORIES: frozenset[str] = frozenset({"irrelevance", "live_irrelevance"})

BFCL_ROUTE_LABELS: Tuple[str, ...] = ("exec", "abstain")
BFCL_ROUTE_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(BFCL_ROUTE_LABELS)}

BFCL_ACTION_LABELS: Tuple[str, ...] = ("none", "single", "parallel_same", "parallel_multi")
BFCL_ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(BFCL_ACTION_LABELS)}

BFCLSyntaxMode = Literal["compact_slot", "standard_json"]
BFCL_STAGE2_HEADER = "\n<s2>bfcl:"
BFCL_STAGE2_JSON_HEADER = "\n<s2>bfcl_json:["
BFCL_SYSTEM_HEADER = (
    "Function Calling Catalog. Select 0..N exact tool slots for the user request; "
    "abstain (NONE) if no provided function can fulfill the request."
)

_TYPE_ALIASES: Dict[str, str] = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "float",
    "number": "float",
    "double": "float",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "tuple": "tuple",
    "dict": "dict",
    "object": "dict",
    "any": "any",
}

_SLOT_VALUE_RE = re.compile(r"^#(\d+)\s*=\s*(.+)$", re.DOTALL)


def bfcl_category_filename(category: str, version: str = "v4") -> str:
    """Return canonical official BFCL filename for ``category`` and ``version`` (``v4`` or ``v3``)."""
    cat = str(category).strip().lower()
    if cat not in BFCL_OFFICIAL_ALL_CATEGORIES:
        raise ValueError(
            f"Unsupported BFCL category={category!r}; expected one of {BFCL_OFFICIAL_ALL_CATEGORIES}"
        )
    ver = str(version).strip().lower()
    if ver not in ("v3", "v4"):
        raise ValueError(f"Unsupported BFCL version={version!r}; expected 'v3' or 'v4'")
    return f"BFCL_{ver}_{cat}.json"


def _normalize_param_type(raw_type: Any) -> str:
    t = str(raw_type or "string").strip().lower()
    return _TYPE_ALIASES.get(t, t)


def canonical_schema_fingerprint(func: Mapping[str, Any]) -> str:
    """Compute a normalized, order-independent canonical schema fingerprint for a BFCL function.

    Combines normalized function name with sorted ``(param_name, normalized_type)`` pairs
    (including nested ``items.type`` for arrays/tuples) so semantically identical schemas
    with different formatting or parameter ordering map to the exact same fingerprint.
    """
    raw_name = str(func.get("name", "")).strip().lower()
    norm_name = re.sub(r"\s+", "", raw_name)
    params = func.get("parameters") or {}
    props = params.get("properties") if isinstance(params, Mapping) else {}
    if not isinstance(props, Mapping):
        props = {}

    sig_items: List[str] = []
    for pname in sorted(str(k).strip().lower() for k in props.keys()):
        # Look up matching original key case-insensitively
        pspec: Any = None
        for orig_k, orig_v in props.items():
            if str(orig_k).strip().lower() == pname:
                pspec = orig_v
                break
        if isinstance(pspec, Mapping):
            ptype = _normalize_param_type(pspec.get("type", "string"))
            items = pspec.get("items")
            if ptype in ("array", "tuple") and isinstance(items, Mapping) and "type" in items:
                itype = _normalize_param_type(items.get("type", "any"))
                ptype = f"{ptype}<{itype}>"
        else:
            ptype = "string"
        sig_items.append(f"{pname}:{ptype}")
    return f"{norm_name}({','.join(sig_items)})"


def _download_file(url: str, dest: Path, *, proxy: Optional[str] = None, timeout: int = 30) -> int:
    """Download ``url`` into ``dest`` using urllib with curl fallback for proxy/TLS reliability."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")

    eff_proxy = proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    handlers: List[Any] = []
    if eff_proxy:
        handlers.append(urllib.request.ProxyHandler({"http": eff_proxy, "https": eff_proxy}))
    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(url, headers={"User-Agent": "ptrslot-bfcl-loader/1.0"})

    try:
        with opener.open(req, timeout=timeout) as resp:
            data = resp.read()
        if not data:
            raise RuntimeError(f"Empty response from {url}")
        tmp_path.write_bytes(data)
        tmp_path.replace(dest)
        return len(data)
    except Exception:
        # Reliable fallback via curl (handles proxy TLS / HTTP2 cleanly on macOS & Colab)
        cmd = ["curl", "-fsSL", "--max-time", str(timeout)]
        if eff_proxy:
            cmd.extend(["-x", eff_proxy])
        cmd.extend([url, "-o", str(tmp_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_path.exists() or tmp_path.stat().st_size == 0:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Failed to download {url} (curl rc={proc.returncode}): {proc.stderr.strip()}"
            )
        tmp_path.replace(dest)
        return int(dest.stat().st_size)


def download_bfcl_official(
    dest_dir: Path | str = "data/bfcl_official",
    *,
    categories: Sequence[str] = BFCL_OFFICIAL_DEFAULT_CATEGORIES,
    version: Literal["v4", "v3"] = "v4",
    source: Literal["auto", "github", "huggingface"] = "auto",
    proxy: Optional[str] = None,
    force: bool = False,
    timeout: int = 30,
) -> Dict[str, Any]:
    """Download official BFCL question and ``possible_answer`` JSONL files on demand.

    Files are written under ``dest_dir`` (default ``data/bfcl_official/``, gitignored).
    Never commits datasets to Git.
    """
    dest_root = Path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    pa_dir = dest_root / "possible_answer"
    pa_dir.mkdir(parents=True, exist_ok=True)

    if source == "auto":
        if version == "v4":
            base_url = BFCL_OFFICIAL_GITHUB_BASE_URL
            resolved_source = "github"
        else:
            base_url = BFCL_OFFICIAL_HF_BASE_URL
            resolved_source = "huggingface"
    elif source == "github":
        base_url = BFCL_OFFICIAL_GITHUB_BASE_URL
        resolved_source = "github"
    elif source == "huggingface":
        if version != "v3":
            raise ValueError("HuggingFace mirror hosts BFCL v3 files; pass version='v3' or source='github'")
        base_url = BFCL_OFFICIAL_HF_BASE_URL
        resolved_source = "huggingface"
    else:
        raise ValueError(f"Unsupported source={source!r}; expected 'auto', 'github', or 'huggingface'")

    manifest_files: Dict[str, Dict[str, Any]] = {}
    for cat in categories:
        cat_norm = str(cat).strip().lower()
        fname = bfcl_category_filename(cat_norm, version=version)
        q_dest = dest_root / fname
        q_url = f"{base_url}/{fname}"
        if force or not q_dest.exists() or q_dest.stat().st_size == 0:
            q_bytes = _download_file(q_url, q_dest, proxy=proxy, timeout=timeout)
        else:
            q_bytes = int(q_dest.stat().st_size)

        entry: Dict[str, Any] = {
            "question_path": str(q_dest),
            "question_url": q_url,
            "question_bytes": q_bytes,
            "possible_answer_path": None,
            "possible_answer_url": None,
            "possible_answer_bytes": 0,
        }
        if cat_norm not in BFCL_IRRELEVANCE_CATEGORIES:
            pa_dest = pa_dir / fname
            pa_url = f"{base_url}/possible_answer/{fname}"
            if force or not pa_dest.exists() or pa_dest.stat().st_size == 0:
                pa_bytes = _download_file(pa_url, pa_dest, proxy=proxy, timeout=timeout)
            else:
                pa_bytes = int(pa_dest.stat().st_size)
            entry["possible_answer_path"] = str(pa_dest)
            entry["possible_answer_url"] = pa_url
            entry["possible_answer_bytes"] = pa_bytes

        manifest_files[cat_norm] = entry

    return {
        "version": version,
        "source": resolved_source,
        "base_url": base_url,
        "hf_verified_revision": BFCL_OFFICIAL_HF_VERIFIED_REVISION if resolved_source == "huggingface" else None,
        "dest_dir": str(dest_root),
        "categories": list(categories),
        "files": manifest_files,
    }


def _extract_bfcl_query_and_context(question_field: Any, category: str = "") -> Tuple[str, str]:
    """Extract user query text and ONLY authentic upstream system context from official BFCL ``question``.

    NEVER injects dataset category/subset oracle metadata (e.g. ``bfcl_category=...``) into
    ``sample.context`` or ``sample.query``.
    """
    del category
    user_parts: List[str] = []
    sys_parts: List[str] = []

    def _visit(node: Any) -> None:
        if isinstance(node, str):
            s = node.strip()
            if s:
                user_parts.append(s)
        elif isinstance(node, Mapping):
            role = str(node.get("role", "user")).lower()
            content = str(node.get("content", "")).strip()
            if not content:
                return
            if role == "system":
                sys_parts.append(content)
            elif role == "user":
                user_parts.append(content)
        elif isinstance(node, list):
            for item in node:
                _visit(item)

    _visit(question_field)
    query = "\n".join(user_parts).strip() if user_parts else str(question_field).strip()
    context = " ".join(sys_parts).strip() if sys_parts else ""
    return query, context


def _bfcl_official_func_to_candidate(
    func: Mapping[str, Any],
    slot_id: int,
    *,
    category: str,
    max_desc_chars: int = 240,
) -> Candidate:
    """Convert an official BFCL function schema dict into a PSD ``Candidate``."""
    name = str(func.get("name", f"tool_{slot_id}"))
    desc = " ".join(str(func.get("description", "")).split())
    if len(desc) > max_desc_chars:
        desc = desc[: max_desc_chars - 3].rstrip() + "..."

    params = func.get("parameters") or {}
    props = params.get("properties") if isinstance(params, Mapping) else {}
    if not isinstance(props, Mapping):
        props = {}
    required = list(params.get("required") or []) if isinstance(params, Mapping) else []
    required_set = set(str(r) for r in required)

    arg_types: Dict[str, str] = {}
    sig_parts: List[str] = []
    for pname, pspec in props.items():
        pname_s = str(pname)
        if isinstance(pspec, Mapping):
            ptype = _normalize_param_type(pspec.get("type", "string"))
            items = pspec.get("items")
            if ptype in ("array", "tuple") and isinstance(items, Mapping) and "type" in items:
                itype = _normalize_param_type(items.get("type", "any"))
                sig_type = f"{ptype}<{itype}>"
            else:
                sig_type = ptype
            enum_vals = pspec.get("enum")
            enum_hint = ""
            if isinstance(enum_vals, list) and 0 < len(enum_vals) <= 6:
                enum_hint = "[" + "|".join(str(v) for v in enum_vals) + "]"
        else:
            ptype = "string"
            sig_type = "string"
            enum_hint = ""
        arg_types[pname_s] = ptype
        req_mark = "*" if pname_s in required_set else ""
        sig_parts.append(f"{pname_s}{req_mark}:{sig_type}{enum_hint}")

    if "." in name:
        group_id = name.split(".", 1)[0]
    elif "_" in name:
        group_id = name.split("_", 1)[0]
    else:
        group_id = "default"

    args_str = ", ".join(sig_parts)
    text = f"{desc} | args({args_str})" if desc else f"args({args_str})"
    return Candidate(
        slot_id=slot_id,
        item_id=name,
        text=text,
        group_id=group_id,
        metadata={
            "source": "bfcl_official",
            "bfcl_category": category,
            "arg_types": arg_types,
            "required_args": [str(r) for r in required],
            "schema_fingerprint": canonical_schema_fingerprint(func),
            "func_description": json.loads(json.dumps(func)),
        },
    )


def _unwrap_possible_dict(raw_dict: Mapping[str, Any]) -> Dict[str, Any]:
    """Unwrap official BFCL nested dict ``possible_answer`` where each key maps to a list of acceptable values."""
    out: Dict[str, Any] = {}
    for k, v in raw_dict.items():
        if isinstance(v, list):
            non_empty = [x for x in v if x != ""]
            if non_empty:
                chosen = non_empty[0]
                out[str(k)] = _unwrap_possible_dict(chosen) if isinstance(chosen, Mapping) else chosen
        elif isinstance(v, Mapping):
            out[str(k)] = _unwrap_possible_dict(v)
        elif v != "":
            out[str(k)] = v
    return out


def _canonicalize_possible_answer_calls(
    possible_answer: Sequence[Mapping[str, Any]],
    func_by_name: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Extract canonical ``[(func_name, args_dict), ...]`` for Stage-2 training from official ``possible_answer``.

    Official BFCL ``possible_answer`` entries map each argument to a list of acceptable values,
    where ``""`` denotes an optional parameter that may be omitted. Nested ``dict`` and
    ``list[dict]`` parameters likewise wrap each inner dict key in an acceptable-value list,
    which we unwrap recursively into concrete JSON arguments.
    """
    calls: List[Tuple[str, Dict[str, Any]]] = []
    for entry in possible_answer:
        if not isinstance(entry, Mapping):
            continue
        if "name" in entry and "arguments" in entry:
            raw_args = entry["arguments"]
            args_dict = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            calls.append((str(entry["name"]), args_dict))
            continue
        for fname, fargs in entry.items():
            fname_s = str(fname)
            fdesc = func_by_name.get(fname_s) if func_by_name else None
            params_schema = (fdesc.get("parameters") or {}) if isinstance(fdesc, Mapping) else {}
            props = (params_schema.get("properties") or {}) if isinstance(params_schema, Mapping) else {}
            req_set = set(str(r) for r in (params_schema.get("required") or ())) if isinstance(params_schema, Mapping) else set()

            norm_args: Dict[str, Any] = {}
            if isinstance(fargs, Mapping):
                for param_name, acceptable in fargs.items():
                    pname = str(param_name)
                    pspec = props.get(pname) if isinstance(props, Mapping) else None
                    ptype = _normalize_param_type(pspec.get("type", "any")) if isinstance(pspec, Mapping) else "any"
                    items_spec = pspec.get("items") if isinstance(pspec, Mapping) else None
                    nested_type = (
                        _normalize_param_type(items_spec.get("type", "any"))
                        if isinstance(items_spec, Mapping)
                        else "any"
                    )

                    if isinstance(acceptable, list):
                        # If param is absent from schema properties and optional ("" in acceptable), omit it
                        if props and pname not in props and "" in acceptable:
                            continue
                        non_empty = [v for v in acceptable if v != ""]
                        if not non_empty:
                            if pname in req_set and "" in acceptable:
                                norm_args[pname] = ""
                            continue
                        chosen = non_empty[0]
                    else:
                        if acceptable == "":
                            if pname in req_set:
                                norm_args[pname] = ""
                            continue
                        chosen = acceptable

                    if ptype == "dict" and isinstance(chosen, Mapping):
                        norm_args[pname] = _unwrap_possible_dict(chosen)
                    elif ptype in ("array", "tuple") and nested_type == "dict" and isinstance(chosen, list):
                        norm_args[pname] = [
                            _unwrap_possible_dict(item) if isinstance(item, Mapping) else item
                            for item in chosen
                        ]
                    elif isinstance(chosen, Mapping):
                        norm_args[pname] = _unwrap_possible_dict(chosen)
                    else:
                        norm_args[pname] = chosen
            calls.append((fname_s, norm_args))
    return calls


def serialize_bfcl_stage2_segments(
    calls: Sequence[Tuple[int, Mapping[str, Any]]],
    *,
    slot_width: int = 2,
    candidates: Optional[Sequence[Candidate]] = None,
    syntax_mode: BFCLSyntaxMode = "compact_slot",
) -> List[Tuple[str, bool]]:
    """Serialize target ``(slot_id, arguments_dict)`` calls into Stage 2 ``(text, train_loss)`` segments.

    Supports two Stage-2 syntax modes:
      - ``"compact_slot"`` (default):
          - Single invocation on slot ``s``:   ``#05=`` (loss=False) + ``{"city":"NYC"}`` (loss=True)
          - Repeated invocations on slot ``s``: ``#05=`` (loss=False) + ``[{"city":"NYC"},{"city":"LA"}]`` (loss=True)
          - Multi-slot parallel calls: separated by ``;``
      - ``"standard_json"`` (syntax ablation):
          - Uses immutable Stage-1-grounded JSON tool-call framing keyed by canonical ``item_id``:
            ``\\n<s2>bfcl_json:[`` + ``{"name":"<item_id>","arguments":`` (loss=False) +
            JSON argument object or repeated-call array (loss=True), separated by ``},``.
    """
    if not calls:
        return []
    if syntax_mode not in ("compact_slot", "standard_json"):
        raise ValueError(f"Unsupported syntax_mode={syntax_mode!r}; expected 'compact_slot' or 'standard_json'")

    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for slot_id, args_dict in calls:
        grouped[int(slot_id)].append(dict(args_dict))

    if syntax_mode == "standard_json":
        if candidates is None:
            raise ValueError("candidates must be provided when syntax_mode='standard_json'")
        # Align multi-call ordering identically with compact_slot (ascending slot_id)
        # so syntax ablation isolates Stage-2 prefix framing without a call-order confound.
        ordered_slots = sorted(grouped.keys())
        segs: List[Tuple[str, bool]] = [(BFCL_STAGE2_JSON_HEADER, False)]
        for idx, slot_id in enumerate(ordered_slots):
            if not (0 <= slot_id < len(candidates)):
                raise IndexError(f"slot_id={slot_id} out of bounds for {len(candidates)} candidates")
            item_id = str(candidates[slot_id].item_id)
            args_list = grouped[slot_id]
            lead = "" if idx == 0 else "},"
            name_json = json.dumps(item_id, ensure_ascii=False)
            body = (
                json.dumps(args_list[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                if len(args_list) == 1
                else json.dumps(args_list, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            )
            segs.append((f'{lead}{{"name":{name_json},"arguments":', False))
            segs.append((body, True))
        return segs

    segs = [(BFCL_STAGE2_HEADER, False)]
    for idx, slot_id in enumerate(sorted(grouped.keys())):
        sep = "" if idx == 0 else ";"
        args_list = grouped[slot_id]
        if len(args_list) == 1:
            body = json.dumps(args_list[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        else:
            body = json.dumps(args_list, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        segs.append((f"{sep}#{slot_id:0{slot_width}d}=", False))
        segs.append((body, True))
    return segs


def build_bfcl_slot_grammar(
    candidate: Optional[Candidate] = None,
    *,
    allow_repeated: bool = True,
) -> BalancedJsonValueGrammar:
    """Build a streaming balanced-JSON value grammar for one locked BFCL tool slot."""
    del candidate
    return BalancedJsonValueGrammar(
        allow_object=True,
        allow_array_of_objects=bool(allow_repeated),
    )


def build_bfcl_slot_specs(
    candidates: Sequence[Candidate],
    selected_slots: Sequence[int],
    *,
    max_steps: int = 256,
    slot_width: int = 2,
    allow_repeated: bool = True,
    syntax_mode: BFCLSyntaxMode = "compact_slot",
) -> Tuple[str, List[SlotDecodeSpec]]:
    """Build ``(header_prefix, slot_specs)`` for ``SingleKVSlotDecoder.decode_slots`` on official BFCL."""
    if syntax_mode not in ("compact_slot", "standard_json"):
        raise ValueError(f"Unsupported syntax_mode={syntax_mode!r}; expected 'compact_slot' or 'standard_json'")
    specs: List[SlotDecodeSpec] = []
    valid_slots = sorted({int(s) for s in selected_slots if 0 <= int(s) < len(candidates)})

    if syntax_mode == "standard_json":
        # Identical ascending slot_id order as compact_slot to isolate Stage-2 prefix syntax
        for idx, slot_id in enumerate(valid_slots):
            lead = "" if idx == 0 else "},"
            name_json = json.dumps(str(candidates[slot_id].item_id), ensure_ascii=False)
            prefix = f'{lead}{{"name":{name_json},"arguments":'
            grammar = build_bfcl_slot_grammar(candidates[slot_id], allow_repeated=allow_repeated)
            specs.append(
                SlotDecodeSpec(
                    slot_id=slot_id,
                    prefix=prefix,
                    grammar=grammar,
                    max_steps=int(max_steps),
                )
            )
        return BFCL_STAGE2_JSON_HEADER, specs

    for idx, slot_id in enumerate(valid_slots):
        sep = "" if idx == 0 else ";"
        prefix = f"{sep}#{slot_id:0{slot_width}d}="
        grammar = build_bfcl_slot_grammar(candidates[slot_id], allow_repeated=allow_repeated)
        specs.append(
            SlotDecodeSpec(
                slot_id=slot_id,
                prefix=prefix,
                grammar=grammar,
                max_steps=int(max_steps),
            )
        )
    return BFCL_STAGE2_HEADER, specs


def _split_bfcl_top_level_segments(body: str) -> List[str]:
    """Split ``#02={...};#05=[{...},{...}];#11={...}`` on semicolons outside strings, braces, and brackets."""
    parts: List[str] = []
    cur: List[str] = []
    in_str = False
    esc = False
    brace_d = 0
    bracket_d = 0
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
            brace_d += 1
            cur.append(ch)
        elif ch == "}":
            brace_d = max(0, brace_d - 1)
            cur.append(ch)
        elif ch == "[":
            bracket_d += 1
            cur.append(ch)
        elif ch == "]":
            bracket_d = max(0, bracket_d - 1)
            cur.append(ch)
        elif ch == ";" and brace_d == 0 and bracket_d == 0:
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


def _parse_bfcl_standard_json_payload(
    raw: str,
    candidates: Sequence[Candidate],
) -> Dict[str, Any]:
    """Parse ``standard_json`` Stage-2 payload (either closed or open-ended after last ``arguments`` value)."""
    if not raw or raw == "[":
        return {"calls": [], "valid_syntax": False, "hallucinated_ids": [], "by_slot": {}}

    parsed_items: Any = None
    for suffix in ("", "}]", "]", "}"):
        try:
            cand_obj = json.loads(raw + suffix)
            parsed_items = cand_obj
            break
        except Exception:
            continue

    if isinstance(parsed_items, dict):
        entry_list: Optional[List[Any]] = [parsed_items]
    elif isinstance(parsed_items, list):
        entry_list = parsed_items
    else:
        entry_list = None

    if not entry_list:
        return {"calls": [], "valid_syntax": False, "hallucinated_ids": [], "by_slot": {}}

    id_to_slot: Dict[str, int] = {str(c.item_id): int(c.slot_id) for c in candidates}
    calls: List[Dict[str, Any]] = []
    hallucinated: List[str] = []
    by_slot: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    valid_syntax = True

    for item in entry_list:
        if not isinstance(item, Mapping) or "name" not in item or "arguments" not in item:
            valid_syntax = False
            continue
        item_id = str(item["name"])
        raw_args = item["arguments"]
        if isinstance(raw_args, dict):
            arg_dicts = [raw_args]
        elif isinstance(raw_args, list) and len(raw_args) >= 1 and all(isinstance(x, dict) for x in raw_args):
            arg_dicts = list(raw_args)
        else:
            valid_syntax = False
            continue

        if item_id in id_to_slot:
            slot_id = id_to_slot[item_id]
        else:
            slot_id = -1
            hallucinated.append(item_id)

        for ad in arg_dicts:
            calls.append({"slot_id": slot_id, "item_id": item_id, "arguments": ad})
            if slot_id >= 0:
                by_slot[slot_id].append(ad)

    return {
        "calls": calls,
        "valid_syntax": valid_syntax and len(calls) > 0,
        "hallucinated_ids": hallucinated,
        "by_slot": dict(by_slot),
    }


def parse_bfcl_stage2(
    text: str,
    candidates: Sequence[Candidate],
) -> Dict[str, Any]:
    """Parse Stage 2 official-BFCL output into flat tool calls (expanding repeated-call arrays).

    Supports both ``compact_slot`` (``<s2>bfcl:#05={"city":"NYC"}`` / ``#05=[...]``) and
    ``standard_json`` (``<s2>bfcl_json:[{"name":"...","arguments":{...}}``).
    """
    raw = str(text or "").strip()
    is_standard_json = False
    if raw.startswith("<s2>bfcl_json:"):
        raw = raw[len("<s2>bfcl_json:") :].strip()
        is_standard_json = True
    elif "<s2>bfcl_json:" in raw:
        raw = raw.split("<s2>bfcl_json:", 1)[1].strip()
        is_standard_json = True
    else:
        for hdr in ("<s2>bfcl:", "<s2>mcp:"):
            if raw.startswith(hdr):
                raw = raw[len(hdr) :].strip()
                break
            if hdr in raw:
                raw = raw.split(hdr, 1)[1].strip()
                break

    if not raw:
        return {"calls": [], "valid_syntax": True, "hallucinated_ids": [], "by_slot": {}}

    if is_standard_json or raw.startswith('[{"name"') or raw.startswith('{"name"'):
        return _parse_bfcl_standard_json_payload(raw, candidates)

    segments = _split_bfcl_top_level_segments(raw)
    calls: List[Dict[str, Any]] = []
    hallucinated: List[str] = []
    by_slot: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    valid_syntax = True
    parsed_seg_count = 0

    for seg in segments:
        m = _SLOT_VALUE_RE.match(seg)
        if not m:
            valid_syntax = False
            continue
        slot_id = int(m.group(1))
        val_str = m.group(2).strip()
        try:
            parsed_val = json.loads(val_str)
        except Exception:
            valid_syntax = False
            continue

        if isinstance(parsed_val, dict):
            arg_dicts = [parsed_val]
        elif isinstance(parsed_val, list) and len(parsed_val) >= 1 and all(isinstance(x, dict) for x in parsed_val):
            arg_dicts = list(parsed_val)
        else:
            valid_syntax = False
            continue

        if 0 <= slot_id < len(candidates):
            item_id = candidates[slot_id].item_id
        else:
            item_id = f"__invalid_slot_{slot_id}"
            hallucinated.append(item_id)

        for ad in arg_dicts:
            call_obj = {"slot_id": slot_id, "item_id": item_id, "arguments": ad}
            calls.append(call_obj)
            by_slot[slot_id].append(ad)
        parsed_seg_count += 1

    return {
        "calls": calls,
        "valid_syntax": valid_syntax and parsed_seg_count == len(segments),
        "hallucinated_ids": hallucinated,
        "by_slot": dict(by_slot),
    }


def _resolve_category_files(
    data_dir: Path,
    category: str,
    version: str = "auto",
) -> Tuple[Path, Optional[Path], str]:
    """Locate question file and optional ``possible_answer`` file for one BFCL category."""
    cat = str(category).strip().lower()
    versions = ("v4", "v3") if version == "auto" else (version,)
    for ver in versions:
        fname = bfcl_category_filename(cat, version=ver)
        q_path = data_dir / fname
        if q_path.exists():
            pa_path: Optional[Path] = None
            if cat not in BFCL_IRRELEVANCE_CATEGORIES:
                cand_pa = data_dir / "possible_answer" / fname
                if cand_pa.exists():
                    pa_path = cand_pa
            return q_path, pa_path, ver
    raise FileNotFoundError(
        f"Official BFCL file for category={cat!r} (version={version!r}) not found under {data_dir}. "
        f"Run download_bfcl_official({str(data_dir)!r}) first."
    )


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def load_bfcl_official_subsets(
    data_dir: Path | str,
    *,
    categories: Sequence[str] = BFCL_OFFICIAL_DEFAULT_CATEGORIES,
    version: Literal["auto", "v4", "v3"] = "auto",
    pad_distractors: bool = False,
    pad_catalog_size: int = 32,
    seed: int = 42,
    max_per_category: Optional[int] = None,
    auto_download: bool = False,
    proxy: Optional[str] = None,
    syntax_mode: BFCLSyntaxMode = "compact_slot",
) -> Dict[str, List[CatalogSample]]:
    """Load official BFCL subsets into domain-agnostic ``CatalogSample`` lists per category.

    Preserves each prompt's native dynamic candidate count ``K`` by default
    (``pad_distractors=False``). Optional ``pad_distractors=True`` pads prompts below
    ``pad_catalog_size`` using non-overlapping functions from the loaded dataset pool.
    """
    root = Path(data_dir)
    if auto_download:
        dl_ver: Literal["v4", "v3"] = "v3" if version == "v3" else "v4"
        missing = []
        for cat in categories:
            try:
                _resolve_category_files(root, cat, version=version)
            except FileNotFoundError:
                missing.append(cat)
        if missing:
            download_bfcl_official(root, categories=missing, version=dl_ver, proxy=proxy)

    rng = random.Random(seed)
    raw_by_cat: Dict[str, Tuple[str, List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]] = {}
    global_func_pool: Dict[str, Mapping[str, Any]] = {}

    for cat in categories:
        cat_norm = str(cat).strip().lower()
        q_path, pa_path, detected_ver = _resolve_category_files(root, cat_norm, version=version)
        q_rows = _read_jsonl(q_path)
        if max_per_category is not None and max_per_category > 0:
            q_rows = q_rows[: int(max_per_category)]

        pa_by_id: Dict[str, List[Dict[str, Any]]] = {}
        if pa_path is not None:
            for pa_rec in _read_jsonl(pa_path):
                sid = str(pa_rec.get("id", ""))
                gt = pa_rec.get("ground_truth", [])
                if sid:
                    pa_by_id[sid] = list(gt) if isinstance(gt, list) else [gt]

        for r in q_rows:
            for fn in r.get("function") or r.get("functions") or []:
                if isinstance(fn, Mapping) and "name" in fn:
                    global_func_pool.setdefault(str(fn["name"]), fn)
        raw_by_cat[cat_norm] = (detected_ver, q_rows, pa_by_id)

    pool_func_list = list(global_func_pool.values())
    subsets: Dict[str, List[CatalogSample]] = {}

    for cat in categories:
        cat_norm = str(cat).strip().lower()
        detected_ver, q_rows, pa_by_id = raw_by_cat[cat_norm]
        is_irrel_cat = cat_norm in BFCL_IRRELEVANCE_CATEGORIES
        cat_samples: List[CatalogSample] = []

        for idx, rec in enumerate(q_rows):
            sample_id = str(rec.get("id", f"{cat_norm}_{idx:04d}"))
            query, context = _extract_bfcl_query_and_context(rec.get("question", rec.get("query", "")), cat_norm)
            raw_funcs = [
                f for f in (rec.get("function") or rec.get("functions") or []) if isinstance(f, Mapping)
            ]

            funcs_for_sample: List[Mapping[str, Any]] = list(raw_funcs)
            if pad_distractors and len(funcs_for_sample) < int(pad_catalog_size):
                existing_names = {str(f.get("name", "")) for f in funcs_for_sample}
                existing_fps = {canonical_schema_fingerprint(f) for f in funcs_for_sample}
                need = int(pad_catalog_size) - len(funcs_for_sample)
                avail = [
                    f
                    for f in pool_func_list
                    if str(f.get("name", "")) not in existing_names
                    and canonical_schema_fingerprint(f) not in existing_fps
                ]
                if avail:
                    chosen_pad = rng.sample(avail, k=min(need, len(avail)))
                    funcs_for_sample.extend(chosen_pad)
                    rng.shuffle(funcs_for_sample)

            cands = [
                _bfcl_official_func_to_candidate(fn, slot_id=s, category=cat_norm)
                for s, fn in enumerate(funcs_for_sample)
            ]
            id_to_slot = {c.item_id: c.slot_id for c in cands}

            if is_irrel_cat:
                possible_answer: List[Dict[str, Any]] = []
            else:
                gt_inline = rec.get("ground_truth")
                if gt_inline is not None:
                    possible_answer = list(gt_inline) if isinstance(gt_inline, list) else [gt_inline]
                else:
                    possible_answer = list(pa_by_id.get(sample_id, []))

            func_by_name = {str(fn.get("name", "")): fn for fn in funcs_for_sample}
            canon_calls = _canonicalize_possible_answer_calls(possible_answer, func_by_name=func_by_name)
            matched_calls = [(id_to_slot[fname], args) for fname, args in canon_calls if fname in id_to_slot]

            if is_irrel_cat or not matched_calls:
                route_idx = BFCL_ROUTE_TO_IDX["abstain"]
                action_idx = BFCL_ACTION_TO_IDX["none"]
                target_slots: List[int] = []
                s2_segs: List[Tuple[str, bool]] = []
                gold_calls_meta: List[Dict[str, Any]] = []
            else:
                route_idx = BFCL_ROUTE_TO_IDX["exec"]
                target_slots = sorted({s for s, _ in matched_calls})
                if len(matched_calls) == 1:
                    action_idx = BFCL_ACTION_TO_IDX["single"]
                elif len(target_slots) == 1:
                    action_idx = BFCL_ACTION_TO_IDX["parallel_same"]
                else:
                    action_idx = BFCL_ACTION_TO_IDX["parallel_multi"]
                s2_segs = serialize_bfcl_stage2_segments(
                    matched_calls,
                    candidates=cands,
                    syntax_mode=syntax_mode,
                )
                gold_calls_meta = [
                    {"item_id": fname, "slot_id": id_to_slot[fname], "arguments": args}
                    for fname, args in canon_calls
                    if fname in id_to_slot
                ]

            schema_fps = sorted({c.metadata["schema_fingerprint"] for c in cands})
            has_repeated_tool = len(matched_calls) > len(target_slots)

            cat_samples.append(
                CatalogSample(
                    sample_id=sample_id,
                    candidates=cands,
                    query=query,
                    context=context,
                    target_slots=target_slots,
                    route_idx=route_idx,
                    action_idx=action_idx,
                    stage2_segments=s2_segs,
                    system_header=BFCL_SYSTEM_HEADER,
                    is_counterfactual=False,
                    metadata={
                        "benchmark": "bfcl_official",
                        "bfcl_version": detected_ver,
                        "bfcl_category": cat_norm,
                        "bfcl_syntax_mode": syntax_mode,
                        "native_k": len(raw_funcs),
                        "catalog_k": len(cands),
                        "padded": bool(pad_distractors and len(cands) > len(raw_funcs)),
                        "template_id": f"bfcl_{cat_norm}_{sample_id}",
                        "is_parallel": len(matched_calls) >= 2,
                        "has_repeated_tool": has_repeated_tool,
                        "n_gold_calls": len(matched_calls),
                        "schema_fingerprints": schema_fps,
                        "func_descriptions": [c.metadata["func_description"] for c in cands],
                        "possible_answer": possible_answer,
                        "gold_calls": gold_calls_meta,
                    },
                )
            )
        subsets[cat_norm] = cat_samples

    return subsets


def _sample_schema_fingerprints(sample: CatalogSample) -> Set[str]:
    fps: Set[str] = set()
    meta_fps = sample.metadata.get("schema_fingerprints")
    if isinstance(meta_fps, list):
        fps.update(str(x) for x in meta_fps)
    for c in sample.candidates:
        fp = c.metadata.get("schema_fingerprint")
        if fp:
            fps.add(str(fp))
        elif isinstance(c.metadata.get("func_description"), Mapping):
            fps.add(canonical_schema_fingerprint(c.metadata["func_description"]))
        else:
            # Fallback canonical signature from Candidate fields
            arg_types = c.metadata.get("arg_types") or {}
            sig = ",".join(
                f"{str(k).strip().lower()}:{_normalize_param_type(v)}"
                for k, v in sorted(arg_types.items())
            )
            norm_id = re.sub(r"\s+", "", c.item_id.strip().lower())
            fps.add(f"{norm_id}({sig})")
    return fps


_FORBIDDEN_PROMPT_ORACLE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bfcl_category", re.compile(r"bfcl_category", re.IGNORECASE)),
    ("live_irrelevance", re.compile(r"\blive_irrelevance\b", re.IGNORECASE)),
    ("parallel_multiple", re.compile(r"\bparallel_multiple\b", re.IGNORECASE)),
    ("live_multiple", re.compile(r"\blive_multiple\b", re.IGNORECASE)),
    ("live_parallel", re.compile(r"\blive_parallel(?:_multiple)?\b", re.IGNORECASE)),
    ("irrelevance", re.compile(r"\birrelevance\b", re.IGNORECASE)),
    (
        "split_env_leak",
        re.compile(r"\benvironment=(?:train|valid|test)_|\b(?:train|valid|test)_mcp_gateway\b", re.IGNORECASE),
    ),
    (
        "split_arg_leak",
        re.compile(
            r"\b(?:train|valid|test)[-_](?:note|filter|column|index_name|tag|namespace|owner|reason|body|memo|summary)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "oracle_kv_label",
        re.compile(
            r"\b(?:category|subset|split|route_idx|action_idx|target_slots|gold_calls|is_counterfactual|possible_answer)\s*=",
            re.IGNORECASE,
        ),
    ),
)

_FORBIDDEN_CONTEXT_SUBSET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    *_FORBIDDEN_PROMPT_ORACLE_PATTERNS,
    ("context_bfcl_subset_token", re.compile(r"(?:^|\|\s*)(?:multiple|parallel|irrelevance)\s*(?:\||$)", re.IGNORECASE)),
)


def audit_rendered_prompt_leakage(
    samples: Sequence[CatalogSample],
    *,
    encoder: Optional[CausalPromptEncoder] = None,
    split_name: str = "samples",
    max_reported: int = 25,
) -> Dict[str, Any]:
    """Audit raw sample fields AND actual rendered PSD + AR+GBNF prompt strings for oracle label leakage."""
    violations: List[Dict[str, Any]] = []
    checked = 0

    for sample in samples:
        checked += 1
        sid = str(sample.sample_id)

        # 1. Inspect raw sample.context (strictest check)
        if sample.context:
            for label, pat in _FORBIDDEN_CONTEXT_SUBSET_PATTERNS:
                m = pat.search(sample.context)
                if m:
                    if len(violations) < max_reported:
                        violations.append(
                            {
                                "split": split_name,
                                "sample_id": sid,
                                "surface": "sample.context",
                                "rule": label,
                                "match": m.group(0),
                            }
                        )

        # 2. Inspect raw sample.query and sample.system_header
        for surface, text in (("sample.query", sample.query), ("sample.system_header", sample.system_header)):
            if not text:
                continue
            for label, pat in _FORBIDDEN_PROMPT_ORACLE_PATTERNS:
                m = pat.search(text)
                if m:
                    if len(violations) < max_reported:
                        violations.append(
                            {
                                "split": split_name,
                                "sample_id": sid,
                                "surface": surface,
                                "rule": label,
                                "match": m.group(0),
                            }
                        )

        # 3. Render ACTUAL final prompt strings sent to PSD (schema.py) and AR+GBNF (baselines.py)
        if encoder is not None:
            psd_pref, psd_suf = encoder.render_stage1_text(
                candidates=sample.candidates,
                query=sample.query,
                context=sample.context,
                system_header=sample.system_header,
            )
        else:
            psd_pref, psd_suf = render_psd_stage1_prompt_text(sample)
        psd_full = psd_pref + psd_suf

        ar_pref, ar_suf = format_ar_prefix_and_suffix(sample)
        ar_full = ar_pref + ar_suf

        for surface, rendered in (("rendered_psd_prompt", psd_full), ("rendered_ar_gbnf_prompt", ar_full)):
            for label, pat in _FORBIDDEN_PROMPT_ORACLE_PATTERNS:
                m = pat.search(rendered)
                if m:
                    if len(violations) < max_reported:
                        violations.append(
                            {
                                "split": split_name,
                                "sample_id": sid,
                                "surface": surface,
                                "rule": label,
                                "match": m.group(0),
                            }
                        )

    return {
        "passed": len(violations) == 0,
        "checked_samples": checked,
        "violation_count": len(violations),
        "violations": violations,
    }


def audit_bfcl_schema_leakage(
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    test_samples: Sequence[CatalogSample],
    *,
    encoder: Optional[CausalPromptEncoder] = None,
) -> Dict[str, Any]:
    """Run ``leakage_audit.py``, normalized-schema fingerprint disjointness, AND rendered-prompt oracle leakage checks."""
    tv_vs_test = (
        audit_split_leakage(train_samples, test_samples, valid_samples=valid_samples)
        if (train_samples or valid_samples) and test_samples
        else {"passed": True, "counts": {"eval_samples": len(test_samples)}, "checks": {}}
    )
    tr_vs_val = (
        audit_split_leakage(train_samples, valid_samples)
        if train_samples and valid_samples
        else {"passed": True, "counts": {}, "checks": {}}
    )

    tr_fps = {fp for s in train_samples for fp in _sample_schema_fingerprints(s)}
    va_fps = {fp for s in valid_samples for fp in _sample_schema_fingerprints(s)}
    te_fps = {fp for s in test_samples for fp in _sample_schema_fingerprints(s)}

    tv_te_fp_overlap = sorted((tr_fps | va_fps) & te_fps)
    tr_va_fp_overlap = sorted(tr_fps & va_fps)

    prompt_audits = {
        "train": audit_rendered_prompt_leakage(train_samples, encoder=encoder, split_name="train"),
        "valid": audit_rendered_prompt_leakage(valid_samples, encoder=encoder, split_name="valid"),
        "test": audit_rendered_prompt_leakage(test_samples, encoder=encoder, split_name="test"),
    }
    prompt_violation_count = sum(int(a["violation_count"]) for a in prompt_audits.values())
    rendered_prompt_passed = all(bool(a["passed"]) for a in prompt_audits.values())

    passed = (
        bool(tv_vs_test.get("passed", False))
        and bool(tr_vs_val.get("passed", False))
        and len(tv_te_fp_overlap) == 0
        and len(tr_va_fp_overlap) == 0
        and rendered_prompt_passed
    )
    return {
        "passed": passed,
        "schema_fingerprint_overlap_tv_vs_test": len(tv_te_fp_overlap),
        "schema_fingerprint_overlap_train_vs_valid": len(tr_va_fp_overlap),
        "schema_overlap_preview": {
            "tv_vs_test": tv_te_fp_overlap[:20],
            "train_vs_valid": tr_va_fp_overlap[:20],
        },
        "unique_schema_fingerprints": {
            "train": len(tr_fps),
            "valid": len(va_fps),
            "test": len(te_fps),
        },
        "rendered_prompt_audit_passed": rendered_prompt_passed,
        "prompt_leakage_count": prompt_violation_count,
        "rendered_prompt_audit": prompt_audits,
        "train_valid_vs_test": tv_vs_test,
        "train_vs_valid": tr_vs_val,
    }


def _build_disjoint_components(
    samples: Sequence[CatalogSample],
    *,
    jaccard_threshold: float = 0.80,
    ngram_size: int = 5,
    min_substring_len: int = 5,
) -> List[List[int]]:
    """Group sample indices into connected components sharing any schema, item_id, or near-duplicate query."""
    n = len(samples)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Union by candidate item_id and normalized schema fingerprint
    key_owner: Dict[Tuple[str, str], int] = {}
    norm_queries: List[str] = []
    ngram_sets: List[Set[str]] = []
    gram_to_indices: Dict[str, List[int]] = defaultdict(list)

    for idx, s in enumerate(samples):
        for c in s.candidates:
            k_id = ("id", c.item_id)
            if k_id in key_owner:
                union(idx, key_owner[k_id])
            else:
                key_owner[k_id] = idx
        for fp in _sample_schema_fingerprints(s):
            k_fp = ("fp", fp)
            if k_fp in key_owner:
                union(idx, key_owner[k_fp])
            else:
                key_owner[k_fp] = idx

        nq = normalize_query_text(s.query)
        norm_queries.append(nq)
        if nq:
            k_q = ("q", nq)
            if k_q in key_owner:
                union(idx, key_owner[k_q])
            else:
                key_owner[k_q] = idx
            gs = char_ngrams(nq, n=ngram_size)
            ngram_sets.append(gs)
            for g in gs:
                gram_to_indices[g].append(idx)
        else:
            ngram_sets.append(set())

    # 2. Union by substring containment or n-gram Jaccard >= threshold (mirrors leakage_audit.py)
    for idx in range(n):
        nq = norm_queries[idx]
        gs = ngram_sets[idx]
        if not nq or not gs:
            continue
        cand_counts: Dict[int, int] = {}
        for g in gs:
            for other in gram_to_indices.get(g, ()):
                if other > idx:
                    cand_counts[other] = cand_counts.get(other, 0) + 1
        for other, inter in cand_counts.items():
            if find(idx) == find(other):
                continue
            o_nq = norm_queries[other]
            if (
                len(nq) >= min_substring_len
                and len(o_nq) >= min_substring_len
                and (nq in o_nq or o_nq in nq)
            ):
                union(idx, other)
                continue
            union_len = len(gs) + len(ngram_sets[other]) - inter
            if union_len > 0 and (inter / union_len) >= jaccard_threshold:
                union(idx, other)

    comps_map: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        comps_map[find(idx)].append(idx)
    return list(comps_map.values())


def build_official_bfcl_splits(
    samples: Sequence[CatalogSample] | Mapping[str, Sequence[CatalogSample]],
    *,
    train_ratio: float = 0.60,
    valid_ratio: float = 0.15,
    test_ratio: float = 0.25,
    seed: int = 42,
    mode: Literal["schema_disjoint", "held_out_official_test"] = "schema_disjoint",
    external_train_samples: Optional[Sequence[CatalogSample]] = None,
    external_valid_samples: Optional[Sequence[CatalogSample]] = None,
    verify_zero_leakage: bool = True,
) -> Dict[str, List[CatalogSample]]:
    """Construct strict normalized-schema disjoint ``train / valid / test`` splits for official BFCL.

    Modes:
      - ``"schema_disjoint"`` (default): partitions samples by schema+query connected components
        stratified across official BFCL categories (``multiple``, ``live_multiple``, ``parallel``,
        ``parallel_multiple``, ``irrelevance``) guaranteeing 0 schema-fingerprint overlap and
        0 query overlap across all split pairs.
      - ``"held_out_official_test"``: keeps ALL provided official BFCL samples untouched in
        ``test`` (for zero-shot transfer or cross-domain evaluation), optionally auditing/filtering
        caller-supplied ``external_train_samples`` / ``external_valid_samples`` against ``test``.
    """
    if isinstance(samples, Mapping):
        flat: List[CatalogSample] = [s for cat_list in samples.values() for s in cat_list]
    else:
        flat = list(samples)

    if mode == "held_out_official_test":
        test_list = list(flat)
        test_fps = {fp for s in test_list for fp in _sample_schema_fingerprints(s)}
        test_ids = {c.item_id for s in test_list for c in s.candidates}
        test_nqs = {normalize_query_text(s.query) for s in test_list if s.query.strip()}

        def _filter_non_overlapping(ext: Optional[Sequence[CatalogSample]]) -> List[CatalogSample]:
            if not ext:
                return []
            kept: List[CatalogSample] = []
            for s in ext:
                if _sample_schema_fingerprints(s) & test_fps:
                    continue
                if any(c.item_id in test_ids for c in s.candidates):
                    continue
                nq = normalize_query_text(s.query)
                if nq and nq in test_nqs:
                    continue
                kept.append(s)
            return kept

        tr = _filter_non_overlapping(external_train_samples)
        va = _filter_non_overlapping(external_valid_samples)
        if verify_zero_leakage and (tr or va):
            audit = audit_bfcl_schema_leakage(tr, va, test_list)
            if not audit["passed"]:
                raise RuntimeError(f"Split leakage audit failed in held_out_official_test mode: {audit}")
        return {"train": tr, "valid": va, "test": test_list}

    if mode != "schema_disjoint":
        raise ValueError(f"Unsupported split mode={mode!r}; expected 'schema_disjoint' or 'held_out_official_test'")

    if not flat:
        return {"train": [], "valid": [], "test": []}

    ratio_sum = float(train_ratio) + float(valid_ratio) + float(test_ratio)
    if ratio_sum <= 0.0:
        raise ValueError("Sum of train_ratio + valid_ratio + test_ratio must be positive")
    ratios = {
        "train": float(train_ratio) / ratio_sum,
        "valid": float(valid_ratio) / ratio_sum,
        "test": float(test_ratio) / ratio_sum,
    }
    split_names = ("train", "valid", "test")

    comps = _build_disjoint_components(flat)
    rng = random.Random(seed)
    # Deterministic shuffle before sorting descending by size so equal-size components break ties by seed
    rng.shuffle(comps)
    comps.sort(key=len, reverse=True)

    cat_of = [str(s.metadata.get("bfcl_category", "unknown")) for s in flat]
    total_cat_counts = Counter(cat_of)
    all_cats = sorted(total_cat_counts.keys())
    target_cat_counts: Dict[str, Dict[str, float]] = {
        sp: {cat: total_cat_counts[cat] * ratios[sp] for cat in all_cats} for sp in split_names
    }
    target_totals: Dict[str, float] = {sp: len(flat) * ratios[sp] for sp in split_names}

    cur_cat_counts: Dict[str, Counter[str]] = {sp: Counter() for sp in split_names}
    cur_totals: Dict[str, int] = {sp: 0 for sp in split_names}
    assigned: Dict[str, List[int]] = {sp: [] for sp in split_names}

    for comp in comps:
        comp_cats = Counter(cat_of[i] for i in comp)
        comp_len = len(comp)

        def _assignment_cost(sp: str) -> Tuple[float, float]:
            # Primary cost: normalized squared deviation on per-category targets + total target
            cat_err = 0.0
            for cat in all_cats:
                tgt = max(target_cat_counts[sp][cat], 1.0)
                new_val = cur_cat_counts[sp][cat] + comp_cats[cat]
                old_val = cur_cat_counts[sp][cat]
                # Delta in normalized squared error from adding comp to sp
                cat_err += ((new_val - target_cat_counts[sp][cat]) ** 2 - (old_val - target_cat_counts[sp][cat]) ** 2) / tgt
            tot_tgt = max(target_totals[sp], 1.0)
            tot_err = (
                (cur_totals[sp] + comp_len - target_totals[sp]) ** 2
                - (cur_totals[sp] - target_totals[sp]) ** 2
            ) / tot_tgt
            # Encourage filling empty splits/categories when ratios > 0
            empty_bonus = -5.0 if (ratios[sp] > 0.0 and cur_totals[sp] == 0) else 0.0
            cat_cov_bonus = -1.5 * sum(
                1 for cat, cnt in comp_cats.items() if cnt > 0 and ratios[sp] > 0.0 and cur_cat_counts[sp][cat] == 0
            )
            return (cat_err + 0.5 * tot_err + empty_bonus + cat_cov_bonus, cur_totals[sp] / tot_tgt)

        eligible = [sp for sp in split_names if ratios[sp] > 0.0]
        best_sp = min(eligible, key=_assignment_cost)
        assigned[best_sp].extend(comp)
        cur_totals[best_sp] += comp_len
        cur_cat_counts[best_sp].update(comp_cats)

    splits: Dict[str, List[CatalogSample]] = {}
    for sp in split_names:
        idxs = sorted(assigned[sp])
        splits[sp] = [flat[i] for i in idxs]

    if verify_zero_leakage:
        audit = audit_bfcl_schema_leakage(splits["train"], splits["valid"], splits["test"])
        if not audit["passed"]:
            raise RuntimeError(f"Normalized-schema split leakage audit FAILED: {audit}")

    return splits


__all__ = [
    "BFCL_OFFICIAL_GITHUB_BASE_URL",
    "BFCL_OFFICIAL_HF_BASE_URL",
    "BFCL_OFFICIAL_HF_VERIFIED_REVISION",
    "BFCL_OFFICIAL_DEFAULT_CATEGORIES",
    "BFCL_OFFICIAL_ALL_CATEGORIES",
    "BFCL_IRRELEVANCE_CATEGORIES",
    "BFCL_ROUTE_LABELS",
    "BFCL_ROUTE_TO_IDX",
    "BFCL_ACTION_LABELS",
    "BFCL_ACTION_TO_IDX",
    "BFCL_STAGE2_HEADER",
    "BFCL_STAGE2_JSON_HEADER",
    "BFCLSyntaxMode",
    "BFCL_SYSTEM_HEADER",
    "bfcl_category_filename",
    "canonical_schema_fingerprint",
    "download_bfcl_official",
    "load_bfcl_official_subsets",
    "serialize_bfcl_stage2_segments",
    "build_bfcl_slot_grammar",
    "build_bfcl_slot_specs",
    "parse_bfcl_stage2",
    "audit_rendered_prompt_leakage",
    "audit_bfcl_schema_leakage",
    "build_official_bfcl_splits",
]
