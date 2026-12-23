#!/usr/bin/env python3
"""Standalone one-command Apple Silicon MLX 4-bit demo for Pointer-Slot Decoding (0.3B MCP).

Runs the packed 4-bit MLX Qwen3 backbone (bits=4, group_size=64, mode="affine")
paired with the unquantized FP32 external dual heads (`dual_heads.safetensors`,
2.04 MB) natively on Apple Silicon Metal GPU with no PyTorch or package installation required.

Requirements (Apple Silicon macOS):
  pip install mlx mlx-lm safetensors numpy

Usage:
  python3 demo_mlx_4bit.py
  python3 demo_mlx_4bit.py --model-dir ./psd-0.3b-mcp-mlx4 --bench-runs 10
  python3 demo_mlx_4bit.py --query "Ops request: invoke gcs -> presign url [bucket=audit-archives-ap, key=nightly-9.parquet]."
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("USE_TORCH", "0")
os.environ.setdefault("TRANSFORMERS_NO_TORCH", "1")

import numpy as np
from safetensors import safe_open

try:
    import mlx.core as mx
    import mlx.nn as mx_nn
    import mlx_lm
    from mlx_lm.models.cache import KVCache, make_prompt_cache

    _MLX_AVAILABLE = True
except ImportError:  # pragma: no cover - allows CLI parsing and pure-NumPy unit tests without MLX
    mx = None  # type: ignore[assignment]
    mx_nn = None  # type: ignore[assignment]
    mlx_lm = None  # type: ignore[assignment]
    KVCache = None  # type: ignore[assignment]
    make_prompt_cache = None  # type: ignore[assignment]
    _MLX_AVAILABLE = False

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


# Default K=32 server-name-disjoint near-neighbor MCP catalog (zero server-name overlap with train/valid)
DEFAULT_K32_CATALOG: Tuple[Tuple[str, str, str, Dict[str, str]], ...] = (
    ("gcs.head_object", "gcs", "Read size and checksum metadata in Google Cloud Storage | args(bucket:string, key:string)", {"bucket": "string", "key": "string"}),
    ("sentry.create_incident", "sentry", "Open a tracked incident in Sentry | args(service:string, title:string, severity:string)", {"service": "string", "title": "string", "severity": "string"}),
    ("datadog.list_events", "datadog", "List error events captured by Datadog | args(service:string, limit:integer)", {"service": "string", "limit": "integer"}),
    ("gcs.get_acl", "gcs", "Inspect access policy on a Google Cloud Storage bucket | args(bucket:string)", {"bucket": "string"}),
    ("gcs.list_objects", "gcs", "List object keys under a Google Cloud Storage prefix | args(bucket:string, prefix:string)", {"bucket": "string", "prefix": "string"}),
    ("datadog.resolve_alert", "datadog", "Mark an open Datadog alert resolved | args(alert_id:string, note:string)", {"alert_id": "string", "note": "string"}),
    ("asana.create_issue", "asana", "Create a new issue in Asana | args(project:string, title:string, priority:string)", {"project": "string", "title": "string", "priority": "string"}),
    ("gcs.presign_url", "gcs", "Generate a signed temporary URL in Google Cloud Storage | args(bucket:string, key:string, ttl:integer)", {"bucket": "string", "key": "string", "ttl": "integer"}),
    ("gcs.delete_object", "gcs", "Delete an object key from Google Cloud Storage | args(bucket:string, key:string)", {"bucket": "string", "key": "string"}),
    ("gcs.put_object", "gcs", "Upload an object payload into Google Cloud Storage | args(bucket:string, key:string)", {"bucket": "string", "key": "string"}),
    ("sentry.query_metrics", "sentry", "Query time-series metrics in Sentry | args(service:string, metric:string, window_min:integer)", {"service": "string", "metric": "string", "window_min": "integer"}),
    ("datadog.query_metrics", "datadog", "Query time-series metrics in Datadog | args(service:string, metric:string, window_min:integer)", {"service": "string", "metric": "string", "window_min": "integer"}),
    ("gcs.copy_object", "gcs", "Copy an object across Google Cloud Storage paths | args(bucket:string, source:string, dest:string)", {"bucket": "string", "source": "string", "dest": "string"}),
    ("datadog.notify_oncall", "datadog", "Page the on-call engineer via Datadog | args(team:string, message:string)", {"team": "string", "message": "string"}),
    ("gcs.create_bucket", "gcs", "Provision a new storage bucket in Google Cloud Storage | args(bucket:string, region:string)", {"bucket": "string", "region": "string"}),
    ("datadog.search_logs", "datadog", "Search structured service logs in Datadog | args(service:string, query:string)", {"service": "string", "query": "string"}),
    ("gcs.get_object", "gcs", "Download an object payload from Google Cloud Storage | args(bucket:string, key:string)", {"bucket": "string", "key": "string"}),
    ("datadog.delete_monitor", "datadog", "Delete an obsolete monitor in Datadog | args(monitor_id:string)", {"monitor_id": "string"}),
    ("datadog.create_incident", "datadog", "Open a tracked incident in Datadog | args(service:string, title:string, severity:string)", {"service": "string", "title": "string", "severity": "string"}),
    ("datadog.get_trace", "datadog", "Fetch distributed trace spans from Datadog | args(trace_id:string)", {"trace_id": "string"}),
    ("datadog.create_monitor", "datadog", "Create a threshold monitor in Datadog | args(service:string, metric:string, threshold:integer)", {"service": "string", "metric": "string", "threshold": "integer"}),
    ("s3.copy_object", "s3", "Copy an object across AWS S3 paths | args(bucket:string, source:string, dest:string)", {"bucket": "string", "source": "string", "dest": "string"}),
    ("s3.create_bucket", "s3", "Provision a new storage bucket in AWS S3 | args(bucket:string, region:string)", {"bucket": "string", "region": "string"}),
    ("gcs.set_acl", "gcs", "Update access policy on a Google Cloud Storage bucket | args(bucket:string, policy:string)", {"bucket": "string", "policy": "string"}),
    ("linear.create_label", "linear", "Create a tag label in Linear | args(project:string, name:string)", {"project": "string", "name": "string"}),
    ("gcs.delete_bucket", "gcs", "Remove an empty storage bucket in Google Cloud Storage | args(bucket:string)", {"bucket": "string"}),
    ("datadog.list_alerts", "datadog", "List firing alerts in Datadog | args(service:string, severity:string)", {"service": "string", "severity": "string"}),
    ("asana.create_label", "asana", "Create a tag label in Asana | args(project:string, name:string)", {"project": "string", "name": "string"}),
    ("datadog.mute_alert", "datadog", "Silence notifications for a Datadog alert | args(alert_id:string, minutes:integer)", {"alert_id": "string", "minutes": "integer"}),
    ("datadog.update_incident", "datadog", "Post a status update on a Datadog incident | args(incident_id:string, status:string)", {"incident_id": "string", "status": "string"}),
    ("sentry.create_monitor", "sentry", "Create a threshold monitor in Sentry | args(service:string, metric:string, threshold:integer)", {"service": "string", "metric": "string", "threshold": "integer"}),
    ("gcs.search_buckets", "gcs", "Find Google Cloud Storage buckets matching prefix | args(query:string)", {"query": "string"}),
)

_CF_REPLACEMENT_TOOL: Tuple[str, str, str, Dict[str, str]] = (
    "sentry.delete_monitor",
    "sentry",
    "Delete an obsolete monitor in Sentry | args(monitor_id:string)",
    {"monitor_id": "string"},
)


@dataclass
class Candidate:
    slot_id: int
    item_id: str
    text: str
    group_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CatalogSample:
    sample_id: str
    candidates: List[Candidate]
    query: str
    context: str = "environment=mcp_gateway"
    system_header: str = MCP_SYSTEM_HEADER


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))


def _softmax_np(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = max(float(temperature), 1e-6)
    z = (arr - np.max(arr, axis=-1, keepdims=True)) / t
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _escape_control(text: str) -> str:
    return _CONTROL_TOKEN_RE.sub(r"<¦\1¦>", str(text))


def _encode_ids(tok: Any, text: str) -> List[int]:
    out = tok.encode(text, add_special_tokens=False)
    return list(out.ids) if hasattr(out, "ids") else list(out)


def _unwrap_tok(tok: Any) -> Any:
    inner = getattr(tok, "_tokenizer", None)
    if inner is not None and type(tok).__name__ == "TokenizerWrapper":
        return inner
    return tok


def _json_balanced_complete(s: str) -> bool:
    if not s.startswith("{"):
        return False
    in_str = esc = False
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


def _scan_json_state(s: str) -> Tuple[int, int, bool, bool, bool]:
    if not s or s[0] != "{":
        return 0, 0, False, False, True
    in_str = esc = False
    brace_d = bracket_d = 0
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


def _token_violates_close(cur_json: str, state: Tuple[int, int, bool, bool, bool], tok_str: str) -> bool:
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
                return not _json_balanced_complete(cur_json + tok_str)
        elif ch == "[":
            bracket_d += 1
        elif ch == "]":
            bracket_d -= 1
            if bracket_d < 0:
                return True
    return False


def _parse_stage2(text: str, candidates: Sequence[Candidate]) -> List[Dict[str, Any]]:
    raw = text.strip()
    if "<s2>mcp:" in raw:
        raw = raw.split("<s2>mcp:", 1)[1].strip()
    if not raw:
        return []
    parts: List[str] = []
    cur: List[str] = []
    in_str = esc = False
    depth = 0
    for ch in raw:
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

    calls: List[Dict[str, Any]] = []
    for seg in parts:
        m = _SLOT_CALL_RE.match(seg)
        if not m:
            continue
        slot_id = int(m.group(1))
        try:
            args_obj = json.loads(m.group(2))
            if not isinstance(args_obj, dict):
                continue
        except Exception:
            continue
        if 0 <= slot_id < len(candidates):
            calls.append({"slot_id": slot_id, "item_id": candidates[slot_id].item_id, "arguments": args_obj})
    return calls


class StandaloneMLXPSD:
    """Self-contained pure-MLX 4-bit PSD runner (backbone + FP32 dual heads, zero PyTorch)."""

    def __init__(self, model_dir: Path, *, max_stage2_steps: int = 64) -> None:
        if not _MLX_AVAILABLE:
            raise RuntimeError("Apple MLX (mlx and mlx-lm) is required to run StandaloneMLXPSD.")
        self.model_dir = Path(model_dir)
        self.max_stage2_steps = int(max_stage2_steps)

        self.model, raw_tok = mlx_lm.load(str(self.model_dir))
        self.tok = _unwrap_tok(raw_tok)

        heads_path = self.model_dir / "dual_heads.safetensors"
        if not heads_path.exists():
            raise FileNotFoundError(f"Missing FP32 dual_heads.safetensors in {self.model_dir}")
        self.head_w: Dict[str, Any] = {}
        with safe_open(str(heads_path), framework="numpy") as f:
            self.head_meta = dict(f.metadata() or {})
            for k in f.keys():
                self.head_w[k] = mx.array(f.get_tensor(k).astype(np.float32))
        mx.eval(*self.head_w.values())

        self._q_wt = self.head_w["pointer.q.weight"].T
        self._q_b = self.head_w["pointer.q.bias"]
        self._k_wt = self.head_w["pointer.k.weight"].T
        self._k_b = self.head_w["pointer.k.bias"]
        self._ptr_scale = 1.0 / math.sqrt(int(self.head_w["pointer.q.weight"].shape[0]))
        self._fc1_wt = self.head_w["cascade.fc1.weight"].T
        self._fc1_b = self.head_w["cascade.fc1.bias"]
        self._norm_w = self.head_w["cascade.norm.weight"]
        self._norm_b = self.head_w["cascade.norm.bias"]
        self._rt_wt = self.head_w["cascade.fc_route.weight"].T
        self._rt_b = self.head_w["cascade.fc_route.bias"]
        act_k = "cascade.fc_tool.weight" if "cascade.fc_tool.weight" in self.head_w else "cascade.fc_action.weight"
        act_b = "cascade.fc_tool.bias" if "cascade.fc_tool.bias" in self.head_w else "cascade.fc_action.bias"
        self._act_wt = self.head_w[act_k].T
        self._act_b = self.head_w[act_b]
        mx.eval(self._q_wt, self._k_wt, self._fc1_wt, self._rt_wt, self._act_wt)

        meta_path = self.model_dir / "heads_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        cal = meta.get("calibration_policy") or {}
        self.t_ptr = float(cal.get("t_ptr", 1.0))
        self.t_route = float(cal.get("t_route", 1.0))
        self.t_action = float(cal.get("t_action", 1.0))
        self.tau = float(cal.get("tau", 0.5))
        self.policy: Dict[str, Any] = dict(cal.get("policy") or {})

        # Resolve sentinel token IDs (zero vocabulary expansion)
        vocab = self.tok.get_vocab()
        self._state_id = int(vocab["<|fim_prefix|>"])
        self._query_id = int(vocab["<|fim_middle|>"])
        self._opt_start_id = int(vocab["<|box_start|>"])
        self._opt_end_id = int(vocab["<|box_end|>"])
        self._decide_id = int(vocab["<|fim_suffix|>"])
        self.eos_id = int(vocab["<|im_end|>"])

        vocab_size = max(len(vocab), self.eos_id + 1)
        self.blocked_specials: Set[int] = {
            int(sid) for sid in (getattr(self.tok, "all_special_ids", ()) or ()) if int(sid) != self.eos_id
        }
        self._by_first_char: Dict[str, List[Tuple[int, str]]] = {}
        self._with_close: List[Tuple[int, str]] = []
        self._id_to_str: Dict[int, str] = {}
        for tid in range(vocab_size):
            if tid in self.blocked_specials or tid == self.eos_id:
                continue
            try:
                tstr = self.tok.decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            if not tstr:
                continue
            self._id_to_str[tid] = tstr
            self._by_first_char.setdefault(tstr[0], []).append((tid, tstr))
            if "}" in tstr or "]" in tstr:
                self._with_close.append((tid, tstr))

    def _encode_stage1(self, sample: CatalogSample) -> Dict[str, Any]:
        lines = [_escape_control(sample.system_header.rstrip("\n"))] if sample.system_header else []
        for i, c in enumerate(sample.candidates):
            grp = f" [{_escape_control(c.group_id)}]" if c.group_id else ""
            lines.append(f"#{i:02d}{grp} {_escape_control(c.item_id)} | {_escape_control(c.text)}")
        prefix_ids = [self._state_id] + _encode_ids(self.tok, "\n".join(lines) + "\n")

        hdr = []
        if sample.context:
            hdr.append(f"Context: {_escape_control(sample.context)}")
        hdr.append(f"Query: {_escape_control(sample.query)}")
        suf_ids = _encode_ids(self.tok, "\n".join(hdr) + "\n")

        suf_ids.append(self._query_id)
        suf_ids.extend(_encode_ids(self.tok, "Select target candidates"))
        opt_end_suf: List[int] = []
        suf_ids.append(self._opt_start_id)
        suf_ids.extend(_encode_ids(self.tok, "NONE"))
        suf_ids.append(self._opt_end_id)
        opt_end_suf.append(len(suf_ids) - 1)
        for i, c in enumerate(sample.candidates):
            suf_ids.append(self._opt_start_id)
            suf_ids.extend(_encode_ids(self.tok, f"#{i:02d} {_escape_control(c.item_id)}"))
            suf_ids.append(self._opt_end_id)
            opt_end_suf.append(len(suf_ids) - 1)
        suf_ids.append(self._decide_id)
        dec_cand_suf = len(suf_ids) - 1

        suf_ids.append(self._query_id)
        suf_ids.extend(_encode_ids(self.tok, "Select route and action"))
        suf_ids.append(self._decide_id)
        dec_rt_suf = len(suf_ids) - 1

        plen = len(prefix_ids)
        return {
            "prefix_ids": prefix_ids,
            "suffix_ids": suf_ids,
            "full_ids": prefix_ids + suf_ids,
            "opt_end": [plen + p for p in opt_end_suf],
            "opt_end_suf": opt_end_suf,
            "dec_cand": plen + dec_cand_suf,
            "dec_cand_suf": dec_cand_suf,
            "dec_rt": plen + dec_rt_suf,
            "dec_rt_suf": dec_rt_suf,
        }

    def prefill_prefix(self, sample: CatalogSample) -> List[Tuple[Any, Any]]:
        enc = self._encode_stage1(sample)
        cache = make_prompt_cache(self.model)
        h = self.model.model(mx.array([enc["prefix_ids"]], dtype=mx.int32), cache=cache)
        states = [(c.state[0], c.state[1]) for c in cache]
        mx.eval(h, *[t for pair in states for t in pair])
        return states

    def _clone_prefix(self, states: List[Tuple[Any, Any]]) -> List[Any]:
        caches: List[Any] = []
        for k, v in states:
            c = KVCache()
            seq_len = int(k.shape[2])
            cap = ((seq_len + c.step - 1) // c.step) * c.step
            if cap == seq_len:
                cap += c.step
            bk = mx.zeros((k.shape[0], k.shape[1], cap, k.shape[3]), dtype=k.dtype)
            bv = mx.zeros((v.shape[0], v.shape[1], cap, v.shape[3]), dtype=v.dtype)
            bk[..., :seq_len, :] = k
            bv[..., :seq_len, :] = v
            c.keys, c.values, c.offset = bk, bv, seq_len
            caches.append(c)
        return caches

    def _run_heads(self, hd: Any, ho: Any, hr: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        def rms(x: Any) -> Any:
            return x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)

        hd, ho, hr = rms(hd.astype(mx.float32)), rms(ho.astype(mx.float32)), rms(hr.astype(mx.float32))
        ptr_logits = ((ho @ self._k_wt + self._k_b) @ (hd @ self._q_wt + self._q_b)) * self._ptr_scale
        probs = mx.sigmoid(ptr_logits)
        p_none, p_real, h_real = probs[0:1], probs[1:], ho[1:]
        sorted_p = mx.sort(p_real)
        top1 = sorted_p[-1:]
        top2 = sorted_p[-2:-1] if int(p_real.shape[0]) >= 2 else mx.zeros((1,), dtype=mx.float32)
        mx.eval(p_real)
        p_np = np.asarray(p_real, dtype=np.float32)
        hits, misses = p_np[p_np >= 0.5], p_np[p_np < 0.5]
        if hits.size >= 1 and misses.size >= 1:
            margin = mx.array([float(hits.min() - misses.max())], dtype=mx.float32)
        elif hits.size == p_np.size and hits.size > 0:
            margin = mx.array([float(hits.min())], dtype=mx.float32)
        else:
            margin = top1 - top2
        hit_count = (p_real >= 0.5).astype(mx.float32).sum(keepdims=True) / 4.0
        h_weighted = (p_real[:, None] * h_real).sum(axis=0) / mx.maximum(p_real.sum(), mx.array(1.0, dtype=mx.float32))

        feat = mx.concatenate([hr, p_none, top1, margin, hit_count, h_weighted], axis=0)
        x = feat @ self._fc1_wt + self._fc1_b
        mean = mx.mean(x, axis=-1, keepdims=True)
        var = mx.mean((x - mean) * (x - mean), axis=-1, keepdims=True)
        x = mx_nn.gelu((x - mean) / mx.sqrt(var + 1e-5) * self._norm_w + self._norm_b)
        rt_logits = x @ self._rt_wt + self._rt_b
        act_logits = x @ self._act_wt + self._act_b
        mx.eval(ptr_logits, rt_logits, act_logits)
        return (
            np.asarray(ptr_logits, dtype=np.float32),
            np.asarray(rt_logits, dtype=np.float32),
            np.asarray(act_logits, dtype=np.float32),
        )

    def _select_slots(self, real_probs: np.ndarray, action: str, groups: Sequence[Optional[str]]) -> List[int]:
        probs = np.asarray(real_probs, dtype=np.float64).reshape(-1)
        cand = list(range(len(probs)))
        if not cand:
            return []

        offsets = self.policy.get("action_tau_offset") or self.policy.get("tool_tau_offset") or {}
        eff_tau = float(self.tau) + float(offsets.get(str(action), 0.0))
        for min_slots, delta in self.policy.get("count_tau_deltas") or []:
            if len(probs) >= int(min_slots):
                eff_tau += float(delta)

        sel = [i for i in cand if float(probs[i]) >= eff_tau]

        gap = float(self.policy.get("probability_gap", 0.0))
        protect = self.policy.get("protect_distinct_groups")
        if protect is None:
            protect = self.policy.get("protect_distinct_room_groups", True)
        if gap > 0.0 and sel:
            if bool(protect) and groups is not None and len(groups) >= len(probs):
                by_g: Dict[str, List[int]] = {}
                for i in sel:
                    g = str(groups[i]) if groups[i] is not None else f"__ungrouped_{i}"
                    by_g.setdefault(g, []).append(i)
                kept: List[int] = []
                for idxs in by_g.values():
                    top = max(float(probs[i]) for i in idxs)
                    kept.extend(i for i in idxs if float(probs[i]) >= top - gap)
                sel = sorted(kept)
            else:
                top = max(float(probs[i]) for i in sel)
                sel = [i for i in sel if float(probs[i]) >= top - gap]

        cap = (self.policy.get("max_slots") or {}).get(str(action))
        if cap is not None and len(sel) > int(cap):
            sel = sorted(sorted(sel, key=lambda i: (-float(probs[i]), i))[: int(cap)])

        fill_floor = float(self.policy.get("fill_floor", 0.0))
        if not sel and fill_floor > 0.0:
            best = max(cand, key=lambda i: (float(probs[i]), -i))
            if float(probs[best]) >= fill_floor:
                sel = [best]

        return sorted(sel)

    def _advance_last_logits(self, cache: List[Any], token_ids: Sequence[int]) -> Any:
        h = self.model.model(mx.array([list(token_ids)], dtype=mx.int32), cache=cache)
        last_h = h[:, -1:, :]
        logits = (
            self.model.model.embed_tokens.as_linear(last_h)
            if getattr(self.model.args, "tie_word_embeddings", False)
            else self.model.lm_head(last_h)
        )
        return logits[0, 0, :]

    def _field_regex(self, cand: Candidate) -> Dict[str, re.Pattern[str]]:
        arg_types = dict((cand.metadata or {}).get("arg_types") or {})
        out: Dict[str, re.Pattern[str]] = {}
        for k, ftype in arg_types.items():
            m = f'"{k}":'
            if ftype == "integer":
                out[m] = re.compile(r"-?(?:[0-9]+(?:,.*|\})?)?")
            elif ftype == "number":
                out[m] = re.compile(r"-?(?:[0-9]+(?:\.(?:[0-9]+(?:,.*|\})?)?|(?:,.*|\}))?)?")
            elif ftype == "boolean":
                out[m] = re.compile(r"(?:t|tr|tru|true(?:,.*|\})?|f|fa|fal|fals|false(?:,.*|\})?)?")
        return out

    def predict(
        self,
        sample: CatalogSample,
        *,
        cached_prefix: Optional[List[Tuple[Any, Any]]] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        enc = self._encode_stage1(sample)
        if cached_prefix is not None:
            cache = self._clone_prefix(cached_prefix)
            h = self.model.model(mx.array([enc["suffix_ids"]], dtype=mx.int32), cache=cache)[0]
            h_opts = h[mx.array(enc["opt_end_suf"], dtype=mx.int32)]
            hd, hr = h[enc["dec_cand_suf"]], h[enc["dec_rt_suf"]]
        else:
            cache = make_prompt_cache(self.model)
            h = self.model.model(mx.array([enc["full_ids"]], dtype=mx.int32), cache=cache)[0]
            h_opts = h[mx.array(enc["opt_end"], dtype=mx.int32)]
            hd, hr = h[enc["dec_cand"]], h[enc["dec_rt"]]

        ptr_logits, rt_logits, act_logits = self._run_heads(hd, h_opts, hr)
        stage1_ms = (time.perf_counter() - t0) * 1000.0

        ptr_probs = _sigmoid_np(ptr_logits / max(self.t_ptr, 1e-6))
        rt_probs = _softmax_np(rt_logits, self.t_route)
        act_probs = _softmax_np(act_logits, self.t_action)
        rt_idx = int(np.argmax(rt_probs))
        act_idx = int(np.argmax(act_probs))
        route = MCP_ROUTE_LABELS[rt_idx]
        action = MCP_ACTION_LABELS[act_idx]

        selected_slots = (
            self._select_slots(ptr_probs[1:], action, [c.group_id for c in sample.candidates])
            if route == "exec"
            else []
        )
        selected_ids = [sample.candidates[s].item_id for s in selected_slots]
        p_none = float(ptr_probs[0]) if len(ptr_probs) > 0 else 0.5
        if route == "exec":
            ptr_conf = (
                float(np.prod([ptr_probs[1 + s] for s in selected_slots]))
                if selected_slots
                else 0.0
            )
        elif route == "abstain":
            ptr_conf = p_none
        else:
            ptr_conf = max(p_none, 1.0 - float(np.max(ptr_probs[1:], initial=0.0)))
        conf = float(np.clip(float(rt_probs[rt_idx]) * ptr_conf, 0.0, 1.0))

        stage2_ms = 0.0
        n_gen = 0
        calls: List[Dict[str, Any]] = []
        raw_s2 = ""

        if route == "exec" and selected_slots:
            t_s2 = time.perf_counter()
            full_parts = [MCP_STAGE2_HEADER]
            pending_ids = _encode_ids(self.tok, _escape_control(MCP_STAGE2_HEADER))
            for idx, sid in enumerate(selected_slots):
                prefix = f"{'' if idx == 0 else ';'}#{sid:02d}={{"
                pref_ids = _encode_ids(self.tok, prefix)
                last_logits = self._advance_last_logits(cache, pending_ids + pref_ids)
                pending_ids = []
                full_parts.append(prefix)

                freg = self._field_regex(sample.candidates[sid])
                gen_ids: List[int] = []
                for _ in range(self.max_stage2_steps):
                    cur_text = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
                    cur_json = "{" + cur_text
                    if _json_balanced_complete(cur_json):
                        break

                    raw_top_mx = mx.argmax(last_logits)
                    mx.eval(raw_top_mx)
                    raw_top = int(raw_top_mx.item())

                    active_pat: Optional[Tuple[str, re.Pattern[str]]] = None
                    for marker, pat in freg.items():
                        if marker in cur_json:
                            after = cur_json.split(marker, 1)[1]
                            if "," not in after and "}" not in after:
                                active_pat = (after, pat)
                                break

                    nxt_id: Optional[int] = None
                    if active_pat is None:
                        is_legal = raw_top not in self.blocked_specials and raw_top != self.eos_id
                        if is_legal:
                            tstr = self._id_to_str.get(raw_top, "")
                            if "}" in tstr or "]" in tstr:
                                st = _scan_json_state(cur_json)
                                if st[4] or _token_violates_close(cur_json, st, tstr):
                                    is_legal = False
                        if is_legal:
                            nxt_id = raw_top

                    if nxt_id is None:
                        lf32 = last_logits.astype(mx.float32)
                        mx.eval(lf32)
                        lnp = np.asarray(lf32, dtype=np.float32)
                        st = _scan_json_state(cur_json)
                        if active_pat is not None:
                            after, pat = active_pat
                            chars = " \ttruefalsnul,}]" if ("true" in pat.pattern) else " \t-+0123456789.eEnul,}]"
                            allowed = [
                                tid
                                for ch in chars
                                for tid, tstr in self._by_first_char.get(ch, ())
                                if pat.fullmatch(after + tstr)
                                and not (("}" in tstr or "]" in tstr) and _token_violates_close(cur_json, st, tstr))
                            ]
                            if allowed:
                                nxt_id = int(allowed[int(np.argmax(lnp[allowed]))])
                        if nxt_id is None:
                            masked = lnp.copy()
                            for bid in self.blocked_specials:
                                masked[bid] = -1e9
                            masked[self.eos_id] = -1e9
                            for tid, tstr in self._with_close:
                                if _token_violates_close(cur_json, st, tstr):
                                    masked[tid] = -1e9
                            nxt_id = int(np.argmax(masked))

                    n_gen += 1
                    if nxt_id == self.eos_id:
                        break
                    gen_ids.append(nxt_id)
                    last_logits = self._advance_last_logits(cache, [nxt_id])
                    if _json_balanced_complete("{" + self.tok.decode(gen_ids, skip_special_tokens=False)):
                        break

                full_parts.append(self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else "")

            stage2_ms = (time.perf_counter() - t_s2) * 1000.0
            raw_s2 = "".join(full_parts)
            calls = _parse_stage2(raw_s2, sample.candidates)

        return {
            "route": route,
            "action": action,
            "confidence": conf,
            "selected_slots": selected_slots,
            "selected_item_ids": selected_ids,
            "calls": calls,
            "n_gen_tokens": n_gen,
            "stage1_ms": round(stage1_ms, 2),
            "stage2_ms": round(stage2_ms, 2),
            "e2e_ms": round(stage1_ms + stage2_ms, 2),
            "raw_stage2": raw_s2,
        }


def _build_default_candidates(remove_item_id: Optional[str] = None) -> List[Candidate]:
    rows = list(DEFAULT_K32_CATALOG)
    if remove_item_id is not None:
        rows = [_CF_REPLACEMENT_TOOL if r[0] == remove_item_id else r for r in rows]
    return [
        Candidate(slot_id=i, item_id=item_id, text=text, group_id=grp, metadata={"arg_types": dict(atypes)})
        for i, (item_id, grp, text, atypes) in enumerate(rows)
    ]


def _disk_footprint_mb(model_dir: Path) -> Tuple[float, float]:
    total_bytes = sum(
        p.stat().st_size for p in model_dir.iterdir() if p.is_file() and not p.name.startswith(".")
    )
    return round(total_bytes / (1024 * 1024), 2), round(total_bytes / 1e6, 2)


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="One-command Apple MLX 4-bit demo for PSD 0.3B (MCP K=32).")
    ap.add_argument(
        "--model-dir",
        "--bundle-dir",
        dest="model_dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Path to exported MLX 4-bit model directory.",
    )
    ap.add_argument("--query", type=str, default=None, help="Run a custom query against the K=32 MCP catalog.")
    ap.add_argument("--bench-runs", type=int, default=10, help="Warm benchmark iterations (0 to skip).")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    disk_mib, disk_mb = _disk_footprint_mb(args.model_dir)
    torch_loaded = sys.modules.get("torch") is not None
    print(f"Loading PSD 0.3B (true packed 4-bit MLX + FP32 dual heads) from: {args.model_dir}")
    print(f"Bundle disk footprint: {disk_mib:.2f} MiB ({disk_mb:.2f} MB) | PyTorch loaded: {torch_loaded}")

    t0 = time.perf_counter()
    runner = StandaloneMLXPSD(args.model_dir)
    print(f"Loaded on Apple Silicon Metal GPU in {(time.perf_counter() - t0) * 1000.0:.1f} ms")

    cands_full = _build_default_candidates()
    cands_cf = _build_default_candidates(remove_item_id="datadog.delete_monitor")

    if args.query:
        sample = CatalogSample("custom", cands_full, args.query)
        prefix_kv = runner.prefill_prefix(sample)
        res = runner.predict(sample, cached_prefix=prefix_kv)
        print(f"\n=== CUSTOM QUERY (K={len(cands_full)}) ===")
        print(f"Query:          {sample.query}")
        print(f"Route / Action: {res['route']} / {res['action']} (conf={res['confidence']:.3f})")
        print(f"Selected Tools: {res['selected_item_ids']}")
        print(f"Parsed Calls:   {json.dumps(res['calls'], ensure_ascii=False)}")
        print(
            f"Timing (warm):  stage1={res['stage1_ms']:.1f}ms, "
            f"stage2={res['stage2_ms']:.1f}ms ({res['n_gen_tokens']} tok), e2e={res['e2e_ms']:.1f}ms"
        )
        return 0

    s_single = CatalogSample(
        "demo_single",
        cands_full,
        "Ops request #2: invoke datadog -> delete monitor [monitor_id=mon_639].",
    )
    s_parallel = CatalogSample(
        "demo_parallel",
        cands_full,
        "Multi-tool dispatch 7: combine gcs copy object "
        "[bucket=audit-archives-ap, dest=processed/feed-3.csv, source=staging/batch-7.json] "
        "together with datadog query metrics [metric=queue_lag_sec, service=billing-worker, window_min=120].",
    )
    s_cf = CatalogSample(
        "demo_counterfactual",
        cands_cf,
        "Ops request #2: invoke datadog -> delete monitor [monitor_id=mon_639].",
    )

    # Prefill static K=32 catalog prefix once (warm KV-cache reuse)
    prefix_full = runner.prefill_prefix(s_single)
    prefix_cf = runner.prefill_prefix(s_cf)
    # Single warmup pass so Metal shader pipelines are compiled
    _ = runner.predict(s_single, cached_prefix=prefix_full)
    _ = runner.predict(s_cf, cached_prefix=prefix_cf)

    cases = (
        ("SINGLE-TOOL EXEC (K=32, warm KV)", s_single, prefix_full),
        ("PARALLEL 2-TOOL EXEC (K=32, warm KV)", s_parallel, prefix_full),
        ("COUNTERFACTUAL ABSTAIN (K=32, target removed -> 0-token early exit)", s_cf, prefix_cf),
    )
    for title, sample, pkv in cases:
        res = runner.predict(sample, cached_prefix=pkv)
        print(f"\n=== {title} ===")
        print(f"Query:          {sample.query}")
        print(f"Route / Action: {res['route']} / {res['action']} (conf={res['confidence']:.3f})")
        print(f"Selected Tools: {res['selected_item_ids']}")
        print(f"Parsed Calls:   {json.dumps(res['calls'], ensure_ascii=False)}")
        print(
            f"Timing (warm):  stage1={res['stage1_ms']:.1f}ms, "
            f"stage2={res['stage2_ms']:.1f}ms ({res['n_gen_tokens']} tok), e2e={res['e2e_ms']:.1f}ms"
        )

    if args.bench_runs > 0:
        mx.reset_peak_memory()
        exec_s1, exec_s2, exec_e2e = [], [], []
        abs_s1, abs_e2e = [], []
        for _ in range(args.bench_runs):
            re_ = runner.predict(s_single, cached_prefix=prefix_full)
            exec_s1.append(re_["stage1_ms"])
            exec_s2.append(re_["stage2_ms"])
            exec_e2e.append(re_["e2e_ms"])
            ra_ = runner.predict(s_cf, cached_prefix=prefix_cf)
            abs_s1.append(ra_["stage1_ms"])
            abs_e2e.append(ra_["e2e_ms"])

        peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
        peak_metal_mb = mx.get_peak_memory() / (1024 * 1024)
        print(f"\n=== WARM LATENCY & MEMORY SUMMARY (K=32, N={args.bench_runs} runs) ===")
        print(
            f"Exec (single):  p50={np.percentile(exec_e2e, 50):.1f}ms (p95={np.percentile(exec_e2e, 95):.1f}ms) | "
            f"stage1 p50={np.percentile(exec_s1, 50):.1f}ms, stage2 p50={np.percentile(exec_s2, 50):.1f}ms"
        )
        print(
            f"Abstain (0tok): p50={np.percentile(abs_e2e, 50):.1f}ms (p95={np.percentile(abs_e2e, 95):.1f}ms) | "
            f"stage1 p50={np.percentile(abs_s1, 50):.1f}ms, stage2=0.0ms (0 tok)"
        )
        print(
            f"Memory & Disk:  peak_rss={peak_rss_mb:.1f} MB | peak_metal={peak_metal_mb:.1f} MB | "
            f"disk={disk_mib:.2f} MiB ({disk_mb:.2f} MB) | torch_loaded={sys.modules.get('torch') is not None}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
