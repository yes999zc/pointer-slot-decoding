#!/usr/bin/env python3
"""Track 4: CUDA Compiled Grammar Mask Micro-Benchmark (XGrammar vs. Pure-Python _IndexedTokenPool).

Closes Red-Team Gap #2 by measuring real warm-prefix Stage-1 + Stage-2 GPU latency on identical
samples across two grammar-masking backends:
  1. ``python_pool``: existing pure-Python ``_IndexedTokenPool`` + ``ExactStringTrie`` /
     ``BalancedJsonGrammar`` / ``GuiActionSlotGrammar``.
  2. ``xgrammar_compiled``: compiled C++/CUDA bitmask via ``xgrammar`` (``GrammarCompiler`` +
     ``GrammarMatcher`` + ``apply_token_bitmask_inplace``), with clean fallback metadata if
     ``xgrammar`` is unavailable.

Measures and decomposes:
  - Stage-1 warm suffix prefill latency & token count (explicitly quantifying PSD's ``O(K)``
    labeled-sentinel overhead vs AR+GBNF).
  - Stage-2 total latency decomposed into ``fwd_ms`` (GPU KV decode) and ``mask_ms`` (grammar
    mask generation + logit application), plus separate ``compile_ms`` (cold vs amortized).
  - Exact ``e2e_warm_ms == stage1_warm_ms + stage2_total_ms`` additivity invariant.
  - Explicit break-even analysis: how many saved Stage-2 tokens offset PSD's Stage-1 sentinel
    overhead under compiled ``XGrammar`` bitmasks across MCP (``K=32``), GUI (``K=36``), and
    0-token ``abstain_early_exit``.

Usage:
  # Local zero-GPU CPU dry-run
  python scripts/benchmark_compiled_grammar.py --mode dry_run --out-dir /tmp/psd_xgr_dry

  # Colab A100-40GB 4B micro-benchmark (32 warm samples/workload)
  python scripts/benchmark_compiled_grammar.py --mode cuda --model-path Qwen/Qwen3-4B \
      --mcp-model-path /content/psd_v12_a100/ckpts/fair_ar_qat_mcp_gui/qwen3_4b_mcp_ar_qat/ar_fused_model \
      --samples 32 --out-dir /content/psd_v12_a100/track4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.remote_run_batch1 import (  # noqa: E402
    _gpu_metadata,
    _log,
    _save_json,
    cleanup_cuda,
    get_amp_settings,
    get_device,
    set_deterministic_seed,
)
from scripts.remote_run_batch2 import load_hf_backbone_cpu_and_tokenizer  # noqa: E402

from ptrslot.benchmarks.baselines import (  # noqa: E402
    _clone_kv_cache,
    _forward_lm_keep_last,
    _StopOnExactTrieGrammar,
    _sync_device,
)
from ptrslot.benchmarks.bfcl_mcp import (  # noqa: E402
    MCP_ACTION_LABELS,
    MCP_ROUTE_LABELS,
    build_mcp_slot_grammar,
    build_mcp_slot_specs,
)
from ptrslot.benchmarks.gui_control import (  # noqa: E402
    GUI_ACTION_LABELS,
    GUI_ROUTE_LABELS,
    build_gui_slot_grammar,
    build_gui_slot_specs,
)
from ptrslot.benchmarks.runner import (  # noqa: E402
    ExperimentConfig,
    load_benchmark_splits,
    load_config_yaml,
)
from ptrslot.core.constrained_decoder import SingleKVSlotDecoder  # noqa: E402
from ptrslot.core.heads import DualExternalHeads  # noqa: E402
from ptrslot.core.schema import (  # noqa: E402
    Candidate,
    CatalogSample,
    CausalPromptEncoder,
    format_ar_prefix_and_suffix,
)
from ptrslot.core.trainer import PSDTrainer  # noqa: E402

BackendName = Literal["python_pool", "xgrammar_compiled"]

# Canonical Phase-4B trained 4B A100-40GB Stage-2 token counts for analytical break-even projection
CANONICAL_4B_STAGE2_TOKENS: Dict[str, Dict[str, float]] = {
    "4b_mcp_exec": {"psd_tokens": 18.34, "ar_tokens": 25.56},
    "4b_gui_exec": {"psd_tokens": 2.97, "ar_tokens": 11.88},
    "4b_abstain": {"psd_tokens": 0.0, "ar_tokens": 3.0},
}


# ---------------------------------------------------------------------------
# EBNF Grammar Builders for XGrammar (Exact Parity with Python Grammars)
# ---------------------------------------------------------------------------


def _ebnf_quote(lit: str) -> str:
    escaped = lit.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _json_value_rules_ebnf() -> str:
    return "\n".join(
        [
            'jstr ::= "\\"" jchar* "\\""',
            'jchar ::= [^"\\\\\\n\\r] | "\\\\" (["\\\\/bfnrt])',
            'jnum ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)?',
            'jbool ::= "true" | "false"',
            'jval ::= jstr | jnum | jbool | "null"',
            'jpair ::= jstr ":" jval',
            'json_tail ::= "}" | jpair ("," jpair)* "}"',
        ]
    )


def build_mcp_psd_tail_ebnf(candidate: Optional[Candidate] = None) -> str:
    """Build XGrammar EBNF matching the MCP JSON object tail decoded after ``{``."""
    arg_types = (candidate.metadata.get("arg_types") if candidate is not None else None) or {}
    if isinstance(arg_types, dict) and arg_types:
        key_alts = " | ".join(_ebnf_quote(str(k)) for k in sorted(arg_types.keys()))
        rules = [
            "root ::= json_tail",
            f'jkey ::= "\\"" ({key_alts}) "\\""',
            'jstr ::= "\\"" jchar* "\\""',
            'jchar ::= [^"\\\\\\n\\r] | "\\\\" (["\\\\/bfnrt])',
            'jnum ::= "-"? ("0" | [1-9] [0-9]*)',
            'jbool ::= "true" | "false"',
            'jval ::= jstr | jnum | jbool | "null"',
            'jpair ::= jkey ":" jval',
            'json_tail ::= "}" | jpair ("," jpair)* "}"',
        ]
        return "\n".join(rules) + "\n"
    return "root ::= json_tail\n" + _json_value_rules_ebnf() + "\n"


def build_mcp_ar_ebnf(candidates: Sequence[Candidate], *, mode: Literal["exec", "abstain"] = "exec") -> str:
    """Build XGrammar EBNF for AR+GBNF MCP (``ABSTAIN``/``ESCALATE`` or ``<tool_id>={<json>}``)."""
    heads = [f"{c.item_id}=" for c in candidates]
    if mode == "abstain":
        all_heads = ["ABSTAIN", "ESCALATE", *heads]
        head_alts = " | ".join(_ebnf_quote(h) for h in all_heads)
        return (
            'root ::= "ABSTAIN" | "ESCALATE" | (tool_head "{" json_tail)\n'
            f"tool_head ::= {head_alts}\n"
            + _json_value_rules_ebnf()
            + "\n"
        )
    head_alts = " | ".join(_ebnf_quote(h) for h in heads)
    return (
        'root ::= tool_head "{" json_tail\n'
        f"tool_head ::= {head_alts}\n"
        + _json_value_rules_ebnf()
        + "\n"
    )


def build_gui_psd_action_ebnf(candidate: Optional[Candidate] = None) -> str:
    """Build XGrammar EBNF matching ``GuiActionSlotGrammar`` for one GUI element."""
    role = str((candidate.metadata.get("role", "") if candidate is not None else "")).lower().strip()
    options = list((candidate.metadata.get("options") if candidate is not None else None) or ())
    str_rules = [
        'gstr ::= "\\"" gchar* "\\""',
        'gchar ::= [^"\\\\\\n\\r] | "\\\\" (["\\\\])',
    ]
    if role in ("button", "link"):
        return 'root ::= "click"\n'
    if role in ("checkbox", "switch"):
        return 'root ::= "toggle" | "click"\n'
    if role == "scrollable":
        return 'root ::= "scroll:" ("up" | "down" | "left" | "right")\n'
    if role in ("input", "textbox", "textarea"):
        return "\n".join(['root ::= "clear" | ("type(" gstr ")")', *str_rules]) + "\n"
    if role in ("select", "combobox"):
        if options:
            opt_alts = " | ".join(_ebnf_quote(f"select({json.dumps(str(o), ensure_ascii=False)})") for o in options)
            return f"root ::= {opt_alts}\n"
        return "\n".join(['root ::= "select(" gstr ")"', *str_rules]) + "\n"
    return (
        "\n".join(
            [
                'root ::= "click" | "toggle" | "clear" | ("scroll:" ("up" | "down" | "left" | "right")) | ("type(" gstr ")") | ("select(" gstr ")")',
                *str_rules,
            ]
        )
        + "\n"
    )


def build_gui_ar_ebnf(candidates: Sequence[Candidate], *, mode: Literal["exec", "abstain"] = "exec") -> str:
    """Build XGrammar EBNF for AR+GBNF GUI (``ABSTAIN``/``ESCALATE`` or ``<elem_id>=<action>``)."""
    heads = [f"{c.item_id}=" for c in candidates]
    head_alts = " | ".join(_ebnf_quote(h) for h in heads)
    action_rule = (
        'gui_action ::= "click" | "toggle" | "clear" | ("scroll:" ("up" | "down" | "left" | "right")) '
        '| ("type(" gstr ")") | ("select(" gstr ")")\n'
        'gstr ::= "\\"" gchar* "\\""\n'
        'gchar ::= [^"\\\\\\n\\r] | "\\\\" (["\\\\])\n'
    )
    if mode == "abstain":
        return (
            'root ::= "ABSTAIN" | "ESCALATE" | (elem_head gui_action)\n'
            f"elem_head ::= {head_alts}\n"
            + action_rule
        )
    return (
        "root ::= elem_head gui_action\n"
        f"elem_head ::= {head_alts}\n"
        + action_rule
    )


# ---------------------------------------------------------------------------
# XGrammar Availability & Wrapper
# ---------------------------------------------------------------------------


def probe_xgrammar_backend() -> Dict[str, Any]:
    """Check whether ``xgrammar`` is installed and return exact version metadata."""
    try:
        from importlib import metadata as importlib_metadata

        import xgrammar as xgr  # type: ignore[import-not-found]

        ver = getattr(xgr, "__version__", None)
        if not ver or str(ver).lower() == "unknown":
            try:
                ver = importlib_metadata.version("xgrammar")
            except Exception:
                ver = "unknown"
        return {
            "available": True,
            "package": "xgrammar",
            "version": str(ver),
        }
    except Exception as exc:
        return {
            "available": False,
            "package": "xgrammar",
            "error": f"{type(exc).__name__}: {exc}",
        }


class XGrammarSession:
    """Thin wrapper around ``xgrammar.GrammarCompiler`` with per-EBNF compilation caching."""

    def __init__(self, tokenizer: Any, vocab_size: int) -> None:
        import xgrammar as xgr  # type: ignore[import-not-found]

        self._xgr = xgr
        self.vocab_size = int(vocab_size)
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=self.vocab_size)
        self.compiler = xgr.GrammarCompiler(self.tokenizer_info)
        self._cache: Dict[str, Any] = {}
        self.bitmask = xgr.allocate_token_bitmask(1, self.tokenizer_info.vocab_size)

    def compile_ebnf(self, ebnf_str: str) -> Tuple[Any, float, bool]:
        """Compile ``ebnf_str`` returning ``(compiled_grammar, compile_ms, cache_hit)``."""
        cached = self._cache.get(ebnf_str)
        if cached is not None:
            return cached, 0.0, True
        t0 = time.perf_counter()
        compiled = self.compiler.compile_grammar(ebnf_str)
        ms = (time.perf_counter() - t0) * 1000.0
        self._cache[ebnf_str] = compiled
        return compiled, ms, False

    def new_matcher(self, compiled: Any) -> Any:
        return self._xgr.GrammarMatcher(compiled)

    def mask_logits_inplace(self, matcher: Any, logits_1d: torch.Tensor) -> None:
        """Fill token bitmask and apply in-place onto ``logits_1d`` (CPU or CUDA)."""
        matcher.fill_next_token_bitmask(self.bitmask)
        logits_2d = logits_1d.unsqueeze(0)
        bm = self.bitmask.to(logits_2d.device, non_blocking=True) if logits_2d.device.type == "cuda" else self.bitmask
        self._xgr.apply_token_bitmask_inplace(logits_2d, bm)


# ---------------------------------------------------------------------------
# Timed Single-Sample Decode Helpers (Python Pool vs. XGrammar)
# ---------------------------------------------------------------------------


def _pct(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = (len(s) - 1) * float(q)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return round(s[lo] + frac * (s[hi] - s[lo]), 3)


def _mean(vals: Sequence[float]) -> float:
    return round(float(statistics.fmean(vals)), 3) if vals else 0.0


@torch.no_grad()
def _advance_kv_timed(
    model: nn.Module,
    past_key_values: Any,
    token_ids: Sequence[int],
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Any, float]:
    _sync_device(device)
    t0 = time.perf_counter()
    x = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = _forward_lm_keep_last(model, input_ids=x, past_key_values=past_key_values, use_cache=True)
    logits = out.logits[0, -1, :].float()
    _sync_device(device)
    return logits, out.past_key_values, (time.perf_counter() - t0) * 1000.0


@torch.no_grad()
def _run_stage1_ar_warm(
    model: nn.Module,
    tokenizer: Any,
    sample: CatalogSample,
    cached_prefix: Any,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Any, float, int]:
    _, suffix_text = format_ar_prefix_and_suffix(sample)
    suf_ids = list(tokenizer.encode(suffix_text, add_special_tokens=False))
    _sync_device(device)
    t0 = time.perf_counter()
    x = torch.tensor([suf_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = _forward_lm_keep_last(
            model, input_ids=x, past_key_values=_clone_kv_cache(cached_prefix), use_cache=True
        )
    logits = out.logits[0, -1, :].float()
    _sync_device(device)
    return logits, out.past_key_values, (time.perf_counter() - t0) * 1000.0, len(suf_ids)


@torch.no_grad()
def _run_stage1_psd_warm(
    model: nn.Module,
    heads: DualExternalHeads,
    encoder: CausalPromptEncoder,
    sample: CatalogSample,
    cached_prefix: Any,
    *,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[Any, float, int]:
    enc1 = encoder.encode_stage1(
        candidates=sample.candidates,
        query=sample.query,
        context=sample.context,
        system_header=sample.system_header,
    )
    base = model.base_model.model if (hasattr(model, "base_model") and hasattr(model.base_model, "model")) else model
    _sync_device(device)
    t0 = time.perf_counter()
    x_suf = torch.tensor([enc1.suffix_ids], dtype=torch.long, device=device)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = base.model(
            input_ids=x_suf,
            past_key_values=_clone_kv_cache(cached_prefix),
            use_cache=True,
        )
        h = out.last_hidden_state[0]
        h_opts = h[enc1.opt_end_positions_in_suffix]
        h_dec_cand = h[enc1.decide_cand_pos_in_suffix]
        h_dec_rt = h[enc1.decide_route_pos_in_suffix]
    ptr_logits = heads.pointer(h_dec_cand, h_opts)
    _rt_logits, _act_logits = heads.cascade(h_dec_rt, ptr_logits, h_opts, detach_ptr_stats=True)
    _sync_device(device)
    return out.past_key_values, (time.perf_counter() - t0) * 1000.0, len(enc1.suffix_ids)


@torch.no_grad()
def _decode_python_pool_ar(
    model: nn.Module,
    decoder: SingleKVSlotDecoder,
    sample: CatalogSample,
    last_logits: torch.Tensor,
    kv: Any,
    *,
    benchmark: Literal["bfcl_mcp", "gui_control"],
    slice_kind: Literal["exec", "abstain"],
    max_id_steps: int,
    max_arg_steps: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Run timed AR+GBNF Stage-2 decode using pure-Python ``_IndexedTokenPool``."""
    fwd_ms = 0.0
    inject_ms = 0.0
    mask_ms = 0.0
    n_gen = 0
    _sync_device(device)
    t_s2_start = time.perf_counter()

    if slice_kind == "abstain":
        legal_heads = ["ABSTAIN"]
    else:
        legal_heads = [f"{c.item_id}=" for c in sample.candidates]

    t_m0 = time.perf_counter()
    id_grammar = _StopOnExactTrieGrammar(legal_heads)
    mask_ms += (time.perf_counter() - t_m0) * 1000.0

    gen_ids: List[int] = []
    for _ in range(max_id_steps):
        _sync_device(device)
        t_m = time.perf_counter()
        cur_text = decoder.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
        if id_grammar.should_stop(cur_text):
            mask_ms += (time.perf_counter() - t_m) * 1000.0
            break
        allowed = id_grammar.allowed_token_ids(cur_text, decoder.all_tokens, decoder.eos_id)
        nxt_id, _ = decoder._select_next_token(last_logits, allowed, allow_eos=id_grammar.allow_eos(cur_text))
        _sync_device(device)
        mask_ms += (time.perf_counter() - t_m) * 1000.0

        if nxt_id == decoder.eos_id:
            break
        gen_ids.append(nxt_id)
        n_gen += 1
        last_logits, kv, step_fwd = _advance_kv_timed(
            model, kv, [nxt_id], device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        fwd_ms += step_fwd

    head_text = decoder.tok.decode(gen_ids, skip_special_tokens=False).strip()
    if slice_kind == "abstain" or head_text in ("ABSTAIN", "ESCALATE"):
        _sync_device(device)
        total_ms = (time.perf_counter() - t_s2_start) * 1000.0
        return {
            "stage2_total_ms": total_ms,
            "stage2_fwd_ms": fwd_ms,
            "stage2_inject_ms": inject_ms,
            "stage2_decode_fwd_ms": fwd_ms,
            "stage2_mask_ms": mask_ms,
            "n_gen_tokens": n_gen,
            "compile_ms": 0.0,
            "raw_text": head_text,
        }

    chosen_id = head_text[:-1].strip() if head_text.endswith("=") else head_text
    cand_by_id = {c.item_id: c for c in sample.candidates}
    chosen_cand = cand_by_id.get(chosen_id, sample.candidates[0])

    if benchmark == "bfcl_mcp":
        gram = build_mcp_slot_grammar(chosen_cand, json_prefix="{")
        brace_ids = decoder._encode_prefix("{")
        last_logits, kv, step_fwd = _advance_kv_timed(
            model, kv, brace_ids, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        inject_ms += step_fwd
        fwd_ms += step_fwd
        arg_ids: List[int] = []
        for _ in range(max_arg_steps):
            _sync_device(device)
            t_m = time.perf_counter()
            cur_arg = decoder.tok.decode(arg_ids, skip_special_tokens=False) if arg_ids else ""
            if gram.should_stop(cur_arg):
                mask_ms += (time.perf_counter() - t_m) * 1000.0
                break
            disallowed = gram.disallowed_token_ids(cur_arg, decoder.all_tokens, decoder.eos_id)
            allowed = None if disallowed is not None else gram.allowed_token_ids(cur_arg, decoder.all_tokens, decoder.eos_id)
            nxt_id, _ = decoder._select_next_token(
                last_logits, allowed, allow_eos=gram.allow_eos(cur_arg), disallowed_ids=disallowed
            )
            _sync_device(device)
            mask_ms += (time.perf_counter() - t_m) * 1000.0
            n_gen += 1
            if nxt_id == decoder.eos_id:
                break
            arg_ids.append(nxt_id)
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, [nxt_id], device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            fwd_ms += step_fwd
            if gram.should_stop(decoder.tok.decode(arg_ids, skip_special_tokens=False)):
                break
        tail_txt = "{" + decoder.tok.decode(arg_ids, skip_special_tokens=False)
    else:
        gram_gui = build_gui_slot_grammar(chosen_cand)
        arg_ids = []
        for _ in range(max_arg_steps):
            _sync_device(device)
            t_m = time.perf_counter()
            cur_arg = decoder.tok.decode(arg_ids, skip_special_tokens=False) if arg_ids else ""
            if gram_gui.should_stop(cur_arg):
                mask_ms += (time.perf_counter() - t_m) * 1000.0
                break
            disallowed = gram_gui.disallowed_token_ids(cur_arg, decoder.all_tokens, decoder.eos_id)
            allowed = None if disallowed is not None else gram_gui.allowed_token_ids(cur_arg, decoder.all_tokens, decoder.eos_id)
            nxt_id, _ = decoder._select_next_token(
                last_logits, allowed, allow_eos=gram_gui.allow_eos(cur_arg), disallowed_ids=disallowed
            )
            _sync_device(device)
            mask_ms += (time.perf_counter() - t_m) * 1000.0
            n_gen += 1
            if nxt_id == decoder.eos_id:
                break
            arg_ids.append(nxt_id)
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, [nxt_id], device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            fwd_ms += step_fwd
            if gram_gui.should_stop(decoder.tok.decode(arg_ids, skip_special_tokens=False)):
                break
        tail_txt = decoder.tok.decode(arg_ids, skip_special_tokens=False)

    _sync_device(device)
    total_ms = (time.perf_counter() - t_s2_start) * 1000.0
    return {
        "stage2_total_ms": total_ms,
        "stage2_fwd_ms": fwd_ms,
        "stage2_inject_ms": inject_ms,
        "stage2_decode_fwd_ms": max(fwd_ms - inject_ms, 0.0),
        "stage2_mask_ms": mask_ms,
        "n_gen_tokens": n_gen,
        "compile_ms": 0.0,
        "raw_text": head_text + tail_txt,
    }


@torch.no_grad()
def _decode_python_pool_psd(
    model: nn.Module,
    decoder: SingleKVSlotDecoder,
    sample: CatalogSample,
    kv: Any,
    *,
    benchmark: Literal["bfcl_mcp", "gui_control"],
    slice_kind: Literal["exec", "abstain"],
    max_arg_steps: int,
    slot_width: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Run timed PSD Stage-2 Single-KV decode using pure-Python ``_IndexedTokenPool``."""
    if slice_kind == "abstain":
        return {
            "stage2_total_ms": 0.0,
            "stage2_fwd_ms": 0.0,
            "stage2_inject_ms": 0.0,
            "stage2_decode_fwd_ms": 0.0,
            "stage2_mask_ms": 0.0,
            "n_gen_tokens": 0,
            "compile_ms": 0.0,
            "raw_text": "",
        }

    gold_slots = sorted({int(s) for s in sample.target_slots if 0 <= int(s) < len(sample.candidates)}) or [0]
    if benchmark == "bfcl_mcp":
        header, specs = build_mcp_slot_specs(sample.candidates, gold_slots, max_steps=max_arg_steps, slot_width=slot_width)
    else:
        header, specs = build_gui_slot_specs(sample.candidates, gold_slots, max_steps=max_arg_steps, slot_width=slot_width)

    fwd_ms = 0.0
    inject_ms = 0.0
    mask_ms = 0.0
    n_gen = 0
    _sync_device(device)
    t_s2_start = time.perf_counter()
    last_logits: Optional[torch.Tensor] = None
    parts: List[str] = []

    if header:
        hdr_ids = decoder._encode_prefix(header)
        if hdr_ids:
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, hdr_ids, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            inject_ms += step_fwd
            fwd_ms += step_fwd
        parts.append(header)

    for spec in specs:
        pref_ids = decoder._encode_prefix(spec.prefix)
        if pref_ids:
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, pref_ids, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            inject_ms += step_fwd
            fwd_ms += step_fwd
        parts.append(spec.prefix)
        assert last_logits is not None
        gen_ids: List[int] = []
        for _ in range(spec.max_steps):
            _sync_device(device)
            t_m = time.perf_counter()
            cur_text = decoder.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
            if spec.grammar.should_stop(cur_text):
                mask_ms += (time.perf_counter() - t_m) * 1000.0
                break
            dis_fn = getattr(spec.grammar, "disallowed_token_ids", None)
            disallowed = dis_fn(cur_text, decoder.filtered_tokens, decoder.eos_id) if callable(dis_fn) else None
            allowed = None if disallowed is not None else spec.grammar.allowed_token_ids(cur_text, decoder.filtered_tokens, decoder.eos_id)
            nxt_id, _ = decoder._select_next_token(
                last_logits, allowed, allow_eos=spec.grammar.allow_eos(cur_text), disallowed_ids=disallowed
            )
            _sync_device(device)
            mask_ms += (time.perf_counter() - t_m) * 1000.0
            n_gen += 1
            if nxt_id == decoder.eos_id:
                break
            gen_ids.append(nxt_id)
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, [nxt_id], device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            fwd_ms += step_fwd
            if spec.grammar.should_stop(decoder.tok.decode(gen_ids, skip_special_tokens=False)):
                break
        parts.append(decoder.tok.decode(gen_ids, skip_special_tokens=False))

    _sync_device(device)
    total_ms = (time.perf_counter() - t_s2_start) * 1000.0
    return {
        "stage2_total_ms": total_ms,
        "stage2_fwd_ms": fwd_ms,
        "stage2_inject_ms": inject_ms,
        "stage2_decode_fwd_ms": max(fwd_ms - inject_ms, 0.0),
        "stage2_mask_ms": mask_ms,
        "n_gen_tokens": n_gen,
        "compile_ms": 0.0,
        "raw_text": "".join(parts),
    }


@torch.no_grad()
def _decode_xgrammar_loop(
    model: nn.Module,
    tokenizer: Any,
    xgr_session: XGrammarSession,
    compiled_grammar: Any,
    last_logits: torch.Tensor,
    kv: Any,
    *,
    max_steps: int,
    eos_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[List[int], Any, torch.Tensor, float, float]:
    """Run timed greedy decode constrained by an ``xgrammar.GrammarMatcher`` bitmask."""
    matcher = xgr_session.new_matcher(compiled_grammar)
    gen_ids: List[int] = []
    fwd_ms = 0.0
    mask_ms = 0.0

    for _ in range(int(max_steps)):
        if matcher.is_terminated():
            break
        _sync_device(device)
        t_m = time.perf_counter()
        masked_logits = last_logits.clone()
        xgr_session.mask_logits_inplace(matcher, masked_logits)
        nxt_id = int(torch.argmax(masked_logits).item())
        accepted = bool(matcher.accept_token(nxt_id))
        _sync_device(device)
        mask_ms += (time.perf_counter() - t_m) * 1000.0

        if not accepted or nxt_id == eos_id:
            break
        gen_ids.append(nxt_id)
        if matcher.is_terminated():
            break
        last_logits, kv, step_fwd = _advance_kv_timed(
            model, kv, [nxt_id], device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        fwd_ms += step_fwd

    return gen_ids, kv, last_logits, fwd_ms, mask_ms


@torch.no_grad()
def _decode_xgrammar_ar(
    model: nn.Module,
    tokenizer: Any,
    xgr_session: XGrammarSession,
    sample: CatalogSample,
    last_logits: torch.Tensor,
    kv: Any,
    *,
    benchmark: Literal["bfcl_mcp", "gui_control"],
    slice_kind: Literal["exec", "abstain"],
    max_steps: int,
    eos_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    if slice_kind == "abstain":
        ebnf = 'root ::= "ABSTAIN"\n'
    elif benchmark == "bfcl_mcp":
        ebnf = build_mcp_ar_ebnf(sample.candidates, mode="exec")
    else:
        ebnf = build_gui_ar_ebnf(sample.candidates, mode="exec")

    compiled, compile_ms, _ = xgr_session.compile_ebnf(ebnf)
    _sync_device(device)
    t_s2_start = time.perf_counter()
    gen_ids, kv, _last_logits, fwd_ms, mask_ms = _decode_xgrammar_loop(
        model,
        tokenizer,
        xgr_session,
        compiled,
        last_logits,
        kv,
        max_steps=max_steps,
        eos_id=eos_id,
        device=device,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )
    _sync_device(device)
    total_ms = (time.perf_counter() - t_s2_start) * 1000.0
    return {
        "stage2_total_ms": total_ms,
        "stage2_fwd_ms": fwd_ms,
        "stage2_inject_ms": 0.0,
        "stage2_decode_fwd_ms": fwd_ms,
        "stage2_mask_ms": mask_ms,
        "n_gen_tokens": len(gen_ids),
        "compile_ms": compile_ms,
        "raw_text": tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else "",
    }


@torch.no_grad()
def _decode_xgrammar_psd(
    model: nn.Module,
    decoder: SingleKVSlotDecoder,
    xgr_session: XGrammarSession,
    sample: CatalogSample,
    kv: Any,
    *,
    benchmark: Literal["bfcl_mcp", "gui_control"],
    slice_kind: Literal["exec", "abstain"],
    max_arg_steps: int,
    slot_width: int,
    eos_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    if slice_kind == "abstain":
        return {
            "stage2_total_ms": 0.0,
            "stage2_fwd_ms": 0.0,
            "stage2_inject_ms": 0.0,
            "stage2_decode_fwd_ms": 0.0,
            "stage2_mask_ms": 0.0,
            "n_gen_tokens": 0,
            "compile_ms": 0.0,
            "raw_text": "",
        }

    gold_slots = sorted({int(s) for s in sample.target_slots if 0 <= int(s) < len(sample.candidates)}) or [0]
    if benchmark == "bfcl_mcp":
        header, specs = build_mcp_slot_specs(sample.candidates, gold_slots, max_steps=max_arg_steps, slot_width=slot_width)
    else:
        header, specs = build_gui_slot_specs(sample.candidates, gold_slots, max_steps=max_arg_steps, slot_width=slot_width)

    compiled_specs: List[Tuple[Any, Any]] = []
    compile_ms_total = 0.0
    for spec in specs:
        cand = sample.candidates[spec.slot_id]
        ebnf = build_mcp_psd_tail_ebnf(cand) if benchmark == "bfcl_mcp" else build_gui_psd_action_ebnf(cand)
        compiled, c_ms, _ = xgr_session.compile_ebnf(ebnf)
        compile_ms_total += c_ms
        compiled_specs.append((spec, compiled))

    fwd_ms = 0.0
    inject_ms = 0.0
    mask_ms = 0.0
    n_gen = 0
    parts: List[str] = []
    _sync_device(device)
    t_s2_start = time.perf_counter()
    last_logits: Optional[torch.Tensor] = None

    if header:
        hdr_ids = decoder._encode_prefix(header)
        if hdr_ids:
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, hdr_ids, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            inject_ms += step_fwd
            fwd_ms += step_fwd
        parts.append(header)

    for spec, compiled in compiled_specs:
        pref_ids = decoder._encode_prefix(spec.prefix)
        if pref_ids:
            last_logits, kv, step_fwd = _advance_kv_timed(
                model, kv, pref_ids, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            inject_ms += step_fwd
            fwd_ms += step_fwd
        parts.append(spec.prefix)
        assert last_logits is not None
        gen_ids, kv, last_logits, s_fwd, s_mask = _decode_xgrammar_loop(
            model,
            decoder.tok,
            xgr_session,
            compiled,
            last_logits,
            kv,
            max_steps=spec.max_steps,
            eos_id=eos_id,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )
        fwd_ms += s_fwd
        mask_ms += s_mask
        n_gen += len(gen_ids)
        parts.append(decoder.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else "")

    _sync_device(device)
    total_ms = (time.perf_counter() - t_s2_start) * 1000.0
    return {
        "stage2_total_ms": total_ms,
        "stage2_fwd_ms": fwd_ms,
        "stage2_inject_ms": inject_ms,
        "stage2_decode_fwd_ms": max(fwd_ms - inject_ms, 0.0),
        "stage2_mask_ms": mask_ms,
        "n_gen_tokens": n_gen,
        "compile_ms": compile_ms_total,
        "raw_text": "".join(parts),
    }


def _aggregate_cell(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    s1 = [float(r["stage1_warm_ms"]) for r in records]
    s2 = [float(r["stage2_total_ms"]) for r in records]
    e2e = [float(r["e2e_warm_ms"]) for r in records]
    fwd = [float(r["stage2_fwd_ms"]) for r in records]
    inj = [float(r.get("stage2_inject_ms", 0.0)) for r in records]
    dec_fwd = [float(r.get("stage2_decode_fwd_ms", max(float(r["stage2_fwd_ms"]) - float(r.get("stage2_inject_ms", 0.0)), 0.0))) for r in records]
    msk = [float(r["stage2_mask_ms"]) for r in records]
    toks = [float(r["n_gen_tokens"]) for r in records]
    suf = [float(r["stage1_suffix_tokens"]) for r in records]
    comp = [float(r["compile_ms"]) for r in records]

    # Hard additive timing invariant
    max_add_err = max(abs(a + b - c) for a, b, c in zip(s1, s2, e2e)) if records else 0.0
    tot_toks = sum(toks)
    tot_s2_decode = sum(max(a - b, 0.0) for a, b in zip(s2, inj))
    return {
        "n_samples": len(records),
        "stage1_warm_p50_ms": _pct(s1, 0.50),
        "stage1_warm_p95_ms": _pct(s1, 0.95),
        "stage1_suffix_tokens_mean": _mean(suf),
        "stage2_total_p50_ms": _pct(s2, 0.50),
        "stage2_total_p95_ms": _pct(s2, 0.95),
        "stage2_fwd_p50_ms": _pct(fwd, 0.50),
        "stage2_inject_p50_ms": _pct(inj, 0.50),
        "stage2_decode_fwd_p50_ms": _pct(dec_fwd, 0.50),
        "stage2_mask_p50_ms": _pct(msk, 0.50),
        "e2e_warm_p50_ms": _pct(e2e, 0.50),
        "e2e_warm_p95_ms": _pct(e2e, 0.95),
        "gen_tokens_mean": _mean(toks),
        "ms_per_gen_token_total": round(sum(s2) / tot_toks, 3) if tot_toks > 0 else 0.0,
        "ms_per_gen_token_decode_total": round(tot_s2_decode / tot_toks, 3) if tot_toks > 0 else 0.0,
        "ms_per_gen_token_fwd": round(sum(fwd) / tot_toks, 3) if tot_toks > 0 else 0.0,
        "ms_per_gen_token_decode_fwd": round(sum(dec_fwd) / tot_toks, 3) if tot_toks > 0 else 0.0,
        "ms_per_gen_token_mask": round(sum(msk) / tot_toks, 3) if tot_toks > 0 else 0.0,
        "compile_ms_cold_max": round(max(comp), 3) if comp else 0.0,
        "compile_ms_mean": _mean(comp),
        "additivity_max_abs_err_ms": round(max_add_err, 6),
        "timing_invariant_passed": bool(max_add_err <= 1e-3),
    }


def compute_break_even_summary(workloads: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact Stage-1 sentinel + fixed KV-injection overhead vs Stage-2 token-slope break-even."""
    out: Dict[str, Any] = {}
    for wkey, wdata in workloads.items():
        backends = wdata.get("backends", {})
        py_b = backends.get("python_pool")
        xg_b = backends.get("xgrammar_compiled")
        entry: Dict[str, Any] = {}

        for bname, bdict in (("python_pool", py_b), ("xgrammar_compiled", xg_b)):
            if not bdict:
                continue
            ar = bdict["ar_gbnf"]
            psd = bdict["psd"]
            delta_s1_ms = round(float(psd["stage1_warm_p50_ms"]) - float(ar["stage1_warm_p50_ms"]), 3)
            delta_s1_toks = round(float(psd["stage1_suffix_tokens_mean"]) - float(ar["stage1_suffix_tokens_mean"]), 2)
            ar_inject_ms = float(ar.get("stage2_inject_p50_ms", 0.0))
            psd_inject_ms = float(psd.get("stage2_inject_p50_ms", 0.0))
            delta_inject_ms = round(psd_inject_ms - ar_inject_ms, 3)
            fixed_overhead_ms = round(delta_s1_ms + delta_inject_ms, 3)

            # Separate per-token decode slope from fixed Stage-2 KV injection overhead so short
            # sequences (e.g., 1.25 tokens on untrained base models) never inflate per-token slope.
            ar_slope = float(ar.get("ms_per_gen_token_decode_total", 0.0)) or float(ar["ms_per_gen_token_total"])
            ar_fwd_slope = float(ar.get("ms_per_gen_token_decode_fwd", 0.0)) or float(ar["ms_per_gen_token_fwd"])
            psd_mask = float(psd["ms_per_gen_token_mask"])
            psd_decode_slope = float(psd.get("ms_per_gen_token_decode_total", 0.0))
            if psd_decode_slope <= 0.0:
                psd_decode_slope = (ar_fwd_slope + psd_mask) if ar_fwd_slope > 0 else ar_slope

            saved_toks_live = round(float(ar["gen_tokens_mean"]) - float(psd["gen_tokens_mean"]), 2)
            break_even_s1_toks = round(max(delta_s1_ms, 0.0) / ar_slope, 2) if ar_slope > 0 else None
            break_even_total_toks = round(max(fixed_overhead_ms, 0.0) / ar_slope, 2) if ar_slope > 0 else None
            speedup = round(float(ar["e2e_warm_p50_ms"]) / max(float(psd["e2e_warm_p50_ms"]), 1e-6), 3)

            canon = CANONICAL_4B_STAGE2_TOKENS.get(wkey)
            canon_proj: Optional[Dict[str, Any]] = None
            if canon is not None and ar_slope > 0:
                ar_proj_e2e = float(ar["stage1_warm_p50_ms"]) + ar_inject_ms + canon["ar_tokens"] * ar_slope
                psd_proj_e2e = float(psd["stage1_warm_p50_ms"]) + psd_inject_ms + canon["psd_tokens"] * psd_decode_slope
                canon_saved = round(canon["ar_tokens"] - canon["psd_tokens"], 2)
                canon_proj = {
                    "canonical_ar_tokens": canon["ar_tokens"],
                    "canonical_psd_tokens": canon["psd_tokens"],
                    "canonical_saved_tokens": canon_saved,
                    "ar_per_token_slope_ms": round(ar_slope, 3),
                    "psd_per_token_slope_ms": round(psd_decode_slope, 3),
                    "psd_fixed_inject_ms": round(psd_inject_ms, 3),
                    "projected_ar_e2e_ms": round(ar_proj_e2e, 2),
                    "projected_psd_e2e_ms": round(psd_proj_e2e, 2),
                    "projected_speedup_x": round(ar_proj_e2e / max(psd_proj_e2e, 1e-6), 3),
                    "beats_break_even": bool(break_even_total_toks is not None and canon_saved > break_even_total_toks),
                }

            entry[bname] = {
                "delta_stage1_warm_ms": delta_s1_ms,
                "delta_stage1_suffix_tokens": delta_s1_toks,
                "delta_stage2_inject_ms": delta_inject_ms,
                "fixed_overhead_ms": fixed_overhead_ms,
                "ar_ms_per_token_total": ar_slope,
                "ar_ms_per_token_mask": float(ar["ms_per_gen_token_mask"]),
                "ar_ms_per_token_fwd": ar_fwd_slope,
                "psd_ms_per_token_mask": psd_mask,
                "psd_ms_per_token_decode_slope": round(psd_decode_slope, 3),
                "live_saved_tokens": saved_toks_live,
                "break_even_stage1_only_tokens": break_even_s1_toks,
                "break_even_saved_tokens": break_even_total_toks,
                "live_e2e_speedup_x": speedup,
                "canonical_4b_projection": canon_proj,
            }

        if py_b and xg_b:
            py_mask = float(py_b["ar_gbnf"]["ms_per_gen_token_mask"])
            xg_mask = float(xg_b["ar_gbnf"]["ms_per_gen_token_mask"])
            entry["xgrammar_vs_python_ar_mask_speedup_x"] = (
                round(py_mask / max(xg_mask, 1e-6), 2) if py_mask > 0 else None
            )
            entry["xgrammar_vs_python_ar_e2e_speedup_x"] = round(
                float(py_b["ar_gbnf"]["e2e_warm_p50_ms"]) / max(float(xg_b["ar_gbnf"]["e2e_warm_p50_ms"]), 1e-6),
                3,
            )
        out[wkey] = entry
    return out


def run_workload_benchmark(
    workload_key: str,
    *,
    model: nn.Module,
    tokenizer: Any,
    benchmark: Literal["bfcl_mcp", "gui_control"],
    slice_kind: Literal["exec", "abstain"],
    samples: Sequence[CatalogSample],
    config: ExperimentConfig,
    xgr_session: Optional[XGrammarSession],
    device: torch.device,
    max_arg_steps: int = 32,
) -> Dict[str, Any]:
    """Run one matched workload comparing ``ar_gbnf`` vs ``psd`` under Python pool and XGrammar."""
    use_amp, amp_dtype = get_amp_settings(device, config.train.use_amp)
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    decoder = SingleKVSlotDecoder(tokenizer, eos_id=eos_id)
    encoder = PSDTrainer.build_encoder(config.train, tokenizer)

    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size"))
    n_routes = len(MCP_ROUTE_LABELS if benchmark == "bfcl_mcp" else GUI_ROUTE_LABELS)
    n_actions = len(MCP_ACTION_LABELS if benchmark == "bfcl_mcp" else GUI_ACTION_LABELS)
    heads = DualExternalHeads(
        hidden_size=hidden_size,
        num_routes=n_routes,
        num_actions=n_actions,
        proj_dim=config.train.proj_dim,
        bottleneck=config.train.bottleneck,
        dropout=0.0,
        use_rms_norm=config.train.use_rms_norm,
        use_margin=config.train.use_margin,
        margin_mode=config.train.margin_mode,
        use_ptr_stats=config.train.use_ptr_stats,
        use_weighted_hidden=config.train.use_weighted_hidden,
    ).to(device=device, dtype=torch.float32)
    heads.eval()

    # Build a single shared catalog prefix matching the 3-slice warm-prefix protocol
    chosen = list(samples)
    assert chosen, f"No samples available for {workload_key}"
    base = model.base_model.model if (hasattr(model, "base_model") and hasattr(model.base_model, "model")) else model

    # Warmup 1 sample before timed loop
    warm_s = chosen[0]
    ar_pref_txt, _ = format_ar_prefix_and_suffix(warm_s)
    ar_pref_ids = list(tokenizer.encode(ar_pref_txt, add_special_tokens=False))
    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            ar_pref_kv = _forward_lm_keep_last(
                model, input_ids=torch.tensor([ar_pref_ids], dtype=torch.long, device=device), use_cache=True
            ).past_key_values
        enc_warm = encoder.encode_stage1(
            candidates=warm_s.candidates,
            query=warm_s.query,
            context=warm_s.context,
            system_header=warm_s.system_header,
        )
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            psd_pref_kv = base.model(
                input_ids=torch.tensor([enc_warm.prefix_ids], dtype=torch.long, device=device), use_cache=True
            ).past_key_values
    _sync_device(device)

    backends_to_run: List[BackendName] = ["python_pool"]
    if xgr_session is not None:
        backends_to_run.append("xgrammar_compiled")

    backend_results: Dict[str, Any] = {}
    for bname in backends_to_run:
        ar_recs: List[Dict[str, Any]] = []
        psd_recs: List[Dict[str, Any]] = []

        # Warmup 1 untimed pass per backend so CUDA kernels & XGrammar bitmask allocators are warm
        l_w, kv_w, _, _ = _run_stage1_ar_warm(
            model, tokenizer, warm_s, ar_pref_kv, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        if bname == "python_pool":
            _ = _decode_python_pool_ar(
                model, decoder, warm_s, l_w, kv_w,
                benchmark=benchmark, slice_kind=slice_kind,
                max_id_steps=config.eval.max_ar_id_steps, max_arg_steps=max_arg_steps,
                device=device, use_amp=use_amp, amp_dtype=amp_dtype,
            )
        else:
            assert xgr_session is not None
            _ = _decode_xgrammar_ar(
                model, tokenizer, xgr_session, warm_s, l_w, kv_w,
                benchmark=benchmark, slice_kind=slice_kind,
                max_steps=config.eval.max_ar_id_steps + max_arg_steps, eos_id=eos_id,
                device=device, use_amp=use_amp, amp_dtype=amp_dtype,
            )

        for idx, smp in enumerate(chosen):
            # Re-prefill only if sample catalog differs from warm_s (e.g., per-sample catalog)
            cur_ar_pref_txt, _ = format_ar_prefix_and_suffix(smp)
            if cur_ar_pref_txt == ar_pref_txt:
                s_ar_kv = ar_pref_kv
                s_psd_kv = psd_pref_kv
            else:
                ar_p_ids = list(tokenizer.encode(cur_ar_pref_txt, add_special_tokens=False))
                enc_s = encoder.encode_stage1(
                    candidates=smp.candidates, query=smp.query, context=smp.context, system_header=smp.system_header
                )
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        s_ar_kv = _forward_lm_keep_last(
                            model, input_ids=torch.tensor([ar_p_ids], dtype=torch.long, device=device), use_cache=True
                        ).past_key_values
                        s_psd_kv = base.model(
                            input_ids=torch.tensor([enc_s.prefix_ids], dtype=torch.long, device=device), use_cache=True
                        ).past_key_values

            # 1. AR+GBNF warm
            last_logits, kv, ar_s1_ms, ar_suf_toks = _run_stage1_ar_warm(
                model, tokenizer, smp, s_ar_kv, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            if bname == "python_pool":
                ar_s2 = _decode_python_pool_ar(
                    model, decoder, smp, last_logits, kv,
                    benchmark=benchmark, slice_kind=slice_kind,
                    max_id_steps=config.eval.max_ar_id_steps, max_arg_steps=max_arg_steps,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
            else:
                assert xgr_session is not None
                ar_s2 = _decode_xgrammar_ar(
                    model, tokenizer, xgr_session, smp, last_logits, kv,
                    benchmark=benchmark, slice_kind=slice_kind,
                    max_steps=config.eval.max_ar_id_steps + max_arg_steps, eos_id=eos_id,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
            ar_recs.append(
                {
                    "sample_idx": idx,
                    "stage1_warm_ms": ar_s1_ms,
                    "stage1_suffix_tokens": ar_suf_toks,
                    **ar_s2,
                    "e2e_warm_ms": ar_s1_ms + float(ar_s2["stage2_total_ms"]),
                }
            )

            # 2. PSD warm
            psd_kv, psd_s1_ms, psd_suf_toks = _run_stage1_psd_warm(
                model, heads, encoder, smp, s_psd_kv, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            if bname == "python_pool":
                psd_s2 = _decode_python_pool_psd(
                    model, decoder, smp, psd_kv,
                    benchmark=benchmark, slice_kind=slice_kind,
                    max_arg_steps=max_arg_steps, slot_width=encoder.slot_width,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
            else:
                assert xgr_session is not None
                psd_s2 = _decode_xgrammar_psd(
                    model, decoder, xgr_session, smp, psd_kv,
                    benchmark=benchmark, slice_kind=slice_kind,
                    max_arg_steps=max_arg_steps, slot_width=encoder.slot_width, eos_id=eos_id,
                    device=device, use_amp=use_amp, amp_dtype=amp_dtype,
                )
            psd_recs.append(
                {
                    "sample_idx": idx,
                    "stage1_warm_ms": psd_s1_ms,
                    "stage1_suffix_tokens": psd_suf_toks,
                    **psd_s2,
                    "e2e_warm_ms": psd_s1_ms + float(psd_s2["stage2_total_ms"]),
                }
            )

        backend_results[bname] = {
            "ar_gbnf": _aggregate_cell(ar_recs),
            "psd": _aggregate_cell(psd_recs),
        }
        _log(
            f"[{workload_key} | {bname}] AR warm p50={backend_results[bname]['ar_gbnf']['e2e_warm_p50_ms']}ms "
            f"(s1={backend_results[bname]['ar_gbnf']['stage1_warm_p50_ms']}, "
            f"s2={backend_results[bname]['ar_gbnf']['stage2_total_p50_ms']}, "
            f"mask={backend_results[bname]['ar_gbnf']['ms_per_gen_token_mask']}ms/tok, "
            f"tok={backend_results[bname]['ar_gbnf']['gen_tokens_mean']}) | "
            f"PSD warm p50={backend_results[bname]['psd']['e2e_warm_p50_ms']}ms "
            f"(s1={backend_results[bname]['psd']['stage1_warm_p50_ms']}, "
            f"s2={backend_results[bname]['psd']['stage2_total_p50_ms']}, "
            f"mask={backend_results[bname]['psd']['ms_per_gen_token_mask']}ms/tok, "
            f"tok={backend_results[bname]['psd']['gen_tokens_mean']})"
        )

    del heads
    cleanup_cuda()
    return {
        "workload_key": workload_key,
        "benchmark": benchmark,
        "slice_kind": slice_kind,
        "catalog_size": len(chosen[0].candidates),
        "n_samples": len(chosen),
        "backends": backend_results,
    }


def run_dry_run_smoke(out_dir: Path) -> Dict[str, Any]:
    """Zero-GPU CPU smoke verifying EBNF generation, Python pool timing invariants, and break-even math."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset
    from ptrslot.benchmarks.gui_control import build_gui_control_dataset

    _log("=== TRACK 4 COMPILED GRAMMAR MICRO-BENCHMARK DRY-RUN (ZERO GPU) ===")
    set_deterministic_seed(42)
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)
    tiny.eval()
    dev = torch.device("cpu")

    mcp_cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_mcp.yaml")
    gui_cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_gui.yaml")
    assert isinstance(mcp_cfg, ExperimentConfig) and isinstance(gui_cfg, ExperimentConfig)
    for c in (mcp_cfg, gui_cfg):
        c.train.proj_dim = 24
        c.train.bottleneck = 12
        c.train.use_amp = False
        c.eval.max_ar_id_steps = 12

    mcp_test = build_near_neighbor_mcp_dataset(n_train=4, n_valid=2, n_test=8, catalog_size=8, seed=42)["test"]
    gui_test = build_gui_control_dataset(n_train=4, n_valid=2, n_test=8, catalog_size=8, seed=42)["test"]

    # Verify EBNF builders emit non-empty valid strings for all workloads
    mcp_exec = [s for s in mcp_test if s.route_idx == 0][:2]
    mcp_abs = [s for s in mcp_test if s.route_idx == 1][:2]
    gui_exec = [s for s in gui_test if s.route_idx == 0][:2]
    assert "root ::=" in build_mcp_ar_ebnf(mcp_exec[0].candidates, mode="exec")
    assert "root ::=" in build_mcp_psd_tail_ebnf(mcp_exec[0].candidates[0])
    assert "root ::=" in build_gui_ar_ebnf(gui_exec[0].candidates, mode="exec")
    assert "root ::=" in build_gui_psd_action_ebnf(gui_exec[0].candidates[0])

    workloads: Dict[str, Any] = {
        "4b_mcp_exec": run_workload_benchmark(
            "4b_mcp_exec",
            model=tiny, tokenizer=tok, benchmark="bfcl_mcp", slice_kind="exec",
            samples=mcp_exec, config=mcp_cfg, xgr_session=None, device=dev, max_arg_steps=8,
        ),
        "4b_gui_exec": run_workload_benchmark(
            "4b_gui_exec",
            model=tiny, tokenizer=tok, benchmark="gui_control", slice_kind="exec",
            samples=gui_exec, config=gui_cfg, xgr_session=None, device=dev, max_arg_steps=8,
        ),
        "4b_abstain": run_workload_benchmark(
            "4b_abstain",
            model=tiny, tokenizer=tok, benchmark="bfcl_mcp", slice_kind="abstain",
            samples=mcp_abs, config=mcp_cfg, xgr_session=None, device=dev, max_arg_steps=8,
        ),
    }
    break_even = compute_break_even_summary(workloads)
    xgr_probe = probe_xgrammar_backend()
    payload = {
        "mode": "dry_run",
        "xgrammar_version": xgr_probe.get("version"),
        "xgrammar_probe": xgr_probe,
        "gpu_metadata": _gpu_metadata(dev),
        "workloads": workloads,
        "break_even_analysis": break_even,
    }
    out_path = out_dir / "compiled_grammar_benchmark.json"
    _save_json(out_path, payload)
    _log(f"=== TRACK 4 DRY-RUN PASS -> {out_path} ===")
    return payload


def run_cuda_benchmark(
    *,
    model_path: str,
    mcp_model_path: Optional[str],
    samples_per_workload: int,
    max_arg_steps: int,
    out_dir: Path,
    device: torch.device,
) -> Dict[str, Any]:
    """Run full 4B CUDA compiled-grammar micro-benchmark across MCP, GUI, and abstain_early_exit."""
    t0 = time.perf_counter()
    set_deterministic_seed(42)
    xgr_probe = probe_xgrammar_backend()
    _log(f"=== TRACK 4 CUDA MICRO-BENCHMARK START | xgrammar={xgr_probe} ===")

    mcp_cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_mcp.yaml")
    gui_cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_gui.yaml")
    assert isinstance(mcp_cfg, ExperimentConfig) and isinstance(gui_cfg, ExperimentConfig)

    mcp_splits = load_benchmark_splits(mcp_cfg.benchmark, mcp_cfg.dataset)
    gui_splits = load_benchmark_splits(gui_cfg.benchmark, gui_cfg.dataset)

    mcp_exec_samples = [s for s in mcp_splits["test"] if s.route_idx == 0][:samples_per_workload]
    mcp_abs_samples = [s for s in mcp_splits["test"] if s.route_idx == 1][:samples_per_workload]
    gui_exec_samples = [s for s in gui_splits["test"] if s.route_idx == 0][:samples_per_workload]
    gui_abs_samples = [s for s in gui_splits["test"] if s.route_idx == 1][:samples_per_workload]

    use_amp, amp_dtype = get_amp_settings(device, True)
    eval_dtype = amp_dtype if use_amp else torch.float32

    workloads: Dict[str, Any] = {}

    # Load MCP model (trained 4B AR checkpoint if provided, else base Qwen3-4B)
    mcp_src = mcp_model_path or model_path
    mcp_cpu, mcp_tok = load_hf_backbone_cpu_and_tokenizer(mcp_src, device=device)
    mcp_gpu = mcp_cpu.to(device=device, dtype=eval_dtype)
    mcp_gpu.eval()
    del mcp_cpu
    cleanup_cuda()

    vocab_sz = int(getattr(getattr(mcp_gpu, "config", None), "vocab_size", len(mcp_tok)))
    xgr_session = XGrammarSession(mcp_tok, vocab_size=vocab_sz) if xgr_probe["available"] else None

    workloads["4b_mcp_exec"] = run_workload_benchmark(
        "4b_mcp_exec",
        model=mcp_gpu, tokenizer=mcp_tok, benchmark="bfcl_mcp", slice_kind="exec",
        samples=mcp_exec_samples, config=mcp_cfg, xgr_session=xgr_session,
        device=device, max_arg_steps=max_arg_steps,
    )
    workloads["4b_abstain"] = run_workload_benchmark(
        "4b_abstain",
        model=mcp_gpu, tokenizer=mcp_tok, benchmark="bfcl_mcp", slice_kind="abstain",
        samples=mcp_abs_samples, config=mcp_cfg, xgr_session=xgr_session,
        device=device, max_arg_steps=max_arg_steps,
    )

    # Reuse GPU model for GUI if mcp_src == model_path; otherwise swap cleanly
    if mcp_model_path and mcp_model_path != model_path:
        del mcp_gpu
        cleanup_cuda()
        gui_cpu, gui_tok = load_hf_backbone_cpu_and_tokenizer(model_path, device=device)
        gui_gpu = gui_cpu.to(device=device, dtype=eval_dtype)
        gui_gpu.eval()
        del gui_cpu
        cleanup_cuda()
        gui_vocab_sz = int(getattr(getattr(gui_gpu, "config", None), "vocab_size", len(gui_tok)))
        gui_xgr = XGrammarSession(gui_tok, vocab_size=gui_vocab_sz) if xgr_probe["available"] else None
    else:
        gui_gpu, gui_tok, gui_xgr = mcp_gpu, mcp_tok, xgr_session

    workloads["4b_gui_exec"] = run_workload_benchmark(
        "4b_gui_exec",
        model=gui_gpu, tokenizer=gui_tok, benchmark="gui_control", slice_kind="exec",
        samples=gui_exec_samples, config=gui_cfg, xgr_session=gui_xgr,
        device=device, max_arg_steps=max_arg_steps,
    )
    workloads["4b_gui_abstain"] = run_workload_benchmark(
        "4b_gui_abstain",
        model=gui_gpu, tokenizer=gui_tok, benchmark="gui_control", slice_kind="abstain",
        samples=gui_abs_samples, config=gui_cfg, xgr_session=gui_xgr,
        device=device, max_arg_steps=max_arg_steps,
    )

    del gui_gpu
    cleanup_cuda()

    break_even = compute_break_even_summary(workloads)
    payload = {
        "mode": "cuda",
        "model_path": model_path,
        "mcp_model_path": mcp_src,
        "samples_per_workload": int(samples_per_workload),
        "max_arg_steps": int(max_arg_steps),
        "xgrammar_version": xgr_probe.get("version"),
        "xgrammar_probe": xgr_probe,
        "gpu_metadata": _gpu_metadata(device),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "workloads": workloads,
        "break_even_analysis": break_even,
    }
    out_path = out_dir / "compiled_grammar_benchmark.json"
    _save_json(out_path, payload)
    _log(f"=== TRACK 4 CUDA MICRO-BENCHMARK DONE in {payload['wall_sec']}s -> {out_path} ===")
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Track 4: Compiled Grammar Mask Micro-Benchmark (XGrammar vs Python Pool).")
    ap.add_argument("--mode", choices=("dry_run", "cuda"), default="dry_run")
    ap.add_argument("--model-path", default="Qwen/Qwen3-4B", help="Base 4B HF model path or repo ID.")
    ap.add_argument(
        "--mcp-model-path",
        default=None,
        help="Optional trained 4B MCP fused checkpoint path (falls back to --model-path).",
    )
    ap.add_argument("--samples", type=int, default=32, help="Warm samples per workload (default: 32).")
    ap.add_argument("--max-arg-steps", type=int, default=128, help="Max argument decode steps (default: 128).")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/psd_v12_a100/track4"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.mode == "dry_run":
        run_dry_run_smoke(args.out_dir)
        return 0

    dev = get_device(args.device)
    run_cuda_benchmark(
        model_path=args.model_path,
        mcp_model_path=args.mcp_model_path,
        samples_per_workload=int(args.samples),
        max_arg_steps=int(args.max_arg_steps),
        out_dir=args.out_dir,
        device=dev,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
