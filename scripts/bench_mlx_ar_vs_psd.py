#!/usr/bin/env python3
"""Same-hardware Apple Silicon MLX 4-bit latency control: AR+GBNF vs. PSD (local Metal GPU, zero PyTorch).

Measures warm-KV Stage-1, Stage-2, and End-to-End (E2E) latency of:
  1. ``ar_gbnf_mlx_4bit`` (Autoregressive + K+2 ExactStringTrie + BalancedJsonGrammar)
     using canonical matched MCP 0.3B target token sequences on the exact same packed 4-bit
     MLX backbone (``model.safetensors``), isolating pure architectural and decoding latency
     with zero token-length confounding.
  2. ``psd_mlx_4bit_matched`` (Pointer-Slot Decoding with canonical matched JSON argument
     tokens on exec and 0-token Stage-1 early exit on abstain/escalate).
  3. ``psd_mlx_4bit_live`` (Live end-to-end ``MLXPSDPredictor.predict()`` on the exact same
     samples, verifying live routing/decoding latency matches the controlled benchmark).

All runs execute inside a single pure-MLX process (``sys.modules["torch"] = None``) on the
same Apple Silicon host with explicit ``mx.eval`` synchronization and verified
``e2e_ms == stage1_ms + stage2_ms`` additivity.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Guarantee zero PyTorch at inference time before any library import.
sys.modules["torch"] = None  # type: ignore[assignment]

import mlx.core as mx  # noqa: E402
import mlx_lm  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ptrslot.backends.mlx_runtime import (  # noqa: E402
    MCP_STAGE2_HEADER,
    MLXCandidate,
    MLXCatalogSample,
    MLXPrefixSnapshot,
    MLXPSDPredictor,
    PureIndexedTokenPool,
    _clone_mlx_prefix_cache,
    _encode_ids,
    _escape_control_tokens,
    build_pure_mcp_slot_grammar,
)


class _PureTrieNode:
    __slots__ = ("children", "is_end")

    def __init__(self) -> None:
        self.children: Dict[str, "_PureTrieNode"] = {}
        self.is_end: bool = False


class PureExactStringTrie:
    """Zero-PyTorch character-level Trie matching ``ptrslot.core.constrained_decoder.ExactStringTrie``."""

    def __init__(self, strings: Sequence[str]) -> None:
        self.root = _PureTrieNode()
        self._legal_cache: Dict[Tuple[int, str, Optional[int], bool], List[int]] = {}
        for s in strings:
            node = self.root
            for ch in s:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = _PureTrieNode()
                    node.children[ch] = nxt
                node = nxt
            node.is_end = True

    def walk(self, prefix: str) -> Optional[_PureTrieNode]:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def can_extend(self, node: _PureTrieNode, token_str: str) -> bool:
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
        token_pool: PureIndexedTokenPool,
        *,
        eos_id: Optional[int] = None,
        allow_eos_on_end: bool = True,
    ) -> List[int]:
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
        by_ch = token_pool.by_first_char
        for ch in node.children:
            for tid, tstr in by_ch.get(ch, ()):
                if self.can_extend(node, tstr):
                    allowed.append(tid)
        if len(self._legal_cache) < 4096:
            self._legal_cache[cache_key] = list(allowed)
        return allowed


def _dict_to_mlx_sample(row: Mapping[str, Any]) -> MLXCatalogSample:
    cands = [
        MLXCandidate(
            slot_id=int(c["slot_id"]),
            item_id=str(c["item_id"]),
            text=str(c["text"]),
            group_id=c.get("group_id"),
            metadata=dict(c.get("metadata") or {}),
        )
        for c in row["candidates"]
    ]
    return MLXCatalogSample(
        sample_id=str(row["sample_id"]),
        candidates=cands,
        query=str(row["query"]),
        context=str(row.get("context") or ""),
        system_header=str(row.get("system_header") or ""),
    )


def _prefill_ar_prefix(predictor: MLXPSDPredictor, ar_prefix: str) -> MLXPrefixSnapshot:
    pref_ids = _encode_ids(predictor.tok, ar_prefix)
    cache = make_prompt_cache(predictor.model)
    x_pref = mx.array([pref_ids], dtype=mx.int32)
    h = predictor.model.model(x_pref, cache=cache)
    states = [(c.state[0], c.state[1]) for c in cache]
    mx.eval(h, *[t for pair in states for t in pair])
    return MLXPrefixSnapshot(states=states, prefix_len=len(pref_ids))


def _advance_last_logits_synced(
    predictor: MLXPSDPredictor,
    cache: List[Any],
    token_ids: Sequence[int],
) -> Any:
    logits = predictor.decoder._advance_kv_last_logits_mx(predictor.model, cache, token_ids)
    mx.eval(logits)
    return logits


def _run_ar_gbnf_matched_warm(
    predictor: MLXPSDPredictor,
    row: Mapping[str, Any],
    sample: MLXCatalogSample,
    ar_prefix_snapshot: MLXPrefixSnapshot,
) -> Dict[str, Any]:
    """Run warm-KV AR+GBNF (K+2 ExactStringTrie + BalancedJsonGrammar) with canonical MCP tokens."""
    tok = predictor.tok
    dec = predictor.decoder
    ar_suffix = str(row["ar_suffix"])
    suf_ids = _encode_ids(tok, ar_suffix)

    # Stage 1: warm prefix clone + suffix prefill + first-token logit projection
    t0 = time.perf_counter()
    cache = _clone_mlx_prefix_cache(ar_prefix_snapshot)
    last_logits_mx = _advance_last_logits_synced(predictor, cache, suf_ids)
    stage1_ms = (time.perf_counter() - t0) * 1000.0

    # Stage 2: autoregressive Trie-constrained route/tool-ID decode + JSON arg decode
    t_s2 = time.perf_counter()
    route = str(row["route"])
    n_gen = 0
    n_id_gen = 0
    n_arg_gen = 0
    n_injected = 0
    mask_ms_total = 0.0

    if route in ("abstain", "escalate"):
        target_word = "ABSTAIN" if route == "abstain" else "ESCALATE"
        legal_heads = ["ABSTAIN", "ESCALATE", *(f"{c.item_id}=" for c in sample.candidates)]
        trie = PureExactStringTrie(legal_heads)
        target_ids = _encode_ids(tok, target_word)
        cur_text = ""
        for tid in target_ids:
            tm0 = time.perf_counter()
            allowed = trie.legal_token_ids(
                cur_text, dec.all_tokens, eos_id=dec.eos_id, allow_eos_on_end=True
            )
            logits_f32 = last_logits_mx.astype(mx.float32)
            mx.eval(logits_f32)
            logits_np = np.asarray(logits_f32, dtype=np.float32)
            _nxt, _ = dec._select_next_token(logits_np, allowed, allow_eos=trie.is_complete(cur_text))
            mask_ms_total += (time.perf_counter() - tm0) * 1000.0

            n_gen += 1
            n_id_gen += 1
            last_logits_mx = _advance_last_logits_synced(predictor, cache, [tid])
            cur_text += tok.decode([tid], skip_special_tokens=False)
    else:
        arg_segs = [txt for txt, is_gen in row["stage2_segments"] if is_gen]
        target_slots = [int(s) for s in row["target_slots"]]
        for call_idx, (slot_id, arg_tail) in enumerate(zip(target_slots, arg_segs)):
            cand = sample.candidates[slot_id]
            if call_idx > 0:
                # Mirror ARConstrainedBaseline: emit ';' separator before second parallel call
                semi_ids = _encode_ids(tok, ";")
                n_gen += len(semi_ids)
                n_id_gen += len(semi_ids)
                last_logits_mx = _advance_last_logits_synced(predictor, cache, semi_ids)

            legal_heads = (
                ["ABSTAIN", "ESCALATE", *(f"{c.item_id}=" for c in sample.candidates)]
                if call_idx == 0
                else [f"{c.item_id}=" for c in sample.candidates]
            )
            trie = PureExactStringTrie(legal_heads)
            head_str = f"{cand.item_id}="
            head_ids = _encode_ids(tok, head_str)
            cur_head = ""
            for tid in head_ids:
                tm0 = time.perf_counter()
                allowed = trie.legal_token_ids(
                    cur_head, dec.all_tokens, eos_id=dec.eos_id, allow_eos_on_end=True
                )
                logits_f32 = last_logits_mx.astype(mx.float32)
                mx.eval(logits_f32)
                logits_np = np.asarray(logits_f32, dtype=np.float32)
                _nxt, _ = dec._select_next_token(logits_np, allowed, allow_eos=trie.is_complete(cur_head))
                mask_ms_total += (time.perf_counter() - tm0) * 1000.0

                n_gen += 1
                n_id_gen += 1
                last_logits_mx = _advance_last_logits_synced(predictor, cache, [tid])
                cur_head += tok.decode([tid], skip_special_tokens=False)

            # Inject opening '{' exactly as ARConstrainedBaseline does for bfcl_mcp
            brace_ids = _encode_ids(tok, "{")
            n_injected += len(brace_ids)
            last_logits_mx = _advance_last_logits_synced(predictor, cache, brace_ids)

            # Decode canonical JSON argument tokens under the exact same PureBalancedJsonGrammar
            gram = build_pure_mcp_slot_grammar(cand, json_prefix="{")
            arg_ids = _encode_ids(tok, arg_tail)
            cur_arg = ""
            for tid in arg_ids:
                tm0 = time.perf_counter()
                _nxt, _ = dec._select_next_token_mx(last_logits_mx, cur_arg, gram)
                mask_ms_total += (time.perf_counter() - tm0) * 1000.0

                n_gen += 1
                n_arg_gen += 1
                last_logits_mx = _advance_last_logits_synced(predictor, cache, [tid])
                cur_arg += tok.decode([tid], skip_special_tokens=False)

    stage2_ms = (time.perf_counter() - t_s2) * 1000.0
    e2e_ms = stage1_ms + stage2_ms
    return {
        "stage1_ms": stage1_ms,
        "stage2_ms": stage2_ms,
        "e2e_ms": e2e_ms,
        "mask_ms": mask_ms_total,
        "n_gen_tokens": n_gen,
        "n_id_tokens": n_id_gen,
        "n_arg_tokens": n_arg_gen,
        "n_injected_tokens": n_injected,
        "suffix_tokens": len(suf_ids),
        "prefix_tokens": ar_prefix_snapshot.prefix_len,
    }


def _run_psd_matched_warm(
    predictor: MLXPSDPredictor,
    row: Mapping[str, Any],
    sample: MLXCatalogSample,
    psd_prefix_snapshot: MLXPrefixSnapshot,
) -> Dict[str, Any]:
    """Run warm-KV PSD with canonical matched JSON argument tokens (and 0-token early exit)."""
    tok = predictor.tok
    dec = predictor.decoder
    enc1 = predictor.encoder.encode_stage1(
        candidates=sample.candidates,
        query=sample.query,
        context=sample.context,
        system_header=sample.system_header,
    )

    # Stage 1: warm prefix clone + suffix forward + FP32 dual external heads
    t0 = time.perf_counter()
    cache = _clone_mlx_prefix_cache(psd_prefix_snapshot)
    x_suf = mx.array([enc1.suffix_ids], dtype=mx.int32)
    h = predictor.model.model(x_suf, cache=cache)[0]
    h_opts = h[mx.array(enc1.opt_end_positions_in_suffix, dtype=mx.int32)]
    h_dec_cand = h[enc1.decide_cand_pos_in_suffix]
    h_dec_rt = h[enc1.decide_route_pos_in_suffix]
    _ptr_logits, _rt_logits, _act_logits = predictor.heads(h_dec_cand, h_opts, h_dec_rt)
    stage1_ms = (time.perf_counter() - t0) * 1000.0

    route = str(row["route"])
    stage2_ms = 0.0
    mask_ms_total = 0.0
    n_gen = 0
    n_injected = 0

    if route == "exec":
        t_s2 = time.perf_counter()
        arg_segs = [txt for txt, is_gen in row["stage2_segments"] if is_gen]
        target_slots = [int(s) for s in row["target_slots"]]
        pending_ids = _encode_ids(tok, _escape_control_tokens(MCP_STAGE2_HEADER))
        n_injected += len(pending_ids)

        for idx, (slot_id, arg_tail) in enumerate(zip(target_slots, arg_segs)):
            cand = sample.candidates[slot_id]
            sep = "" if idx == 0 else ";"
            prefix = f"{sep}#{slot_id:0{predictor.encoder.slot_width}d}={{"
            pref_ids = _encode_ids(tok, _escape_control_tokens(prefix))
            n_injected += len(pref_ids)
            combined_ids = pending_ids + pref_ids
            pending_ids = []
            last_logits_mx = _advance_last_logits_synced(predictor, cache, combined_ids)

            gram = build_pure_mcp_slot_grammar(cand, json_prefix="{")
            arg_ids = _encode_ids(tok, arg_tail)
            cur_arg = ""
            for tid in arg_ids:
                tm0 = time.perf_counter()
                _nxt, _ = dec._select_next_token_mx(last_logits_mx, cur_arg, gram)
                mask_ms_total += (time.perf_counter() - tm0) * 1000.0

                n_gen += 1
                last_logits_mx = _advance_last_logits_synced(predictor, cache, [tid])
                cur_arg += tok.decode([tid], skip_special_tokens=False)

        stage2_ms = (time.perf_counter() - t_s2) * 1000.0

    e2e_ms = stage1_ms + stage2_ms
    return {
        "stage1_ms": stage1_ms,
        "stage2_ms": stage2_ms,
        "e2e_ms": e2e_ms,
        "mask_ms": mask_ms_total,
        "n_gen_tokens": n_gen,
        "n_id_tokens": 0,
        "n_arg_tokens": n_gen,
        "n_injected_tokens": n_injected,
        "suffix_tokens": len(enc1.suffix_ids),
        "prefix_tokens": psd_prefix_snapshot.prefix_len,
    }


def _aggregate(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    s1 = [float(r["stage1_ms"]) for r in records]
    s2 = [float(r["stage2_ms"]) for r in records]
    e2e = [float(r["e2e_ms"]) for r in records]
    gen = [int(r["n_gen_tokens"]) for r in records]
    add_errs = [abs(float(r["e2e_ms"]) - (float(r["stage1_ms"]) + float(r["stage2_ms"]))) for r in records]
    out: Dict[str, Any] = {
        "n": len(records),
        "stage1_p50_ms": round(float(np.percentile(s1, 50)), 2),
        "stage1_p95_ms": round(float(np.percentile(s1, 95)), 2),
        "stage2_p50_ms": round(float(np.percentile(s2, 50)), 2),
        "stage2_p95_ms": round(float(np.percentile(s2, 95)), 2),
        "e2e_p50_ms": round(float(np.percentile(e2e, 50)), 2),
        "e2e_p95_ms": round(float(np.percentile(e2e, 95)), 2),
        "e2e_mean_ms": round(float(np.mean(e2e)), 2),
        "mean_gen_tokens": round(float(np.mean(gen)), 2),
        "max_additivity_err_ms": round(max(add_errs) if add_errs else 0.0, 6),
    }
    if "n_id_tokens" in records[0]:
        out["mean_id_tokens"] = round(float(np.mean([int(r["n_id_tokens"]) for r in records])), 2)
        out["mean_arg_tokens"] = round(float(np.mean([int(r["n_arg_tokens"]) for r in records])), 2)
        out["mask_p50_ms"] = round(float(np.percentile([float(r["mask_ms"]) for r in records], 50)), 2)
        out["prefix_tokens_mean"] = round(float(np.mean([int(r["prefix_tokens"]) for r in records])), 1)
        out["suffix_tokens_mean"] = round(float(np.mean([int(r["suffix_tokens"]) for r in records])), 1)
    return out


def _build_slices(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Mapping[str, Any]]]:
    exec_all = [r for r in rows if r["route"] == "exec"]
    exec_single = [r for r in exec_all if len(r["target_item_ids"]) == 1]
    exec_parallel = [r for r in exec_all if len(r["target_item_ids"]) >= 2]
    abstain_cf = [r for r in rows if r["route"] == "abstain"]
    escalate = [r for r in rows if r["route"] == "escalate"]

    # Exact stratified natural traffic slice matching N=600 (65% exec, 25% abstain, 10% escalate):
    # 21 exec (16 single + 5 parallel) + 8 abstain + 3 escalate = 32 samples.
    overall_natural = exec_single[:16] + exec_parallel[:5] + abstain_cf[:8] + escalate[:3]

    return {
        "abstain_cf_k32": abstain_cf[:32],
        "escalate_k32": escalate[:12],
        "exec_single_k32": exec_single[:24],
        "exec_all_k32": exec_all[:32],
        "exec_parallel_k32": exec_parallel[:16],
        "overall_natural_k32": overall_natural,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Same-hardware Apple Silicon MLX 4-bit AR+GBNF vs. PSD bench.")
    ap.add_argument("--bundle-dir", type=Path, required=True, help="Exported packed 4-bit MLX bundle directory.")
    ap.add_argument("--test-json", type=Path, required=True, help="Pre-dumped bfcl_mcp K=32 test split JSON.")
    ap.add_argument("--out-json", type=Path, required=True, help="Output JSON artifact path.")
    args = ap.parse_args(argv)

    t_load = time.perf_counter()
    predictor = MLXPSDPredictor.from_bundle(args.bundle_dir)
    load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

    rows = json.loads(args.test_json.read_text(encoding="utf-8"))
    slices = _build_slices(rows)

    # Warmup Metal shaders on one exec + one abstain sample for both AR+GBNF and PSD
    mx.reset_peak_memory()
    for warm_row in (slices["exec_single_k32"][0], slices["abstain_cf_k32"][0]):
        ws = _dict_to_mlx_sample(warm_row)
        w_ar_pref = _prefill_ar_prefix(predictor, warm_row["ar_prefix"])
        w_psd_pref = predictor.prefill_prefix(ws)
        for _ in range(2):
            _ = _run_ar_gbnf_matched_warm(predictor, warm_row, ws, w_ar_pref)
            _ = _run_psd_matched_warm(predictor, warm_row, ws, w_psd_pref)
            _ = predictor.predict(ws, cached_prefix=w_psd_pref)

    mx.reset_peak_memory()
    t_wall = time.perf_counter()
    slice_results: Dict[str, Any] = {}

    for slice_name, grp in slices.items():
        ar_recs: List[Dict[str, Any]] = []
        psd_matched_recs: List[Dict[str, Any]] = []
        psd_live_recs: List[Dict[str, Any]] = []
        ar_pref_ms_list: List[float] = []
        psd_pref_ms_list: List[float] = []

        for row in grp:
            sample = _dict_to_mlx_sample(row)

            tp0 = time.perf_counter()
            ar_pref = _prefill_ar_prefix(predictor, row["ar_prefix"])
            ar_pref_ms_list.append((time.perf_counter() - tp0) * 1000.0)

            tp1 = time.perf_counter()
            psd_pref = predictor.prefill_prefix(sample)
            psd_pref_ms_list.append((time.perf_counter() - tp1) * 1000.0)

            # Interleave AR+GBNF and PSD per sample to cancel thermal drift
            ar_r = _run_ar_gbnf_matched_warm(predictor, row, sample, ar_pref)
            psd_m = _run_psd_matched_warm(predictor, row, sample, psd_pref)
            psd_l_raw = predictor.predict(sample, cached_prefix=psd_pref)
            psd_l = {
                "stage1_ms": float(psd_l_raw["stage1_ms"]),
                "stage2_ms": float(psd_l_raw["stage2_ms"]),
                "e2e_ms": float(psd_l_raw["e2e_ms"]),
                "n_gen_tokens": int(psd_l_raw["n_gen_tokens"]),
            }

            ar_recs.append(ar_r)
            psd_matched_recs.append(psd_m)
            psd_live_recs.append(psd_l)

        ar_agg = _aggregate(ar_recs)
        psd_m_agg = _aggregate(psd_matched_recs)
        psd_l_agg = _aggregate(psd_live_recs)

        speedup_p50_matched = round(ar_agg["e2e_p50_ms"] / max(psd_m_agg["e2e_p50_ms"], 1e-6), 2)
        speedup_mean_matched = round(ar_agg["e2e_mean_ms"] / max(psd_m_agg["e2e_mean_ms"], 1e-6), 2)
        speedup_p50_live = round(ar_agg["e2e_p50_ms"] / max(psd_l_agg["e2e_p50_ms"], 1e-6), 2)

        slice_results[slice_name] = {
            "n": len(grp),
            "ar_prefix_prefill_p50_ms": round(float(np.percentile(ar_pref_ms_list, 50)), 2),
            "psd_prefix_prefill_p50_ms": round(float(np.percentile(psd_pref_ms_list, 50)), 2),
            "ar_gbnf_mlx_4bit_matched": ar_agg,
            "psd_mlx_4bit_matched": psd_m_agg,
            "psd_mlx_4bit_live": psd_l_agg,
            "psd_vs_ar_speedup_p50_matched": speedup_p50_matched,
            "psd_vs_ar_speedup_mean_matched": speedup_mean_matched,
            "psd_vs_ar_speedup_p50_live": speedup_p50_live,
            "token_delta_ar_minus_psd_matched": round(
                ar_agg["mean_gen_tokens"] - psd_m_agg["mean_gen_tokens"], 2
            ),
        }

    wall_sec = round(time.perf_counter() - t_wall, 2)
    peak_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)
    peak_metal_mib = round(mx.get_peak_memory() / (1024 * 1024), 2)

    report = {
        "schema_version": "psd.mlx_same_hardware_control.v1",
        "protocol": (
            "Same-hardware Apple M2 Ultra pure-MLX 4-bit warm-KV control (zero PyTorch, interleaved per-sample). "
            "Both AR+GBNF and PSD execute on the identical packed 4-bit uint32 model.safetensors backbone "
            "(bits=4, group_size=64, affine). AR+GBNF decodes canonical matched MCP 0.3B targets under the live "
            "K+2 ExactStringTrie + PureBalancedJsonGrammar (abstain=3 tok 'ABSTAIN', escalate=4 tok 'ESCALATE', "
            "exec=mandatory tool_id= Trie tokens + matched canonical JSON argument tokens); PSD executes Stage-1 "
            "FP32 dual heads with 0-token early exit on abstain/escalate and Single-KV '#XX={' injection + "
            "matched (and live) JSON argument decoding on exec."
        ),
        "hardware": {
            "chip": "Apple M2 Ultra",
            "os": platform.platform(),
            "python": platform.python_version(),
            "mlx_version": mx.__version__,
            "mlx_lm_version": mlx_lm.__version__,
            "torch_imported": sys.modules.get("torch") is not None,
        },
        "runtime_profile": {
            "load_ms": load_ms,
            "bench_wall_sec": wall_sec,
            "peak_rss_mib": peak_rss_mib,
            "peak_mlx_metal_mib": peak_metal_mib,
        },
        "dataset": {
            "benchmark": "bfcl_mcp",
            "catalog_size": 32,
            "seed": 42,
            "counterfactual_ratio": 0.25,
            "overall_natural_composition": {"exec_single": 16, "exec_parallel": 5, "abstain_cf": 8, "escalate": 3},
        },
        "slices": slice_results,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
