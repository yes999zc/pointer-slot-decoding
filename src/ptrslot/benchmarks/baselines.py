"""Unified 3-paradigm baseline and PSD predictors for Benchmark #2 (BFCL/MCP) & #3 (GUI Control).

Implements identical inference & profiling interfaces across all 3 paper paradigms:
  1. ``ARConstrainedBaseline`` (``ar_gbnf``): Autoregressive + GBNF/Trie constrained decoding.
  2. ``PointerOnlyBaseline`` (``pointer_only``): Pure Stage-1 Pointer/Decision baseline
     (``Kev`` / ``GUI-JEV``-style; zero Stage-2 tokens, explicitly marks ``args_supported=False``
     so free-argument EM is reported as ``null`` / ``"N/A"``).
  3. ``PSDPredictor`` (``psd``): Full Two-Stage Pointer-Slot Decoding (BF16 / W4A16 PTQ /
     W4A16 Self-OPD QAT) with Single-KV zero-re-prefill Stage 2 constrained decoding.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ptrslot.benchmarks.bfcl_mcp import (
    MCP_ACTION_LABELS,
    MCP_ROUTE_LABELS,
    build_mcp_slot_grammar,
    build_mcp_slot_specs,
    parse_mcp_stage2,
)
from ptrslot.benchmarks.bfcl_official import (
    BFCL_ACTION_LABELS,
    BFCL_ROUTE_LABELS,
    BFCLSyntaxMode,
    build_bfcl_slot_grammar,
    build_bfcl_slot_specs,
    parse_bfcl_stage2,
)
from ptrslot.benchmarks.gui_control import (
    GUI_ACTION_LABELS,
    GUI_ROUTE_LABELS,
    POINTER_COMPATIBLE_OPS,
    build_gui_slot_grammar,
    build_gui_slot_specs,
    parse_gui_stage2,
)
from ptrslot.core.constrained_decoder import ExactStringTrie, SingleKVSlotDecoder, SlotDecodeSpec
from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.policy import PointerSelectionPolicy, fit_pointer_selection_policy, select_pointer_slots
from ptrslot.core.quantization import (
    W4A16STEEmbedding,
    W4A16STELinear,
    fake_quant_affine,
    wrap_model_w4a16_ste,
)
from ptrslot.core.schema import CatalogSample, CausalPromptEncoder, format_ar_prefix_and_suffix
from ptrslot.eval.calibration import (
    fit_binary_temperature,
    fit_categorical_temperature,
    sigmoid_np,
    softmax_np,
)

BenchmarkName = Literal["bfcl_mcp", "gui_control", "bfcl_official"]
PrecisionVariant = Literal["bf16", "ptq_w4a16", "qat_w4a16"]


def _get_base_lm(model: nn.Module) -> nn.Module:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _sync_device(device: torch.device) -> None:
    """Synchronize CUDA/MPS device before/after latency boundaries to prevent async kernel timing leaks."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _clone_kv_cache(past_key_values: Any) -> Any:
    """Lightweight tensor-only clone of DynamicCache or legacy tuple KV caches (avoids copy.deepcopy overhead)."""
    if past_key_values is None:
        return None
    if isinstance(past_key_values, tuple):
        return tuple(
            tuple(t.detach().clone() if isinstance(t, torch.Tensor) else t for t in layer)
            for layer in past_key_values
        )
    cls = type(past_key_values)
    # Transformers >=4.55 / 5.x DynamicCache with `.layers` (list of DynamicLayer)
    layers = getattr(past_key_values, "layers", None)
    if isinstance(layers, list):
        new_layers: List[Any] = []
        fast_ok = True
        for layer in layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if (
                isinstance(k, torch.Tensor)
                and isinstance(v, torch.Tensor)
                and not bool(getattr(layer, "is_sliding", False))
            ):
                lcls = type(layer)
                new_layer = lcls.__new__(lcls)
                new_layer.__dict__.update(layer.__dict__)
                new_layer.keys = k.detach().clone()
                new_layer.values = v.detach().clone()
                new_layers.append(new_layer)
            else:
                fast_ok = False
                break
        if fast_ok:
            new_cache = cls.__new__(cls)
            new_cache.__dict__.update(past_key_values.__dict__)
            new_cache.layers = new_layers
            return new_cache
    # Transformers 4.x DynamicCache with `.key_cache` & `.value_cache`
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if isinstance(key_cache, list) and isinstance(value_cache, list):
        new_cache = cls.__new__(cls)
        new_cache.__dict__.update(past_key_values.__dict__)
        new_cache.key_cache = [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in key_cache]
        new_cache.value_cache = [t.detach().clone() if isinstance(t, torch.Tensor) else t for t in value_cache]
        return new_cache
    return copy.deepcopy(past_key_values)


def quantization_provenance_metadata(
    precision: PrecisionVariant,
    *,
    model: Optional[nn.Module] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Return explicit quantization kernel provenance so simulated BF16 is never conflated with real INT4."""
    inferred_backend = backend
    inferred_real: Optional[bool] = None
    if inferred_backend is None and model is not None:
        inferred_backend = getattr(model, "_ptrslot_quantization_backend", None)
        attr_real = getattr(model, "_ptrslot_is_real_int4_kernel", None)
        if attr_real is not None:
            inferred_real = bool(attr_real)

    if precision == "bf16" and inferred_backend is None:
        return {
            "quantization_backend": "none_bf16",
            "is_real_int4_kernel": False,
            "weight_storage_dtype": "bfloat16_or_fp32",
        }
    if inferred_backend == "real_int4_mlx":
        return {
            "quantization_backend": "real_int4_mlx",
            "is_real_int4_kernel": True,
            "weight_storage_dtype": "packed_int4_mlx",
        }
    resolved_backend = str(inferred_backend or "simulated_bf16_fake_quant")
    is_real = bool(inferred_real) if inferred_real is not None else (resolved_backend == "real_int4_mlx")
    return {
        "quantization_backend": resolved_backend,
        "is_real_int4_kernel": is_real,
        "weight_storage_dtype": (
            "packed_int4" if is_real else "bfloat16_rounded_w4a16_grid"
        ),
    }


def prepare_w4a16_eval_model(
    model: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_embed: bool = True,
    device: Optional[torch.device | str] = None,
    eval_dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """Return a deep-copied eval model with frozen weights pre-quantized on the exact W4A16 affine grid."""
    q_model = copy.deepcopy(model)
    if device is not None:
        q_model = q_model.to(device)
    q_model.eval()
    for p in q_model.parameters():
        p.requires_grad_(False)
    wrap_model_w4a16_ste(
        q_model,
        group_size=group_size,
        bits=bits,
        quantize_embed=quantize_embed,
        quantize_lm_head=quantize_embed,
    )
    q_model.eval()
    for p in q_model.parameters():
        p.requires_grad_(False)

    # Materialize bit-exact fake-quantized frozen weights once in native precision BEFORE eval_dtype cast
    seen_weights: set[int] = set()
    with torch.no_grad():
        for mod in q_model.modules():
            if isinstance(mod, (W4A16STELinear, W4A16STEEmbedding)):
                wid = id(mod.weight)
                if wid not in seen_weights:
                    seen_weights.add(wid)
                    mod.weight.data.copy_(fake_quant_affine(mod.weight.data, group_size=mod.group_size, bits=mod.bits))
                mod.enabled = False

    if eval_dtype is not None:
        q_model = q_model.to(dtype=eval_dtype)

    q_model.eval()
    setattr(q_model, "_ptrslot_quantization_backend", "simulated_bf16_fake_quant")
    setattr(q_model, "_ptrslot_is_real_int4_kernel", False)
    setattr(q_model, "_ptrslot_quant_bits", int(bits))
    setattr(q_model, "_ptrslot_quant_group_size", int(group_size))
    return q_model


def _benchmark_vocabs(benchmark: BenchmarkName) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    if benchmark == "bfcl_mcp":
        return MCP_ROUTE_LABELS, MCP_ACTION_LABELS
    if benchmark == "bfcl_official":
        return BFCL_ROUTE_LABELS, BFCL_ACTION_LABELS
    if benchmark == "gui_control":
        return GUI_ROUTE_LABELS, GUI_ACTION_LABELS
    raise ValueError(
        f"Unsupported benchmark={benchmark!r}; expected 'bfcl_mcp', 'bfcl_official', or 'gui_control'"
    )


@dataclass
class CalibrationAndPolicyBundle:
    """Validation-only fitted temperatures and pointer selection policy."""

    t_ptr: float = 1.0
    t_route: float = 1.0
    t_action: float = 1.0
    tau: float = 0.5
    policy: Optional[PointerSelectionPolicy] = None
    policy_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "t_ptr": round(float(self.t_ptr), 4),
            "t_route": round(float(self.t_route), 4),
            "t_action": round(float(self.t_action), 4),
            "tau": round(float(self.tau), 4),
            "policy": self.policy.to_dict() if self.policy is not None else None,
            "policy_diagnostics": dict(self.policy_diagnostics),
        }


Stage2ConfidenceMode = Literal["none", "seq_prod", "geom_mean"]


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
    if mode == "none" or route_name != "exec" or not selected_slots or not stage2_logprobs:
        return base
    lp_sum = float(sum(float(x) for x in stage2_logprobs))
    if mode == "seq_prod":
        s2_prob = math.exp(lp_sum)
    elif mode == "geom_mean":
        s2_prob = math.exp(lp_sum / max(len(stage2_logprobs), 1))
    else:
        raise ValueError(f"Unsupported stage2_confidence_mode={mode!r}; expected 'none', 'seq_prod', or 'geom_mean'")
    return float(np.clip(base * s2_prob, 0.0, 1.0))


def _joint_pointer_confidence(
    ptr_probs: np.ndarray,
    selected_slots: Sequence[int],
    route_prob: float,
    route_name: str,
    *,
    stage2_logprobs: Optional[Sequence[float]] = None,
    stage2_mode: Stage2ConfidenceMode = "none",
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
        mode=stage2_mode,
    )


class _StopOnExactTrieGrammar:
    """ExactStringTrie grammar that stops as soon as any complete terminal string is matched."""

    def __init__(self, strings: Sequence[str]) -> None:
        self.trie = ExactStringTrie(strings)

    def should_stop(self, cur_text: str) -> bool:
        return self.trie.is_complete(cur_text)

    def allow_eos(self, cur_text: str) -> bool:
        return self.trie.is_complete(cur_text)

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
            allow_eos_on_end=True,
        )


def _forward_lm_keep_last(model: nn.Module, **kwargs: Any) -> Any:
    """Call causal LM forward computing only the last-token logits when supported (saves >10 GB on 152k vocab)."""
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


@torch.no_grad()
def _batched_constrained_generate(
    model: nn.Module,
    decoder: SingleKVSlotDecoder,
    prompt_ids_list: Sequence[Sequence[int]],
    grammars: Sequence[Any],
    *,
    max_steps: int,
    token_pool: Sequence[Tuple[int, str]],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    record_logprobs: bool = False,
    need_final_logits: bool = False,
) -> Tuple[List[List[int]], List[int], List[List[float]], Optional[torch.Tensor]]:
    """Left-padded batched greedy constrained decoding matching unbatched ``bs=1`` semantics."""
    bsz = len(prompt_ids_list)
    if bsz == 0:
        return [], [], [], None

    pad_id = getattr(decoder.tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(decoder.tok, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    lengths = [len(p) for p in prompt_ids_list]
    max_len = max(lengths)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, pids in enumerate(prompt_ids_list):
        ln = len(pids)
        if ln > 0:
            input_ids[i, max_len - ln :] = torch.tensor(pids, dtype=torch.long, device=device)
            attn_mask[i, max_len - ln :] = 1
    pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = _forward_lm_keep_last(
            model,
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            use_cache=True,
        )
    kv = out.past_key_values
    cur_logits = out.logits[:, -1, :].float()
    final_logits = cur_logits.clone() if need_final_logits else None

    gen_ids: List[List[int]] = [[] for _ in range(bsz)]
    cur_texts: List[str] = [""] * bsz
    interventions: List[int] = [0] * bsz
    log_probs: List[List[float]] = [[] for _ in range(bsz)]
    done: List[bool] = [False] * bsz
    cur_pos: List[int] = list(lengths)
    min_lp = math.log(1e-9)

    for _step in range(int(max_steps)):
        any_active = False
        step_toks = [pad_id] * bsz
        step_mask = [0] * bsz
        step_pos = [0] * bsz
        advanced_indices: List[int] = []
        lp_pick_rows: List[int] = []
        lp_pick_toks: List[int] = []

        # Single batched GPU argmax across all rows (1 CUDA sync instead of bsz syncs)
        raw_tops = torch.argmax(cur_logits, dim=-1).tolist()

        for i in range(bsz):
            if done[i]:
                continue
            gram = grammars[i]
            cur_text = cur_texts[i]
            if gram.should_stop(cur_text):
                done[i] = True
                continue

            nxt_id, intervened = decoder._select_next_token_for_grammar(
                cur_logits[i],
                gram,
                cur_text,
                token_pool,
                raw_top=int(raw_tops[i]),
            )
            if intervened:
                interventions[i] += 1
            if nxt_id == decoder.eos_id:
                done[i] = True
                continue

            if record_logprobs:
                lp_pick_rows.append(i)
                lp_pick_toks.append(nxt_id)
            gen_ids[i].append(nxt_id)
            new_text = decoder.tok.decode(gen_ids[i], skip_special_tokens=False)
            cur_texts[i] = new_text
            hit_stop = gram.should_stop(new_text)
            if hit_stop:
                done[i] = True

            if (not hit_stop) or need_final_logits:
                step_toks[i] = nxt_id
                step_mask[i] = 1
                step_pos[i] = cur_pos[i]
                cur_pos[i] += 1
                advanced_indices.append(i)
                if not hit_stop:
                    any_active = True

        if record_logprobs and lp_pick_rows:
            row_idx_t = torch.tensor(lp_pick_rows, dtype=torch.long, device=device)
            tok_idx_t = torch.tensor(lp_pick_toks, dtype=torch.long, device=device)
            step_lps = torch.log_softmax(cur_logits[row_idx_t], dim=-1).gather(1, tok_idx_t.unsqueeze(1)).squeeze(1)
            for row_i, lp_val in zip(lp_pick_rows, step_lps.tolist()):
                log_probs[row_i].append(max(float(lp_val), min_lp))

        if not advanced_indices:
            break

        next_x = torch.tensor(step_toks, dtype=torch.long, device=device).unsqueeze(1)
        next_m = torch.tensor(step_mask, dtype=torch.long, device=device).unsqueeze(1)
        next_p = torch.tensor(step_pos, dtype=torch.long, device=device).unsqueeze(1)
        attn_mask = torch.cat([attn_mask, next_m], dim=1)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                input_ids=next_x,
                attention_mask=attn_mask,
                position_ids=next_p,
                past_key_values=kv,
                use_cache=True,
            )
        kv = out.past_key_values
        cur_logits = out.logits[:, -1, :].float()
        if final_logits is not None:
            for i in advanced_indices:
                final_logits[i] = cur_logits[i]

        if not any_active:
            break

    return gen_ids, interventions, log_probs, final_logits


class ARConstrainedBaseline:
    """Autoregressive + GBNF/Trie constrained decoding baseline (``ar_gbnf``).

    Generates the routing decision or target item ID autoregressively under a dynamic
    candidate-ID Trie (or unconstrained when ``constrain_mode="free"``), then decodes
    structured arguments/actions on the same KV cache.
    """

    paradigm: str = "ar_gbnf"

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        *,
        benchmark: BenchmarkName,
        constrain_mode: Literal["gbnf_trie", "free"] = "gbnf_trie",
        max_id_steps: int = 32,
        max_arg_steps: int = 48,
        max_calls: Optional[int] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.benchmark = benchmark
        self.constrain_mode = constrain_mode
        self.max_id_steps = int(max_id_steps)
        self.max_arg_steps = int(max_arg_steps)
        default_calls = 8 if benchmark == "bfcl_official" else 2
        self.max_calls = max(1, int(default_calls if max_calls is None else max_calls))
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        )
        self.decoder = SingleKVSlotDecoder(tokenizer)
        self._semi_ids: List[int] = [tid for tid, tstr in self.decoder.all_tokens if tstr == ";"]
        self.model.eval()

    def _format_prefix_and_suffix(self, sample: CatalogSample) -> Tuple[str, str]:
        return format_ar_prefix_and_suffix(sample)

    @torch.no_grad()
    def prefill_prefix(self, sample: CatalogSample) -> Tuple[Any, int]:
        prefix_text, _ = self._format_prefix_and_suffix(sample)
        pref_ids = list(self.tok.encode(prefix_text, add_special_tokens=False))
        x = torch.tensor([pref_ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = _forward_lm_keep_last(self.model, input_ids=x, use_cache=True)
        _sync_device(self.device)
        return out.past_key_values, len(pref_ids)

    def _legal_heads_for_call(self, sample: CatalogSample, call_idx: int) -> List[str]:
        if self.benchmark == "bfcl_official":
            return (
                ["ABSTAIN", *(f"{c.item_id}=" for c in sample.candidates)]
                if call_idx == 0
                else [f"{c.item_id}=" for c in sample.candidates]
            )
        return (
            ["ABSTAIN", "ESCALATE", *(f"{c.item_id}=" for c in sample.candidates)]
            if call_idx == 0
            else [f"{c.item_id}=" for c in sample.candidates]
        )

    @torch.no_grad()
    def predict(
        self,
        sample: CatalogSample,
        *,
        cached_prefix: Any = None,
    ) -> Dict[str, Any]:
        _sync_device(self.device)
        t0 = time.perf_counter()
        prefix_text, suffix_text = self._format_prefix_and_suffix(sample)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            if cached_prefix is not None:
                suf_ids = list(self.tok.encode(suffix_text, add_special_tokens=False))
                x = torch.tensor([suf_ids], dtype=torch.long, device=self.device)
                out = _forward_lm_keep_last(
                    self.model, input_ids=x, past_key_values=_clone_kv_cache(cached_prefix), use_cache=True
                )
            else:
                full_ids = list(self.tok.encode(prefix_text, add_special_tokens=False)) + list(
                    self.tok.encode(suffix_text, add_special_tokens=False)
                )
                x = torch.tensor([full_ids], dtype=torch.long, device=self.device)
                out = _forward_lm_keep_last(self.model, input_ids=x, use_cache=True)

        kv = out.past_key_values
        last_logits = out.logits[0, -1, :].float()
        _sync_device(self.device)
        stage1_ms = (time.perf_counter() - t0) * 1000.0

        t_s2 = time.perf_counter()
        cand_by_id = {c.item_id: c for c in sample.candidates}
        log_probs: List[float] = []
        n_gen = 0
        interventions = 0
        hallucinated: List[str] = []
        calls: List[Dict[str, Any]] = []
        actions: List[Dict[str, Any]] = []
        selected_item_ids: List[str] = []
        raw_parts: List[str] = []
        route = "exec"

        for call_idx in range(self.max_calls):
            legal_heads = self._legal_heads_for_call(sample, call_idx)
            if not legal_heads:
                break
            id_grammar = _StopOnExactTrieGrammar(legal_heads) if self.constrain_mode == "gbnf_trie" else None

            gen_ids: List[int] = []
            for _ in range(self.max_id_steps):
                cur_text = self.tok.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
                if id_grammar is not None and id_grammar.should_stop(cur_text):
                    break
                if id_grammar is not None:
                    allowed = id_grammar.allowed_token_ids(cur_text, self.decoder.all_tokens, self.decoder.eos_id)
                    nxt_id, intervened = self.decoder._select_next_token(
                        last_logits, allowed, allow_eos=id_grammar.allow_eos(cur_text)
                    )
                else:
                    nxt_id, intervened = self.decoder._select_next_token(last_logits, None, allow_eos=bool(gen_ids))
                if intervened:
                    interventions += 1
                if nxt_id == self.decoder.eos_id:
                    break
                probs = torch.softmax(last_logits, dim=-1)
                p_tok = max(float(probs[nxt_id].item()), 1e-9)
                log_probs.append(math.log(p_tok))
                gen_ids.append(nxt_id)
                last_logits, kv = self.decoder._advance_kv(self.model, kv, [nxt_id], self.device)
                new_text = self.tok.decode(gen_ids, skip_special_tokens=False)
                if id_grammar is None and (new_text.endswith("=") or new_text in ("ABSTAIN", "ESCALATE")):
                    break

            head_text = self.tok.decode(gen_ids, skip_special_tokens=False).strip()
            n_gen += len(gen_ids)
            if call_idx == 0 and head_text == "ABSTAIN":
                route = "abstain"
                raw_parts.append(head_text)
                break
            if call_idx == 0 and head_text == "ESCALATE":
                route = "escalate"
                raw_parts.append(head_text)
                break

            chosen_id = head_text[:-1].strip() if head_text.endswith("=") else head_text
            chosen_cand = cand_by_id.get(chosen_id)
            if chosen_cand is None:
                hallucinated.append(chosen_id or "__empty__")
                if chosen_id:
                    selected_item_ids.append(chosen_id)
                if self.benchmark in ("bfcl_mcp", "bfcl_official"):
                    calls.append({"item_id": chosen_id, "arguments": {}})
                else:
                    actions.append({"item_id": chosen_id, "op": "click", "arg": None})
                raw_parts.append(head_text)
                break

            selected_item_ids.append(chosen_cand.item_id)
            if self.benchmark == "bfcl_official":
                gram_bfcl = build_bfcl_slot_grammar(chosen_cand, allow_repeated=True)
                gen_json_ids: List[int] = []
                for _ in range(self.max_arg_steps):
                    cur_json = self.tok.decode(gen_json_ids, skip_special_tokens=False) if gen_json_ids else ""
                    if gram_bfcl.should_stop(cur_json):
                        break
                    disallowed = gram_bfcl.disallowed_token_ids(cur_json, self.decoder.all_tokens, self.decoder.eos_id)
                    if disallowed is not None:
                        allowed = None
                    else:
                        allowed = gram_bfcl.allowed_token_ids(cur_json, self.decoder.all_tokens, self.decoder.eos_id)
                    nxt_id, intervened = self.decoder._select_next_token(
                        last_logits,
                        allowed,
                        allow_eos=gram_bfcl.allow_eos(cur_json),
                        disallowed_ids=disallowed,
                    )
                    if intervened:
                        interventions += 1
                    n_gen += 1
                    if nxt_id == self.decoder.eos_id:
                        break
                    gen_json_ids.append(nxt_id)
                    last_logits, kv = self.decoder._advance_kv(self.model, kv, [nxt_id], self.device)
                    if gram_bfcl.should_stop(self.tok.decode(gen_json_ids, skip_special_tokens=False)):
                        break
                json_text = self.tok.decode(gen_json_ids, skip_special_tokens=False) if gen_json_ids else ""
                raw_parts.append(head_text + json_text)
                parsed = parse_bfcl_stage2(f"#{chosen_cand.slot_id:02d}={json_text}", sample.candidates)
                calls.extend(parsed["calls"])
            elif self.benchmark == "bfcl_mcp":
                gram = build_mcp_slot_grammar(chosen_cand, json_prefix="{")
                brace_ids = self.decoder._encode_prefix("{")
                last_logits, kv = self.decoder._advance_kv(self.model, kv, brace_ids, self.device)
                gen_json_ids: List[int] = []
                for _ in range(self.max_arg_steps):
                    cur_json = self.tok.decode(gen_json_ids, skip_special_tokens=False) if gen_json_ids else ""
                    if gram.should_stop(cur_json):
                        break
                    disallowed = gram.disallowed_token_ids(cur_json, self.decoder.all_tokens, self.decoder.eos_id)
                    if disallowed is not None:
                        allowed = None
                    else:
                        allowed = gram.allowed_token_ids(cur_json, self.decoder.all_tokens, self.decoder.eos_id)
                    nxt_id, intervened = self.decoder._select_next_token(
                        last_logits,
                        allowed,
                        allow_eos=gram.allow_eos(cur_json),
                        disallowed_ids=disallowed,
                    )
                    if intervened:
                        interventions += 1
                    n_gen += 1
                    if nxt_id == self.decoder.eos_id:
                        break
                    gen_json_ids.append(nxt_id)
                    last_logits, kv = self.decoder._advance_kv(self.model, kv, [nxt_id], self.device)
                    if gram.should_stop(self.tok.decode(gen_json_ids, skip_special_tokens=False)):
                        break
                json_text = "{" + (self.tok.decode(gen_json_ids, skip_special_tokens=False) if gen_json_ids else "")
                raw_parts.append(head_text + json_text)
                parsed = parse_mcp_stage2(f"#{chosen_cand.slot_id:02d}={json_text}", sample.candidates)
                calls.extend(parsed["calls"])
            else:
                gram_gui = build_gui_slot_grammar(chosen_cand)
                spec = SlotDecodeSpec(
                    slot_id=chosen_cand.slot_id,
                    prefix="",
                    grammar=gram_gui,
                    max_steps=self.max_arg_steps,
                )
                gen_arg_ids: List[int] = []
                for _ in range(spec.max_steps):
                    cur_arg = self.tok.decode(gen_arg_ids, skip_special_tokens=False) if gen_arg_ids else ""
                    if gram_gui.should_stop(cur_arg):
                        break
                    disallowed = gram_gui.disallowed_token_ids(cur_arg, self.decoder.all_tokens, self.decoder.eos_id)
                    if disallowed is not None:
                        allowed = None
                    else:
                        allowed = gram_gui.allowed_token_ids(cur_arg, self.decoder.all_tokens, self.decoder.eos_id)
                    nxt_id, intervened = self.decoder._select_next_token(
                        last_logits,
                        allowed,
                        allow_eos=gram_gui.allow_eos(cur_arg),
                        disallowed_ids=disallowed,
                    )
                    if intervened:
                        interventions += 1
                    n_gen += 1
                    if nxt_id == self.decoder.eos_id:
                        break
                    gen_arg_ids.append(nxt_id)
                    last_logits, kv = self.decoder._advance_kv(self.model, kv, [nxt_id], self.device)
                    if gram_gui.should_stop(self.tok.decode(gen_arg_ids, skip_special_tokens=False)):
                        break
                arg_expr = self.tok.decode(gen_arg_ids, skip_special_tokens=False)
                raw_parts.append(head_text + arg_expr)
                parsed_gui = parse_gui_stage2(f"#{chosen_cand.slot_id:02d}={arg_expr}", sample.candidates)
                actions.extend(parsed_gui["actions"])

            # Optional chained multi-call continuation: allow model to emit EOS or ';' for next call
            if call_idx + 1 < self.max_calls and self._semi_ids:
                cont_allowed = [self.decoder.eos_id, *self._semi_ids]
                nxt_cont, intervened = self.decoder._select_next_token(last_logits, cont_allowed, allow_eos=True)
                if intervened:
                    interventions += 1
                n_gen += 1
                if nxt_cont == self.decoder.eos_id:
                    break
                last_logits, kv = self.decoder._advance_kv(self.model, kv, [nxt_cont], self.device)
                raw_parts.append(";")
            else:
                break

        raw_text = "".join(raw_parts)

        _sync_device(self.device)
        stage2_ms = (time.perf_counter() - t_s2) * 1000.0
        e2e_ms = stage1_ms + stage2_ms
        conf = float(math.exp(sum(log_probs) / max(len(log_probs), 1))) if log_probs else 0.5

        out_dict: Dict[str, Any] = {
            "paradigm": self.paradigm,
            "route": route,
            "selected_item_ids": selected_item_ids,
            "args_supported": True,
            "confidence": float(np.clip(conf, 0.0, 1.0)),
            "conf_raw": float(np.clip(conf, 0.0, 1.0)),
            "n_gen_tokens": int(n_gen),
            "grammar_interventions": int(interventions),
            "hallucinated_ids": hallucinated,
            "raw_text": raw_text,
            "stage1_ms": round(stage1_ms, 3),
            "stage2_ms": round(stage2_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
        }
        if self.benchmark in ("bfcl_mcp", "bfcl_official"):
            out_dict["calls"] = calls
        else:
            out_dict["actions"] = actions
        return out_dict

    @torch.no_grad()
    def predict_batch(
        self,
        samples: Sequence[CatalogSample],
        *,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Batched AR+GBNF/Trie prediction matching ``predict()`` semantics with faster CUDA throughput."""
        n = len(samples)
        if n == 0:
            return []
        eff_bs = _default_eval_batch_size(self.device) if batch_size is None else int(batch_size)
        if self.constrain_mode != "gbnf_trie" or bsz_invalid(eff_bs):
            return [self.predict(s) for s in samples]

        results: List[Optional[Dict[str, Any]]] = [None] * n
        encoded_prompts: List[List[int]] = []
        for s in samples:
            pref_txt, suf_txt = self._format_prefix_and_suffix(s)
            encoded_prompts.append(
                list(self.tok.encode(pref_txt, add_special_tokens=False))
                + list(self.tok.encode(suf_txt, add_special_tokens=False))
            )

        # Length-sorted batching minimizes left-padding waste
        order = sorted(range(n), key=lambda idx: len(encoded_prompts[idx]))
        bsz = max(1, int(eff_bs))
        brace_ids = self.decoder._encode_prefix("{") if self.benchmark == "bfcl_mcp" else []

        for start in range(0, n, bsz):
            chunk_idx = order[start : start + bsz]
            t0 = time.perf_counter()
            head_prompts = [encoded_prompts[i] for i in chunk_idx]
            head_grams = [
                _StopOnExactTrieGrammar(
                    ["ABSTAIN", *(f"{c.item_id}=" for c in samples[i].candidates)]
                    if self.benchmark == "bfcl_official"
                    else ["ABSTAIN", "ESCALATE", *(f"{c.item_id}=" for c in samples[i].candidates)]
                )
                for i in chunk_idx
            ]
            head_gen_ids, head_ints, head_lps, _ = _batched_constrained_generate(
                self.model,
                self.decoder,
                head_prompts,
                head_grams,
                max_steps=self.max_id_steps,
                token_pool=self.decoder.all_tokens,
                device=self.device,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                record_logprobs=True,
                need_final_logits=False,
            )

            exec_items: List[Tuple[int, int, str, Any, List[int], int, List[float]]] = []
            for loc_i, orig_i in enumerate(chunk_idx):
                sample = samples[orig_i]
                gids = head_gen_ids[loc_i]
                head_text = self.tok.decode(gids, skip_special_tokens=False).strip()
                lps = head_lps[loc_i]
                inter = head_ints[loc_i]
                if head_text in ("ABSTAIN", "ESCALATE"):
                    route = "abstain" if head_text == "ABSTAIN" else "escalate"
                    conf = float(math.exp(sum(lps) / max(len(lps), 1))) if lps else 0.5
                    out_d: Dict[str, Any] = {
                        "paradigm": self.paradigm,
                        "route": route,
                        "selected_item_ids": [],
                        "args_supported": True,
                        "confidence": float(np.clip(conf, 0.0, 1.0)),
                        "conf_raw": float(np.clip(conf, 0.0, 1.0)),
                        "n_gen_tokens": len(gids),
                        "grammar_interventions": int(inter),
                        "hallucinated_ids": [],
                        "raw_text": head_text,
                        "stage1_ms": 0.0,
                        "stage2_ms": 0.0,
                        "e2e_ms": round((time.perf_counter() - t0) * 1000.0 / max(len(chunk_idx), 1), 3),
                    }
                    if self.benchmark in ("bfcl_mcp", "bfcl_official"):
                        out_d["calls"] = []
                    else:
                        out_d["actions"] = []
                    results[orig_i] = out_d
                    continue

                cand_by_id = {c.item_id: c for c in sample.candidates}
                chosen_id = head_text[:-1].strip() if head_text.endswith("=") else head_text
                chosen_cand = cand_by_id.get(chosen_id)
                if chosen_cand is None:
                    results[orig_i] = self.predict(sample)
                    continue
                exec_items.append((loc_i, orig_i, head_text, chosen_cand, gids, inter, lps))

            if exec_items:
                arg_prompts: List[List[int]] = []
                arg_grams: List[Any] = []
                for _, orig_i, _, chosen_cand, gids, _, _ in exec_items:
                    if self.benchmark == "bfcl_official":
                        arg_prompts.append(encoded_prompts[orig_i] + gids)
                        arg_grams.append(build_bfcl_slot_grammar(chosen_cand, allow_repeated=True))
                    elif self.benchmark == "bfcl_mcp":
                        arg_prompts.append(encoded_prompts[orig_i] + gids + brace_ids)
                        arg_grams.append(build_mcp_slot_grammar(chosen_cand, json_prefix="{"))
                    else:
                        arg_prompts.append(encoded_prompts[orig_i] + gids)
                        arg_grams.append(build_gui_slot_grammar(chosen_cand))

                need_cont = self.max_calls > 1 and bool(self._semi_ids)
                arg_gen_ids, arg_ints, _, final_logits = _batched_constrained_generate(
                    self.model,
                    self.decoder,
                    arg_prompts,
                    arg_grams,
                    max_steps=self.max_arg_steps,
                    token_pool=self.decoder.all_tokens,
                    device=self.device,
                    use_amp=self.use_amp,
                    amp_dtype=self.amp_dtype,
                    record_logprobs=False,
                    need_final_logits=need_cont,
                )

                cont_allowed = [self.decoder.eos_id, *self._semi_ids] if need_cont else []
                for e_pos, (_, orig_i, head_text, chosen_cand, gids, inter, lps) in enumerate(exec_items):
                    sample = samples[orig_i]
                    agids = arg_gen_ids[e_pos]
                    total_inter = inter + arg_ints[e_pos]
                    n_gen = len(gids) + len(agids)
                    if need_cont and final_logits is not None:
                        nxt_cont, c_inter = self.decoder._select_next_token(
                            final_logits[e_pos], cont_allowed, allow_eos=True
                        )
                        if nxt_cont != self.decoder.eos_id:
                            # Rare chained 2-call sample: defer to exact single-sample multi-call loop
                            results[orig_i] = self.predict(sample)
                            continue
                        if c_inter:
                            total_inter += 1
                        n_gen += 1

                    conf = float(math.exp(sum(lps) / max(len(lps), 1))) if lps else 0.5
                    arg_decoded = self.tok.decode(agids, skip_special_tokens=False) if agids else ""
                    out_d = {
                        "paradigm": self.paradigm,
                        "route": "exec",
                        "selected_item_ids": [chosen_cand.item_id],
                        "args_supported": True,
                        "confidence": float(np.clip(conf, 0.0, 1.0)),
                        "conf_raw": float(np.clip(conf, 0.0, 1.0)),
                        "n_gen_tokens": int(n_gen),
                        "grammar_interventions": int(total_inter),
                        "hallucinated_ids": [],
                        "stage1_ms": 0.0,
                        "stage2_ms": 0.0,
                        "e2e_ms": round((time.perf_counter() - t0) * 1000.0 / max(len(chunk_idx), 1), 3),
                    }
                    if self.benchmark == "bfcl_official":
                        out_d["raw_text"] = head_text + arg_decoded
                        parsed = parse_bfcl_stage2(f"#{chosen_cand.slot_id:02d}={arg_decoded}", sample.candidates)
                        out_d["calls"] = list(parsed["calls"])
                    elif self.benchmark == "bfcl_mcp":
                        json_text = "{" + arg_decoded
                        out_d["raw_text"] = head_text + json_text
                        parsed = parse_mcp_stage2(f"#{chosen_cand.slot_id:02d}={json_text}", sample.candidates)
                        out_d["calls"] = list(parsed["calls"])
                    else:
                        out_d["raw_text"] = head_text + arg_decoded
                        parsed_gui = parse_gui_stage2(f"#{chosen_cand.slot_id:02d}={arg_decoded}", sample.candidates)
                        out_d["actions"] = list(parsed_gui["actions"])
                    results[orig_i] = out_d

        return [r if r is not None else self.predict(samples[i]) for i, r in enumerate(results)]


class _Stage1BasePredictor:
    """Shared Stage-1 prefill, Warm KV prefix cache, and valid-only calibration/policy engine."""

    def __init__(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
        encoder: CausalPromptEncoder,
        *,
        benchmark: BenchmarkName,
        calibration: Optional[CalibrationAndPolicyBundle] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.model = model
        self.heads = heads
        self.encoder = encoder
        self.benchmark = benchmark
        self.route_labels, self.action_labels = _benchmark_vocabs(benchmark)
        self.calibration = calibration if calibration is not None else CalibrationAndPolicyBundle()
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.use_amp = self.device.type == "cuda"
        self.amp_dtype = (
            torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        )
        self.pad_id = int(getattr(encoder.tok, "pad_token_id", 0) or 0)
        self.model.eval()
        self.heads.eval()

    @torch.no_grad()
    def prefill_prefix(self, sample: CatalogSample) -> Tuple[Any, int]:
        enc1 = self.encoder.encode_stage1(
            candidates=sample.candidates,
            query=sample.query,
            context=sample.context,
            system_header=sample.system_header,
        )
        base = _get_base_lm(self.model)
        x_pref = torch.tensor([enc1.prefix_ids], dtype=torch.long, device=self.device)
        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = base.model(input_ids=x_pref, use_cache=True)
        _sync_device(self.device)
        return out.past_key_values, len(enc1.prefix_ids)

    def _postprocess_stage1_logits(
        self,
        sample: CatalogSample,
        enc1: Any,
        ptr_logits_t: torch.Tensor,
        rt_logits_t: torch.Tensor,
        act_logits_t: torch.Tensor,
        *,
        stage1_ms: float,
        past_key_values: Any = None,
    ) -> Dict[str, Any]:
        ptr_logits = ptr_logits_t.detach().cpu().float().numpy()
        rt_logits = rt_logits_t.detach().cpu().float().numpy()
        act_logits = act_logits_t.detach().cpu().float().numpy()

        cal = self.calibration
        ptr_probs_raw = sigmoid_np(ptr_logits)
        ptr_probs_cal = sigmoid_np(ptr_logits / max(cal.t_ptr, 1e-6))
        rt_probs_raw = softmax_np(rt_logits, temperature=1.0)
        rt_probs_cal = softmax_np(rt_logits, temperature=cal.t_route)
        act_probs_cal = softmax_np(act_logits, temperature=cal.t_action)

        route_idx = int(np.argmax(rt_probs_cal))
        action_idx = int(np.argmax(act_probs_cal))
        route_name = self.route_labels[route_idx]
        action_name = self.action_labels[action_idx]

        slot_groups = [c.group_id for c in sample.candidates]
        if route_name == "exec":
            selected_slots = select_pointer_slots(
                ptr_probs_cal[1:],
                tau=cal.tau,
                action=action_name,
                policy=cal.policy,
                slot_groups=slot_groups,
            )
            selected_slots_raw = select_pointer_slots(ptr_probs_raw[1:], tau=cal.tau)
        else:
            selected_slots = []
            selected_slots_raw = []

        selected_item_ids = [sample.candidates[s].item_id for s in selected_slots]
        conf_raw = _joint_pointer_confidence(
            ptr_probs_raw,
            selected_slots_raw,
            float(rt_probs_raw[int(np.argmax(rt_probs_raw))]),
            self.route_labels[int(np.argmax(rt_probs_raw))],
        )
        conf_cal = _joint_pointer_confidence(
            ptr_probs_cal,
            selected_slots,
            float(rt_probs_cal[route_idx]),
            route_name,
        )

        return {
            "enc1": enc1,
            "past_key_values": past_key_values,
            "ptr_logits": ptr_logits,
            "route_logits": rt_logits,
            "action_logits": act_logits,
            "ptr_probs_cal": ptr_probs_cal,
            "route_idx": route_idx,
            "action_idx": action_idx,
            "route": route_name,
            "action": action_name,
            "selected_slots": selected_slots,
            "selected_item_ids": selected_item_ids,
            "conf_raw": conf_raw,
            "confidence": conf_cal,
            "stage1_ms": stage1_ms,
        }

    @torch.no_grad()
    def _run_stage1(
        self,
        sample: CatalogSample,
        *,
        cached_prefix: Any = None,
        return_kv: bool = False,
    ) -> Dict[str, Any]:
        _sync_device(self.device)
        t0 = time.perf_counter()
        enc1 = self.encoder.encode_stage1(
            candidates=sample.candidates,
            query=sample.query,
            context=sample.context,
            system_header=sample.system_header,
        )
        base = _get_base_lm(self.model)

        with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            if cached_prefix is not None:
                x_suf = torch.tensor([enc1.suffix_ids], dtype=torch.long, device=self.device)
                out = base.model(
                    input_ids=x_suf,
                    past_key_values=_clone_kv_cache(cached_prefix),
                    use_cache=return_kv,
                )
                h = out.last_hidden_state[0]  # [L_suf, D]
                h_opts = h[enc1.opt_end_positions_in_suffix]
                h_dec_cand = h[enc1.decide_cand_pos_in_suffix]
                h_dec_rt = h[enc1.decide_route_pos_in_suffix]
            else:
                x_full = torch.tensor([enc1.full_ids], dtype=torch.long, device=self.device)
                out = base.model(input_ids=x_full, use_cache=return_kv)
                h = out.last_hidden_state[0]  # [L_full, D]
                h_opts = h[enc1.opt_end_positions]
                h_dec_cand = h[enc1.decide_cand_pos]
                h_dec_rt = h[enc1.decide_route_pos]

        ptr_logits_t = self.heads.pointer(h_dec_cand, h_opts)
        rt_logits_t, act_logits_t = self.heads.cascade(h_dec_rt, ptr_logits_t, h_opts, detach_ptr_stats=True)
        _sync_device(self.device)
        stage1_ms = (time.perf_counter() - t0) * 1000.0
        return self._postprocess_stage1_logits(
            sample,
            enc1,
            ptr_logits_t,
            rt_logits_t,
            act_logits_t,
            stage1_ms=stage1_ms,
            past_key_values=out.past_key_values if return_kv else None,
        )

    @torch.no_grad()
    def _run_stage1_batch(
        self,
        samples: Sequence[CatalogSample],
        *,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        """Batched right-padded causal Stage-1 forward pass (identical to unbatched causal attention)."""
        if not samples:
            return []
        base = _get_base_lm(self.model)
        results: List[Dict[str, Any]] = []
        bsz_cap = max(1, int(batch_size))
        for start in range(0, len(samples), bsz_cap):
            chunk = samples[start : start + bsz_cap]
            t0 = time.perf_counter()
            encs = [
                self.encoder.encode_stage1(
                    candidates=s.candidates,
                    query=s.query,
                    context=s.context,
                    system_header=s.system_header,
                )
                for s in chunk
            ]
            max_len = max(len(e.full_ids) for e in encs)
            x = torch.full((len(chunk), max_len), self.pad_id, dtype=torch.long)
            for i, e in enumerate(encs):
                x[i, : len(e.full_ids)] = torch.tensor(e.full_ids, dtype=torch.long)
            x = x.to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = base.model(input_ids=x, attention_mask=None, use_cache=False)
                h = out.last_hidden_state  # [B, T, D]
            per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(chunk), 1)
            for i, (s, e) in enumerate(zip(chunk, encs)):
                h_opts = h[i, e.opt_end_positions]
                h_dec_cand = h[i, e.decide_cand_pos]
                h_dec_rt = h[i, e.decide_route_pos]
                ptr_logits_t = self.heads.pointer(h_dec_cand, h_opts)
                rt_logits_t, act_logits_t = self.heads.cascade(h_dec_rt, ptr_logits_t, h_opts, detach_ptr_stats=True)
                results.append(
                    self._postprocess_stage1_logits(
                        s, e, ptr_logits_t, rt_logits_t, act_logits_t, stage1_ms=per_ms, past_key_values=None
                    )
                )
        return results

    @torch.no_grad()
    def fit_calibration_and_policy(
        self,
        valid_samples: Sequence[CatalogSample],
        *,
        fit_calibration: bool = True,
        fit_policy: bool = True,
        tau: float = 0.5,
        batch_size: int = 16,
    ) -> CalibrationAndPolicyBundle:
        """Fit out-of-fold temperatures & pointer selection policy strictly on ``valid_samples``."""
        if not valid_samples:
            self.calibration = CalibrationAndPolicyBundle(tau=tau)
            return self.calibration

        ptr_logit_list: List[np.ndarray] = []
        ptr_target_list: List[np.ndarray] = []
        rt_logits_all: List[np.ndarray] = []
        rt_labels_all: List[int] = []
        act_logits_all: List[np.ndarray] = []
        act_labels_all: List[int] = []
        valid_records: List[Dict[str, Any]] = []

        s1_list = self._run_stage1_batch(valid_samples, batch_size=batch_size)
        for sample, s1 in zip(valid_samples, s1_list):
            k = len(sample.candidates)
            y_ptr = np.zeros(k + 1, dtype=np.float64)
            if sample.target_slots:
                for sl in sample.target_slots:
                    if 0 <= sl < k:
                        y_ptr[1 + sl] = 1.0
            else:
                y_ptr[0] = 1.0
            ptr_logit_list.append(s1["ptr_logits"])
            ptr_target_list.append(y_ptr)
            rt_logits_all.append(s1["route_logits"])
            rt_labels_all.append(int(sample.route_idx))
            act_logits_all.append(s1["action_logits"])
            act_labels_all.append(int(sample.action_idx))
            valid_records.append(
                {
                    "ptr_logits": s1["ptr_logits"],
                    "target_slots": list(sample.target_slots),
                    "action": self.action_labels[int(s1["action_idx"])],
                    "slot_groups": [c.group_id for c in sample.candidates],
                    "route_idx": int(sample.route_idx),
                }
            )

        t_ptr = fit_binary_temperature(ptr_logit_list, ptr_target_list) if fit_calibration else 1.0
        t_route = fit_categorical_temperature(np.stack(rt_logits_all), rt_labels_all) if fit_calibration else 1.0
        t_action = fit_categorical_temperature(np.stack(act_logits_all), act_labels_all) if fit_calibration else 1.0

        policy: Optional[PointerSelectionPolicy] = None
        pol_diag: Dict[str, Any] = {}
        if fit_policy:
            pol_recs = [
                {
                    "real_probs": sigmoid_np(rec["ptr_logits"][1:] / max(t_ptr, 1e-6)),
                    "target_slots": rec["target_slots"],
                    "action": rec["action"],
                    "slot_groups": rec["slot_groups"],
                }
                for rec in valid_records
                if rec["route_idx"] == 0
            ]
            pol_diag = fit_pointer_selection_policy(pol_recs, base_tau=tau, protect_distinct_groups=True)
            policy = PointerSelectionPolicy.from_dict(pol_diag["policy"])

        self.calibration = CalibrationAndPolicyBundle(
            t_ptr=t_ptr,
            t_route=t_route,
            t_action=t_action,
            tau=tau,
            policy=policy,
            policy_diagnostics=pol_diag,
        )
        return self.calibration


class PointerOnlyBaseline(_Stage1BasePredictor):
    """Pure Stage-1 Pointer/Decision baseline (``Kev`` / ``GUI-JEV``-style).

    Emits zero Stage-2 tokens and explicitly marks ``args_supported=False`` so
    free-argument EM is reported as ``null`` / ``"N/A"``.
    """

    paradigm: str = "pointer_only"

    def _format_pointer_pred(self, sample: CatalogSample, s1: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "paradigm": self.paradigm,
            "route": s1["route"],
            "route_idx": s1["route_idx"],
            "action": s1["action"],
            "action_idx": s1["action_idx"],
            "selected_slots": s1["selected_slots"],
            "selected_item_ids": s1["selected_item_ids"],
            "args_supported": False,
            "arg_em": None,
            "confidence": s1["confidence"],
            "conf_raw": s1["conf_raw"],
            "ptr_logits": s1["ptr_logits"].tolist(),
            "route_logits": s1["route_logits"].tolist(),
            "action_logits": s1["action_logits"].tolist(),
            "n_gen_tokens": 0,
            "hallucinated_ids": [],
            "stage1_ms": round(s1["stage1_ms"], 3),
            "stage2_ms": 0.0,
            "e2e_ms": round(s1["stage1_ms"], 3),
        }
        if self.benchmark in ("bfcl_mcp", "bfcl_official"):
            out["calls"] = []
        else:
            # Direct GUI-JEV compatibility on pointer-only actions (`click` / `toggle` / `clear`)
            if (
                s1["route"] == "exec"
                and len(s1["selected_slots"]) == 1
                and s1["action"] in POINTER_COMPATIBLE_OPS
            ):
                sl = s1["selected_slots"][0]
                out["actions"] = [
                    {
                        "slot_id": sl,
                        "item_id": sample.candidates[sl].item_id,
                        "op": s1["action"],
                        "arg": None,
                    }
                ]
            else:
                out["actions"] = []
        return out

    @torch.no_grad()
    def predict(
        self,
        sample: CatalogSample,
        *,
        cached_prefix: Any = None,
    ) -> Dict[str, Any]:
        s1 = self._run_stage1(sample, cached_prefix=cached_prefix, return_kv=False)
        return self._format_pointer_pred(sample, s1)

    @torch.no_grad()
    def predict_batch(
        self,
        samples: Sequence[CatalogSample],
        *,
        batch_size: int = 16,
    ) -> List[Dict[str, Any]]:
        s1_list = self._run_stage1_batch(samples, batch_size=batch_size)
        return [self._format_pointer_pred(s, s1) for s, s1 in zip(samples, s1_list)]


class PSDPredictor(_Stage1BasePredictor):
    """Full Two-Stage Pointer-Slot Decoding predictor (BF16 / W4A16 PTQ / W4A16 Self-OPD QAT).

    Reuses Stage 1 ``past_key_values`` with ZERO re-prefill and injects immutable selected
    slot prefixes into ``SingleKVSlotDecoder`` for short grammar-constrained Stage 2 decoding.
    """

    paradigm: str = "psd"

    def __init__(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
        encoder: CausalPromptEncoder,
        tokenizer: Any,
        *,
        benchmark: BenchmarkName,
        precision: PrecisionVariant = "bf16",
        calibration: Optional[CalibrationAndPolicyBundle] = None,
        max_stage2_steps: int = 48,
        device: Optional[torch.device | str] = None,
        stage2_confidence_mode: Stage2ConfidenceMode = "none",
        bfcl_syntax_mode: BFCLSyntaxMode = "compact_slot",
    ) -> None:
        super().__init__(
            model,
            heads,
            encoder,
            benchmark=benchmark,
            calibration=calibration,
            device=device,
        )
        self.precision: PrecisionVariant = precision
        self.max_stage2_steps = int(max_stage2_steps)
        self.stage2_confidence_mode: Stage2ConfidenceMode = stage2_confidence_mode
        self.bfcl_syntax_mode: BFCLSyntaxMode = bfcl_syntax_mode
        self.decoder = SingleKVSlotDecoder(tokenizer, eos_id=encoder.eos_id)

    @torch.no_grad()
    def predict(
        self,
        sample: CatalogSample,
        *,
        cached_prefix: Any = None,
    ) -> Dict[str, Any]:
        s1 = self._run_stage1(sample, cached_prefix=cached_prefix, return_kv=True)
        stage2_ms = 0.0
        n_gen = 0
        n_inj = 0
        interventions = 0
        kv_seq_len: Optional[int] = None
        raw_s2 = ""
        s2_logprobs: List[float] = []
        calls: List[Dict[str, Any]] = []
        actions: List[Dict[str, Any]] = []
        hallucinated: List[str] = []

        if s1["route"] == "exec" and s1["selected_slots"]:
            if self.benchmark == "bfcl_official":
                header, specs = build_bfcl_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                    syntax_mode=self.bfcl_syntax_mode,
                )
            elif self.benchmark == "bfcl_mcp":
                header, specs = build_mcp_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                )
            else:
                header, specs = build_gui_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                )

            if specs:
                _sync_device(self.device)
                t_s2 = time.perf_counter()
                res = self.decoder.decode_slots(
                    self.model,
                    s1["past_key_values"],
                    specs,
                    header_prefix=header,
                    device=self.device,
                    record_logprobs=True,
                )
                _sync_device(self.device)
                stage2_ms = (time.perf_counter() - t_s2) * 1000.0
                n_gen = res.n_gen_tokens
                n_inj = res.n_injected_tokens
                interventions = res.grammar_interventions
                kv_seq_len = res.kv_seq_len
                raw_s2 = res.text
                s2_logprobs = list(res.token_logprobs)

                if self.benchmark == "bfcl_official":
                    parsed = parse_bfcl_stage2(res.text, sample.candidates)
                    calls = parsed["calls"]
                    hallucinated = parsed["hallucinated_ids"]
                elif self.benchmark == "bfcl_mcp":
                    parsed = parse_mcp_stage2(res.text, sample.candidates)
                    calls = parsed["calls"]
                    hallucinated = parsed["hallucinated_ids"]
                else:
                    parsed = parse_gui_stage2(res.text, sample.candidates)
                    actions = parsed["actions"]
                    hallucinated = parsed["hallucinated_ids"]

        e2e_ms = s1["stage1_ms"] + stage2_ms
        eff_conf = _combine_stage1_stage2_confidence(
            s1["confidence"],
            s2_logprobs,
            route_name=s1["route"],
            selected_slots=s1["selected_slots"],
            mode=self.stage2_confidence_mode,
        )
        eff_conf_raw = _combine_stage1_stage2_confidence(
            s1["conf_raw"],
            s2_logprobs,
            route_name=s1["route"],
            selected_slots=s1["selected_slots"],
            mode=self.stage2_confidence_mode,
        )
        conf_s2_geom_mean = _combine_stage1_stage2_confidence(
            s1["confidence"],
            s2_logprobs,
            route_name=s1["route"],
            selected_slots=s1["selected_slots"],
            mode="geom_mean",
        )
        conf_s2_seq_prod = _combine_stage1_stage2_confidence(
            s1["confidence"],
            s2_logprobs,
            route_name=s1["route"],
            selected_slots=s1["selected_slots"],
            mode="seq_prod",
        )
        out: Dict[str, Any] = {
            "paradigm": self.paradigm,
            "precision": self.precision,
            "route": s1["route"],
            "route_idx": s1["route_idx"],
            "action": s1["action"],
            "action_idx": s1["action_idx"],
            "selected_slots": s1["selected_slots"],
            "selected_item_ids": s1["selected_item_ids"],
            "args_supported": True,
            "confidence": eff_conf,
            "conf_raw": eff_conf_raw,
            "stage1_confidence": s1["confidence"],
            "conf_s2_geom_mean": conf_s2_geom_mean,
            "conf_s2_seq_prod": conf_s2_seq_prod,
            "ptr_logits": s1["ptr_logits"].tolist(),
            "route_logits": s1["route_logits"].tolist(),
            "action_logits": s1["action_logits"].tolist(),
            "n_gen_tokens": int(n_gen),
            "n_injected_tokens": int(n_inj),
            "grammar_interventions": int(interventions),
            "kv_seq_len": kv_seq_len,
            "hallucinated_ids": hallucinated,
            "raw_stage2": raw_s2,
            "stage1_ms": round(s1["stage1_ms"], 3),
            "stage2_ms": round(stage2_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
        }
        if self.benchmark in ("bfcl_mcp", "bfcl_official"):
            out["calls"] = calls
        else:
            out["actions"] = actions
        return out

    @torch.no_grad()
    def predict_batch(
        self,
        samples: Sequence[CatalogSample],
        *,
        batch_size: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Batched Stage-1 + Single-KV Stage-2 prediction matching ``predict()`` semantics."""
        n = len(samples)
        if n == 0:
            return []
        eff_bs = _default_eval_batch_size(self.device) if batch_size is None else int(batch_size)
        if bsz_invalid(eff_bs):
            return [self.predict(s) for s in samples]

        s1_bs = min(16, max(1, eff_bs)) if eff_bs >= 24 else min(8, max(1, eff_bs))
        s1_list = self._run_stage1_batch(samples, batch_size=s1_bs)
        results: List[Optional[Dict[str, Any]]] = [None] * n
        single_slot_items: List[Tuple[int, str, SlotDecodeSpec, List[int]]] = []
        multi_slot_indices: List[int] = []

        for i, (sample, s1) in enumerate(zip(samples, s1_list)):
            if s1["route"] != "exec" or not s1["selected_slots"]:
                out: Dict[str, Any] = {
                    "paradigm": self.paradigm,
                    "precision": self.precision,
                    "route": s1["route"],
                    "route_idx": s1["route_idx"],
                    "action": s1["action"],
                    "action_idx": s1["action_idx"],
                    "selected_slots": s1["selected_slots"],
                    "selected_item_ids": s1["selected_item_ids"],
                    "args_supported": True,
                    "confidence": s1["confidence"],
                    "conf_raw": s1["conf_raw"],
                    "stage1_confidence": s1["confidence"],
                    "conf_s2_geom_mean": s1["confidence"],
                    "conf_s2_seq_prod": s1["confidence"],
                    "ptr_logits": s1["ptr_logits"].tolist(),
                    "route_logits": s1["route_logits"].tolist(),
                    "action_logits": s1["action_logits"].tolist(),
                    "n_gen_tokens": 0,
                    "n_injected_tokens": 0,
                    "grammar_interventions": 0,
                    "kv_seq_len": None,
                    "hallucinated_ids": [],
                    "raw_stage2": "",
                    "stage1_ms": round(s1["stage1_ms"], 3),
                    "stage2_ms": 0.0,
                    "e2e_ms": round(s1["stage1_ms"], 3),
                }
                if self.benchmark in ("bfcl_mcp", "bfcl_official"):
                    out["calls"] = []
                else:
                    out["actions"] = []
                results[i] = out
                continue

            if self.benchmark == "bfcl_official":
                header, specs = build_bfcl_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                    syntax_mode=self.bfcl_syntax_mode,
                )
            elif self.benchmark == "bfcl_mcp":
                header, specs = build_mcp_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                )
            else:
                header, specs = build_gui_slot_specs(
                    sample.candidates,
                    s1["selected_slots"],
                    max_steps=self.max_stage2_steps,
                    slot_width=self.encoder.slot_width,
                )
            if not specs:
                results[i] = self.predict(sample)
            elif len(specs) > 1:
                multi_slot_indices.append(i)
            else:
                enc = self.encoder.encode_stage1(
                    candidates=sample.candidates,
                    query=sample.query,
                    context=sample.context,
                    system_header=sample.system_header,
                )
                hdr_ids = self.decoder._encode_prefix(header) if header else []
                pref_ids = self.decoder._encode_prefix(specs[0].prefix) if specs[0].prefix else []
                single_slot_items.append((i, header, specs[0], enc.full_ids + hdr_ids + pref_ids))

        # Batched Stage-2 decoding for all single-slot exec samples (~85% of exec traffic)
        single_slot_items.sort(key=lambda item: len(item[3]))
        bsz = max(1, int(eff_bs))
        for start in range(0, len(single_slot_items), bsz):
            chunk = single_slot_items[start : start + bsz]
            t_s2 = time.perf_counter()
            prompt_ids_list = [item[3] for item in chunk]
            grammars = [item[2].grammar for item in chunk]
            max_st = max(item[2].max_steps for item in chunk)
            gen_ids_list, inter_list, lp_list, _ = _batched_constrained_generate(
                self.model,
                self.decoder,
                prompt_ids_list,
                grammars,
                max_steps=max_st,
                token_pool=self.decoder.filtered_tokens,
                device=self.device,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                record_logprobs=True,
                need_final_logits=False,
            )
            s2_ms = (time.perf_counter() - t_s2) * 1000.0 / max(len(chunk), 1)
            for loc_k, (orig_i, header, spec, p_ids) in enumerate(chunk):
                sample = samples[orig_i]
                s1 = s1_list[orig_i]
                gids = gen_ids_list[loc_k]
                decoded_slot = self.decoder.tok.decode(gids, skip_special_tokens=False) if gids else ""
                raw_s2 = f"{header}{spec.prefix}{decoded_slot}"
                if self.benchmark == "bfcl_official":
                    parsed = parse_bfcl_stage2(raw_s2, sample.candidates)
                    calls = parsed["calls"]
                    actions = []
                    hallucinated = parsed["hallucinated_ids"]
                elif self.benchmark == "bfcl_mcp":
                    parsed = parse_mcp_stage2(raw_s2, sample.candidates)
                    calls = parsed["calls"]
                    actions = []
                    hallucinated = parsed["hallucinated_ids"]
                else:
                    parsed = parse_gui_stage2(raw_s2, sample.candidates)
                    calls = []
                    actions = parsed["actions"]
                    hallucinated = parsed["hallucinated_ids"]

                hdr_len = len(self.decoder._encode_prefix(header)) if header else 0
                pref_len = len(self.decoder._encode_prefix(spec.prefix)) if spec.prefix else 0
                e2e_ms = s1["stage1_ms"] + s2_ms
                tok_lps = lp_list[loc_k]
                eff_conf = _combine_stage1_stage2_confidence(
                    s1["confidence"],
                    tok_lps,
                    route_name=s1["route"],
                    selected_slots=s1["selected_slots"],
                    mode=self.stage2_confidence_mode,
                )
                eff_conf_raw = _combine_stage1_stage2_confidence(
                    s1["conf_raw"],
                    tok_lps,
                    route_name=s1["route"],
                    selected_slots=s1["selected_slots"],
                    mode=self.stage2_confidence_mode,
                )
                conf_s2_geom_mean = _combine_stage1_stage2_confidence(
                    s1["confidence"],
                    tok_lps,
                    route_name=s1["route"],
                    selected_slots=s1["selected_slots"],
                    mode="geom_mean",
                )
                conf_s2_seq_prod = _combine_stage1_stage2_confidence(
                    s1["confidence"],
                    tok_lps,
                    route_name=s1["route"],
                    selected_slots=s1["selected_slots"],
                    mode="seq_prod",
                )
                out = {
                    "paradigm": self.paradigm,
                    "precision": self.precision,
                    "route": s1["route"],
                    "route_idx": s1["route_idx"],
                    "action": s1["action"],
                    "action_idx": s1["action_idx"],
                    "selected_slots": s1["selected_slots"],
                    "selected_item_ids": s1["selected_item_ids"],
                    "args_supported": True,
                    "confidence": eff_conf,
                    "conf_raw": eff_conf_raw,
                    "stage1_confidence": s1["confidence"],
                    "conf_s2_geom_mean": conf_s2_geom_mean,
                    "conf_s2_seq_prod": conf_s2_seq_prod,
                    "ptr_logits": s1["ptr_logits"].tolist(),
                    "route_logits": s1["route_logits"].tolist(),
                    "action_logits": s1["action_logits"].tolist(),
                    "n_gen_tokens": len(gids),
                    "n_injected_tokens": hdr_len + pref_len,
                    "grammar_interventions": int(inter_list[loc_k]),
                    "kv_seq_len": len(p_ids) + len(gids),
                    "hallucinated_ids": hallucinated,
                    "raw_stage2": raw_s2,
                    "stage1_ms": round(s1["stage1_ms"], 3),
                    "stage2_ms": round(s2_ms, 3),
                    "e2e_ms": round(e2e_ms, 3),
                }
                if self.benchmark in ("bfcl_mcp", "bfcl_official"):
                    out["calls"] = calls
                else:
                    out["actions"] = actions
                results[orig_i] = out

        # Multi-slot parallel calls (~10-15%) run exact sequential multi-slot Single-KV decode
        for orig_i in multi_slot_indices:
            results[orig_i] = self.predict(samples[orig_i])

        return [r if r is not None else self.predict(samples[i]) for i, r in enumerate(results)]


def _default_eval_batch_size(device: torch.device, *, total_vram_bytes: Optional[int] = None) -> int:
    if device.type == "cuda" and (total_vram_bytes is not None or torch.cuda.is_available()):
        total_bytes = (
            int(total_vram_bytes)
            if total_vram_bytes is not None
            else int(torch.cuda.get_device_properties(device).total_memory)
        )
        # G4 96GB / H100 80GB (>= 75 GiB) -> 64; A100 40GB reports 39.56 GiB (>= 38 GiB) -> 32
        if total_bytes >= 75 * (1024**3):
            return 64
        if total_bytes >= 38 * (1024**3):
            return 32
    return 12


def bsz_invalid(batch_size: int) -> bool:
    return int(batch_size) <= 1
