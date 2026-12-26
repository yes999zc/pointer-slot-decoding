"""Apples-to-apples full-parameter W4A16 Self-OPD QAT for AR+GBNF (``ar_gbnf_qat_w4a16``).

Mirrors PSD Stage 3C parameter-for-parameter and budget-for-budget:
  - Starts from the fused LoRA-finetuned BF16 AR+GBNF model (trained for ``epochs_3a + epochs_3b``).
  - Unfreezes 100% of backbone weights and wraps them with the exact same W4A16 STE grid
    (``bits``, ``group_size``, ``quantize_embed``).
  - Uses the exact same Stage-3C optimizer regime:
      * ``standard`` (0.3B / 4B / CPU): FP32 master weights + ``torch.optim.AdamW``.
      * ``bf16_sr_full`` (8B CUDA): chunked ``BF16StochasticAdamW`` (IEEE-754 bitwise stochastic
        rounding) + cached-teacher exact Self-OPD + gradient checkpointing (<72 GB VRAM on 96 GB G4).
  - Uses identical ``epochs_3c``, ``lr_3c_backbone``, ``weight_decay``, cosine decay
    (``min_ratio=0.10``), ``qat_batch_size``, ``grad_accum``, ``counterfactual_ratio``,
    ``dynamic_shuffle``, ``preserve_catalog_size``, and Self-OPD loss
    (``1.0 * topk_reverse_kl(ar_s, ar_t, k=opd_topk) + ar_gt_weight * CE``).
"""

from __future__ import annotations

import copy
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from ptrslot.benchmarks.baselines import BenchmarkName
from ptrslot.benchmarks.bfcl_mcp import MCP_ROUTE_LABELS
from ptrslot.benchmarks.bfcl_official import BFCL_ROUTE_LABELS
from ptrslot.benchmarks.gui_control import GUI_ROUTE_LABELS, format_gui_action_expr
from ptrslot.core.losses import topk_reverse_kl
from ptrslot.core.quantization import unwrap_model_w4a16_ste, wrap_model_w4a16_ste
from ptrslot.core.schema import Candidate, CatalogSample, format_ar_prefix_and_suffix
from ptrslot.core.trainer import (
    PSDTrainConfig,
    _accum_window_len,
    _get_base_lm,
    _make_cosine_scheduler,
    _set_gradient_checkpointing,
    apply_counterfactual_augmentation,
    split_decay_param_groups,
)

ARQATMode = Literal["auto", "standard", "bf16_sr_full"]
AR_QAT_BF16_SR_PARAM_THRESHOLD = 3_500_000_000


def resolve_ar_qat_mode(
    qat_mode: ARQATMode,
    *,
    backbone_params_count: int,
    device: torch.device,
) -> Literal["standard", "bf16_sr_full"]:
    """Resolve Stage-3C AR QAT optimizer regime: ``bf16_sr_full`` for >=4B CUDA, ``standard`` otherwise."""
    if qat_mode == "auto":
        return (
            "bf16_sr_full"
            if (device.type == "cuda" and int(backbone_params_count) >= AR_QAT_BF16_SR_PARAM_THRESHOLD)
            else "standard"
        )
    return qat_mode


def _build_standard_adamw(
    opt_groups: Sequence[Dict[str, Any]],
    device: torch.device,
) -> torch.optim.AdamW:
    """Create AdamW with ``foreach=False`` (and ``fused=True`` on CUDA) to prevent +16-32 GB step spikes."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(opt_groups, fused=True, foreach=False)
        except (RuntimeError, TypeError):
            return torch.optim.AdamW(opt_groups, foreach=False)
    return torch.optim.AdamW(opt_groups, foreach=False)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def fp32_to_bf16_stochastic(x_fp32: torch.Tensor) -> torch.Tensor:
    """Unbiased IEEE-754 bitwise stochastic rounding from float32 to bfloat16."""
    x = x_fp32.float().contiguous()
    u32 = x.view(torch.int32)
    noise = torch.randint(0, 65536, size=u32.shape, device=u32.device, dtype=torch.int32)
    rounded = (u32 + noise) & (-65536)
    return rounded.view(torch.float32).to(torch.bfloat16)


class BF16StochasticAdamW(torch.optim.Optimizer):
    """Memory-safe AdamW with FP32 math & unbiased stochastic rounding for BF16 params (chunked for >32M elems)."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-5,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state_dtype = torch.bfloat16 if p.dtype == torch.bfloat16 else torch.float32
                    state["exp_avg"] = torch.zeros_like(p, dtype=state_dtype)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=state_dtype)

                state["step"] += 1
                step_t = int(state["step"])
                bc1 = 1.0 - beta1**step_t
                bc2 = 1.0 - beta2**step_t
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                chunk_elems = 32_000_000
                if p.dtype == torch.bfloat16 and p.numel() > chunk_elems:
                    p_flat = p.view(-1)
                    g_flat = p.grad.detach().view(-1)
                    m_flat = state["exp_avg"].view(-1)
                    v_flat = state["exp_avg_sq"].view(-1)
                    n_total = p_flat.numel()
                    for start in range(0, n_total, chunk_elems):
                        end = min(start + chunk_elems, n_total)
                        g_f = g_flat[start:end].float()
                        m_f = m_flat[start:end].float()
                        v_f = v_flat[start:end].float()
                        p_f = p_flat[start:end].float()
                        if wd != 0.0:
                            p_f.mul_(1.0 - lr * wd)
                        m_f.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                        v_f.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                        denom = (v_f.sqrt().mul_(inv_sqrt_bc2)).add_(eps)
                        p_f.addcdiv_(m_f, denom, value=-step_size)
                        p_flat[start:end].copy_(fp32_to_bf16_stochastic(p_f))
                        m_flat[start:end].copy_(fp32_to_bf16_stochastic(m_f))
                        v_flat[start:end].copy_(fp32_to_bf16_stochastic(v_f.clamp_(min=0.0)))
                else:
                    grad_f = p.grad.detach().float()
                    m_f = state["exp_avg"].float()
                    v_f = state["exp_avg_sq"].float()
                    p_f = p.detach().float()

                    if wd != 0.0:
                        p_f.mul_(1.0 - lr * wd)

                    m_f.mul_(beta1).add_(grad_f, alpha=1.0 - beta1)
                    v_f.mul_(beta2).addcmul_(grad_f, grad_f, value=1.0 - beta2)

                    denom = (v_f.sqrt().mul_(inv_sqrt_bc2)).add_(eps)
                    p_f.addcdiv_(m_f, denom, value=-step_size)

                    if p.dtype == torch.bfloat16:
                        p.copy_(fp32_to_bf16_stochastic(p_f))
                        state["exp_avg"].copy_(fp32_to_bf16_stochastic(m_f))
                        state["exp_avg_sq"].copy_(fp32_to_bf16_stochastic(v_f.clamp_(min=0.0)))
                    else:
                        p.copy_(p_f.to(p.dtype))
                        state["exp_avg"].copy_(m_f)
                        state["exp_avg_sq"].copy_(v_f)

        return loss


def format_ar_sample_for_benchmark(
    sample: CatalogSample,
    tokenizer: Any,
    benchmark: BenchmarkName,
    *,
    shuffle_candidates: bool,
    rng: random.Random,
    eos_id: int,
) -> Dict[str, Any]:
    """Encode an AR+GBNF training sample matching ``ARConstrainedBaseline`` prompt formatting across all 3 benchmarks."""
    orig_cands = list(sample.candidates)
    order = list(range(len(orig_cands)))
    if shuffle_candidates and len(order) > 1:
        rng.shuffle(order)

    ordered_cands = [
        Candidate(
            slot_id=new_idx,
            item_id=orig_cands[old_idx].item_id,
            text=orig_cands[old_idx].text,
            group_id=orig_cands[old_idx].group_id,
            metadata=orig_cands[old_idx].metadata,
        )
        for new_idx, old_idx in enumerate(order)
    ]
    ordered_sample = CatalogSample(
        sample_id=sample.sample_id,
        candidates=ordered_cands,
        query=sample.query,
        context=sample.context,
        target_slots=sample.target_slots,
        route_idx=sample.route_idx,
        action_idx=sample.action_idx,
        stage2_segments=sample.stage2_segments,
        system_header=sample.system_header,
        is_counterfactual=sample.is_counterfactual,
        metadata=sample.metadata,
    )
    prefix_text, suffix_text = format_ar_prefix_and_suffix(ordered_sample)
    prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False)) + list(
        tokenizer.encode(suffix_text, add_special_tokens=False)
    )

    if benchmark == "bfcl_official":
        route_labels = BFCL_ROUTE_LABELS
    elif benchmark == "bfcl_mcp":
        route_labels = MCP_ROUTE_LABELS
    else:
        route_labels = GUI_ROUTE_LABELS
    gold_route = route_labels[int(sample.route_idx)] if int(sample.route_idx) < len(route_labels) else "abstain"

    target_ids: List[int] = []
    target_mask: List[int] = []

    if gold_route == "abstain":
        t_ids = list(tokenizer.encode("ABSTAIN", add_special_tokens=False))
        target_ids.extend(t_ids)
        target_mask.extend([1] * len(t_ids))
    elif gold_route == "escalate":
        t_ids = list(tokenizer.encode("ESCALATE", add_special_tokens=False))
        target_ids.extend(t_ids)
        target_mask.extend([1] * len(t_ids))
    elif benchmark == "bfcl_official":
        gold_calls = list(sample.metadata.get("gold_calls") or [])
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for gcall in gold_calls:
            grouped[str(gcall.get("item_id", ""))].append(dict(gcall.get("arguments") or {}))
        for idx, item_id in enumerate(sorted(grouped.keys())):
            if idx > 0:
                semi_ids = list(tokenizer.encode(";", add_special_tokens=False))
                target_ids.extend(semi_ids)
                target_mask.extend([1] * len(semi_ids))
            head_ids = list(tokenizer.encode(f"{item_id}=", add_special_tokens=False))
            arg_list = grouped[item_id]
            body_str = (
                json.dumps(arg_list[0], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                if len(arg_list) == 1
                else json.dumps(arg_list, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            )
            body_ids = list(tokenizer.encode(body_str, add_special_tokens=False))
            target_ids.extend(head_ids + body_ids)
            target_mask.extend([1] * (len(head_ids) + len(body_ids)))
    elif benchmark == "bfcl_mcp":
        gold_calls = list(sample.metadata.get("gold_calls") or [])
        gold_calls_sorted = sorted(gold_calls, key=lambda c: str(c.get("item_id", "")))
        for idx, call in enumerate(gold_calls_sorted):
            if idx > 0:
                semi_ids = list(tokenizer.encode(";", add_special_tokens=False))
                target_ids.extend(semi_ids)
                target_mask.extend([1] * len(semi_ids))
            head_ids = list(tokenizer.encode(f"{call['item_id']}=", add_special_tokens=False))
            brace_ids = list(tokenizer.encode("{", add_special_tokens=False))
            compact = json.dumps(
                dict(call.get("arguments") or {}),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            body_ids = list(tokenizer.encode(compact[1:], add_special_tokens=False))
            target_ids.extend(head_ids + brace_ids + body_ids)
            target_mask.extend([1] * len(head_ids) + [0] * len(brace_ids) + [1] * len(body_ids))
    else:
        gold_actions = list(sample.metadata.get("gold_actions") or [])
        for idx, act in enumerate(gold_actions):
            if idx > 0:
                semi_ids = list(tokenizer.encode(";", add_special_tokens=False))
                target_ids.extend(semi_ids)
                target_mask.extend([1] * len(semi_ids))
            head_ids = list(tokenizer.encode(f"{act['item_id']}=", add_special_tokens=False))
            expr = format_gui_action_expr(str(act.get("op", "click")), act.get("arg"))
            expr_ids = list(tokenizer.encode(expr, add_special_tokens=False))
            target_ids.extend(head_ids + expr_ids)
            target_mask.extend([1] * (len(head_ids) + len(expr_ids)))

    target_ids.append(int(eos_id))
    target_mask.append(1)

    full_ids = prompt_ids + target_ids
    return {
        "input_ids": full_ids,
        "prompt_len": len(prompt_ids),
        "target_ids": target_ids,
        "target_mask": target_mask,
        "seq_len": len(full_ids),
    }


def _forward_ar_sparse_logits(
    model: nn.Module,
    batch: Sequence[Dict[str, Any]],
    *,
    pad_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], List[int]]:
    """Compute sparse target-position logits ``(logits [N_tok, V], targets [N_tok], seq_lens)``."""
    max_len = max(item["seq_len"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    for i, item in enumerate(batch):
        ln = item["seq_len"]
        input_ids[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
    input_ids = input_ids.to(device)

    base = _get_base_lm(model)
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        out = base.model(input_ids=input_ids, attention_mask=None, use_cache=False)
        h = out.last_hidden_state

        h_list: List[torch.Tensor] = []
        y_list: List[torch.Tensor] = []
        seq_lens: List[int] = []
        for i, item in enumerate(batch):
            p_len = item["prompt_len"]
            t_ids = item["target_ids"]
            t_mask = item["target_mask"]
            pred_pos = [p_len + j - 1 for j, m in enumerate(t_mask) if m == 1]
            tgts = [t_ids[j] for j, m in enumerate(t_mask) if m == 1]
            if pred_pos:
                h_list.append(h[i, pred_pos])
                y_list.append(torch.tensor(tgts, dtype=torch.long, device=device))
                seq_lens.append(len(tgts))

        if not h_list:
            return None, None, []

        h_cat = torch.cat(h_list, dim=0)
        y_cat = torch.cat(y_list, dim=0)

        # Mirror Stage-3C QAT tied-embedding lm_head parity (`trainer.py:395-396`)
        emb_mod = getattr(getattr(base, "model", None), "embed_tokens", None)
        tie_emb = bool(getattr(getattr(base, "config", None), "tie_word_embeddings", False))
        if tie_emb and hasattr(emb_mod, "as_linear"):
            logits = emb_mod.as_linear(h_cat.to(amp_dtype) if use_amp else h_cat)
        else:
            logits = base.lm_head(h_cat.to(amp_dtype) if use_amp else h_cat)

    return logits, y_cat, seq_lens


@torch.no_grad()
def _extract_teacher_lm_head(
    teacher_model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    base = _get_base_lm(teacher_model)
    tie_emb = bool(getattr(getattr(base, "config", None), "tie_word_embeddings", False))
    if tie_emb:
        w = base.model.embed_tokens.weight.detach().to(device=device, dtype=dtype).clone()
        return w, None
    w = base.lm_head.weight.detach().to(device=device, dtype=dtype).clone()
    b_raw = getattr(base.lm_head, "bias", None)
    b = b_raw.detach().to(device=device, dtype=dtype).clone() if b_raw is not None else None
    return w, b


@torch.no_grad()
def _precompute_ar_teacher_hidden_cache(
    teacher_model_cpu: nn.Module,
    batches: Sequence[Sequence[Dict[str, Any]]],
    *,
    pad_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[List[Optional[torch.Tensor]], torch.Tensor, Optional[torch.Tensor]]:
    """Run one no-grad pass of the frozen AR teacher and cache sparse target hidden states on CPU.

    Preserves the caller's ``teacher_model_cpu`` parameter dtypes and device without in-place dtype mutation.
    """
    eval_dtype = amp_dtype if use_amp else torch.float32
    orig_device = next(teacher_model_cpu.parameters()).device
    orig_training = bool(teacher_model_cpu.training)
    t_model = teacher_model_cpu.to(device=device)
    t_model.eval()
    try:
        t_lm_w, t_lm_b = _extract_teacher_lm_head(t_model, device=device, dtype=eval_dtype)
        base_t = _get_base_lm(t_model)

        cache: List[Optional[torch.Tensor]] = []
        for batch in batches:
            max_len = max(item["seq_len"] for item in batch)
            bsz = len(batch)
            input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
            for i, item in enumerate(batch):
                ln = item["seq_len"]
                input_ids[i, :ln] = torch.tensor(item["input_ids"], dtype=torch.long)
            input_ids = input_ids.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = base_t.model(input_ids=input_ids, attention_mask=None, use_cache=False)
                h_t = out.last_hidden_state

            h_list: List[torch.Tensor] = []
            for i, item in enumerate(batch):
                p_len = item["prompt_len"]
                t_mask = item["target_mask"]
                pred_pos = [p_len + j - 1 for j, m in enumerate(t_mask) if m == 1]
                if pred_pos:
                    h_list.append(h_t[i, pred_pos])
            h_cat = (
                torch.cat(h_list, dim=0).detach().to(device="cpu", dtype=eval_dtype)
                if h_list
                else None
            )
            cache.append(h_cat)
    finally:
        teacher_model_cpu.to(device=orig_device)
        if orig_training:
            teacher_model_cpu.train()
        _cleanup_cuda()
    return cache, t_lm_w, t_lm_b


@torch.no_grad()
def _eval_ar_batches(
    model: nn.Module,
    valid_batches: Sequence[Sequence[Dict[str, Any]]],
    *,
    pad_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    v_loss = 0.0
    v_tok_ok = v_tok_tot = v_seq_ok = v_seq_tot = 0
    for vb in valid_batches:
        logits, y_cat, seq_lens = _forward_ar_sparse_logits(
            model, vb, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        if logits is None or y_cat is None:
            continue
        loss = F.cross_entropy(logits.float(), y_cat)
        v_loss += float(loss.item())
        preds = torch.argmax(logits, dim=-1)
        v_tok_tot += int(y_cat.numel())
        v_tok_ok += int((preds == y_cat).sum().item())
        v_seq_tot += len(seq_lens)
        offset = 0
        for n_t in seq_lens:
            if bool((preds[offset : offset + n_t] == y_cat[offset : offset + n_t]).all().item()):
                v_seq_ok += 1
            offset += n_t
    return {
        "loss_ar": round(v_loss / max(len(valid_batches), 1), 4),
        "tok_acc": round(v_tok_ok / max(v_tok_tot, 1), 4),
        "seq_exact": round(v_seq_ok / max(v_seq_tot, 1), 4),
    }


def _is_better_ar_valid(
    cand: Dict[str, float],
    best: Optional[Dict[str, float]],
    *,
    tie_eps: float = 0.005,
    strict_floor_seq_exact: Optional[float] = None,
) -> bool:
    """Compare AR validation dicts, breaking ``seq_exact`` near-ties (<= tie_eps) by lower ``loss_ar``."""
    if strict_floor_seq_exact is not None and float(cand["seq_exact"]) < float(strict_floor_seq_exact) - 1e-9:
        return False
    if best is None:
        return True
    cand_seq = float(cand["seq_exact"])
    best_seq = float(best["seq_exact"])
    if cand_seq > best_seq + float(tie_eps):
        return True
    if abs(cand_seq - best_seq) <= float(tie_eps):
        cand_loss = float(cand["loss_ar"])
        best_loss = float(best["loss_ar"])
        if cand_loss < best_loss - 1e-9:
            return True
        if abs(cand_loss - best_loss) <= 1e-9 and cand_seq > best_seq:
            return True
    return False


def train_ar_gbnf_lora(
    base_model_cpu: nn.Module,
    tokenizer: Any,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    *,
    benchmark: BenchmarkName,
    train_cfg: PSDTrainConfig,
    device: torch.device,
    epochs_override: Optional[int] = None,
    save_adapter_dir: Optional[Path | str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train compute-matched LoRA AR+GBNF baseline (decoupled batch shuffle, no-decay 1D/bias, exact tail accum)."""
    t0 = time.perf_counter()
    use_amp = (device.type == "cuda") and bool(train_cfg.use_amp)
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_amp else torch.float32)
    )
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    n_epochs = (
        int(epochs_override)
        if epochs_override is not None
        else max(1, int(train_cfg.epochs_3a + train_cfg.epochs_3b))
    )

    lora_cfg = LoraConfig(
        r=train_cfg.lora_r,
        lora_alpha=train_cfg.lora_alpha,
        lora_dropout=train_cfg.lora_dropout,
        bias="none",
        target_modules=list(train_cfg.lora_target_modules),
    )
    peft_model = get_peft_model(copy.deepcopy(base_model_cpu), lora_cfg).to(device)
    if train_cfg.gradient_checkpointing:
        _set_gradient_checkpointing(peft_model, True)

    lora_named = [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad]
    lora_params = [p for _, p in lora_named]

    valid_encoded = [
        format_ar_sample_for_benchmark(
            s,
            tokenizer,
            benchmark,
            shuffle_candidates=False,
            rng=random.Random(train_cfg.seed),
            eos_id=eos_id,
        )
        for s in valid_samples
    ]
    valid_encoded.sort(key=lambda x: x["seq_len"])
    valid_batches = [
        valid_encoded[i : i + train_cfg.batch_size]
        for i in range(0, len(valid_encoded), train_cfg.batch_size)
    ]

    opt_groups = split_decay_param_groups(
        lora_named, lr=train_cfg.lr_3a_lora, weight_decay=train_cfg.weight_decay
    )
    optimizer = torch.optim.AdamW(opt_groups)
    n_pos = sum(1 for s in train_samples if s.target_slots)
    est_n = max(1, len(train_samples) + int(round(n_pos * max(0.0, train_cfg.counterfactual_ratio))))
    steps_per_ep = math.ceil(math.ceil(est_n / train_cfg.batch_size) / train_cfg.grad_accum)
    scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * n_epochs))

    history: List[Dict[str, Any]] = []
    best_valid: Optional[Dict[str, float]] = None
    best_lora_state: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, n_epochs + 1):
        rng_cf = random.Random(train_cfg.seed + 500 + ep * 13)
        ep_samples = apply_counterfactual_augmentation(
            train_samples,
            ratio=train_cfg.counterfactual_ratio,
            rng=rng_cf,
            abstain_route_idx=train_cfg.abstain_route_idx,
            abstain_action_idx=train_cfg.abstain_action_idx,
            preserve_catalog_size=train_cfg.preserve_catalog_size,
        )
        rng_shuf = random.Random(train_cfg.seed + 500 + ep * 17)
        encoded = [
            format_ar_sample_for_benchmark(
                s,
                tokenizer,
                benchmark,
                shuffle_candidates=train_cfg.dynamic_shuffle,
                rng=rng_shuf,
                eos_id=eos_id,
            )
            for s in ep_samples
        ]
        # Decoupled batch shuffling: ALWAYS shuffle training batch order independent of dynamic_shuffle
        rng_shuf.shuffle(encoded)
        encoded.sort(key=lambda x: x["seq_len"])
        batches = [
            encoded[i : i + train_cfg.batch_size]
            for i in range(0, len(encoded), train_cfg.batch_size)
        ]
        rng_shuf.shuffle(batches)

        peft_model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)
        for step_idx, batch in enumerate(batches, start=1):
            ar_s, y_ar, _ = _forward_ar_sparse_logits(
                peft_model, batch, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            if ar_s is not None and y_ar is not None:
                loss = F.cross_entropy(ar_s.float(), y_ar)
            else:
                loss = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
            win_len = _accum_window_len(step_idx, n_batches, train_cfg.grad_accum)
            (loss / float(win_len)).backward()
            loss_sum += float(loss.item())
            if step_idx % train_cfg.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(lora_params, train_cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        val = _eval_ar_batches(
            peft_model, valid_batches, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": len(ep_samples),
                "valid": val,
            }
        )
        if _is_better_ar_valid(val, best_valid, tie_eps=0.005):
            best_valid = dict(val)
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k
            }

    if best_lora_state is not None:
        peft_model.load_state_dict(best_lora_state, strict=False)
    if save_adapter_dir is not None:
        adapter_path = Path(save_adapter_dir)
        adapter_path.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(adapter_path)
    if train_cfg.gradient_checkpointing:
        _set_gradient_checkpointing(peft_model, False)
    fused_ar = peft_model.merge_and_unload()
    fused_ar.eval()
    del peft_model, optimizer, scheduler, best_lora_state
    _cleanup_cuda()

    best_seq_exact = float(best_valid["seq_exact"]) if best_valid is not None else -1.0
    return fused_ar, {
        "stage": "AR_LORA",
        "benchmark": benchmark,
        "epochs": n_epochs,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "best_valid_seq_exact": round(best_seq_exact, 4),
        "best_valid": best_valid,
        "history": history,
    }


def train_ar_gbnf_qat_w4a16(
    ar_fused_model_cpu: nn.Module,
    tokenizer: Any,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    *,
    benchmark: BenchmarkName,
    train_cfg: PSDTrainConfig,
    device: torch.device,
    qat_mode: ARQATMode = "auto",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Run apples-to-apples full-parameter W4A16 Self-OPD QAT on a fused AR+GBNF model.

    Uses the exact same Stage-3C budget as PSD:
      - ``epochs_3c`` full-parameter epochs
      - ``lr_3c_backbone``, ``weight_decay``, cosine decay (``min_ratio=0.10``), ``max_grad_norm``
      - ``qat_batch_size``, ``grad_accum``, ``counterfactual_ratio``, ``dynamic_shuffle``,
        ``preserve_catalog_size``
      - ``1.0 * topk_reverse_kl(student, teacher, k=opd_topk) + ar_gt_weight * CE``
      - ``bf16_sr_full`` (chunked ``BF16StochasticAdamW`` + cached teacher) for >=6B CUDA models,
        ``standard`` (FP32 master weights + ``AdamW``) for 0.3B / 4B / CPU.
    """
    t0 = time.perf_counter()
    use_amp = (device.type == "cuda") and bool(train_cfg.use_amp)
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_amp else torch.float32)
    )
    eval_dtype = amp_dtype if use_amp else torch.float32

    backbone_params_count = int(sum(p.numel() for p in ar_fused_model_cpu.parameters()))
    resolved_mode = resolve_ar_qat_mode(
        qat_mode,
        backbone_params_count=backbone_params_count,
        device=device,
    )

    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    qat_bs = max(1, int(train_cfg.qat_batch_size))
    n_epochs = max(1, int(train_cfg.epochs_3c))

    valid_encoded = [
        format_ar_sample_for_benchmark(
            s,
            tokenizer,
            benchmark,
            shuffle_candidates=False,
            rng=random.Random(train_cfg.seed),
            eos_id=eos_id,
        )
        for s in valid_samples
    ]
    valid_encoded.sort(key=lambda x: x["seq_len"])
    valid_batches = [
        valid_encoded[i : i + qat_bs] for i in range(0, len(valid_encoded), qat_bs)
    ]

    # Pre-plan identical counterfactual + dynamic-shuffle epoch batches as PSD Stage 3C
    epoch_plans: List[Tuple[int, int, List[List[Dict[str, Any]]]]] = []
    for ep in range(1, n_epochs + 1):
        rng_cf = random.Random(train_cfg.seed + 300 + ep * 29)
        ep_samples = apply_counterfactual_augmentation(
            train_samples,
            ratio=train_cfg.counterfactual_ratio,
            rng=rng_cf,
            abstain_route_idx=train_cfg.abstain_route_idx,
            abstain_action_idx=train_cfg.abstain_action_idx,
            preserve_catalog_size=train_cfg.preserve_catalog_size,
        )
        rng_shuf = random.Random(train_cfg.seed + 300 + ep * 43)
        encoded = [
            format_ar_sample_for_benchmark(
                s,
                tokenizer,
                benchmark,
                shuffle_candidates=train_cfg.dynamic_shuffle,
                rng=rng_shuf,
                eos_id=eos_id,
            )
            for s in ep_samples
        ]
        # Always shuffle training batch order independent of dynamic_shuffle
        rng_shuf.shuffle(encoded)
        encoded.sort(key=lambda x: x["seq_len"])
        batches = [encoded[i : i + qat_bs] for i in range(0, len(encoded), qat_bs)]
        rng_shuf.shuffle(batches)
        epoch_plans.append((ep, len(ep_samples), batches))

    # Pre-cache frozen BF16 teacher hidden states on CPU when running bf16_sr_full (saves ~16 GB VRAM on 8B)
    use_cached_teacher = resolved_mode == "bf16_sr_full"
    epoch_caches: List[List[Optional[torch.Tensor]]] = []
    t_lm_w: Optional[torch.Tensor] = None
    t_lm_b: Optional[torch.Tensor] = None
    teacher_gpu: Optional[nn.Module] = None

    if use_cached_teacher:
        for _ep, _n_samp, batches in epoch_plans:
            cache, t_lm_w, t_lm_b = _precompute_ar_teacher_hidden_cache(
                ar_fused_model_cpu,
                batches,
                pad_id=pad_id,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            epoch_caches.append(cache)
    else:
        teacher_gpu = copy.deepcopy(ar_fused_model_cpu).to(device=device, dtype=eval_dtype)
        teacher_gpu.eval()
        for p in teacher_gpu.parameters():
            p.requires_grad_(False)

    # Build full-parameter W4A16 STE student
    student_dtype = (
        torch.bfloat16
        if (resolved_mode == "bf16_sr_full" and device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    student_model = copy.deepcopy(ar_fused_model_cpu).to(device=device, dtype=student_dtype)
    for p in student_model.parameters():
        p.requires_grad_(True)
    n_wrapped = wrap_model_w4a16_ste(
        student_model,
        group_size=train_cfg.quant_group_size,
        bits=train_cfg.quant_bits,
        quantize_embed=train_cfg.quantize_embed,
    )

    ptq_valid = _eval_ar_batches(
        student_model, valid_batches, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
    )

    high_vram_cuda = (
        device.type == "cuda"
        and torch.cuda.is_available()
        and float(torch.cuda.get_device_properties(device).total_memory) >= 75.0 * (1024**3)
    )
    enable_gc = bool(train_cfg.gradient_checkpointing) or (
        resolved_mode == "bf16_sr_full" and device.type == "cuda" and not high_vram_cuda
    )
    if enable_gc:
        _set_gradient_checkpointing(student_model, True)

    backbone_named = list(student_model.named_parameters())
    backbone_params = [p for _, p in backbone_named]
    opt_groups = split_decay_param_groups(
        backbone_named, lr=train_cfg.lr_3c_backbone, weight_decay=train_cfg.weight_decay
    )
    if resolved_mode == "bf16_sr_full":
        optimizer: torch.optim.Optimizer = BF16StochasticAdamW(opt_groups)
        opt_desc = "BF16StochasticAdamW (full-param BF16 W4A16 STE + IEEE-754 stochastic rounding + cached-teacher Self-OPD)"
        opt_foreach: Optional[bool] = None
    else:
        optimizer = _build_standard_adamw(opt_groups, device)
        opt_foreach = bool(optimizer.defaults.get("foreach", False))
        opt_fused = bool(optimizer.defaults.get("fused", False))
        opt_desc = (
            f"AdamW (full-param FP32-master W4A16 STE + Self-OPD, fused={opt_fused}, foreach={opt_foreach})"
        )

    total_opt_steps = sum(math.ceil(len(batches) / train_cfg.grad_accum) for _, _, batches in epoch_plans)
    scheduler = _make_cosine_scheduler(optimizer, max(1, total_opt_steps), min_ratio=0.10)
    opd_temp = max(float(train_cfg.opd_temperature), 1e-6)

    history: List[Dict[str, Any]] = []
    best_valid: Dict[str, float] = dict(ptq_valid)
    best_source = "ptq_valid_floor"
    best_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()
    }

    for ep_idx, (ep, n_ep_samples, batches) in enumerate(epoch_plans):
        student_model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)
        ep_cache = epoch_caches[ep_idx] if use_cached_teacher else None
        ga = max(1, int(train_cfg.grad_accum))
        mid_step: Optional[int] = None
        if n_batches >= 2:
            cand_mid = ((n_batches // 2) // ga) * ga
            if cand_mid < 1:
                cand_mid = ga
            if cand_mid < n_batches:
                mid_step = cand_mid

        for step_idx, batch in enumerate(batches, start=1):
            ar_s, y_ar, _ = _forward_ar_sparse_logits(
                student_model, batch, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
            )
            if ar_s is not None and y_ar is not None:
                with torch.no_grad():
                    if use_cached_teacher and ep_cache is not None and t_lm_w is not None:
                        h_t_cpu = ep_cache[step_idx - 1]
                        ar_t = (
                            F.linear(h_t_cpu.to(device=device, dtype=eval_dtype), t_lm_w, t_lm_b)
                            if h_t_cpu is not None
                            else None
                        )
                    else:
                        assert teacher_gpu is not None
                        ar_t, _, _ = _forward_ar_sparse_logits(
                            teacher_gpu,
                            batch,
                            pad_id=pad_id,
                            device=device,
                            use_amp=use_amp,
                            amp_dtype=amp_dtype,
                        )
                l_rkl = (
                    topk_reverse_kl(ar_s, ar_t, k=train_cfg.opd_topk, temperature=opd_temp)
                    if ar_t is not None
                    else torch.zeros((), device=device, dtype=torch.float32)
                )
                l_ce = F.cross_entropy(ar_s.float(), y_ar)
                total_l = 1.0 * l_rkl + float(train_cfg.ar_gt_weight) * l_ce
            else:
                total_l = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)

            win_len = _accum_window_len(step_idx, n_batches, train_cfg.grad_accum)
            (total_l / float(win_len)).backward()
            loss_sum += float(total_l.item())

            if step_idx % train_cfg.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(backbone_params, train_cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if mid_step is not None and step_idx == mid_step:
                val_mid = _eval_ar_batches(
                    student_model,
                    valid_batches,
                    pad_id=pad_id,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                history.append(
                    {
                        "epoch": round(ep - 0.5, 2),
                        "step": step_idx,
                        "train_loss": round(loss_sum / max(step_idx, 1), 4),
                        "n_train_samples": n_ep_samples,
                        "valid": val_mid,
                    }
                )
                if _is_better_ar_valid(
                    val_mid,
                    best_valid,
                    tie_eps=0.005,
                    strict_floor_seq_exact=ptq_valid["seq_exact"],
                ):
                    best_valid = dict(val_mid)
                    best_source = f"epoch_{ep}_mid"
                    best_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}
                student_model.train()

        val = _eval_ar_batches(
            student_model, valid_batches, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        history.append(
            {
                "epoch": ep,
                "step": n_batches,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": n_ep_samples,
                "valid": val,
            }
        )
        if _is_better_ar_valid(
            val,
            best_valid,
            tie_eps=0.005,
            strict_floor_seq_exact=ptq_valid["seq_exact"],
        ):
            best_valid = dict(val)
            best_source = f"epoch_{ep}_end"
            best_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}

    student_model.load_state_dict(best_state, strict=True)
    if enable_gc:
        _set_gradient_checkpointing(student_model, False)

    final_valid = _eval_ar_batches(
        student_model, valid_batches, pad_id=pad_id, device=device, use_amp=use_amp, amp_dtype=amp_dtype
    )
    n_unwrapped = unwrap_model_w4a16_ste(student_model)
    student_model.eval()
    del epoch_caches, t_lm_w, t_lm_b, teacher_gpu, optimizer, scheduler, best_state
    _cleanup_cuda()

    stats: Dict[str, Any] = {
        "stage": "AR_3C_QAT",
        "benchmark": benchmark,
        "qat_mode": resolved_mode,
        "qat_optimizer": opt_desc,
        "optimizer_foreach": opt_foreach,
        "gradient_checkpointing": bool(enable_gc),
        "student_dtype": str(student_dtype),
        "trainable_params": backbone_params_count,
        "full_parameter_unfrozen": True,
        "epochs": n_epochs,
        "lr": float(train_cfg.lr_3c_backbone),
        "counterfactual_ratio": float(train_cfg.counterfactual_ratio),
        "dynamic_shuffle": bool(train_cfg.dynamic_shuffle),
        "opd_topk": int(train_cfg.opd_topk),
        "opd_temperature": float(opd_temp),
        "ar_gt_weight": float(train_cfg.ar_gt_weight),
        "selected_checkpoint": best_source,
        "fell_back_to_ptq_valid": bool(best_source == "ptq_valid_floor"),
        "wrapped_modules": n_wrapped,
        "unwrapped_modules": n_unwrapped,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "ptq_valid": ptq_valid,
        "qat_valid": final_valid,
        "best_valid": best_valid,
        "history": history,
    }
    return student_model, stats


__all__ = [
    "ARQATMode",
    "AR_QAT_BF16_SR_PARAM_THRESHOLD",
    "BF16StochasticAdamW",
    "fp32_to_bf16_stochastic",
    "resolve_ar_qat_mode",
    "format_ar_sample_for_benchmark",
    "train_ar_gbnf_lora",
    "train_ar_gbnf_qat_w4a16",
]
