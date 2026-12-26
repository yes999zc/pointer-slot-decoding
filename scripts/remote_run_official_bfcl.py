#!/usr/bin/env python3
"""Reusable CUDA / local-dry-run runner for Pointer-Slot Decoding (PSD) Official BFCL v4.

Evaluates official BFCL v4/v3 categories (``multiple``, ``live_multiple``, ``parallel``,
``parallel_multiple``, ``irrelevance``) with:
  - Native dynamic candidate count ``K`` (``--pad-distractors`` OFF by default)
  - 3–4+ parallel calls AND same-tool repeated calls (``#05=[{...},{...}]``)
  - Normalized-schema disjoint train/valid/test splits (``audit_bfcl_schema_leakage``)
  - Official BFCL AST accuracy (overall + per-subset) + full PSD paper metrics
    (``tool_id_exact_pct``, ``hallucination_rate_pct``, 4-bit drop, 3-seed permutation flip rate,
    OOF calibration ECE/Brier/Cov@<=5%, Cold/Warm p50 latency)
  - Isolated G4 output directory (default ``/content/psd_bfcl_official``), ``--resume``,
    and optional immediate local JSON pull (``--local-pull-dir``).

Usage examples:
    # Local zero-GPU synthetic CPU smoke test (AR+GBNF, Pointer-Only, PSD BF16/PTQ/QAT)
    python scripts/remote_run_official_bfcl.py --dry-run

    # CUDA official BFCL v4 run on Qwen3-4B (with --resume)
    python scripts/remote_run_official_bfcl.py --scale 4b --device cuda --resume
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.remote_run_batch1 import (  # noqa: E402
    _build_summary_dict,
    _forward_ar_sparse_loss,
    _gpu_metadata,
    _log,
    _save_json,
    apply_l4_microbatch_tuning,
    cleanup_cuda,
    get_amp_settings,
    get_device,
    set_deterministic_seed,
)
from scripts.remote_run_batch2 import (  # noqa: E402
    LOW_VRAM_BF16_SR_THRESHOLD_GB,
    _get_cuda_total_vram_gb,
    load_hf_backbone_cpu_and_tokenizer,
    verify_tokenizer_sentinels_and_heads_report,
)

from ptrslot.benchmarks.baselines import (  # noqa: E402
    ARConstrainedBaseline,
    PointerOnlyBaseline,
    PSDPredictor,
    prepare_w4a16_eval_model,
)
from ptrslot.benchmarks.bfcl_ast_eval import compute_bfcl_quantization_drop  # noqa: E402
from ptrslot.benchmarks.bfcl_official import (  # noqa: E402
    BFCL_ACTION_LABELS,
    BFCL_ROUTE_LABELS,
    BFCLSyntaxMode,
    audit_bfcl_schema_leakage,
    build_official_bfcl_splits,
    load_bfcl_official_subsets,
)
from ptrslot.benchmarks.runner import (  # noqa: E402
    ExperimentConfig,
    attach_qat_selection_provenance,
    evaluate_predictor_suite,
    load_benchmark_splits,
    load_config_yaml,
)
from ptrslot.core.ar_qat import (  # noqa: E402
    BF16StochasticAdamW,
    _is_better_ar_valid,
    resolve_ar_qat_mode,
    train_ar_gbnf_qat_w4a16,
)
from ptrslot.core.heads import DualExternalHeads  # noqa: E402
from ptrslot.core.losses import (  # noqa: E402
    binary_bce_sum,
    binary_kl_sum,
    categorical_kl,
    topk_reverse_kl,
)
from ptrslot.core.quantization import (  # noqa: E402
    W4A16STEEmbedding,
    W4A16STELinear,
    unwrap_model_w4a16_ste,
    wrap_model_w4a16_ste,
)
from ptrslot.core.schema import Candidate, CatalogSample, escape_control_tokens  # noqa: E402
from ptrslot.core.trainer import (  # noqa: E402
    PSDTrainConfig,
    PSDTrainer,
    _accum_window_len,
    _get_base_lm,
    _make_cosine_scheduler,
    _set_gradient_checkpointing,
    apply_counterfactual_augmentation,
    build_epoch_batches,
    collate_encoded_batch,
    forward_backbone_and_stage2,
    forward_heads_batch,
    split_decay_param_groups,
)

QATMode = Literal["auto", "standard", "bf16_sr_full", "lora_ste"]
PSD_BF16_SR_ALWAYS_PARAM_THRESHOLD = 6_000_000_000
PSD_BF16_SR_LOW_VRAM_PARAM_THRESHOLD = 3_500_000_000


def resolve_bfcl_psd_qat_mode(
    qat_mode: QATMode,
    *,
    backbone_params_count: int,
    device: torch.device,
    vram_gb: Optional[float] = None,
) -> Literal["standard", "bf16_sr_full", "lora_ste"]:
    """Resolve Stage-3C PSD QAT mode for Official BFCL.

    When ``qat_mode == "auto"`` on CUDA:
      - Selects ``bf16_sr_full`` for ``>= 6B`` models on any GPU, OR
      - Selects ``bf16_sr_full`` for ``>= 3.5B`` models (e.g., 4B) on ``< 60 GB`` GPUs (e.g., A100-40GB).
    Otherwise selects ``standard``.
    """
    if qat_mode != "auto":
        return qat_mode
    if device.type != "cuda":
        return "standard"
    n_params = int(backbone_params_count)
    if n_params >= PSD_BF16_SR_ALWAYS_PARAM_THRESHOLD:
        return "bf16_sr_full"
    if n_params >= PSD_BF16_SR_LOW_VRAM_PARAM_THRESHOLD:
        total_vram = float(vram_gb) if vram_gb is not None else _get_cuda_total_vram_gb(device)
        if total_vram is not None and total_vram < LOW_VRAM_BF16_SR_THRESHOLD_GB:
            return "bf16_sr_full"
    return "standard"

SCALE_TO_CONFIG: Dict[str, str] = {
    "0.3b": "mnn_pocket_03b_bfcl_official.yaml",
    "4b": "qwen3_4b_bfcl_official.yaml",
    "8b": "qwen3_8b_bfcl_official.yaml",
}


# ---------------------------------------------------------------------------
# Memory-Safe Full-Parameter 8B QAT (BF16StochasticAdamW imported from ar_qat)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_teacher_lm_head(
    teacher_model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Copy ONLY the teacher's output projection weight to GPU."""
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
def _precompute_teacher_epoch_cache(
    teacher_model_cpu: nn.Module,
    teacher_heads_cpu: DualExternalHeads,
    batches: Sequence[Sequence[Dict[str, Any]]],
    *,
    pad_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[List[Dict[str, Any]], torch.Tensor, Optional[torch.Tensor]]:
    """Run one deterministic no-grad forward pass of the frozen BF16 teacher and cache targets on CPU."""
    t0 = time.perf_counter()
    eval_dtype = amp_dtype if use_amp else torch.float32
    orig_model_device = next(teacher_model_cpu.parameters()).device
    orig_heads_device = next(teacher_heads_cpu.parameters()).device
    orig_model_training = bool(teacher_model_cpu.training)
    orig_heads_training = bool(teacher_heads_cpu.training)

    t_model = teacher_model_cpu.to(device=device)
    t_model.eval()
    t_heads = teacher_heads_cpu.to(device=device, dtype=torch.float32)
    t_heads.eval()

    try:
        t_lm_w, t_lm_b = _extract_teacher_lm_head(t_model, device=device, dtype=eval_dtype)
        base_t = _get_base_lm(t_model)

        cache: List[Dict[str, Any]] = []
        for batch in batches:
            input_ids = collate_encoded_batch(batch, pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = base_t.model(input_ids=input_ids, attention_mask=None, use_cache=False)
                h_t = out.last_hidden_state

            t_ptr, t_rt, t_act = forward_heads_batch(t_heads, h_t, batch, detach_ptr_stats=True)

            h_ar_list: List[torch.Tensor] = []
            for i, item in enumerate(batch):
                if item["s2_ids"]:
                    l1 = item["s1_len"]
                    s2_mask = item["s2_mask"]
                    pred_pos = [l1 + j - 1 for j, m in enumerate(s2_mask) if m == 1]
                    if pred_pos:
                        h_ar_list.append(h_t[i, pred_pos])
            h_t_ar = (
                torch.cat(h_ar_list, dim=0).detach().to(device="cpu", dtype=eval_dtype)
                if h_ar_list
                else None
            )
            cache.append(
                {
                    "t_ptr": [x.detach().cpu() for x in t_ptr],
                    "t_rt": [x.detach().cpu() for x in t_rt],
                    "t_act": [x.detach().cpu() for x in t_act],
                    "h_t_ar": h_t_ar,
                }
            )
    finally:
        teacher_model_cpu.to(device=orig_model_device)
        if orig_model_training:
            teacher_model_cpu.train()
        teacher_heads_cpu.to(device=orig_heads_device)
        if orig_heads_training:
            teacher_heads_cpu.train()
        cleanup_cuda()
    _log(
        f"[Stage 3C Teacher Cache] Cached {len(batches)} batches in {time.perf_counter() - t0:.1f}s "
        f"(GPU teacher_lm_head={t_lm_w.numel() * t_lm_w.element_size() / (1024**3):.2f}GB)"
    )
    return cache, t_lm_w, t_lm_b


def run_stage_3c_qat_bf16_sr(
    trainer: PSDTrainer,
    fused_model_cpu: nn.Module,
    fused_heads_cpu: DualExternalHeads,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
    """Full-parameter BF16 W4A16 STE Self-OPD QAT with BF16StochasticAdamW + cached-teacher OPD."""
    trainer._validate_heads(fused_heads_cpu)
    cfg = trainer.cfg
    device = trainer.device
    t0 = time.perf_counter()

    freeze_s1 = bool(cfg.freeze_stage1_in_3c)
    s1_kl_w = float(cfg.s1_kl_weight) if cfg.s1_kl_weight is not None else (2.0 if freeze_s1 else 1.0)
    s1_gt_w = float(cfg.s1_gt_weight) if cfg.s1_gt_weight is not None else (0.15 if freeze_s1 else 0.30)

    qat_bs = max(1, int(cfg.qat_batch_size))
    student_dtype = (
        torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    )
    eval_dtype = trainer.amp_dtype if trainer.use_amp else torch.float32

    valid_batches = build_epoch_batches(
        valid_samples,
        trainer.encoder,
        batch_size=qat_bs,
        include_stage2=True,
        shuffle_candidates=False,
        shuffle_batches=False,
        seed=cfg.seed,
    )

    epoch_plans: List[Tuple[int, int, List[List[Dict[str, Any]]]]] = []
    for ep in range(1, cfg.epochs_3c + 1):
        rng_cf = random.Random(cfg.seed + 300 + ep * 29)
        ep_samples = apply_counterfactual_augmentation(
            train_samples,
            ratio=cfg.counterfactual_ratio,
            rng=rng_cf,
            abstain_route_idx=cfg.abstain_route_idx,
            abstain_action_idx=cfg.abstain_action_idx,
            preserve_catalog_size=cfg.preserve_catalog_size,
        )
        batches = build_epoch_batches(
            ep_samples,
            trainer.encoder,
            batch_size=qat_bs,
            include_stage2=True,
            shuffle_candidates=cfg.dynamic_shuffle,
            seed=cfg.seed + 300 + ep * 43,
        )
        epoch_plans.append((ep, len(ep_samples), batches))

    epoch_caches: List[List[Dict[str, Any]]] = []
    t_lm_w: Optional[torch.Tensor] = None
    t_lm_b: Optional[torch.Tensor] = None
    for _ep, _n_samp, batches in epoch_plans:
        cache, t_lm_w, t_lm_b = _precompute_teacher_epoch_cache(
            fused_model_cpu,
            fused_heads_cpu,
            batches,
            pad_id=trainer.pad_id,
            device=device,
            use_amp=trainer.use_amp,
            amp_dtype=trainer.amp_dtype,
        )
        epoch_caches.append(cache)
    assert t_lm_w is not None

    student_model = copy.deepcopy(fused_model_cpu).to(device=device, dtype=student_dtype)
    for p in student_model.parameters():
        p.requires_grad_(True)
    n_wrapped = wrap_model_w4a16_ste(
        student_model,
        group_size=cfg.quant_group_size,
        bits=cfg.quant_bits,
        quantize_embed=cfg.quantize_embed,
    )

    student_heads = copy.deepcopy(fused_heads_cpu).to(device=device, dtype=torch.float32)
    for p in student_heads.parameters():
        p.requires_grad_(not freeze_s1)

    ptq_valid = trainer.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)

    if cfg.gradient_checkpointing:
        _set_gradient_checkpointing(student_model, True)

    backbone_named = list(student_model.named_parameters())
    head_named = [] if freeze_s1 else list(student_heads.named_parameters())
    backbone_params = [p for _, p in backbone_named]
    head_params = [p for _, p in head_named]
    opt_groups: List[Dict[str, Any]] = split_decay_param_groups(
        backbone_named, lr=cfg.lr_3c_backbone, weight_decay=cfg.weight_decay
    )
    if head_named:
        opt_groups.extend(
            split_decay_param_groups(head_named, lr=cfg.lr_3c_heads, weight_decay=cfg.weight_decay)
        )
    optimizer = BF16StochasticAdamW(opt_groups)

    total_opt_steps = sum(math.ceil(len(batches) / cfg.grad_accum) for _, _, batches in epoch_plans)
    scheduler = _make_cosine_scheduler(optimizer, max(1, total_opt_steps), min_ratio=0.10)
    opd_temp = max(float(cfg.opd_temperature if cfg.opd_temperature is not None else 1.0), 1e-6)

    def _psd_valid_score(val_dict: Dict[str, float]) -> float:
        return float(
            val_dict["ptr_exact"]
            + val_dict["route_acc"]
            + val_dict["action_acc"]
            + val_dict.get("s2_seq_exact", 0.0)
        )

    def _is_better_psd_valid(
        cand_val: Dict[str, float],
        cand_score: float,
        cur_best_val: Dict[str, float],
        cur_best_score: float,
        floor_score: float,
    ) -> bool:
        if cand_score < floor_score - 1e-9:
            return False
        if cand_score > cur_best_score + 1e-6:
            return True
        if abs(cand_score - cur_best_score) <= 1e-6:
            return float(cand_val.get("loss_ar", 0.0)) < float(cur_best_val.get("loss_ar", 0.0))
        return False

    ptq_score = _psd_valid_score(ptq_valid)
    best_score = ptq_score
    best_valid: Dict[str, float] = dict(ptq_valid)
    best_source = "ptq_valid_floor"
    best_model_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()
    }
    best_head_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()
    }

    history: List[Dict[str, Any]] = []

    for (ep, n_ep_samples, batches), cache in zip(epoch_plans, epoch_caches):
        student_model.train()
        if freeze_s1:
            student_heads.eval()
        else:
            student_heads.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)
        ga = max(1, int(cfg.grad_accum))
        mid_step: Optional[int] = None
        if n_batches >= 2:
            cand_mid = ((n_batches // 2) // ga) * ga
            if cand_mid < 1:
                cand_mid = ga
            if cand_mid < n_batches:
                mid_step = cand_mid

        for step_idx, (batch, c_item) in enumerate(zip(batches, cache), start=1):
            input_ids = collate_encoded_batch(batch, trainer.pad_id, device)

            with torch.amp.autocast(device_type=device.type, dtype=trainer.amp_dtype, enabled=trainer.use_amp):
                h_s, ar_s, y_ar = forward_backbone_and_stage2(
                    student_model, input_ids, batch, compute_s2=True, amp_dtype=trainer.amp_dtype
                )
            s_ptr, s_rt, s_act = forward_heads_batch(student_heads, h_s, batch, detach_ptr_stats=True)

            t_ptr = [x.to(device=device) for x in c_item["t_ptr"]]
            t_rt = [x.to(device=device) for x in c_item["t_rt"]]
            t_act = [x.to(device=device) for x in c_item["t_act"]]

            l_s1_kl = torch.zeros((), device=device, dtype=torch.float32)
            l_s1_gt = torch.zeros((), device=device, dtype=torch.float32)
            for i, item in enumerate(batch):
                y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=device)
                l_s1_kl = (
                    l_s1_kl
                    + binary_kl_sum(t_ptr[i], s_ptr[i], mode="forward")
                    + categorical_kl(t_rt[i], s_rt[i], mode="forward")
                    + categorical_kl(t_act[i], s_act[i], mode="forward")
                )
                l_s1_gt = (
                    l_s1_gt
                    + binary_bce_sum(s_ptr[i], y_ptr)
                    + F.cross_entropy(s_rt[i].unsqueeze(0), torch.tensor([item["y_route"]], device=device))
                    + F.cross_entropy(s_act[i].unsqueeze(0), torch.tensor([item["y_action"]], device=device))
                )

            bsz = float(len(batch))
            l_s1_kl = l_s1_kl / bsz
            l_s1_gt = l_s1_gt / bsz

            h_t_ar_cpu = c_item["h_t_ar"]
            if ar_s is not None and y_ar is not None and h_t_ar_cpu is not None:
                with torch.no_grad():
                    ar_t = F.linear(h_t_ar_cpu.to(device=device, dtype=eval_dtype), t_lm_w, t_lm_b)
                l_rkl = topk_reverse_kl(ar_s, ar_t, k=cfg.opd_topk, temperature=opd_temp)
                l_ar_gt = F.cross_entropy(ar_s.float(), y_ar)
            else:
                l_rkl = torch.zeros((), device=device, dtype=torch.float32)
                l_ar_gt = torch.zeros((), device=device, dtype=torch.float32)

            total_l = s1_kl_w * l_s1_kl + s1_gt_w * l_s1_gt + 1.0 * l_rkl + cfg.ar_gt_weight * l_ar_gt
            win_len = _accum_window_len(step_idx, n_batches, cfg.grad_accum)
            (total_l / float(win_len)).backward()
            loss_sum += float(total_l.item())

            if step_idx % cfg.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(backbone_params + head_params, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if mid_step is not None and step_idx == mid_step:
                val_mid = trainer.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
                score_mid = _psd_valid_score(val_mid)
                history.append(
                    {
                        "epoch": round(ep - 0.5, 2),
                        "step": step_idx,
                        "train_loss": round(loss_sum / max(step_idx, 1), 4),
                        "valid": val_mid,
                        "valid_score": round(score_mid, 4),
                    }
                )
                if _is_better_psd_valid(val_mid, score_mid, best_valid, best_score, ptq_score):
                    best_score = score_mid
                    best_valid = dict(val_mid)
                    best_source = f"epoch_{ep}_mid"
                    best_model_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}
                    best_head_state = {k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()}
                student_model.train()
                if freeze_s1:
                    student_heads.eval()
                else:
                    student_heads.train()

        val = trainer.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
        score = _psd_valid_score(val)
        history.append(
            {
                "epoch": ep,
                "step": n_batches,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": n_ep_samples,
                "valid": val,
                "valid_score": round(score, 4),
            }
        )
        if _is_better_psd_valid(val, score, best_valid, best_score, ptq_score):
            best_score = score
            best_valid = dict(val)
            best_source = f"epoch_{ep}_end"
            best_model_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}
            best_head_state = {k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()}

    student_model.load_state_dict(best_model_state, strict=True)
    student_heads.load_state_dict(best_head_state, strict=True)

    if cfg.gradient_checkpointing:
        _set_gradient_checkpointing(student_model, False)

    final_valid = trainer.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
    n_unwrapped = unwrap_model_w4a16_ste(student_model)
    del epoch_caches, t_lm_w, t_lm_b, optimizer, scheduler, best_model_state, best_head_state
    cleanup_cuda()

    stats = {
        "stage": "3C_QAT",
        "qat_mode": "bf16_sr_full",
        "qat_optimizer": "BF16StochasticAdamW (full-param BF16 W4A16 STE + IEEE-754 stochastic rounding + FP32 heads + cached-teacher exact Self-OPD)",
        "student_dtype": str(student_dtype),
        "opd_temperature": float(opd_temp),
        "selected_checkpoint": best_source,
        "fell_back_to_ptq_valid": bool(best_source == "ptq_valid_floor"),
        "ptq_valid_score": round(ptq_score, 4),
        "qat_valid_score": round(_psd_valid_score(final_valid), 4),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "wrapped_modules": n_wrapped,
        "unwrapped_modules": n_unwrapped,
        "freeze_stage1_in_3c": freeze_s1,
        "ptq_valid": ptq_valid,
        "qat_valid": final_valid,
        "history": history,
    }
    return student_model, student_heads, stats


def _wrap_peft_base_layers_w4a16_ste(
    peft_model: nn.Module,
    *,
    group_size: int = 64,
    bits: int = 4,
    quantize_embed: bool = True,
    quantize_lm_head: Optional[bool] = None,
) -> int:
    """Wrap frozen base_layer nn.Linear inside PEFT LoRA modules, embed_tokens, and lm_head with W4A16 STE."""
    count = 0
    root = _get_base_lm(peft_model)
    backbone = getattr(root, "model", root)
    if quantize_embed and hasattr(backbone, "embed_tokens"):
        emb = getattr(backbone, "embed_tokens")
        if isinstance(emb, nn.Embedding) and emb.embedding_dim % group_size == 0:
            setattr(backbone, "embed_tokens", W4A16STEEmbedding(emb, group_size=group_size, bits=bits))
            count += 1
    for _name, mod in peft_model.named_modules():
        base_layer = getattr(mod, "base_layer", None)
        if isinstance(base_layer, nn.Linear) and base_layer.in_features % group_size == 0:
            setattr(mod, "base_layer", W4A16STELinear(base_layer, group_size=group_size, bits=bits))
            count += 1
    do_lm_head = bool(quantize_embed if quantize_lm_head is None else quantize_lm_head)
    lm_head = getattr(root, "lm_head", None)
    if (
        do_lm_head
        and isinstance(lm_head, nn.Linear)
        and not isinstance(lm_head, W4A16STELinear)
        and lm_head.in_features % group_size == 0
    ):
        q_head = W4A16STELinear(lm_head, group_size=group_size, bits=bits)
        emb_mod = getattr(backbone, "embed_tokens", None)
        tie_emb = bool(getattr(getattr(root, "config", None), "tie_word_embeddings", False))
        if tie_emb and isinstance(emb_mod, W4A16STEEmbedding) and emb_mod.weight.shape == q_head.weight.shape:
            q_head.weight = emb_mod.weight
        setattr(root, "lm_head", q_head)
        count += 1
    return count


def _unwrap_peft_base_layers_w4a16_ste(peft_model: nn.Module) -> int:
    """Restore plain nn.Linear / nn.Embedding inside PEFT LoRA modules (and lm_head) prior to merge_and_unload()."""
    count = 0
    root = _get_base_lm(peft_model)
    backbone = getattr(root, "model", root)
    if hasattr(backbone, "embed_tokens") and isinstance(backbone.embed_tokens, W4A16STEEmbedding):
        setattr(backbone, "embed_tokens", backbone.embed_tokens.to_embedding())
        count += 1
    for _name, mod in peft_model.named_modules():
        base_layer = getattr(mod, "base_layer", None)
        if isinstance(base_layer, W4A16STELinear):
            setattr(mod, "base_layer", base_layer.to_linear())
            count += 1
    lm_head = getattr(root, "lm_head", None)
    if isinstance(lm_head, W4A16STELinear):
        setattr(root, "lm_head", lm_head.to_linear())
        count += 1
    cfg = getattr(root, "config", None)
    if cfg is not None and getattr(cfg, "tie_word_embeddings", False) and hasattr(root, "tie_weights"):
        root.tie_weights()
    return count


def run_stage_3c_qat_lora_ste(
    trainer: PSDTrainer,
    fused_model_cpu: nn.Module,
    fused_heads_cpu: DualExternalHeads,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
    """Fallback Option B: LoRA-STE W4A16 Self-OPD QAT (< 45 GB VRAM, guaranteed fit)."""
    trainer._validate_heads(fused_heads_cpu)
    cfg = trainer.cfg
    device = trainer.device
    t0 = time.perf_counter()

    freeze_s1 = bool(cfg.freeze_stage1_in_3c)
    s1_kl_w = float(cfg.s1_kl_weight) if cfg.s1_kl_weight is not None else (2.0 if freeze_s1 else 1.0)
    s1_gt_w = float(cfg.s1_gt_weight) if cfg.s1_gt_weight is not None else (0.15 if freeze_s1 else 0.30)

    qat_bs = max(1, int(cfg.qat_batch_size))
    eval_dtype = trainer.amp_dtype if trainer.use_amp else torch.float32

    valid_batches = build_epoch_batches(
        valid_samples,
        trainer.encoder,
        batch_size=qat_bs,
        include_stage2=True,
        shuffle_candidates=False,
        shuffle_batches=False,
        seed=cfg.seed,
    )

    epoch_plans: List[Tuple[int, int, List[List[Dict[str, Any]]]]] = []
    for ep in range(1, cfg.epochs_3c + 1):
        rng_cf = random.Random(cfg.seed + 300 + ep * 29)
        ep_samples = apply_counterfactual_augmentation(
            train_samples,
            ratio=cfg.counterfactual_ratio,
            rng=rng_cf,
            abstain_route_idx=cfg.abstain_route_idx,
            abstain_action_idx=cfg.abstain_action_idx,
            preserve_catalog_size=cfg.preserve_catalog_size,
        )
        batches = build_epoch_batches(
            ep_samples,
            trainer.encoder,
            batch_size=qat_bs,
            include_stage2=True,
            shuffle_candidates=cfg.dynamic_shuffle,
            seed=cfg.seed + 300 + ep * 43,
        )
        epoch_plans.append((ep, len(ep_samples), batches))

    epoch_caches: List[List[Dict[str, Any]]] = []
    t_lm_w: Optional[torch.Tensor] = None
    t_lm_b: Optional[torch.Tensor] = None
    for _ep, _n_samp, batches in epoch_plans:
        cache, t_lm_w, t_lm_b = _precompute_teacher_epoch_cache(
            fused_model_cpu,
            fused_heads_cpu,
            batches,
            pad_id=trainer.pad_id,
            device=device,
            use_amp=trainer.use_amp,
            amp_dtype=trainer.amp_dtype,
        )
        epoch_caches.append(cache)
    assert t_lm_w is not None

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=list(cfg.lora_target_modules),
    )
    student_peft = get_peft_model(
        copy.deepcopy(fused_model_cpu).to(device=device, dtype=eval_dtype), lora_cfg
    ).to(device)
    n_wrapped = _wrap_peft_base_layers_w4a16_ste(
        student_peft,
        group_size=cfg.quant_group_size,
        bits=cfg.quant_bits,
        quantize_embed=cfg.quantize_embed,
    )
    student_heads = copy.deepcopy(fused_heads_cpu).to(device=device, dtype=torch.float32)
    for p in student_heads.parameters():
        p.requires_grad_(not freeze_s1)

    ptq_valid = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
    if cfg.gradient_checkpointing:
        _set_gradient_checkpointing(student_peft, True)

    lora_named_params = [(n, p) for n, p in student_peft.named_parameters() if p.requires_grad]
    head_named_params = [] if freeze_s1 else [(n, p) for n, p in student_heads.named_parameters() if p.requires_grad]
    lora_params = [p for _, p in lora_named_params]
    head_params = [p for _, p in head_named_params]
    lr_lora_qat = min(float(cfg.lr_3b_lora), float(cfg.lr_3c_backbone) * 5.0)
    opt_groups: List[Dict[str, Any]] = split_decay_param_groups(
        lora_named_params, lr=lr_lora_qat, weight_decay=cfg.weight_decay
    )
    if head_named_params:
        opt_groups.extend(
            split_decay_param_groups(head_named_params, lr=cfg.lr_3c_heads, weight_decay=cfg.weight_decay)
        )
    optimizer = torch.optim.AdamW(opt_groups)
    total_opt_steps = sum(math.ceil(len(batches) / cfg.grad_accum) for _, _, batches in epoch_plans)
    scheduler = _make_cosine_scheduler(optimizer, max(1, total_opt_steps), min_ratio=0.10)
    opd_temp = max(float(cfg.opd_temperature if cfg.opd_temperature is not None else 1.0), 1e-6)

    def _psd_valid_score(val_dict: Dict[str, float]) -> float:
        return float(
            val_dict["ptr_exact"]
            + val_dict["route_acc"]
            + val_dict["action_acc"]
            + val_dict.get("s2_seq_exact", 0.0)
        )

    def _is_better_psd_valid(
        cand_val: Dict[str, float],
        cand_score: float,
        cur_best_val: Dict[str, float],
        cur_best_score: float,
        floor_score: float,
    ) -> bool:
        if cand_score < floor_score - 1e-9:
            return False
        if cand_score > cur_best_score + 1e-6:
            return True
        if abs(cand_score - cur_best_score) <= 1e-6:
            return float(cand_val.get("loss_ar", 0.0)) < float(cur_best_val.get("loss_ar", 0.0))
        return False

    ptq_score = _psd_valid_score(ptq_valid)
    best_score = ptq_score
    best_valid: Dict[str, float] = dict(ptq_valid)
    best_source = "ptq_valid_floor"
    best_lora_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in student_peft.state_dict().items() if "lora_" in k
    }
    best_head_state: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()
    }

    history: List[Dict[str, Any]] = []
    for (ep, n_ep_samples, batches), cache in zip(epoch_plans, epoch_caches):
        student_peft.train()
        if freeze_s1:
            student_heads.eval()
        else:
            student_heads.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)
        ga = max(1, int(cfg.grad_accum))
        mid_step: Optional[int] = None
        if n_batches >= 2:
            cand_mid = ((n_batches // 2) // ga) * ga
            if cand_mid < 1:
                cand_mid = ga
            if cand_mid < n_batches:
                mid_step = cand_mid

        for step_idx, (batch, c_item) in enumerate(zip(batches, cache), start=1):
            input_ids = collate_encoded_batch(batch, trainer.pad_id, device)
            with torch.amp.autocast(device_type=device.type, dtype=trainer.amp_dtype, enabled=trainer.use_amp):
                h_s, ar_s, y_ar = forward_backbone_and_stage2(
                    student_peft, input_ids, batch, compute_s2=True, amp_dtype=trainer.amp_dtype
                )
            s_ptr, s_rt, s_act = forward_heads_batch(student_heads, h_s, batch, detach_ptr_stats=True)

            t_ptr = [x.to(device=device) for x in c_item["t_ptr"]]
            t_rt = [x.to(device=device) for x in c_item["t_rt"]]
            t_act = [x.to(device=device) for x in c_item["t_act"]]

            l_s1_kl = torch.zeros((), device=device, dtype=torch.float32)
            l_s1_gt = torch.zeros((), device=device, dtype=torch.float32)
            for i, item in enumerate(batch):
                y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=device)
                l_s1_kl = (
                    l_s1_kl
                    + binary_kl_sum(t_ptr[i], s_ptr[i], mode="forward")
                    + categorical_kl(t_rt[i], s_rt[i], mode="forward")
                    + categorical_kl(t_act[i], s_act[i], mode="forward")
                )
                l_s1_gt = (
                    l_s1_gt
                    + binary_bce_sum(s_ptr[i], y_ptr)
                    + F.cross_entropy(s_rt[i].unsqueeze(0), torch.tensor([item["y_route"]], device=device))
                    + F.cross_entropy(s_act[i].unsqueeze(0), torch.tensor([item["y_action"]], device=device))
                )

            bsz = float(len(batch))
            l_s1_kl = l_s1_kl / bsz
            l_s1_gt = l_s1_gt / bsz

            h_t_ar_cpu = c_item["h_t_ar"]
            if ar_s is not None and y_ar is not None and h_t_ar_cpu is not None:
                with torch.no_grad():
                    ar_t = F.linear(h_t_ar_cpu.to(device=device, dtype=eval_dtype), t_lm_w, t_lm_b)
                l_rkl = topk_reverse_kl(ar_s, ar_t, k=cfg.opd_topk, temperature=opd_temp)
                l_ar_gt = F.cross_entropy(ar_s.float(), y_ar)
            else:
                l_rkl = torch.zeros((), device=device, dtype=torch.float32)
                l_ar_gt = torch.zeros((), device=device, dtype=torch.float32)

            total_l = s1_kl_w * l_s1_kl + s1_gt_w * l_s1_gt + 1.0 * l_rkl + cfg.ar_gt_weight * l_ar_gt
            win_len = _accum_window_len(step_idx, n_batches, cfg.grad_accum)
            (total_l / float(win_len)).backward()
            loss_sum += float(total_l.item())

            if step_idx % cfg.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if mid_step is not None and step_idx == mid_step:
                val_mid = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
                score_mid = _psd_valid_score(val_mid)
                history.append(
                    {
                        "epoch": round(ep - 0.5, 2),
                        "step": step_idx,
                        "train_loss": round(loss_sum / max(step_idx, 1), 4),
                        "valid": val_mid,
                        "valid_score": round(score_mid, 4),
                    }
                )
                if _is_better_psd_valid(val_mid, score_mid, best_valid, best_score, ptq_score):
                    best_score = score_mid
                    best_valid = dict(val_mid)
                    best_source = f"epoch_{ep}_mid"
                    best_lora_state = {
                        k: v.detach().cpu().clone() for k, v in student_peft.state_dict().items() if "lora_" in k
                    }
                    best_head_state = {k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()}
                student_peft.train()
                if freeze_s1:
                    student_heads.eval()
                else:
                    student_heads.train()

        val = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
        score = _psd_valid_score(val)
        history.append(
            {
                "epoch": ep,
                "step": n_batches,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": n_ep_samples,
                "valid": val,
                "valid_score": round(score, 4),
            }
        )
        if _is_better_psd_valid(val, score, best_valid, best_score, ptq_score):
            best_score = score
            best_valid = dict(val)
            best_source = f"epoch_{ep}_end"
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in student_peft.state_dict().items() if "lora_" in k
            }
            best_head_state = {k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()}

    student_peft.load_state_dict(best_lora_state, strict=False)
    student_heads.load_state_dict(best_head_state, strict=True)

    if cfg.gradient_checkpointing:
        _set_gradient_checkpointing(student_peft, False)

    final_valid = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
    n_unwrapped = _unwrap_peft_base_layers_w4a16_ste(student_peft)
    qat_merged = student_peft.merge_and_unload()
    qat_merged.eval()
    del student_peft, epoch_caches, t_lm_w, t_lm_b, optimizer, scheduler, best_lora_state, best_head_state
    cleanup_cuda()

    stats = {
        "stage": "3C_QAT",
        "qat_mode": "lora_ste",
        "qat_optimizer": f"AdamW (LoRA-STE r={cfg.lora_r} lr={lr_lora_qat:.1e} on W4A16-STE frozen backbone + FP32 heads + cached-teacher exact Self-OPD)",
        "student_dtype": str(eval_dtype),
        "opd_temperature": float(opd_temp),
        "selected_checkpoint": best_source,
        "fell_back_to_ptq_valid": bool(best_source == "ptq_valid_floor"),
        "ptq_valid_score": round(ptq_score, 4),
        "qat_valid_score": round(_psd_valid_score(final_valid), 4),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "wrapped_modules": n_wrapped,
        "unwrapped_modules": n_unwrapped,
        "freeze_stage1_in_3c": freeze_s1,
        "ptq_valid": ptq_valid,
        "qat_valid": final_valid,
        "history": history,
    }
    return qat_merged, student_heads, stats


def resolve_official_bfcl_config(
    *,
    config_path: Optional[Path] = None,
    scale: str = "4b",
    repo_root: Path = REPO_ROOT,
) -> ExperimentConfig:
    """Resolve an official BFCL YAML config by explicit path or scale tag (``0.3b`` / ``4b`` / ``8b``)."""
    if config_path is not None:
        p = Path(config_path)
    else:
        key = str(scale).strip().lower()
        if key not in SCALE_TO_CONFIG:
            raise ValueError(f"Unsupported scale={scale!r}; expected one of {sorted(SCALE_TO_CONFIG.keys())}")
        p = repo_root / "configs" / "official_bfcl" / SCALE_TO_CONFIG[key]
    cfg = load_config_yaml(p)
    assert isinstance(cfg, ExperimentConfig), f"Expected ExperimentConfig in {p}"
    return cfg


def _format_bfcl_ar_prompt_and_target_ids(
    sample: CatalogSample,
    tokenizer: Any,
    *,
    shuffle_candidates: bool,
    rng: random.Random,
    eos_id: int,
) -> Dict[str, Any]:
    """Encode an official-BFCL AR+GBNF training sample matching ``ARConstrainedBaseline`` prompt formatting."""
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

    lines: List[str] = []
    if sample.system_header:
        lines.append(escape_control_tokens(sample.system_header.rstrip("\n")))
    for c in ordered_cands:
        grp = f" [{escape_control_tokens(c.group_id)}]" if c.group_id else ""
        lines.append(f"-{grp} {escape_control_tokens(c.item_id)} | {escape_control_tokens(c.text)}")
    prefix_text = "\n".join(lines) + "\n"

    suf_parts: List[str] = []
    if sample.context:
        suf_parts.append(f"Context: {escape_control_tokens(sample.context)}")
    suf_parts.append(f"Query: {escape_control_tokens(sample.query)}")
    suf_parts.append("Decision:")
    suffix_text = "\n".join(suf_parts)

    prompt_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False)) + list(
        tokenizer.encode(suffix_text, add_special_tokens=False)
    )

    gold_route = BFCL_ROUTE_LABELS[int(sample.route_idx)] if int(sample.route_idx) < len(BFCL_ROUTE_LABELS) else "abstain"
    target_ids: List[int] = []
    target_mask: List[int] = []

    if gold_route != "exec":
        t_ids = list(tokenizer.encode("ABSTAIN", add_special_tokens=False))
        target_ids.extend(t_ids)
        target_mask.extend([1] * len(t_ids))
    else:
        gold_calls = list(sample.metadata.get("gold_calls") or [])
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for gc in gold_calls:
            grouped[str(gc.get("item_id", ""))].append(dict(gc.get("arguments") or {}))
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


def train_bfcl_ar_lora(
    base_model_cpu: nn.Module,
    tokenizer: Any,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    *,
    train_cfg: PSDTrainConfig,
    device: torch.device,
    epochs_override: Optional[int] = None,
    snapshot_epochs: Sequence[int] = (),
    snapshot_out: Optional[Dict[int, Dict[str, Any]]] = None,
    save_adapter_dir: Optional[Path | str] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train compute-matched LoRA AR+GBNF baseline on official BFCL with repeated & parallel call support."""
    t0 = time.perf_counter()
    use_amp, amp_dtype = get_amp_settings(device, train_cfg.use_amp)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    n_epochs = int(epochs_override) if epochs_override is not None else int(train_cfg.epochs_3a + train_cfg.epochs_3b)
    snapshot_set = {int(e) for e in snapshot_epochs if 1 <= int(e) < n_epochs}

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
    lora_params = [p for p in peft_model.parameters() if p.requires_grad]

    valid_encoded = [
        _format_bfcl_ar_prompt_and_target_ids(
            s,
            tokenizer,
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

    optimizer = torch.optim.AdamW(
        split_decay_param_groups(
            [(n, p) for n, p in peft_model.named_parameters() if p.requires_grad],
            lr=train_cfg.lr_3a_lora,
            weight_decay=train_cfg.weight_decay,
        )
    )
    est_n = max(1, int(len(train_samples) * (1.0 + max(0.0, train_cfg.counterfactual_ratio))))
    steps_per_ep = math.ceil(math.ceil(est_n / train_cfg.batch_size) / train_cfg.grad_accum)
    scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * n_epochs))

    history: List[Dict[str, Any]] = []
    best_valid: Optional[Dict[str, float]] = None
    best_seq_exact = -1.0
    best_lora_state: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, n_epochs + 1):
        ep_t0 = time.perf_counter()
        rng_cf = random.Random(train_cfg.seed + 700 + ep * 13)
        ep_samples = apply_counterfactual_augmentation(
            train_samples,
            ratio=train_cfg.counterfactual_ratio,
            rng=rng_cf,
            abstain_route_idx=train_cfg.abstain_route_idx,
            abstain_action_idx=train_cfg.abstain_action_idx,
            preserve_catalog_size=train_cfg.preserve_catalog_size,
        )
        rng_shuf = random.Random(train_cfg.seed + 700 + ep * 17)
        encoded = [
            _format_bfcl_ar_prompt_and_target_ids(
                s,
                tokenizer,
                shuffle_candidates=train_cfg.dynamic_shuffle,
                rng=rng_shuf,
                eos_id=eos_id,
            )
            for s in ep_samples
        ]
        # Batch shuffle is strictly decoupled from dynamic_shuffle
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
            loss, _, _, _, _ = _forward_ar_sparse_loss(
                peft_model,
                batch,
                pad_id=pad_id,
                device=device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
            )
            win_len = _accum_window_len(step_idx, n_batches, train_cfg.grad_accum)
            (loss / float(win_len)).backward()
            loss_sum += float(loss.item())
            if step_idx % train_cfg.grad_accum == 0 or step_idx == n_batches:
                torch.nn.utils.clip_grad_norm_(lora_params, train_cfg.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        peft_model.eval()
        v_loss = 0.0
        v_tok_ok = v_tok_tot = v_seq_ok = v_seq_tot = 0
        with torch.no_grad():
            for vb in valid_batches:
                vl, tok_ok, tok_tot, seq_ok, seq_tot = _forward_ar_sparse_loss(
                    peft_model,
                    vb,
                    pad_id=pad_id,
                    device=device,
                    use_amp=use_amp,
                    amp_dtype=amp_dtype,
                )
                v_loss += float(vl.item())
                v_tok_ok += tok_ok
                v_tok_tot += tok_tot
                v_seq_ok += seq_ok
                v_seq_tot += seq_tot

        seq_exact = v_seq_ok / max(v_seq_tot, 1)
        tok_acc = v_tok_ok / max(v_tok_tot, 1)
        ep_sec = round(time.perf_counter() - ep_t0, 2)
        val_metrics = {
            "loss_ar": round(v_loss / max(len(valid_batches), 1), 4),
            "tok_acc": round(tok_acc, 4),
            "seq_exact": round(seq_exact, 4),
        }
        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": len(ep_samples),
                "valid": val_metrics,
                "wall_sec": ep_sec,
            }
        )
        _log(
            f"[AR+GBNF LoRA bfcl_official] ep {ep}/{n_epochs} "
            f"train_loss={history[-1]['train_loss']:.4f} val_loss={val_metrics['loss_ar']:.4f} "
            f"val_tok={tok_acc:.4f} val_seq={seq_exact:.4f} ({ep_sec}s)"
        )
        if _is_better_ar_valid(val_metrics, best_valid, tie_eps=0.005):
            best_valid = dict(val_metrics)
            best_seq_exact = float(val_metrics["seq_exact"])
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k
            }
        if ep in snapshot_set and snapshot_out is not None and best_lora_state is not None:
            snapshot_out[ep] = {
                "epoch": ep,
                "total_scheduled_epochs": n_epochs,
                "best_valid_seq_exact": round(best_seq_exact, 4),
                "best_valid_loss_ar": float(best_valid["loss_ar"]) if best_valid is not None else None,
                "lora_state": {k: v.clone() for k, v in best_lora_state.items()},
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
    cleanup_cuda()

    return fused_ar, {
        "stage": "AR_LORA",
        "epochs": n_epochs,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "best_valid_seq_exact": round(best_seq_exact, 4),
        "best_valid_loss_ar": float(best_valid["loss_ar"]) if best_valid is not None else None,
        "history": history,
    }


def _pull_to_local(src: Path, local_pull_dir: Optional[Path], rel_name: str) -> None:
    if local_pull_dir is None or not src.exists():
        return
    dst = Path(local_pull_dir) / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    _log(f"Pulled canonical artifact -> {dst}")


def run_official_bfcl_experiment(
    config: ExperimentConfig,
    *,
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    splits: Optional[Dict[str, List[CatalogSample]]] = None,
    base_model_cpu: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    model_path_override: Optional[str] = None,
    resume: bool = False,
    local_pull_dir: Optional[Path] = None,
    micro_batch_size: Optional[int] = None,
    qat_micro_batch_size: Optional[int] = None,
    gradient_checkpointing: Optional[bool] = None,
    gc_3c_only: bool = False,
    qat_mode: QATMode = "auto",
    run_training: bool = True,
    run_ar_qat: bool = True,
    save_fused_ckpt: bool = False,
    save_lora_adapters: bool = False,
    save_qat_backbone: bool = False,
    artifact_dir: Optional[Path] = None,
    ar_eval_snapshot_epochs: Sequence[int] = (),
    bfcl_syntax_mode: Optional[BFCLSyntaxMode] = None,
    allow_lora_ste_fallback: bool = True,
    allow_ar_qat_mode_switch: bool = True,
) -> Dict[str, Any]:
    """Run full official BFCL evaluation (AR+GBNF BF16/PTQ/QAT + Pointer-Only + PSD BF16/PTQ/QAT)."""
    out_path = out_dir / config.experiment_name / "results_summary.json"
    if resume and out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            has_ar_qat = (not run_ar_qat) or bool(existing.get("paradigms", {}).get("ar_gbnf_qat_w4a16"))
            audit_passed = bool(existing.get("leakage_audit", {}).get("rendered_prompt_audit_passed") is True)
            if (
                isinstance(existing, dict)
                and existing.get("schema_version")
                and existing.get("paradigms")
                and has_ar_qat
                and audit_passed
            ):
                _log(f"[RESUME] Skipping already-completed clean {config.experiment_name} ({out_path})")
                _pull_to_local(out_path, local_pull_dir, f"{config.experiment_name}/results_summary.json")
                return existing
            _log(
                f"[RESUME] Existing {out_path} failed clean resume gate "
                f"(has_ar_qat={has_ar_qat}, rendered_prompt_audit_passed={audit_passed}); re-running."
            )
        except Exception:
            pass

    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    cfg = copy.deepcopy(config)
    if bfcl_syntax_mode is not None:
        cfg.dataset.bfcl_syntax_mode = bfcl_syntax_mode
    cfg.train = apply_l4_microbatch_tuning(cfg.train, micro_batch_size)
    if gradient_checkpointing is not None:
        cfg.train.gradient_checkpointing = bool(gradient_checkpointing)
    if gc_3c_only:
        cfg.train.gradient_checkpointing = False

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _log(
        f"[{cfg.experiment_name}] TF32 policy: "
        f"cuda.matmul.allow_tf32={bool(torch.backends.cuda.matmul.allow_tf32)} "
        f"cudnn.allow_tf32={bool(torch.backends.cudnn.allow_tf32)}"
    )
    set_deterministic_seed(cfg.train.seed)

    model_load_source = model_path_override or cfg.model_name_or_path
    if base_model_cpu is None or tokenizer is None:
        base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_load_source, device=device)

    if splits is None:
        splits = load_benchmark_splits(cfg.benchmark, cfg.dataset)
    train_samples = splits["train"]
    valid_samples = splits["valid"]
    test_samples = splits["test"]

    leak_audit = audit_bfcl_schema_leakage(train_samples, valid_samples, test_samples)
    if not leak_audit["passed"]:
        raise RuntimeError(f"Official BFCL split-leakage audit FAILED: {leak_audit}")

    num_routes = len(BFCL_ROUTE_LABELS)
    num_actions = len(BFCL_ACTION_LABELS)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    use_amp, amp_dtype = get_amp_settings(device, cfg.train.use_amp)
    eval_dtype = amp_dtype if use_amp else torch.float32

    sentinel_and_heads = verify_tokenizer_sentinels_and_heads_report(
        tokenizer,
        base_model_cpu,
        num_routes=num_routes,
        num_actions=num_actions,
        train_cfg=cfg.train,
    )
    resolved_qat_mode = resolve_bfcl_psd_qat_mode(
        qat_mode,
        backbone_params_count=int(sentinel_and_heads["backbone_params"]),
        device=device,
    )
    _gpu_vram_gb_meta = _get_cuda_total_vram_gb(device)
    _is_high_vram_meta = _gpu_vram_gb_meta is not None and _gpu_vram_gb_meta >= 75.0
    effective_gc_3c_only = bool(
        gc_3c_only
        or (resolved_qat_mode == "bf16_sr_full" and not _is_high_vram_meta and not bool(cfg.train.gradient_checkpointing))
    )

    _log(
        f"[{cfg.experiment_name}] Splits: train={len(train_samples)} valid={len(valid_samples)} "
        f"test={len(test_samples)} | zero_leakage={leak_audit['passed']} | "
        f"zero_vocab_expansion={sentinel_and_heads['zero_vocab_expansion']} | "
        f"qat_mode={resolved_qat_mode} | gc_3c_only={effective_gc_3c_only} | model_src={model_load_source}"
    )

    paradigms: Dict[str, Any] = {}
    training_summary: Dict[str, Any] = {}
    ar_qat_oom_fallback = False

    # 1. AR+GBNF (BF16 + W4A16 PTQ + optional intermediate epoch snapshots + W4A16 QAT)
    task_artifact_dir = Path(artifact_dir) if artifact_dir is not None else (ckpt_dir / cfg.experiment_name)
    if "ar_gbnf" in cfg.paradigms:
        ar_snapshots: Dict[int, Dict[str, Any]] = {}
        if run_training and train_samples and valid_samples:
            ar_adapter_out = (task_artifact_dir / "ar_lora_adapter") if save_lora_adapters else None
            ar_lora_cfg = copy.deepcopy(cfg.train)
            ar_lora_oom_fallback = False
            while True:
                ar_snapshots.clear()
                ar_lora_oom = False
                try:
                    ar_fused_gpu, ar_stats = train_bfcl_ar_lora(
                        base_model_cpu,
                        tokenizer,
                        train_samples,
                        valid_samples,
                        train_cfg=ar_lora_cfg,
                        device=device,
                        snapshot_epochs=ar_eval_snapshot_epochs,
                        snapshot_out=ar_snapshots,
                        save_adapter_dir=ar_adapter_out,
                    )
                except torch.cuda.OutOfMemoryError as exc:
                    traceback.clear_frames(exc.__traceback__)
                    ar_lora_oom = True
                if not ar_lora_oom:
                    break
                cleanup_cuda()
                ar_lora_oom_fallback = True
                if not ar_lora_cfg.gradient_checkpointing:
                    ar_lora_cfg.gradient_checkpointing = True
                    _log(
                        f"[{cfg.experiment_name}] AR LoRA OOM -> retrying with grad_ckpt=True "
                        f"(bs={ar_lora_cfg.batch_size}, ga={ar_lora_cfg.grad_accum})"
                    )
                elif ar_lora_cfg.batch_size > 1:
                    eff_b = int(ar_lora_cfg.batch_size) * int(ar_lora_cfg.grad_accum)
                    ar_lora_cfg.batch_size = max(1, ar_lora_cfg.batch_size // 2)
                    ar_lora_cfg.grad_accum = max(1, eff_b // ar_lora_cfg.batch_size)
                    _log(
                        f"[{cfg.experiment_name}] AR LoRA OOM -> halving bs={ar_lora_cfg.batch_size}, "
                        f"ga={ar_lora_cfg.grad_accum} (grad_ckpt=True)"
                    )
                else:
                    raise torch.cuda.OutOfMemoryError(
                        f"[{cfg.experiment_name}] AR LoRA OOM at minimum config (bs=1, grad_ckpt=True)"
                    )
            if ar_lora_oom_fallback:
                ar_stats["oom_fallback"] = True
            training_summary["ar_lora"] = ar_stats
            ar_eval_mode = "lora_finetuned_constrained"
        else:
            ar_fused_gpu = copy.deepcopy(base_model_cpu).to(device=device, dtype=eval_dtype)
            ar_fused_gpu.eval()
            ar_eval_mode = "zero_shot_constrained"

        _log(f"[{cfg.experiment_name}] Evaluating ar_gbnf (BF16)...")
        ar_pred_bf16 = ARConstrainedBaseline(
            ar_fused_gpu,
            tokenizer,
            benchmark="bfcl_official",
            constrain_mode="gbnf_trie",
            max_id_steps=cfg.eval.max_ar_id_steps,
            max_arg_steps=cfg.eval.max_stage2_steps,
            max_calls=cfg.eval.max_ar_calls,
            device=device,
        )
        ar_bf16_entry = evaluate_predictor_suite(
            "bfcl_official", ar_pred_bf16, test_samples, cfg.eval, precision="bf16"
        )
        ar_bf16_entry["eval_mode"] = ar_eval_mode
        paradigms["ar_gbnf"] = ar_bf16_entry
        _log(
            f"[{cfg.experiment_name}] ar_gbnf BF16 -> ast_acc={ar_bf16_entry['metrics']['ast_acc_pct']}% "
            f"subsets={ar_bf16_entry['metrics']['subset_ast_acc_pct']}"
        )

        ar_fused_cpu = ar_fused_gpu.to("cpu")
        if save_fused_ckpt and run_training:
            ar_ckpt_dir = ckpt_dir / cfg.experiment_name / "ar_fused_model"
            ar_ckpt_dir.mkdir(parents=True, exist_ok=True)
            ar_fused_cpu.save_pretrained(ar_ckpt_dir)
            tokenizer.save_pretrained(ar_ckpt_dir)
            _log(f"[{cfg.experiment_name}] Saved fused AR checkpoint -> {ar_ckpt_dir}")
        del ar_fused_gpu, ar_pred_bf16
        cleanup_cuda()

        if "ptq_w4a16" in cfg.precision_variants:
            _log(f"[{cfg.experiment_name}] Evaluating ar_gbnf_ptq_w4a16...")
            ar_ptq_gpu = prepare_w4a16_eval_model(
                ar_fused_cpu,
                bits=cfg.train.quant_bits,
                group_size=cfg.train.quant_group_size,
                quantize_embed=cfg.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            ar_pred_ptq = ARConstrainedBaseline(
                ar_ptq_gpu,
                tokenizer,
                benchmark="bfcl_official",
                constrain_mode="gbnf_trie",
                max_id_steps=cfg.eval.max_ar_id_steps,
                max_arg_steps=cfg.eval.max_stage2_steps,
                max_calls=cfg.eval.max_ar_calls,
                device=device,
            )
            ar_ptq_entry = evaluate_predictor_suite(
                "bfcl_official", ar_pred_ptq, test_samples, cfg.eval, precision="ptq_w4a16"
            )
            ar_ptq_entry["eval_mode"] = ar_eval_mode
            paradigms["ar_gbnf_ptq_w4a16"] = ar_ptq_entry
            _log(
                f"[{cfg.experiment_name}] ar_gbnf PTQ -> ast_acc={ar_ptq_entry['metrics']['ast_acc_pct']}%"
            )
            del ar_ptq_gpu, ar_pred_ptq
            cleanup_cuda()

        if "qat_w4a16" in cfg.precision_variants and run_ar_qat:
            ar_qat_mode_req: Literal["auto", "standard", "bf16_sr_full"] = (
                "bf16_sr_full" if qat_mode == "lora_ste" else qat_mode
            )
            ar_qat_mode = resolve_ar_qat_mode(
                ar_qat_mode_req,
                backbone_params_count=int(sentinel_and_heads["backbone_params"]),
                device=device,
            )
            if run_training and train_samples and valid_samples:
                ar_qat_cfg = copy.deepcopy(cfg.train)
                gpu_vram_gb = _get_cuda_total_vram_gb(device)
                is_high_vram = gpu_vram_gb is not None and gpu_vram_gb >= 75.0
                if gc_3c_only or (ar_qat_mode == "bf16_sr_full" and not is_high_vram):
                    ar_qat_cfg.gradient_checkpointing = True
                if qat_micro_batch_size is not None and qat_micro_batch_size > 0:
                    qbs = int(qat_micro_batch_size)
                    eff_qat = int(ar_qat_cfg.qat_batch_size) * int(ar_qat_cfg.grad_accum)
                    ar_qat_cfg.qat_batch_size = qbs
                    ar_qat_cfg.grad_accum = max(1, eff_qat // qbs)
                    if eff_qat % qbs != 0:
                        _log(
                            f"[{cfg.experiment_name}] WARNING: eff_qat={eff_qat} not divisible by "
                            f"qat_micro_batch_size={qbs}; using floor-div grad_accum={ar_qat_cfg.grad_accum} "
                            f"(effective qat batch={qbs * ar_qat_cfg.grad_accum})."
                        )
                cur_ar_qat_mode: Literal["standard", "bf16_sr_full"] = ar_qat_mode
                while True:
                    _log(
                        f"[{cfg.experiment_name}] Fair AR+GBNF Stage-3C W4A16 Self-OPD QAT "
                        f"(mode={cur_ar_qat_mode}, ep={ar_qat_cfg.epochs_3c}, lr={ar_qat_cfg.lr_3c_backbone}, "
                        f"qat_bs={ar_qat_cfg.qat_batch_size}, ga={ar_qat_cfg.grad_accum}, "
                        f"grad_ckpt={ar_qat_cfg.gradient_checkpointing})..."
                    )
                    ar_qat_oom = False
                    try:
                        ar_qat_trained_gpu, ar_qat_stats = train_ar_gbnf_qat_w4a16(
                            ar_fused_cpu,
                            tokenizer,
                            train_samples,
                            valid_samples,
                            benchmark="bfcl_official",
                            train_cfg=ar_qat_cfg,
                            device=device,
                            qat_mode=cur_ar_qat_mode,
                        )
                    except torch.cuda.OutOfMemoryError as exc:
                        traceback.clear_frames(exc.__traceback__)
                        ar_qat_oom = True
                    if not ar_qat_oom:
                        break
                    cleanup_cuda()
                    ar_qat_oom_fallback = True
                    if not ar_qat_cfg.gradient_checkpointing:
                        ar_qat_cfg.gradient_checkpointing = True
                        _log(
                            f"[{cfg.experiment_name}] AR QAT {cur_ar_qat_mode} OOM with grad_ckpt=False -> "
                            f"retrying {cur_ar_qat_mode} with grad_ckpt=True "
                            f"(qat_bs={ar_qat_cfg.qat_batch_size}, grad_accum={ar_qat_cfg.grad_accum})"
                        )
                    elif ar_qat_cfg.qat_batch_size > 1:
                        fallback_bs = max(1, ar_qat_cfg.qat_batch_size // 2)
                        eff_qat = int(ar_qat_cfg.qat_batch_size) * int(ar_qat_cfg.grad_accum)
                        ar_qat_cfg.qat_batch_size = fallback_bs
                        ar_qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
                        ar_qat_cfg.gradient_checkpointing = True
                        _log(
                            f"[{cfg.experiment_name}] AR QAT {cur_ar_qat_mode} OOM -> halving micro-batch "
                            f"(qat_bs={ar_qat_cfg.qat_batch_size}, grad_accum={ar_qat_cfg.grad_accum}, grad_ckpt=True)"
                        )
                    elif allow_ar_qat_mode_switch and cur_ar_qat_mode != "bf16_sr_full":
                        cur_ar_qat_mode = "bf16_sr_full"
                        ar_qat_cfg.gradient_checkpointing = True
                        _log(
                            f"[{cfg.experiment_name}] AR QAT OOM at qat_bs=1 (allow_ar_qat_mode_switch=True) -> "
                            "switching to bf16_sr_full (qat_bs=1, grad_ckpt=True)"
                        )
                    else:
                        raise RuntimeError(
                            f"[{cfg.experiment_name}] AR QAT OOM already at minimum config "
                            f"({cur_ar_qat_mode}, qat_bs={ar_qat_cfg.qat_batch_size}, grad_ckpt=True); "
                            "refusing silent mode switch or identical retry."
                        )
                if ar_qat_oom_fallback:
                    ar_qat_stats["oom_fallback"] = True
                training_summary["ar_qat"] = ar_qat_stats
                ar_qat_cpu = ar_qat_trained_gpu.to(device="cpu", dtype=eval_dtype)
                if save_qat_backbone:
                    ar_qat_dir = task_artifact_dir / "ar_qat_fused_model"
                    ar_qat_dir.mkdir(parents=True, exist_ok=True)
                    ar_qat_cpu.save_pretrained(ar_qat_dir, safe_serialization=True)
                    if hasattr(tokenizer, "save_pretrained"):
                        tokenizer.save_pretrained(ar_qat_dir)
                    _log(f"[{cfg.experiment_name}] Saved AR QAT backbone -> {ar_qat_dir}")
                del ar_qat_trained_gpu
                cleanup_cuda()
                ar_qat_eval_mode = "full_param_self_opd_qat_constrained"
            else:
                ar_qat_cpu = ar_fused_cpu
                ar_qat_eval_mode = ar_eval_mode

            _log(f"[{cfg.experiment_name}] Evaluating ar_gbnf_qat_w4a16...")
            ar_qat_gpu = prepare_w4a16_eval_model(
                ar_qat_cpu,
                bits=cfg.train.quant_bits,
                group_size=cfg.train.quant_group_size,
                quantize_embed=cfg.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            ar_pred_qat = ARConstrainedBaseline(
                ar_qat_gpu,
                tokenizer,
                benchmark="bfcl_official",
                constrain_mode="gbnf_trie",
                max_id_steps=cfg.eval.max_ar_id_steps,
                max_arg_steps=cfg.eval.max_stage2_steps,
                max_calls=cfg.eval.max_ar_calls,
                device=device,
            )
            ar_qat_entry = evaluate_predictor_suite(
                "bfcl_official", ar_pred_qat, test_samples, cfg.eval, precision="qat_w4a16"
            )
            ar_qat_entry["eval_mode"] = ar_qat_eval_mode
            attach_qat_selection_provenance(ar_qat_entry, training_summary.get("ar_qat"))
            paradigms["ar_gbnf_qat_w4a16"] = ar_qat_entry
            _log(
                f"[{cfg.experiment_name}] ar_gbnf QAT -> ast_acc={ar_qat_entry['metrics']['ast_acc_pct']}%"
            )
            del ar_qat_gpu, ar_pred_qat
            if ar_qat_cpu is not ar_fused_cpu:
                del ar_qat_cpu
            cleanup_cuda()

        # Evaluate any captured intermediate AR LoRA epoch snapshots (e.g. epoch 4 during a 6-epoch run)
        if ar_snapshots:
            snap_lora_cfg = LoraConfig(
                r=cfg.train.lora_r,
                lora_alpha=cfg.train.lora_alpha,
                lora_dropout=cfg.train.lora_dropout,
                bias="none",
                target_modules=list(cfg.train.lora_target_modules),
            )
            for snap_ep in sorted(ar_snapshots.keys()):
                snap_info = ar_snapshots[snap_ep]
                _log(
                    f"[{cfg.experiment_name}] Evaluating intermediate AR+GBNF snapshot at epoch {snap_ep} "
                    f"(best_valid_seq_exact={snap_info['best_valid_seq_exact']})..."
                )
                snap_peft = get_peft_model(copy.deepcopy(base_model_cpu), snap_lora_cfg)
                snap_peft.load_state_dict(snap_info["lora_state"], strict=False)
                snap_cpu = snap_peft.merge_and_unload()
                snap_cpu.eval()
                del snap_peft

                snap_meta = {
                    "snapshot_epoch": int(snap_ep),
                    "total_scheduled_epochs": int(snap_info["total_scheduled_epochs"]),
                    "best_valid_seq_exact": float(snap_info["best_valid_seq_exact"]),
                    "best_valid_loss_ar": snap_info.get("best_valid_loss_ar"),
                }

                snap_eval_cfg = copy.deepcopy(cfg.eval)
                snap_eval_cfg.run_permutation = False
                snap_eval_cfg.run_latency = False

                snap_gpu = snap_cpu.to(device=device, dtype=eval_dtype)
                snap_pred_bf16 = ARConstrainedBaseline(
                    snap_gpu,
                    tokenizer,
                    benchmark="bfcl_official",
                    constrain_mode="gbnf_trie",
                    max_id_steps=cfg.eval.max_ar_id_steps,
                    max_arg_steps=cfg.eval.max_stage2_steps,
                    max_calls=cfg.eval.max_ar_calls,
                    device=device,
                )
                snap_bf16_entry = evaluate_predictor_suite(
                    "bfcl_official", snap_pred_bf16, test_samples, snap_eval_cfg, precision="bf16"
                )
                snap_bf16_entry["eval_mode"] = ar_eval_mode
                snap_bf16_entry["snapshot_meta"] = snap_meta
                paradigms[f"ar_gbnf_ep{snap_ep}"] = snap_bf16_entry
                snap_gpu.to("cpu")
                del snap_gpu, snap_pred_bf16
                cleanup_cuda()

                if "ptq_w4a16" in cfg.precision_variants:
                    snap_ptq_gpu = prepare_w4a16_eval_model(
                        snap_cpu,
                        bits=cfg.train.quant_bits,
                        group_size=cfg.train.quant_group_size,
                        quantize_embed=cfg.train.quantize_embed,
                        device=device,
                        eval_dtype=eval_dtype,
                    )
                    snap_pred_ptq = ARConstrainedBaseline(
                        snap_ptq_gpu,
                        tokenizer,
                        benchmark="bfcl_official",
                        constrain_mode="gbnf_trie",
                        max_id_steps=cfg.eval.max_ar_id_steps,
                        max_arg_steps=cfg.eval.max_stage2_steps,
                        max_calls=cfg.eval.max_ar_calls,
                        device=device,
                    )
                    snap_ptq_entry = evaluate_predictor_suite(
                        "bfcl_official", snap_pred_ptq, test_samples, snap_eval_cfg, precision="ptq_w4a16"
                    )
                    snap_ptq_entry["eval_mode"] = ar_eval_mode
                    snap_ptq_entry["snapshot_meta"] = snap_meta
                    paradigms[f"ar_gbnf_ptq_w4a16_ep{snap_ep}"] = snap_ptq_entry
                    del snap_ptq_gpu, snap_pred_ptq
                    cleanup_cuda()

                del snap_cpu
                cleanup_cuda()
            ar_snapshots.clear()

        del ar_fused_cpu
        cleanup_cuda()

    # 2. PSD 3-Stage Training + Pointer-Only + PSD (BF16 / PTQ W4A16 / QAT W4A16)
    need_stage1 = any(p in ("pointer_only", "psd") for p in cfg.paradigms)
    need_qat = ("psd" in cfg.paradigms) and ("qat_w4a16" in cfg.precision_variants)

    if need_stage1:
        # Re-seed deterministically so PSD initialization and training are invariant to prior AR runs
        set_deterministic_seed(cfg.train.seed)
        encoder = PSDTrainer.build_encoder(cfg.train, tokenizer)
        trainer = PSDTrainer(cfg.train, encoder, pad_id=pad_id, device=device)
        hidden_size = int(getattr(getattr(base_model_cpu, "config", None), "hidden_size"))

        if run_training and train_samples and valid_samples:
            s3a_cfg = copy.deepcopy(cfg.train)
            s3a_oom_fallback = False
            while True:
                set_deterministic_seed(s3a_cfg.seed)
                s3a_trainer = PSDTrainer(s3a_cfg, encoder, pad_id=pad_id, device=device)
                heads = s3a_trainer.build_heads(
                    hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions
                ).to(device)
                peft_model = s3a_trainer.attach_single_lora(copy.deepcopy(base_model_cpu)).to(device)
                _log(
                    f"[{cfg.experiment_name}] Stage 3A ({s3a_cfg.epochs_3a} ep, "
                    f"bs={s3a_cfg.batch_size}, ga={s3a_cfg.grad_accum}, gc={s3a_cfg.gradient_checkpointing})..."
                )
                s3a_oom = False
                try:
                    s3a = s3a_trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
                except torch.cuda.OutOfMemoryError as exc:
                    traceback.clear_frames(exc.__traceback__)
                    s3a_oom = True
                if not s3a_oom:
                    break
                del peft_model, heads
                cleanup_cuda()
                s3a_oom_fallback = True
                if not s3a_cfg.gradient_checkpointing:
                    s3a_cfg.gradient_checkpointing = True
                    _log(f"[{cfg.experiment_name}] Stage 3A OOM -> retrying cleanly with grad_ckpt=True")
                elif s3a_cfg.batch_size > 1:
                    eff_b = int(s3a_cfg.batch_size) * int(s3a_cfg.grad_accum)
                    s3a_cfg.batch_size = max(1, s3a_cfg.batch_size // 2)
                    s3a_cfg.grad_accum = max(1, eff_b // s3a_cfg.batch_size)
                    _log(
                        f"[{cfg.experiment_name}] Stage 3A OOM -> retrying cleanly with "
                        f"bs={s3a_cfg.batch_size}, ga={s3a_cfg.grad_accum}, grad_ckpt=True"
                    )
                else:
                    raise torch.cuda.OutOfMemoryError(
                        f"[{cfg.experiment_name}] Stage 3A OOM at minimum config (bs=1, grad_ckpt=True)"
                    )
            if s3a_oom_fallback:
                s3a["oom_fallback"] = True
            training_summary["stage_3a"] = s3a
            _log(
                f"[{cfg.experiment_name}] Stage 3A done in {s3a['wall_sec']}s "
                f"(best_score={s3a['best_score']}, peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
            )

            # Preserve exact-dtype (FP32) trainable LoRA + heads snapshots on CPU BEFORE Stage-3B
            # so OOM retries never load BF16-truncated weights from frozen teacher t3a_m.
            s3a_lora_snap_cpu = {
                k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k
            }
            s3a_heads_snap_cpu = {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}
            t3a_m, t3a_h = s3a_trainer._clone_frozen_teacher(peft_model, heads)
            s3b_cfg = copy.deepcopy(s3a_cfg)
            s3b_oom_fallback = False
            while True:
                s3b_trainer = PSDTrainer(s3b_cfg, encoder, pad_id=pad_id, device=device)
                _log(
                    f"[{cfg.experiment_name}] Stage 3B ({s3b_cfg.epochs_3b} ep, lambda_kl={s3b_cfg.lambda_kl}, "
                    f"bs={s3b_cfg.batch_size}, ga={s3b_cfg.grad_accum}, gc={s3b_cfg.gradient_checkpointing})..."
                )
                s3b_oom = False
                try:
                    s3b = s3b_trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
                except torch.cuda.OutOfMemoryError as exc:
                    traceback.clear_frames(exc.__traceback__)
                    s3b_oom = True
                if not s3b_oom:
                    break
                cleanup_cuda()
                s3b_oom_fallback = True
                # Restore exact-dtype (FP32) post-3A LoRA + heads snapshots before clean retry
                peft_model.load_state_dict(s3a_lora_snap_cpu, strict=False)
                heads.load_state_dict(s3a_heads_snap_cpu, strict=True)
                if not s3b_cfg.gradient_checkpointing:
                    s3b_cfg.gradient_checkpointing = True
                    _log(
                        f"[{cfg.experiment_name}] Stage 3B OOM -> restored exact-dtype post-3A weights and "
                        f"retrying with grad_ckpt=True"
                    )
                elif s3b_cfg.batch_size > 1:
                    eff_b = int(s3b_cfg.batch_size) * int(s3b_cfg.grad_accum)
                    s3b_cfg.batch_size = max(1, s3b_cfg.batch_size // 2)
                    s3b_cfg.grad_accum = max(1, eff_b // s3b_cfg.batch_size)
                    _log(
                        f"[{cfg.experiment_name}] Stage 3B OOM -> restored exact-dtype post-3A weights and "
                        f"retrying with bs={s3b_cfg.batch_size}, ga={s3b_cfg.grad_accum}, grad_ckpt=True"
                    )
                else:
                    raise torch.cuda.OutOfMemoryError(
                        f"[{cfg.experiment_name}] Stage 3B OOM at minimum config (bs=1, grad_ckpt=True)"
                    )
            if s3b_oom_fallback:
                s3b["oom_fallback"] = True
            training_summary["stage_3b"] = s3b
            _log(
                f"[{cfg.experiment_name}] Stage 3B done in {s3b['wall_sec']}s "
                f"(best_score={s3b['best_score']}, peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
            )
            del t3a_m, t3a_h, s3a_lora_snap_cpu, s3a_heads_snap_cpu
            cleanup_cuda()

            task_ckpt = task_artifact_dir
            task_ckpt.mkdir(parents=True, exist_ok=True)
            if save_lora_adapters:
                psd_adapter_dir = task_ckpt / "psd_lora_adapter"
                psd_adapter_dir.mkdir(parents=True, exist_ok=True)
                peft_model.save_pretrained(psd_adapter_dir)
                _log(f"[{cfg.experiment_name}] Saved PSD LoRA adapter -> {psd_adapter_dir}")

            fused_model = peft_model.merge_and_unload()
            fused_model.eval()
            fused_heads_cpu = copy.deepcopy(heads).to("cpu")
            fused_heads_cpu.eval()
            fused_model_cpu = fused_model.to("cpu")
            del peft_model, heads, fused_model
            cleanup_cuda()

            fused_heads_cpu.save_safetensors(task_ckpt / "fused_heads.safetensors")
            if save_fused_ckpt:
                psd_ckpt_dir = task_ckpt / "fused_model"
                psd_ckpt_dir.mkdir(parents=True, exist_ok=True)
                fused_model_cpu.save_pretrained(psd_ckpt_dir)
                tokenizer.save_pretrained(psd_ckpt_dir)
                _log(f"[{cfg.experiment_name}] Saved fused PSD checkpoint -> {psd_ckpt_dir}")

            qat_model_cpu: Optional[nn.Module] = None
            qat_heads_cpu: Optional[DualExternalHeads] = None
            if need_qat:
                qat_cfg = copy.deepcopy(cfg.train)
                gpu_vram_gb = _get_cuda_total_vram_gb(device)
                is_high_vram = gpu_vram_gb is not None and gpu_vram_gb >= 75.0
                if gc_3c_only or (resolved_qat_mode == "bf16_sr_full" and not is_high_vram):
                    qat_cfg.gradient_checkpointing = True
                if qat_micro_batch_size is not None and qat_micro_batch_size > 0:
                    qbs = int(qat_micro_batch_size)
                    eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
                    qat_cfg.qat_batch_size = qbs
                    qat_cfg.grad_accum = max(1, eff_qat // qbs)
                    if eff_qat % qbs != 0:
                        _log(
                            f"[{cfg.experiment_name}] WARNING: eff_qat={eff_qat} not divisible by "
                            f"qat_micro_batch_size={qbs}; using floor-div grad_accum={qat_cfg.grad_accum} "
                            f"(effective qat batch={qbs * qat_cfg.grad_accum})."
                        )
                qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)
                _log(
                    f"[{cfg.experiment_name}] Stage 3C W4A16 Self-OPD QAT (mode={resolved_qat_mode}, "
                    f"ep={qat_cfg.epochs_3c}, qat_bs={qat_cfg.qat_batch_size}, "
                    f"qat_accum={qat_cfg.grad_accum}, grad_ckpt={qat_cfg.gradient_checkpointing})..."
                )
                if resolved_qat_mode == "bf16_sr_full":
                    s3c_oom_fallback = False
                    while True:
                        qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)
                        s3c_oom = False
                        try:
                            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_bf16_sr(
                                qat_trainer, fused_model_cpu, fused_heads_cpu, train_samples, valid_samples
                            )
                        except torch.cuda.OutOfMemoryError as exc:
                            traceback.clear_frames(exc.__traceback__)
                            s3c_oom = True
                        if not s3c_oom:
                            break
                        cleanup_cuda()
                        s3c_oom_fallback = True
                        if not qat_cfg.gradient_checkpointing:
                            qat_cfg.gradient_checkpointing = True
                            _log(
                                f"[{cfg.experiment_name}] Stage 3C bf16_sr_full OOM -> retrying with "
                                f"grad_ckpt=True (qat_bs={qat_cfg.qat_batch_size}, grad_accum={qat_cfg.grad_accum})"
                            )
                        elif qat_cfg.qat_batch_size > 1:
                            fallback_bs = max(1, qat_cfg.qat_batch_size // 2)
                            eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
                            qat_cfg.qat_batch_size = fallback_bs
                            qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
                            qat_cfg.gradient_checkpointing = True
                            _log(
                                f"[{cfg.experiment_name}] Stage 3C bf16_sr_full OOM -> retrying bf16_sr_full "
                                f"with halved micro-batch (qat_bs={qat_cfg.qat_batch_size}, "
                                f"grad_accum={qat_cfg.grad_accum}, grad_ckpt=True)"
                            )
                        elif allow_lora_ste_fallback:
                            _log(
                                f"[{cfg.experiment_name}] Stage 3C bf16_sr_full OOM at qat_bs={qat_cfg.qat_batch_size} -> falling back cleanly to lora_ste"
                            )
                            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_lora_ste(
                                qat_trainer, fused_model_cpu, fused_heads_cpu, train_samples, valid_samples
                            )
                            resolved_qat_mode = "lora_ste"
                            break
                        else:
                            raise RuntimeError(
                                f"[{cfg.experiment_name}] Stage 3C bf16_sr_full OOM at minimum config "
                                f"(qat_bs=1, grad_ckpt=True); refusing silent downgrade to lora_ste."
                            )
                    if s3c_oom_fallback:
                        s3c["oom_fallback"] = True
                elif resolved_qat_mode == "lora_ste":
                    qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_lora_ste(
                        qat_trainer, fused_model_cpu, fused_heads_cpu, train_samples, valid_samples
                    )
                else:
                    s3c_std_oom = False
                    try:
                        qat_model_gpu, qat_heads_gpu, s3c = qat_trainer.run_stage_3c_qat(
                            fused_model_cpu, fused_heads_cpu, train_samples, valid_samples
                        )
                    except torch.cuda.OutOfMemoryError as exc:
                        traceback.clear_frames(exc.__traceback__)
                        s3c_std_oom = True
                    if s3c_std_oom:
                        cleanup_cuda()
                        fallback_bs = max(1, qat_cfg.qat_batch_size // 2)
                        eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
                        qat_cfg.qat_batch_size = fallback_bs
                        qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
                        qat_cfg.gradient_checkpointing = True
                        _log(
                            f"[{cfg.experiment_name}] Stage 3C standard OOM -> retrying with bf16_sr_full "
                            f"(qat_bs={qat_cfg.qat_batch_size}, grad_accum={qat_cfg.grad_accum}, grad_ckpt=True)"
                        )
                        qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)
                        qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_bf16_sr(
                            qat_trainer, fused_model_cpu, fused_heads_cpu, train_samples, valid_samples
                        )
                        s3c["oom_fallback"] = True
                        resolved_qat_mode = "bf16_sr_full"
                        if not bool(cfg.train.gradient_checkpointing):
                            effective_gc_3c_only = True
                training_summary["stage_3c"] = s3c
                _log(
                    f"[{cfg.experiment_name}] Stage 3C ({s3c.get('qat_mode', 'standard')}) done in {s3c['wall_sec']}s "
                    f"(ptq_valid={s3c['ptq_valid']}, qat_valid={s3c['qat_valid']}, "
                    f"peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
                )
                qat_heads_cpu = qat_heads_gpu.to("cpu")
                qat_heads_cpu.save_safetensors(task_ckpt / "qat_heads.safetensors")
                qat_model_cpu = qat_model_gpu.to(device="cpu", dtype=eval_dtype)
                if save_qat_backbone:
                    psd_qat_dir = task_ckpt / "psd_qat_fused_model"
                    psd_qat_dir.mkdir(parents=True, exist_ok=True)
                    qat_model_cpu.save_pretrained(psd_qat_dir, safe_serialization=True)
                    if hasattr(tokenizer, "save_pretrained"):
                        tokenizer.save_pretrained(psd_qat_dir)
                    _log(f"[{cfg.experiment_name}] Saved PSD QAT backbone -> {psd_qat_dir}")
                del qat_model_gpu, qat_heads_gpu
                cleanup_cuda()
        else:
            fused_model_cpu = copy.deepcopy(base_model_cpu).to("cpu")
            fused_heads_cpu = trainer.build_heads(
                hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions
            ).to("cpu")
            qat_model_cpu = fused_model_cpu
            qat_heads_cpu = fused_heads_cpu

        # Evaluate BF16 fused backbone: pointer_only + psd_bf16
        fused_gpu = fused_model_cpu.to(device=device, dtype=eval_dtype)
        fused_gpu.eval()
        fused_h_gpu = fused_heads_cpu.to(device=device, dtype=torch.float32)
        fused_h_gpu.eval()

        if "pointer_only" in cfg.paradigms:
            _log(f"[{cfg.experiment_name}] Evaluating pointer_only (BF16)...")
            ptr_pred = PointerOnlyBaseline(
                fused_gpu,
                fused_h_gpu,
                encoder,
                benchmark="bfcl_official",
                device=device,
            )
            ptr_pred.fit_calibration_and_policy(
                valid_samples,
                fit_calibration=cfg.eval.fit_calibration,
                fit_policy=cfg.eval.fit_policy,
                tau=cfg.eval.tau,
            )
            paradigms["pointer_only"] = evaluate_predictor_suite(
                "bfcl_official", ptr_pred, test_samples, cfg.eval, precision="bf16"
            )
            del ptr_pred

        if "psd" in cfg.paradigms and "bf16" in cfg.precision_variants:
            _log(f"[{cfg.experiment_name}] Evaluating psd_bf16...")
            psd_bf16 = PSDPredictor(
                fused_gpu,
                fused_h_gpu,
                encoder,
                tokenizer,
                benchmark="bfcl_official",
                precision="bf16",
                max_stage2_steps=cfg.eval.max_stage2_steps,
                device=device,
                bfcl_syntax_mode=cfg.dataset.bfcl_syntax_mode,
            )
            psd_bf16.fit_calibration_and_policy(
                valid_samples,
                fit_calibration=cfg.eval.fit_calibration,
                fit_policy=cfg.eval.fit_policy,
                tau=cfg.eval.tau,
            )
            paradigms["psd_bf16"] = evaluate_predictor_suite(
                "bfcl_official", psd_bf16, test_samples, cfg.eval, precision="bf16"
            )
            _log(
                f"[{cfg.experiment_name}] psd_bf16 -> ast_acc={paradigms['psd_bf16']['metrics']['ast_acc_pct']}% "
                f"subsets={paradigms['psd_bf16']['metrics']['subset_ast_acc_pct']}"
            )
            del psd_bf16

        fused_gpu.to("cpu")
        cleanup_cuda()

        if "psd" in cfg.paradigms and "ptq_w4a16" in cfg.precision_variants:
            _log(f"[{cfg.experiment_name}] Evaluating psd_ptq_w4a16...")
            ptq_gpu = prepare_w4a16_eval_model(
                fused_model_cpu,
                bits=cfg.train.quant_bits,
                group_size=cfg.train.quant_group_size,
                quantize_embed=cfg.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            psd_ptq = PSDPredictor(
                ptq_gpu,
                fused_h_gpu,
                encoder,
                tokenizer,
                benchmark="bfcl_official",
                precision="ptq_w4a16",
                max_stage2_steps=cfg.eval.max_stage2_steps,
                device=device,
                bfcl_syntax_mode=cfg.dataset.bfcl_syntax_mode,
            )
            psd_ptq.fit_calibration_and_policy(
                valid_samples,
                fit_calibration=cfg.eval.fit_calibration,
                fit_policy=cfg.eval.fit_policy,
                tau=cfg.eval.tau,
            )
            paradigms["psd_ptq_w4a16"] = evaluate_predictor_suite(
                "bfcl_official", psd_ptq, test_samples, cfg.eval, precision="ptq_w4a16"
            )
            _log(
                f"[{cfg.experiment_name}] psd_ptq_w4a16 -> ast_acc={paradigms['psd_ptq_w4a16']['metrics']['ast_acc_pct']}% "
                f"subsets={paradigms['psd_ptq_w4a16']['metrics']['subset_ast_acc_pct']}"
            )
            del ptq_gpu, psd_ptq
            cleanup_cuda()

        if "psd" in cfg.paradigms and "qat_w4a16" in cfg.precision_variants:
            assert qat_model_cpu is not None and qat_heads_cpu is not None
            _log(f"[{cfg.experiment_name}] Evaluating psd_qat_w4a16...")
            qat_h_gpu = qat_heads_cpu.to(device=device, dtype=torch.float32)
            qat_h_gpu.eval()
            qat_gpu = prepare_w4a16_eval_model(
                qat_model_cpu,
                bits=cfg.train.quant_bits,
                group_size=cfg.train.quant_group_size,
                quantize_embed=cfg.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            psd_qat = PSDPredictor(
                qat_gpu,
                qat_h_gpu,
                encoder,
                tokenizer,
                benchmark="bfcl_official",
                precision="qat_w4a16",
                max_stage2_steps=cfg.eval.max_stage2_steps,
                device=device,
                bfcl_syntax_mode=cfg.dataset.bfcl_syntax_mode,
            )
            psd_qat.fit_calibration_and_policy(
                valid_samples,
                fit_calibration=cfg.eval.fit_calibration,
                fit_policy=cfg.eval.fit_policy,
                tau=cfg.eval.tau,
            )
            psd_qat_entry = evaluate_predictor_suite(
                "bfcl_official", psd_qat, test_samples, cfg.eval, precision="qat_w4a16"
            )
            attach_qat_selection_provenance(psd_qat_entry, training_summary.get("stage_3c"))
            paradigms["psd_qat_w4a16"] = psd_qat_entry
            _log(
                f"[{cfg.experiment_name}] psd_qat_w4a16 -> ast_acc={paradigms['psd_qat_w4a16']['metrics']['ast_acc_pct']}% "
                f"subsets={paradigms['psd_qat_w4a16']['metrics']['subset_ast_acc_pct']}"
            )
            del qat_gpu, qat_h_gpu, psd_qat
            cleanup_cuda()

        del fused_model_cpu, fused_heads_cpu, fused_h_gpu
        cleanup_cuda()

    quant_drop = {
        "psd": compute_bfcl_quantization_drop(
            paradigms.get("psd_bf16"),
            paradigms.get("psd_ptq_w4a16"),
            paradigms.get("psd_qat_w4a16"),
        ),
        "ar_gbnf": compute_bfcl_quantization_drop(
            paradigms.get("ar_gbnf"),
            paradigms.get("ar_gbnf_ptq_w4a16"),
            paradigms.get("ar_gbnf_qat_w4a16"),
        ),
    }

    wall_sec = time.perf_counter() - t_start
    summary = _build_summary_dict(
        cfg,
        splits=splits,
        leakage_audit=leak_audit,
        training_summary=training_summary,
        paradigms=paradigms,
        wall_sec=wall_sec,
        device=device,
        extra_meta={
            "sentinel_and_heads": sentinel_and_heads,
            "quantization_drop": quant_drop,
            "gpu_metadata": _gpu_metadata(device),
            "qat_mode": resolved_qat_mode,
            "ar_qat_oom_fallback": bool(ar_qat_oom_fallback),
            "gc_3c_only": bool(effective_gc_3c_only),
            "bfcl_syntax_mode": str(cfg.dataset.bfcl_syntax_mode),
            "ar_eval_snapshot_epochs": [int(e) for e in ar_eval_snapshot_epochs],
            "model_load_source": model_load_source,
            "tf32_policy": {
                "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            },
            "qat_selection_policy": {
                "selection_floor": "ptq_valid_floor",
                "psd_valid_metric": "ptr_exact + route_acc + action_acc + s2_seq_exact",
                "psd_valid_tie_eps": 1e-6,
                "ar_valid_metric": "seq_exact (tie-broken by lower loss_ar)",
                "ar_valid_tie_eps": 0.005,
                "note": (
                    "PSD compares composite 4-head validation score (tie_eps=1e-6) whereas AR+GBNF "
                    "compares seq_exact with tie_eps=0.005 (breaking near-ties by lower loss_ar); "
                    "both enforce strict ptq_valid_floor before replacing PTQ."
                ),
            },
        },
    )
    summary["quantization_drop"] = quant_drop
    _save_json(out_path, summary)
    _pull_to_local(out_path, local_pull_dir, f"{cfg.experiment_name}/results_summary.json")
    _log(
        f"=== FINISHED {cfg.experiment_name} in {summary['runtime']['wall_sec']}s "
        f"(wall={wall_sec:.1f}s, peak_vram={summary['runtime']['peak_allocated_gb']}GB) -> {out_path} ==="
    )
    return summary


def build_synthetic_bfcl_official_fixture(root_dir: Path) -> Path:
    """Create a tiny self-contained official-BFCL-v4-formatted dataset covering all 5 categories.

    Used strictly for ``--dry-run`` local CPU smoke testing (zero network, zero GPU) with
    strictly schema-disjoint components across train / valid / test, dynamic K (2..18),
    3–4 parallel calls, and same-tool repeated calls.
    """
    root_dir = Path(root_dir)
    pa_dir = root_dir / "possible_answer"
    root_dir.mkdir(parents=True, exist_ok=True)
    pa_dir.mkdir(parents=True, exist_ok=True)

    def _fn(name: str, props: Mapping[str, str], required: Sequence[str], desc: str) -> Dict[str, Any]:
        return {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "dict",
                "properties": {k: {"type": v, "description": f"Param {k}"} for k, v in props.items()},
                "required": list(required),
            },
        }

    # Generate 6 strictly schema- and query-disjoint clusters per category (30 distinct components)
    cat_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cat_pa: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    m_prompts = (
        ("Check weather in Oslo using celsius.", "Oslo"),
        ("Report forecast for Kyoto in celsius.", "Kyoto"),
        ("Fetch climate readout around Lisbon in celsius.", "Lisbon"),
        ("Inspect temperature inside Zurich using celsius.", "Zurich"),
        ("Show atmospheric conditions near Prague in celsius.", "Prague"),
        ("Query meteorology over Reykjavik in celsius.", "Reykjavik"),
    )
    l_prompts = (
        ("Reserve Meridian Inn for two evenings via room_0.", "Meridian Inn", 2),
        ("Book Harbor Lodge across three nights through room_0.", "Harbor Lodge", 3),
        ("Arrange Alpine Suites spanning four stays using room_0.", "Alpine Suites", 4),
        ("Confirm Cedar Resort totaling five nights with room_0.", "Cedar Resort", 5),
        ("Secure Coral Villas during six days via room_0.", "Coral Villas", 6),
        ("Schedule Summit Plaza over seven nights on room_0.", "Summit Plaza", 7),
    )
    p_prompts = (
        ("Fetch five-day ticker quotes for AAPL, MSFT, and NVDA.", ("AAPL", "MSFT", "NVDA")),
        ("Pull weekly equity snapshots covering GOOG, META, and AMZN.", ("GOOG", "META", "AMZN")),
        ("Retrieve market prices matching TSLA, AMD, and INTC.", ("TSLA", "AMD", "INTC")),
        ("Lookup recent shares across NFLX, ORCL, and CRM.", ("NFLX", "ORCL", "CRM")),
        ("Inspect trading history spanning UBER, SHOP, and SNOW.", ("UBER", "SHOP", "SNOW")),
        ("Gather closing figures regarding PYPL, ADBE, and QCOM.", ("PYPL", "ADBE", "QCOM")),
    )
    pm_prompts = (
        ("Ping alpha-1 and alpha-2, inspect CPU on core-a, urgently alert #sre-alpha.", "alpha-1", "alpha-2", "core-a", "#sre-alpha"),
        ("Probe bravo-1 plus bravo-2, read processor load for edge-b, notify #ops-bravo now.", "bravo-1", "bravo-2", "edge-b", "#ops-bravo"),
        ("Check reachability on charlie-1 and charlie-2, measure util of mesh-c, page #net-charlie.", "charlie-1", "charlie-2", "mesh-c", "#net-charlie"),
        ("Test delta-1 alongside delta-2, gather compute metric from pod-d, message #sec-delta.", "delta-1", "delta-2", "pod-d", "#sec-delta"),
        ("Verify echo-1 with echo-2, sample utilization on worker-e, warn #infra-echo.", "echo-1", "echo-2", "worker-e", "#infra-echo"),
        ("Monitor foxtrot-1 and foxtrot-2, query load at rack-f, broadcast #platform-foxtrot.", "foxtrot-1", "foxtrot-2", "rack-f", "#platform-foxtrot"),
    )
    irrel_prompts = (
        "Compose a short haiku describing autumn clouds drifting above quiet mountains.",
        "Explain the Sicilian Defense chess opening strategy for black pieces.",
        "List basic hydration steps for baking country sourdough bread at home.",
        "Summarize how Perseverance collects Martian rock samples in Jezero Crater.",
        "Compare Miles Davis modal jazz phrasing against bebop trumpet solos.",
        "Describe step by step how to fold a traditional paper origami crane.",
    )

    for grp in range(6):
        # 1. multiple (K=3)
        m_q, m_city = m_prompts[grp]
        f_m1 = _fn(f"geo_{grp}.get_weather", {"city": "string", "unit": "string"}, ["city"], f"Weather lookup cluster {grp}")
        f_m2 = _fn(f"geo_{grp}.get_timezone", {"city": "string"}, ["city"], f"Timezone lookup cluster {grp}")
        f_m3 = _fn(f"geo_{grp}.get_elevation", {"lat": "float", "lon": "float"}, ["lat", "lon"], f"Elevation lookup cluster {grp}")
        cat_q["multiple"].append(
            {
                "id": f"multiple_{grp}",
                "question": [[{"role": "user", "content": m_q}]],
                "function": [f_m1, f_m2, f_m3],
            }
        )
        cat_pa["multiple"].append(
            {
                "id": f"multiple_{grp}",
                "ground_truth": [{f"geo_{grp}.get_weather": {"city": [m_city], "unit": ["celsius", "C", ""]}}],
            }
        )

        # 2. live_multiple (dynamic larger K = 6 + 2*grp -> up to K=16)
        l_q, l_hotel, l_nights = l_prompts[grp]
        live_fns = [
            _fn(f"live_{grp}.book_room_{k}", {"hotel": "string", "nights": "integer"}, ["hotel", "nights"], f"Book hotel option {k} cluster {grp}")
            for k in range(6 + 2 * grp)
        ]
        cat_q["live_multiple"].append(
            {
                "id": f"live_multiple_{grp}-0-0",
                "question": [[{"role": "user", "content": l_q}]],
                "function": live_fns,
            }
        )
        cat_pa["live_multiple"].append(
            {
                "id": f"live_multiple_{grp}-0-0",
                "ground_truth": [{f"live_{grp}.book_room_0": {"hotel": [l_hotel], "nights": [l_nights]}}],
            }
        )

        # 3. parallel (K=1, SAME tool called 3 times!)
        p_q, p_syms = p_prompts[grp]
        f_p = _fn(f"stock_{grp}.fetch_quote", {"ticker": "string", "days": "integer"}, ["ticker"], f"Fetch stock quote cluster {grp}")
        cat_q["parallel"].append(
            {
                "id": f"parallel_{grp}",
                "question": [[{"role": "user", "content": p_q}]],
                "function": [f_p],
            }
        )
        cat_pa["parallel"].append(
            {
                "id": f"parallel_{grp}",
                "ground_truth": [
                    {f"stock_{grp}.fetch_quote": {"ticker": [sym], "days": [5, ""]}} for sym in p_syms
                ],
            }
        )

        # 4. parallel_multiple (K=4, 3 distinct tools + 1 repeated = 4 total calls!)
        pm_q, h1, h2, nd, ch = pm_prompts[grp]
        f_pm1 = _fn(f"ops_{grp}.ping_host", {"host": "string"}, ["host"], f"Ping server cluster {grp}")
        f_pm2 = _fn(f"ops_{grp}.get_cpu", {"node": "string"}, ["node"], f"Read CPU load cluster {grp}")
        f_pm3 = _fn(f"ops_{grp}.notify_team", {"channel": "string", "urgent": "boolean"}, ["channel"], f"Send alert cluster {grp}")
        f_pm4 = _fn(f"ops_{grp}.unused_tool", {"x": "integer"}, ["x"], f"Distractor tool cluster {grp}")
        cat_q["parallel_multiple"].append(
            {
                "id": f"parallel_multiple_{grp}",
                "question": [[{"role": "user", "content": pm_q}]],
                "function": [f_pm1, f_pm2, f_pm3, f_pm4],
            }
        )
        cat_pa["parallel_multiple"].append(
            {
                "id": f"parallel_multiple_{grp}",
                "ground_truth": [
                    {f"ops_{grp}.ping_host": {"host": [h1]}},
                    {f"ops_{grp}.ping_host": {"host": [h2]}},
                    {f"ops_{grp}.get_cpu": {"node": [nd]}},
                    {f"ops_{grp}.notify_team": {"channel": [ch], "urgent": [True, ""]}},
                ],
            }
        )

        # 5. irrelevance (K=2, abstain)
        f_ir1 = _fn(f"irrel_{grp}.calc_bmi", {"weight": "float", "height": "float"}, ["weight", "height"], f"BMI calc cluster {grp}")
        f_ir2 = _fn(f"irrel_{grp}.calc_tax", {"income": "float"}, ["income"], f"Tax calc cluster {grp}")
        cat_q["irrelevance"].append(
            {
                "id": f"irrelevance_{grp}",
                "question": [[{"role": "user", "content": irrel_prompts[grp]}]],
                "function": [f_ir1, f_ir2],
            }
        )

    for cat, rows in cat_q.items():
        (root_dir / f"BFCL_v4_{cat}.json").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
    for cat, rows in cat_pa.items():
        (pa_dir / f"BFCL_v4_{cat}.json").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
    return root_dir


def run_dry_run_cpu_smoke(
    out_dir: Path,
    *,
    scale: str = "4b",
    local_pull_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run an end-to-end local CPU dry-run smoke test with a tiny synthetic Qwen3 model."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    _log("=== OFFICIAL BFCL CPU DRY-RUN SMOKE TEST (ZERO GPU) ===")
    fixture_dir = out_dir / "synthetic_bfcl_fixture"
    build_synthetic_bfcl_official_fixture(fixture_dir)

    cfg = resolve_official_bfcl_config(scale=scale)
    cfg.experiment_name = f"dryrun_{cfg.experiment_name}"
    cfg.dataset.bfcl_data_dir = str(fixture_dir)
    cfg.dataset.auto_download = False
    cfg.train.proj_dim = 32
    cfg.train.bottleneck = 16
    cfg.train.lora_r = 4
    cfg.train.lora_alpha = 8
    cfg.train.epochs_3a = 1
    cfg.train.epochs_3b = 1
    cfg.train.epochs_3c = 1
    cfg.train.batch_size = 2
    cfg.train.qat_batch_size = 2
    cfg.train.grad_accum = 1
    cfg.train.quant_group_size = 32
    cfg.train.use_amp = False
    cfg.train.gradient_checkpointing = False
    cfg.eval.run_permutation = True
    cfg.eval.permutation_seeds = (101, 202)
    cfg.eval.permutation_max_samples = 4
    cfg.eval.run_latency = True
    cfg.eval.latency_samples = 2
    cfg.eval.max_stage2_steps = 24
    cfg.eval.max_ar_id_steps = 24
    cfg.eval.max_ar_calls = 4

    subsets = load_bfcl_official_subsets(fixture_dir, version="v4", pad_distractors=False)
    splits = build_official_bfcl_splits(subsets, seed=42)

    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny_model = make_tiny_qwen3(vocab_size=len(tok), hidden_size=128)

    summary = run_official_bfcl_experiment(
        cfg,
        out_dir=out_dir,
        ckpt_dir=out_dir / "checkpoints",
        device=torch.device("cpu"),
        splits=splits,
        base_model_cpu=tiny_model,
        tokenizer=tok,
        resume=False,
        local_pull_dir=local_pull_dir,
        run_training=True,
    )
    _log(
        f"[DRY-RUN PASS] paradigms={list(summary['paradigms'].keys())} | "
        f"leakage_passed={summary['leakage_audit']['passed']} | "
        f"quant_drop={summary['quantization_drop']}"
    )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Official BFCL v4/v3 runner for Pointer-Slot Decoding (PSD).")
    ap.add_argument("--config", type=Path, default=None, help="Explicit path to official BFCL YAML config.")
    ap.add_argument(
        "--scale",
        choices=sorted(SCALE_TO_CONFIG.keys()),
        default="4b",
        help="Model scale preset when --config is omitted (default: 4b).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-GPU local CPU end-to-end smoke test on a synthetic official-BFCL fixture.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/content/psd_bfcl_official"),
        help="Isolated output directory for results_summary.json (default: /content/psd_bfcl_official).",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=None,
        help="Checkpoint directory (defaults to <out-dir>/checkpoints).",
    )
    ap.add_argument(
        "--local-pull-dir",
        type=Path,
        default=None,
        help="Optional local directory to immediately copy results_summary.json upon completion.",
    )
    ap.add_argument("--bfcl-data-dir", type=Path, default=None, help="Override dataset.bfcl_data_dir.")
    ap.add_argument(
        "--pad-distractors",
        action="store_true",
        help="Optional flag (OFF by default) to pad small BFCL catalogs with distractors.",
    )
    ap.add_argument(
        "--split-mode",
        choices=("schema_disjoint", "held_out_official_test"),
        default=None,
        help="Override dataset.bfcl_split_mode.",
    )
    ap.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, or cuda.")
    ap.add_argument("--model-path", type=str, default=None, help="Optional read-only local model directory override.")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed results_summary.json.")
    ap.add_argument("--skip-training", action="store_true", help="Run zero-shot / eval-only without LoRA/QAT.")
    ap.add_argument("--micro-batch-size", type=int, default=None, help="Override train micro-batch size.")
    ap.add_argument("--qat-micro-batch-size", type=int, default=None, help="Override Stage-3C QAT micro-batch size.")
    ap.add_argument("--gradient-checkpointing", action="store_true", help="Force gradient checkpointing ON.")
    ap.add_argument(
        "--gc-3c-only",
        action="store_true",
        help="Disable gradient checkpointing during AR/3A/3B and enable it strictly for Stage 3C QAT.",
    )
    ap.add_argument(
        "--qat-mode",
        choices=("auto", "standard", "bf16_sr_full", "lora_ste"),
        default="auto",
        help=(
            "Stage 3C QAT strategy (auto selects bf16_sr_full on CUDA for >=6B models on any GPU "
            "or >=3.5B models on <60GB GPUs like A100-40GB, standard otherwise)."
        ),
    )
    ap.add_argument(
        "--skip-ar-qat",
        action="store_true",
        help="Optional opt-out to skip fair full-parameter AR+GBNF W4A16 QAT (enabled by default).",
    )
    ap.add_argument(
        "--bfcl-syntax-mode",
        choices=("compact_slot", "standard_json"),
        default=None,
        help="Override dataset.bfcl_syntax_mode for Stage-2 syntax ablations (default: compact_slot).",
    )
    ap.add_argument(
        "--ar-eval-snapshot-epochs",
        type=int,
        nargs="*",
        default=(),
        help="Intermediate AR LoRA epoch(s) to snapshot and evaluate (e.g. --ar-eval-snapshot-epochs 4).",
    )
    ap.add_argument(
        "--save-fused-ckpt",
        action="store_true",
        help="Persist fused HF model checkpoints (fused_model/ & ar_fused_model/) under --ckpt-dir.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.dry_run:
        dry_out = (
            args.out_dir
            if str(args.out_dir) != "/content/psd_bfcl_official"
            else Path("/tmp/psd_bfcl_official_dryrun")
        )
        run_dry_run_cpu_smoke(dry_out, scale=args.scale, local_pull_dir=args.local_pull_dir)
        return 0

    cfg = resolve_official_bfcl_config(config_path=args.config, scale=args.scale)
    if args.bfcl_data_dir is not None:
        cfg.dataset.bfcl_data_dir = str(args.bfcl_data_dir)
    if args.pad_distractors:
        cfg.dataset.pad_distractors = True
    if args.split_mode is not None:
        cfg.dataset.bfcl_split_mode = args.split_mode

    dev = get_device(args.device)
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.out_dir / "checkpoints")
    run_official_bfcl_experiment(
        cfg,
        out_dir=args.out_dir,
        ckpt_dir=ckpt_dir,
        device=dev,
        model_path_override=args.model_path,
        resume=bool(args.resume),
        local_pull_dir=args.local_pull_dir,
        micro_batch_size=args.micro_batch_size,
        qat_micro_batch_size=args.qat_micro_batch_size,
        gradient_checkpointing=(True if args.gradient_checkpointing else None),
        gc_3c_only=bool(args.gc_3c_only),
        qat_mode=args.qat_mode,
        run_training=not bool(args.skip_training),
        run_ar_qat=not bool(args.skip_ar_qat),
        save_fused_ckpt=bool(args.save_fused_ckpt),
        ar_eval_snapshot_epochs=tuple(int(e) for e in (args.ar_eval_snapshot_epochs or ())),
        bfcl_syntax_mode=args.bfcl_syntax_mode,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
