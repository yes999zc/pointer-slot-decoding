#!/usr/bin/env python3
"""Reusable CUDA training & evaluation runner for Pointer-Slot Decoding (PSD) Phase 2B Batch 3 (`Qwen3-8B`).

Completes the 3-point scaling curve (`0.3B -> 4B -> 8B`) on `Qwen/Qwen3-8B` (Apache 2.0, `hidden_size=4096`)
with strict 96 GB VRAM discipline (CPU base-model staging, cached-teacher exact Self-OPD + full-parameter
BF16 Stochastic-Rounding W4A16 STE QAT as Preferred Option A, plus LoRA-STE W4A16 QAT as Fallback Option B):

  1. `qwen3_8b_mcp_psd`  (Benchmark #2 MCP K=32: pointer_only, psd_bf16, psd_ptq_w4a16, psd_qat_w4a16)
  2. `qwen3_8b_mcp_ar`   (Benchmark #2 MCP K=32: compute-matched LoRA ar_gbnf BF16 + PTQ W4A16)
  3. `qwen3_8b_gui_psd`  (Benchmark #3 GUI K=36: pointer_only, psd_bf16, psd_ptq_w4a16, psd_qat_w4a16)
  4. `qwen3_8b_gui_ar`   (Benchmark #3 GUI K=36: compute-matched LoRA ar_gbnf BF16 + PTQ W4A16)

Modes:
  - `--mode smoke` : Local CPU 1-step synthetic pre-flight verifying all 8B configs, parity with
                     Batch 1 & Batch 2, zero vocab expansion, BF16StochasticAdamW, Option A & Option B
                     Stage-3C QAT, AR LoRA, and full 3-stage PSD + 4-precision evaluation.
  - `--mode probe` : Fast ~60-90s CUDA VRAM & throughput probe on `Qwen3-8B` (Stage 3A + 3B + 3C QAT +
                     batched PSD/AR eval) verifying peak VRAM < 86 GB and projecting Batch 3 wall time & CU.
  - `--mode task`  : Execute a single canonical Batch 3 task (`--task <name>`).
  - `--mode all`   : Execute all 4 Batch 3 tasks sequentially with `--resume` support.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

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
    _gpu_metadata,
    _log,
    _run_leakage_audit,
    _save_json,
    apply_l4_microbatch_tuning,
    cleanup_cuda,
    get_amp_settings,
    get_device,
    set_deterministic_seed,
)
from scripts.remote_run_batch2 import (  # noqa: E402
    _eval_psd_precisions_vram_safe,
    load_hf_backbone_cpu_and_tokenizer,
    train_ar_gbnf_lora_4b,
    verify_tokenizer_sentinels_and_heads_report,
)

from ptrslot.benchmarks.baselines import (  # noqa: E402
    ARConstrainedBaseline,
    PSDPredictor,
)
from ptrslot.benchmarks.bfcl_mcp import MCP_ACTION_LABELS, MCP_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.gui_control import GUI_ACTION_LABELS, GUI_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.runner import (  # noqa: E402
    DatasetConfig,
    EvalConfig,
    ExperimentConfig,
    evaluate_predictor_suite,
    load_benchmark_splits,
    load_config_yaml,
)
from ptrslot.core.ar_qat import BF16StochasticAdamW, fp32_to_bf16_stochastic  # noqa: E402, F401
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
from ptrslot.core.schema import CatalogSample  # noqa: E402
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

QATMode = Literal["bf16_sr_full", "lora_ste"]

BATCH3_TASKS: Tuple[str, ...] = (
    "qwen3_8b_mcp_psd",
    "qwen3_8b_mcp_ar",
    "qwen3_8b_gui_psd",
    "qwen3_8b_gui_ar",
)


def resolve_batch3_task_config(task_name: str, repo_root: Path = REPO_ROOT) -> ExperimentConfig:
    """Resolve any canonical Batch 3 task name into its validated ExperimentConfig."""
    scales = repo_root / "configs" / "scales"
    if task_name in ("qwen3_8b_mcp_psd", "qwen3_8b_mcp_ar"):
        cfg = load_config_yaml(scales / "qwen3_8b_mcp.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg
    if task_name in ("qwen3_8b_gui_psd", "qwen3_8b_gui_ar"):
        cfg = load_config_yaml(scales / "qwen3_8b_gui.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg
    raise ValueError(f"Unknown Batch 3 task {task_name!r}; expected one of {BATCH3_TASKS}")


# ---------------------------------------------------------------------------
# Unbiased IEEE-754 Stochastic-Rounding BF16 AdamW (imported from ptrslot.core.ar_qat)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Cached-Teacher Exact Self-OPD Helper (Saves 15.2 GB VRAM + Faster 3C)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _extract_teacher_lm_head(
    teacher_model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Copy ONLY the teacher's output projection weight (~1.24 GB BF16 on 8B) to GPU."""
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
    """Run one deterministic no-grad forward pass of the frozen BF16 teacher and cache targets on CPU.

    Stores exact Stage-1 logits (`t_ptr`, `t_rt`, `t_act`) and sparse Stage-2 hidden states (`h_t_ar`)
    on host RAM (~300 MB/epoch for 8B) and returns ONLY `teacher_lm_head` (~1.24 GB) on GPU,
    recovering ~15.2 GB VRAM for full-parameter 8B Stage-3C QAT with bit-identical Self-OPD targets.
    """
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


# ---------------------------------------------------------------------------
# Stage 3C Option A: Full-Parameter 8B BF16 W4A16 STE Self-OPD QAT (< 78 GB)
# ---------------------------------------------------------------------------


def run_stage_3c_qat_8b_bf16_sr(
    trainer: PSDTrainer,
    fused_model_cpu: nn.Module,
    fused_heads_cpu: DualExternalHeads,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
    """Preferred Option A: Full-parameter 8B BF16 W4A16 STE Self-OPD QAT with BF16StochasticAdamW.

    Preserves exact W4A16 STE (`group_size=64, bits=4, quantize_embed=True`), exact Self-OPD
    Top-K Reverse KL (`opd_topk=64`) + Stage-1 KL + Stage-1 GT + AR GT objective, and exact
    unfrozen FP32 Stage-1 heads inside < 80 GB VRAM on a single 96 GB RTX PRO 6000.
    """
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

    # Pre-build deterministic epoch batches & precompute frozen teacher targets per epoch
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

    # Cache all epochs of frozen teacher BEFORE putting student + optimizer on GPU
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

    # Instantiate full-parameter BF16 W4A16-STE student + FP32 Stage-1 heads on GPU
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

    history: List[Dict[str, Any]] = []
    best_score = -1.0
    best_model_state: Optional[Dict[str, torch.Tensor]] = None
    best_head_state: Optional[Dict[str, torch.Tensor]] = None

    for (ep, n_ep_samples, batches), cache in zip(epoch_plans, epoch_caches):
        student_model.train()
        if freeze_s1:
            student_heads.eval()
        else:
            student_heads.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = len(batches)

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
                l_rkl = topk_reverse_kl(ar_s, ar_t, k=cfg.opd_topk)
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

        val = trainer.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
        score = val["ptr_exact"] + val["route_acc"] + val["action_acc"] + val.get("s2_seq_exact", 0.0)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": n_ep_samples,
                "valid": val,
            }
        )
        if cfg.epochs_3c > 1 and score >= best_score:
            best_score = score
            best_model_state = {k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()}
            best_head_state = {k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()}

    if best_model_state is not None and best_head_state is not None:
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
        "wall_sec": round(time.perf_counter() - t0, 3),
        "wrapped_modules": n_wrapped,
        "unwrapped_modules": n_unwrapped,
        "freeze_stage1_in_3c": freeze_s1,
        "ptq_valid": ptq_valid,
        "qat_valid": final_valid,
        "history": history,
    }
    return student_model, student_heads, stats


# ---------------------------------------------------------------------------
# Stage 3C Option B (Fallback): LoRA-STE W4A16 Self-OPD QAT (< 45 GB VRAM)
# ---------------------------------------------------------------------------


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


def run_stage_3c_qat_8b_lora_ste(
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
    # LoRA adapters need slightly larger step than full-param lr_3c_backbone (scaled by 5x, capped at lr_3b_lora)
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
                l_rkl = topk_reverse_kl(ar_s, ar_t, k=cfg.opd_topk)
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

        val = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / max(n_batches, 1), 4),
                "n_train_samples": n_ep_samples,
                "valid": val,
            }
        )

    if cfg.gradient_checkpointing:
        _set_gradient_checkpointing(student_peft, False)

    final_valid = trainer.evaluate(student_peft, student_heads, valid_batches, eval_stage2=True)
    n_unwrapped = _unwrap_peft_base_layers_w4a16_ste(student_peft)
    qat_merged = student_peft.merge_and_unload()
    qat_merged.eval()
    del student_peft, epoch_caches, t_lm_w, t_lm_b, optimizer, scheduler
    cleanup_cuda()

    stats = {
        "stage": "3C_QAT",
        "qat_mode": "lora_ste",
        "qat_optimizer": f"AdamW (LoRA-STE r={cfg.lora_r} lr={lr_lora_qat:.1e} on W4A16-STE frozen 8B backbone + FP32 heads + cached-teacher exact Self-OPD)",
        "student_dtype": str(eval_dtype),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "wrapped_modules": n_wrapped,
        "unwrapped_modules": n_unwrapped,
        "freeze_stage1_in_3c": freeze_s1,
        "ptq_valid": ptq_valid,
        "qat_valid": final_valid,
        "history": history,
    }
    return qat_merged, student_heads, stats


# ---------------------------------------------------------------------------
# Task Execution (4 Canonical Batch 3 Tasks)
# ---------------------------------------------------------------------------


def run_batch3_task(
    task_name: str,
    *,
    model_path_override: Optional[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    base_model_cpu: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    micro_batch_size: Optional[int] = None,
    gradient_checkpointing: Optional[bool] = None,
    gc_3c_only: bool = False,
    qat_micro_batch_size: Optional[int] = None,
    qat_mode: QATMode = "bf16_sr_full",
    lr_8b_safeguard: bool = False,
    save_fused_ckpt: bool = False,
) -> Dict[str, Any]:
    """Execute one canonical Batch 3 (`Qwen3-8B`) task and persist results_summary.json immediately."""
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = resolve_batch3_task_config(task_name)
    if lr_8b_safeguard:
        config.train.lr_3a_lora = max(float(config.train.lr_3a_lora), 1.5e-4)
        config.train.lr_3b_lora = max(float(config.train.lr_3b_lora), 8.0e-5)
        config.train.lr_3c_backbone = max(float(config.train.lr_3c_backbone), 1.5e-5)
    config.train = apply_l4_microbatch_tuning(config.train, micro_batch_size)
    if gradient_checkpointing is not None:
        config.train.gradient_checkpointing = bool(gradient_checkpointing)
    if gc_3c_only:
        config.train.gradient_checkpointing = False

    model_id = model_path_override or config.model_name_or_path
    set_deterministic_seed(config.train.seed)

    if base_model_cpu is None or tokenizer is None:
        base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_id, device=device)

    splits = load_benchmark_splits(config.benchmark, config.dataset)
    train_samples = splits["train"]
    valid_samples = splits["valid"]
    test_samples = splits["test"]
    leak_audit = _run_leakage_audit(train_samples, valid_samples, test_samples)
    assert leak_audit["passed"] is True, f"Leakage audit FAILED for {task_name}: {leak_audit}"

    num_routes = len(MCP_ROUTE_LABELS if config.benchmark == "bfcl_mcp" else GUI_ROUTE_LABELS)
    num_actions = len(MCP_ACTION_LABELS if config.benchmark == "bfcl_mcp" else GUI_ACTION_LABELS)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    use_amp, amp_dtype = get_amp_settings(device, config.train.use_amp)
    eval_dtype = amp_dtype if use_amp else torch.float32

    sentinel_and_heads = verify_tokenizer_sentinels_and_heads_report(
        tokenizer,
        base_model_cpu,
        num_routes=num_routes,
        num_actions=num_actions,
        train_cfg=config.train,
    )
    _log(
        f"[{task_name}] Sentinel & heads audit: zero_vocab_expansion={sentinel_and_heads['zero_vocab_expansion']}, "
        f"hidden_size={sentinel_and_heads['hidden_size']}, margin_mode={sentinel_and_heads['margin_mode']}, "
        f"heads_mb={sentinel_and_heads['heads_param_bytes_report']['total_fp32_mb']}MB "
        f"({sentinel_and_heads['heads_pct_of_backbone']}% of backbone)"
    )

    out_path = out_dir / task_name / "results_summary.json"
    _log(
        f"=== START BATCH 3 TASK {task_name} (benchmark={config.benchmark}, K={config.dataset.catalog_size}, "
        f"bs={config.train.batch_size}, qat_bs={config.train.qat_batch_size}, accum={config.train.grad_accum}, "
        f"grad_ckpt={config.train.gradient_checkpointing}, gc_3c_only={gc_3c_only}, "
        f"qat_mode={qat_mode}, margin_mode={config.train.margin_mode}) ==="
    )

    if task_name in ("qwen3_8b_mcp_ar", "qwen3_8b_gui_ar"):
        ar_fused_gpu, ar_train_stats = train_ar_gbnf_lora_4b(
            base_model_cpu,
            tokenizer,
            train_samples,
            valid_samples,
            benchmark=config.benchmark,
            train_cfg=config.train,
            device=device,
        )
        paradigms: Dict[str, Any] = {}

        _log(f"[{task_name}] Evaluating ar_gbnf (BF16)...")
        ar_pred_bf16 = ARConstrainedBaseline(
            ar_fused_gpu,
            tokenizer,
            benchmark=config.benchmark,
            constrain_mode="gbnf_trie",
            max_id_steps=config.eval.max_ar_id_steps,
            max_arg_steps=config.eval.max_stage2_steps,
            device=device,
        )
        ar_bf16_entry = evaluate_predictor_suite(
            config.benchmark, ar_pred_bf16, test_samples, config.eval, precision="bf16"
        )
        ar_bf16_entry["eval_mode"] = "lora_finetuned_constrained"
        paradigms["ar_gbnf"] = ar_bf16_entry
        _log(
            f"[{task_name}] ar_gbnf BF16 -> e2e={ar_bf16_entry['metrics']['e2e_exact_pct']}% "
            f"arg_em={ar_bf16_entry['arg_em_display']}"
        )

        ar_fused_cpu = ar_fused_gpu.to("cpu")
        if save_fused_ckpt:
            ar_ckpt_dir = ckpt_dir / config.experiment_name / "ar_fused_model"
            ar_ckpt_dir.mkdir(parents=True, exist_ok=True)
            ar_fused_cpu.save_pretrained(ar_ckpt_dir)
            tokenizer.save_pretrained(ar_ckpt_dir)
            _log(f"[{task_name}] Saved fused AR checkpoint -> {ar_ckpt_dir}")
        del ar_fused_gpu, ar_pred_bf16
        cleanup_cuda()

        _log(f"[{task_name}] Evaluating ar_gbnf_ptq_w4a16 (W4A16 PTQ)...")
        from ptrslot.benchmarks.baselines import prepare_w4a16_eval_model

        ar_ptq_gpu = prepare_w4a16_eval_model(
            ar_fused_cpu,
            bits=config.train.quant_bits,
            group_size=config.train.quant_group_size,
            quantize_embed=config.train.quantize_embed,
            device=device,
            eval_dtype=eval_dtype,
        )
        ar_pred_ptq = ARConstrainedBaseline(
            ar_ptq_gpu,
            tokenizer,
            benchmark=config.benchmark,
            constrain_mode="gbnf_trie",
            max_id_steps=config.eval.max_ar_id_steps,
            max_arg_steps=config.eval.max_stage2_steps,
            device=device,
        )
        ar_ptq_entry = evaluate_predictor_suite(
            config.benchmark, ar_pred_ptq, test_samples, config.eval, precision="ptq_w4a16"
        )
        ar_ptq_entry["eval_mode"] = "lora_finetuned_constrained"
        paradigms["ar_gbnf_ptq_w4a16"] = ar_ptq_entry
        _log(
            f"[{task_name}] ar_gbnf PTQ -> e2e={ar_ptq_entry['metrics']['e2e_exact_pct']}% "
            f"arg_em={ar_ptq_entry['arg_em_display']}"
        )

        del ar_ptq_gpu, ar_fused_cpu, ar_pred_ptq
        cleanup_cuda()

        summary = _build_summary_dict(
            config,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary={"ar_lora": ar_train_stats},
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t_start,
            device=device,
            extra_meta={
                "task_name": task_name,
                "sentinel_and_heads": sentinel_and_heads,
            },
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Full 3-stage PSD (`qwen3_8b_mcp_psd` / `qwen3_8b_gui_psd`)
    encoder = PSDTrainer.build_encoder(config.train, tokenizer)
    trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=device)
    hidden_size = int(getattr(getattr(base_model_cpu, "config", None), "hidden_size"))

    heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
    peft_model = trainer.attach_single_lora(copy.deepcopy(base_model_cpu)).to(device)

    _log(f"[{task_name}] Stage 3A ({config.train.epochs_3a} ep)...")
    s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
    _log(
        f"[{task_name}] Stage 3A done in {s3a['wall_sec']}s (best_score={s3a['best_score']}, "
        f"peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
    )

    t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
    _log(f"[{task_name}] Stage 3B ({config.train.epochs_3b} ep, lambda_kl={config.train.lambda_kl})...")
    try:
        s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
    except torch.cuda.OutOfMemoryError:
        cleanup_cuda()
        _log(f"[{task_name}] Stage 3B OOM with grad_ckpt=False -> retrying Stage 3B with grad_ckpt=True")
        s3b_cfg = copy.deepcopy(config.train)
        s3b_cfg.gradient_checkpointing = True
        s3b_trainer = PSDTrainer(s3b_cfg, encoder, pad_id=pad_id, device=device)
        s3b = s3b_trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
    del t3a_m, t3a_h
    cleanup_cuda()
    _log(
        f"[{task_name}] Stage 3B done in {s3b['wall_sec']}s (best_score={s3b['best_score']}, "
        f"peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
    )

    fused_model = peft_model.merge_and_unload()
    fused_model.eval()
    fused_heads = copy.deepcopy(heads).to("cpu")
    fused_heads.eval()
    fused_model_cpu = fused_model.to("cpu")
    del peft_model, heads, fused_model
    cleanup_cuda()

    task_ckpt = ckpt_dir / task_name
    task_ckpt.mkdir(parents=True, exist_ok=True)
    fused_heads.save_safetensors(task_ckpt / "fused_heads.safetensors")
    if save_fused_ckpt:
        psd_ckpt_dir = ckpt_dir / config.experiment_name / "fused_model"
        psd_ckpt_dir.mkdir(parents=True, exist_ok=True)
        fused_model_cpu.save_pretrained(psd_ckpt_dir)
        tokenizer.save_pretrained(psd_ckpt_dir)
        fused_heads.save_safetensors(ckpt_dir / config.experiment_name / "fused_heads.safetensors")
        _log(f"[{task_name}] Saved fused PSD checkpoint -> {psd_ckpt_dir}")

    # Configure Stage 3C QAT trainer preserving exact effective QAT batch size
    qat_cfg = copy.deepcopy(config.train)
    if gc_3c_only or qat_mode == "bf16_sr_full":
        qat_cfg.gradient_checkpointing = True
    if qat_micro_batch_size is not None and qat_micro_batch_size > 0:
        eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
        if eff_qat % int(qat_micro_batch_size) == 0:
            qat_cfg.qat_batch_size = int(qat_micro_batch_size)
            qat_cfg.grad_accum = max(1, eff_qat // int(qat_micro_batch_size))
    qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)

    _log(
        f"[{task_name}] Stage 3C W4A16 Self-OPD QAT (mode={qat_mode}, ep={qat_cfg.epochs_3c}, "
        f"qat_bs={qat_cfg.qat_batch_size}, qat_accum={qat_cfg.grad_accum}, "
        f"grad_ckpt={qat_cfg.gradient_checkpointing})..."
    )
    if qat_mode == "lora_ste":
        qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_8b_lora_ste(
            qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
        )
    else:
        try:
            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_8b_bf16_sr(
                qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
            )
        except torch.cuda.OutOfMemoryError:
            cleanup_cuda()
            _log(f"[{task_name}] Stage 3C bf16_sr_full OOM -> falling back cleanly to lora_ste Option B")
            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_8b_lora_ste(
                qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
            )
    _log(
        f"[{task_name}] Stage 3C ({s3c['qat_mode']}) done in {s3c['wall_sec']}s "
        f"(ptq_valid={s3c['ptq_valid']}, qat_valid={s3c['qat_valid']}, "
        f"peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
    )

    qat_heads_cpu = qat_heads_gpu.to("cpu")
    qat_heads_cpu.save_safetensors(task_ckpt / "qat_heads.safetensors")
    qat_model_cpu = qat_model_gpu.to(device="cpu", dtype=eval_dtype)
    del qat_model_gpu, qat_heads_gpu
    cleanup_cuda()

    paradigms = _eval_psd_precisions_vram_safe(
        config,
        fused_model_cpu=fused_model_cpu,
        fused_heads=fused_heads,
        qat_model_cpu=qat_model_cpu,
        qat_heads=qat_heads_cpu,
        encoder=encoder,
        tokenizer=tokenizer,
        valid_samples=valid_samples,
        test_samples=test_samples,
        device=device,
    )
    del fused_model_cpu, fused_heads, qat_model_cpu, qat_heads_cpu
    cleanup_cuda()

    summary = _build_summary_dict(
        config,
        splits=splits,
        leakage_audit=leak_audit,
        training_summary={"stage_3a": s3a, "stage_3b": s3b, "stage_3c": s3c},
        paradigms=paradigms,
        wall_sec=time.perf_counter() - t_start,
        device=device,
        extra_meta={
            "task_name": task_name,
            "sentinel_and_heads": sentinel_and_heads,
            "qat_mode": s3c["qat_mode"],
            "qat_optimizer": s3c["qat_optimizer"],
            "lr_8b_safeguard": bool(lr_8b_safeguard),
        },
    )
    _save_json(out_path, summary)
    _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
    return summary


# ---------------------------------------------------------------------------
# 60-Second CUDA 8B VRAM & Throughput Probe
# ---------------------------------------------------------------------------


def run_8b_probe(
    model_path: str,
    *,
    device: torch.device,
    out_path: Path,
    micro_batch_size: int = 8,
    qat_micro_batch_size: int = 4,
    gc_3c_only: bool = True,
    qat_mode: QATMode = "bf16_sr_full",
) -> Dict[str, Any]:
    """Fast ~60-90s VRAM & speed probe on Qwen3-8B (Stage 3A + 3B + 3C QAT + batched PSD/AR eval)."""
    _log(
        f"=== 8B VRAM & SPEED PROBE START ({model_path} on {device}, "
        f"mbs={micro_batch_size}, qbs={qat_micro_batch_size}, gc_3c_only={gc_3c_only}, qat_mode={qat_mode}) ==="
    )
    set_deterministic_seed(42)
    base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_path, device=device)

    cfg = resolve_batch3_task_config("qwen3_8b_mcp_psd")
    cfg.train = apply_l4_microbatch_tuning(cfg.train, micro_batch_size)
    cfg.train.gradient_checkpointing = not gc_3c_only

    sentinel_and_heads = verify_tokenizer_sentinels_and_heads_report(
        tokenizer,
        base_model_cpu,
        num_routes=len(MCP_ROUTE_LABELS),
        num_actions=len(MCP_ACTION_LABELS),
        train_cfg=cfg.train,
    )
    _log(f"[PROBE 8B] Sentinel & heads report:\n{json.dumps(sentinel_and_heads, indent=2)}")

    probe_ds = DatasetConfig(
        source="synthetic_stress",
        n_train=32,
        n_valid=8,
        n_test=32,
        catalog_size=32,
        counterfactual_ratio=0.25,
        train_counterfactual_ratio=0.0,
        seed=42,
    )
    splits = load_benchmark_splits("bfcl_mcp", probe_ds)
    train_s, valid_s, test_s = splits["train"], splits["valid"], splits["test"]

    probe_train = copy.deepcopy(cfg.train)
    probe_train.epochs_3a = 1
    probe_train.epochs_3b = 1
    probe_train.epochs_3c = 1

    encoder = PSDTrainer.build_encoder(probe_train, tokenizer)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    trainer = PSDTrainer(probe_train, encoder, pad_id=pad_id, device=device)
    hidden_size = int(getattr(getattr(base_model_cpu, "config", None), "hidden_size"))

    # Probe Stage 3A
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    heads = trainer.build_heads(
        hidden_size=hidden_size, num_routes=len(MCP_ROUTE_LABELS), num_actions=len(MCP_ACTION_LABELS)
    ).to(device)
    peft_model = trainer.attach_single_lora(copy.deepcopy(base_model_cpu)).to(device)
    s3a = trainer.run_stage_3a(peft_model, heads, train_s, valid_s)
    vram_3a = _gpu_metadata(device)["peak_allocated_gb"]
    n_3a = s3a["history"][0]["n_train_samples"]
    s3a_rec_s = round(n_3a / max(s3a["wall_sec"], 1e-6), 2)
    _log(f"[PROBE 8B] Stage 3A: {s3a['wall_sec']}s ({s3a_rec_s} rec/s), peak_vram={vram_3a}GB")

    # Probe Stage 3B
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
    s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_s, valid_s)
    vram_3b = _gpu_metadata(device)["peak_allocated_gb"]
    s3b_rec_s = round(n_3a / max(s3b["wall_sec"], 1e-6), 2)
    del t3a_m, t3a_h
    fused_cpu = peft_model.merge_and_unload().to("cpu")
    fused_cpu.eval()
    heads_cpu = heads.to("cpu")
    heads_cpu.eval()
    del peft_model, heads
    cleanup_cuda()
    _log(f"[PROBE 8B] Stage 3B: {s3b['wall_sec']}s ({s3b_rec_s} rec/s), peak_vram={vram_3b}GB")

    # Probe Stage 3C QAT
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    qat_cfg = copy.deepcopy(probe_train)
    qat_cfg.gradient_checkpointing = True
    eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
    if eff_qat % int(qat_micro_batch_size) == 0:
        qat_cfg.qat_batch_size = int(qat_micro_batch_size)
        qat_cfg.grad_accum = max(1, eff_qat // int(qat_micro_batch_size))
    qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)

    if qat_mode == "lora_ste":
        qat_m, qat_h, s3c = run_stage_3c_qat_8b_lora_ste(qat_trainer, fused_cpu, heads_cpu, train_s[:16], valid_s)
    else:
        qat_m, qat_h, s3c = run_stage_3c_qat_8b_bf16_sr(qat_trainer, fused_cpu, heads_cpu, train_s[:16], valid_s)
    vram_3c = _gpu_metadata(device)["peak_allocated_gb"]
    n_3c = s3c["history"][0].get("n_train_samples", int(round(16 * 1.25)))
    s3c_rec_s = round(n_3c / max(s3c["wall_sec"], 1e-6), 2)
    del qat_m, qat_h
    cleanup_cuda()
    _log(f"[PROBE 8B] Stage 3C QAT ({s3c['qat_mode']}): {s3c['wall_sec']}s ({s3c_rec_s} rec/s), peak_vram={vram_3c}GB")

    # Probe batched PSD & AR eval at bs=32
    use_amp, amp_dtype = get_amp_settings(device, True)
    eval_dtype = amp_dtype if use_amp else torch.float32
    fused_gpu = fused_cpu.to(device=device, dtype=eval_dtype)
    heads_gpu = heads_cpu.to(device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    psd_pred = PSDPredictor(
        fused_gpu, heads_gpu, encoder, tokenizer, benchmark="bfcl_mcp", max_stage2_steps=64, device=device
    )
    psd_pred.fit_calibration_and_policy(valid_s)
    t_ev0 = time.perf_counter()
    psd_pred.predict_batch(test_s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    psd_ms = round((time.perf_counter() - t_ev0) * 1000.0 / len(test_s), 2)
    vram_eval_psd = _gpu_metadata(device)["peak_allocated_gb"]

    ar_pred = ARConstrainedBaseline(
        fused_gpu, tokenizer, benchmark="bfcl_mcp", max_id_steps=32, max_arg_steps=64, device=device
    )
    t_ar0 = time.perf_counter()
    ar_pred.predict_batch(test_s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ar_ms = round((time.perf_counter() - t_ar0) * 1000.0 / len(test_s), 2)
    vram_eval_ar = _gpu_metadata(device)["peak_allocated_gb"]

    del fused_gpu, heads_gpu, psd_pred, ar_pred
    cleanup_cuda()

    n_ep = 2900.0
    est_train_sec = (
        (4.0 * n_ep / max(s3a_rec_s, 0.5))
        + (4.0 * n_ep / max(s3b_rec_s, 0.5))
        + (2.0 * n_ep / max(s3c_rec_s, 0.2))
        + (8.0 * n_ep / max(s3a_rec_s, 0.5))
    )
    est_eval_sec = (8 * 2400 * psd_ms / 1000.0) + (4 * 2400 * ar_ms / 1000.0)
    est_total_hr = (est_train_sec + est_eval_sec) / 3600.0
    est_cu_g4 = est_total_hr * 12.35

    report = {
        "mode": "probe_8b",
        "model": model_path,
        "micro_batch_size": micro_batch_size,
        "qat_micro_batch_size": qat_micro_batch_size,
        "gc_3c_only": bool(gc_3c_only),
        "qat_mode": s3c["qat_mode"],
        "qat_optimizer": s3c["qat_optimizer"],
        "gpu": _gpu_metadata(device),
        "sentinel_and_heads": sentinel_and_heads,
        "peak_vram_gb": {
            "stage_3a": vram_3a,
            "stage_3b": vram_3b,
            "stage_3c_qat": vram_3c,
            "eval_psd_batch": vram_eval_psd,
            "eval_ar_batch": vram_eval_ar,
            "max_overall": max(vram_3a, vram_3b, vram_3c, vram_eval_psd, vram_eval_ar),
        },
        "throughput": {
            "stage_3a_rec_per_sec": s3a_rec_s,
            "stage_3b_rec_per_sec": s3b_rec_s,
            "stage_3c_qat_rec_per_sec": s3c_rec_s,
            "psd_batch_eval_ms_per_sample": psd_ms,
            "ar_batch_eval_ms_per_sample": ar_ms,
        },
        "projection_batch3_g4": {
            "est_train_min": round(est_train_sec / 60.0, 1),
            "est_eval_min": round(est_eval_sec / 60.0, 1),
            "est_total_hr": round(est_total_hr, 2),
            "est_cu_at_12_35_per_hr": round(est_cu_g4, 2),
        },
    }
    _save_json(out_path, report)
    _log(f"=== 8B PROBE REPORT ===\n{json.dumps(report, indent=2)}")
    return report


# ---------------------------------------------------------------------------
# Local CPU 1-Step Synthetic Smoke Pre-Flight
# ---------------------------------------------------------------------------


def run_local_cpu_smoke_batch3(out_dir: Path) -> Dict[str, Any]:
    """Local CPU 1-step synthetic smoke test for Batch 3 runner, 8B configs, and BOTH Stage 3C QAT modes."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    _log("=== LOCAL CPU SMOKE PRE-FLIGHT (BATCH 3) START ===")
    set_deterministic_seed(42)
    tok = SyntheticByteTokenizer()
    tiny = make_tiny_qwen3(vocab_size=tok.vocab_size, hidden_size=64)
    dev = torch.device("cpu")

    resolved_tasks: Dict[str, Dict[str, Any]] = {}
    for t in BATCH3_TASKS:
        cfg = resolve_batch3_task_config(t)
        assert cfg.scale_tag == "8B"
        assert cfg.model_name_or_path == "Qwen/Qwen3-8B"
        assert cfg.train.margin_mode == "boundary"
        assert cfg.train.labeled_sentinels is True
        assert cfg.train.preserve_catalog_size is True
        assert cfg.train.lambda_kl == 0.50
        assert cfg.train.freeze_stage1_in_3c is False
        resolved_tasks[t] = {
            "experiment_name": cfg.experiment_name,
            "benchmark": cfg.benchmark,
            "margin_mode": cfg.train.margin_mode,
            "catalog_size": cfg.dataset.catalog_size,
        }

    ds_cfg = DatasetConfig(
        source="synthetic_stress",
        n_train=6,
        n_valid=4,
        n_test=4,
        catalog_size=8,
        counterfactual_ratio=0.25,
        train_counterfactual_ratio=0.0,
        seed=42,
    )
    t_cfg = PSDTrainConfig(
        proj_dim=24,
        bottleneck=12,
        dropout=0.0,
        margin_mode="boundary",
        labeled_sentinels=True,
        preserve_catalog_size=True,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        epochs_3a=1,
        epochs_3b=1,
        epochs_3c=1,
        batch_size=3,
        qat_batch_size=2,
        grad_accum=1,
        opd_topk=16,
        use_amp=False,
        gradient_checkpointing=True,
    )
    e_cfg = EvalConfig(
        permutation_seeds=(101, 202, 303),
        run_permutation=True,
        permutation_max_samples=2,
        run_latency=True,
        latency_samples=2,
        max_stage2_steps=10,
        max_ar_id_steps=10,
    )

    sentinel_report = verify_tokenizer_sentinels_and_heads_report(
        tok, tiny, num_routes=3, num_actions=4, train_cfg=t_cfg
    )
    assert sentinel_report["zero_vocab_expansion"] is True
    assert sentinel_report["margin_mode"] == "boundary"

    smoke_results: Dict[str, Any] = {
        "resolved_tasks": resolved_tasks,
        "sentinel_and_heads": sentinel_report,
        "benchmarks": {},
    }

    for bm in ("bfcl_mcp", "gui_control"):
        splits = load_benchmark_splits(bm, ds_cfg)  # type: ignore[arg-type]
        ar_fused, ar_stats = train_ar_gbnf_lora_4b(
            tiny,
            tok,
            splits["train"],
            splits["valid"],
            benchmark=bm,  # type: ignore[arg-type]
            train_cfg=t_cfg,
            device=dev,
            epochs_override=1,
        )
        ar_pred = ARConstrainedBaseline(
            ar_fused, tok, benchmark=bm, max_id_steps=10, max_arg_steps=10, device=dev  # type: ignore[arg-type]
        )
        ar_ev = evaluate_predictor_suite(bm, ar_pred, splits["test"], e_cfg, precision="bf16")  # type: ignore[arg-type]

        exp_cfg = ExperimentConfig(
            experiment_name=f"smoke_batch3_{bm}",
            benchmark=bm,  # type: ignore[arg-type]
            model_name_or_path="synthetic_tiny",
            scale_tag="8B",
            dataset=ds_cfg,
            train=t_cfg,
            eval=e_cfg,
        )
        encoder = PSDTrainer.build_encoder(t_cfg, tok)
        trainer = PSDTrainer(t_cfg, encoder, pad_id=0, device=dev)
        n_rt = len(MCP_ROUTE_LABELS if bm == "bfcl_mcp" else GUI_ROUTE_LABELS)
        n_act = len(MCP_ACTION_LABELS if bm == "bfcl_mcp" else GUI_ACTION_LABELS)

        heads = trainer.build_heads(hidden_size=64, num_routes=n_rt, num_actions=n_act).to(dev)
        peft_m = trainer.attach_single_lora(copy.deepcopy(tiny)).to(dev)
        trainer.run_stage_3a(peft_m, heads, splits["train"], splits["valid"])
        t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_m, heads)
        trainer.run_stage_3b(peft_m, heads, t3a_m, t3a_h, splits["train"], splits["valid"])
        fused_m = peft_m.merge_and_unload()
        fused_h = copy.deepcopy(heads)

        # Verify Preferred Option A (bf16_sr_full) AND Fallback Option B (lora_ste)
        qat_m_a, qat_h_a, s3c_a = run_stage_3c_qat_8b_bf16_sr(
            trainer, fused_m, fused_h, splits["train"], splits["valid"]
        )
        assert s3c_a["qat_mode"] == "bf16_sr_full"
        assert s3c_a["wrapped_modules"] == s3c_a["unwrapped_modules"]

        qat_m_b, qat_h_b, s3c_b = run_stage_3c_qat_8b_lora_ste(
            trainer, fused_m, fused_h, splits["train"], splits["valid"]
        )
        assert s3c_b["qat_mode"] == "lora_ste"
        assert s3c_b["wrapped_modules"] == s3c_b["unwrapped_modules"]
        del qat_m_b, qat_h_b

        psd_evs = _eval_psd_precisions_vram_safe(
            exp_cfg,
            fused_model_cpu=fused_m,
            fused_heads=fused_h,
            qat_model_cpu=qat_m_a,
            qat_heads=qat_h_a,
            encoder=encoder,
            tokenizer=tok,
            valid_samples=splits["valid"],
            test_samples=splits["test"],
            device=dev,
        )
        smoke_results["benchmarks"][bm] = {
            "ar_train_loss": ar_stats["history"][0]["train_loss"],
            "ar_bf16_e2e": ar_ev["metrics"]["e2e_exact_pct"],
            "qat_modes_verified": [s3c_a["qat_mode"], s3c_b["qat_mode"]],
            "psd_keys": sorted(psd_evs.keys()),
        }

    out_path = out_dir / "smoke_batch3_report.json"
    _save_json(out_path, smoke_results)
    _log(f"=== LOCAL CPU SMOKE (BATCH 3) PASS -> {out_path} ===")
    return smoke_results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CUDA Batch 3 (Qwen3-8B) runner for Pointer-Slot Decoding (PSD).")
    ap.add_argument(
        "--mode",
        choices=("smoke", "probe", "task", "all"),
        default="smoke",
        help="Execution mode.",
    )
    ap.add_argument(
        "--task",
        choices=BATCH3_TASKS,
        default=None,
        help="Task name when --mode task.",
    )
    ap.add_argument(
        "--model-path",
        default=None,
        help="Local model directory or HF repo ID override (default: from YAML, i.e. Qwen/Qwen3-8B).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/content/psd_batch3/out"),
        help="Output directory for results_summary.json files.",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/content/psd_batch3/ckpts"),
        help="Directory for lightweight head checkpoints.",
    )
    ap.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, cpu).")
    ap.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Optional micro-batch size override (preserves effective batch size).",
    )
    ap.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing for all training stages.",
    )
    ap.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        default=False,
        help="Disable gradient checkpointing for 3A/3B/AR.",
    )
    ap.add_argument(
        "--gc-3c-only",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing ONLY in Stage 3C QAT (faster 3A/3B/AR on 96GB G4).",
    )
    ap.add_argument(
        "--qat-micro-batch-size",
        type=int,
        default=None,
        help="Optional Stage 3C micro-batch size override (preserves effective QAT batch size).",
    )
    ap.add_argument(
        "--qat-mode",
        choices=("bf16_sr_full", "lora_ste"),
        default="bf16_sr_full",
        help="Stage 3C 8B QAT strategy (bf16_sr_full = Option A full-param BF16+SR; lora_ste = Option B fallback).",
    )
    ap.add_argument(
        "--lr-8b-safeguard",
        action="store_true",
        help="Raise 8B LR to 4B-matched convergence floor (1.5e-4 / 8e-5 / 1.5e-5).",
    )
    ap.add_argument(
        "--save-fused-ckpt",
        action="store_true",
        help="Persist fused HF model checkpoints (fused_model/ & ar_fused_model/) under --ckpt-dir.",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Skip tasks whose results_summary.json already exists.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    grad_ckpt: Optional[bool] = None
    if args.gradient_checkpointing:
        grad_ckpt = True
    elif args.no_gradient_checkpointing:
        grad_ckpt = False

    if args.mode == "smoke":
        run_local_cpu_smoke_batch3(args.out_dir)
        return 0

    device = get_device(args.device)
    if args.mode == "probe":
        model_id = args.model_path or "Qwen/Qwen3-8B"
        run_8b_probe(
            model_id,
            device=device,
            out_path=args.out_dir / "probe_8b_report.json",
            micro_batch_size=(args.micro_batch_size or 8),
            qat_micro_batch_size=(args.qat_micro_batch_size or 4),
            gc_3c_only=(True if grad_ckpt is None else not grad_ckpt),
            qat_mode=args.qat_mode,
        )
        return 0

    if args.mode == "task":
        if not args.task:
            raise SystemExit("--task is required when --mode task")
        out_file = args.out_dir / args.task / "results_summary.json"
        if args.resume and out_file.exists():
            _log(f"[RESUME] Skipping completed task {args.task} ({out_file})")
            return 0
        run_batch3_task(
            args.task,
            model_path_override=args.model_path,
            out_dir=args.out_dir,
            ckpt_dir=args.ckpt_dir,
            device=device,
            micro_batch_size=args.micro_batch_size,
            gradient_checkpointing=grad_ckpt,
            gc_3c_only=args.gc_3c_only,
            qat_micro_batch_size=args.qat_micro_batch_size,
            qat_mode=args.qat_mode,
            lr_8b_safeguard=bool(args.lr_8b_safeguard),
            save_fused_ckpt=bool(args.save_fused_ckpt),
        )
        return 0

    if args.mode == "all":
        model_id = args.model_path or "Qwen/Qwen3-8B"
        base_model_cpu: Optional[nn.Module] = None
        tokenizer: Optional[Any] = None
        for task_name in BATCH3_TASKS:
            out_file = args.out_dir / task_name / "results_summary.json"
            if args.resume and out_file.exists():
                _log(f"[RESUME] Skipping completed task {task_name} ({out_file})")
                continue
            if base_model_cpu is None or tokenizer is None:
                base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_id, device=device)
            run_batch3_task(
                task_name,
                model_path_override=model_id,
                out_dir=args.out_dir,
                ckpt_dir=args.ckpt_dir,
                device=device,
                base_model_cpu=base_model_cpu,
                tokenizer=tokenizer,
                micro_batch_size=args.micro_batch_size,
                gradient_checkpointing=grad_ckpt,
                gc_3c_only=args.gc_3c_only,
                qat_micro_batch_size=args.qat_micro_batch_size,
                qat_mode=args.qat_mode,
                lr_8b_safeguard=bool(args.lr_8b_safeguard),
                save_fused_ckpt=bool(args.save_fused_ckpt),
            )
        _log("=== ALL BATCH 3 TASKS COMPLETE ===")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
