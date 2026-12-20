#!/usr/bin/env python3
"""Reusable CUDA training & evaluation runner for Pointer-Slot Decoding (PSD) Phase 2B Batch 2 (`Qwen3-4B`).

Executes the 4-task cross-scale Main Table on `Qwen/Qwen3-4B` (Apache 2.0) with strict
96 GB VRAM discipline (CPU base-model staging, CPU offload of BF16 fused backbone during
Stage 3C QAT, optional gradient checkpointing, fused AdamW, and `logits_to_keep=1` batched eval):

  1. `qwen3_4b_mcp_psd`  (Benchmark #2 MCP K=32: pointer_only, psd_bf16, psd_ptq_w4a16, psd_qat_w4a16)
  2. `qwen3_4b_mcp_ar`   (Benchmark #2 MCP K=32: compute-matched LoRA ar_gbnf BF16 + PTQ W4A16)
  3. `qwen3_4b_gui_psd`  (Benchmark #3 GUI K=36: pointer_only, psd_bf16, psd_ptq_w4a16, psd_qat_w4a16)
  4. `qwen3_4b_gui_ar`   (Benchmark #3 GUI K=36: compute-matched LoRA ar_gbnf BF16 + PTQ W4A16)

Modes:
  - `--mode smoke` : Local CPU 1-step synthetic pre-flight verifying all 4B configs, boundary margin,
                     sentinel audit, AR LoRA, and full 3-stage PSD + eval pipeline.
  - `--mode probe` : Fast ~1-minute CUDA VRAM & throughput probe on `Qwen3-4B` (Stage 3A + 3C QAT +
                     batched PSD/AR eval) to verify peak VRAM < 85 GB and project Batch 2 wall time & CU.
  - `--mode task`  : Execute a single canonical Batch 2 task (`--task <name>`).
  - `--mode all`   : Execute all 4 Batch 2 tasks sequentially with `--resume` support.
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
    _format_ar_prompt_and_target_ids,
    _forward_ar_sparse_loss,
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

from ptrslot.benchmarks.baselines import (  # noqa: E402
    ARConstrainedBaseline,
    BenchmarkName,
    PointerOnlyBaseline,
    PSDPredictor,
    prepare_w4a16_eval_model,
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
from ptrslot.core.ar_qat import BF16StochasticAdamW  # noqa: E402
from ptrslot.core.heads import DualExternalHeads  # noqa: E402
from ptrslot.core.losses import (  # noqa: E402
    binary_bce_sum,
    binary_kl_sum,
    categorical_kl,
    topk_reverse_kl,
)
from ptrslot.core.quantization import (  # noqa: E402
    unwrap_model_w4a16_ste,
    wrap_model_w4a16_ste,
)
from ptrslot.core.schema import (  # noqa: E402
    CatalogSample,
    SentinelConfig,
    _resolve_single_token_id,
)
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

LOW_VRAM_BF16_SR_THRESHOLD_GB = 60.0
Batch2QATMode = Literal["auto", "standard", "bf16_sr_full"]

BATCH2_TASKS: Tuple[str, ...] = (
    "qwen3_4b_mcp_psd",
    "qwen3_4b_mcp_ar",
    "qwen3_4b_gui_psd",
    "qwen3_4b_gui_ar",
)


def resolve_batch2_task_config(task_name: str, repo_root: Path = REPO_ROOT) -> ExperimentConfig:
    """Resolve any canonical Batch 2 task name into its validated ExperimentConfig."""
    scales = repo_root / "configs" / "scales"
    if task_name in ("qwen3_4b_mcp_psd", "qwen3_4b_mcp_ar"):
        cfg = load_config_yaml(scales / "qwen3_4b_mcp.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg
    if task_name in ("qwen3_4b_gui_psd", "qwen3_4b_gui_ar"):
        cfg = load_config_yaml(scales / "qwen3_4b_gui.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg
    raise ValueError(f"Unknown Batch 2 task {task_name!r}; expected one of {BATCH2_TASKS}")


def _get_cuda_total_vram_gb(device: torch.device) -> Optional[float]:
    """Return total CUDA device memory in GiB when available, else None."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(device)
        return float(props.total_memory) / float(1024**3)
    except Exception:
        return None


def resolve_batch2_qat_mode(
    qat_mode: Batch2QATMode,
    *,
    device: torch.device,
    vram_gb: Optional[float] = None,
) -> Literal["standard", "bf16_sr_full"]:
    """Resolve Stage-3C QAT mode for Batch 2 (4B).

    When ``qat_mode == "auto"`` on CUDA:
      - Selects ``bf16_sr_full`` whenever GPU total VRAM < 60 GB (e.g., A100-40GB).
      - Selects ``standard`` (FP32 AdamW ``foreach=False``) on >=60 GB GPUs (G4/H100).
    Non-CUDA (CPU) defaults to ``standard``.
    """
    if qat_mode != "auto":
        return qat_mode
    if device.type != "cuda":
        return "standard"
    total_vram = float(vram_gb) if vram_gb is not None else _get_cuda_total_vram_gb(device)
    if total_vram is not None and total_vram < LOW_VRAM_BF16_SR_THRESHOLD_GB:
        return "bf16_sr_full"
    return "standard"


@torch.no_grad()
def _extract_teacher_lm_head(
    teacher_model: nn.Module,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Copy ONLY the teacher's output projection weight to GPU (~0.78 GB BF16 on 4B)."""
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
    """Run one deterministic no-grad forward pass of the frozen teacher and cache targets on CPU."""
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
    """Full-parameter BF16 W4A16 STE Self-OPD QAT with BF16StochasticAdamW + cached-teacher OPD.

    Fits 4B Stage 3C comfortably inside A100-40GB (~34-36 GB peak VRAM) with bit-identical
    cached-teacher Self-OPD targets, row-chunked W4A16 STE quantization, and FP32 Stage-1 heads.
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


def verify_tokenizer_sentinels_and_heads_report(
    tokenizer: Any,
    model: nn.Module,
    *,
    num_routes: int,
    num_actions: int,
    train_cfg: PSDTrainConfig,
) -> Dict[str, Any]:
    """Verify zero-vocab-expansion sentinel resolution and compute exact DualExternalHeads footprint."""
    vocab_before = len(tokenizer) if hasattr(tokenizer, "__len__") else int(getattr(tokenizer, "vocab_size", 0))
    sentinels = SentinelConfig.for_tokenizer(tokenizer)
    token_ids = {tok: _resolve_single_token_id(tokenizer, tok) for tok in sentinels.special_tokens}
    all_native_single_tokens = all(tid is not None for tid in token_ids.values())
    vocab_after = len(tokenizer) if hasattr(tokenizer, "__len__") else int(getattr(tokenizer, "vocab_size", 0))

    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size"))
    heads = DualExternalHeads(
        hidden_size=hidden_size,
        num_routes=num_routes,
        num_actions=num_actions,
        proj_dim=train_cfg.proj_dim,
        bottleneck=train_cfg.bottleneck,
        dropout=train_cfg.dropout,
        use_rms_norm=train_cfg.use_rms_norm,
        use_margin=train_cfg.use_margin,
        margin_mode=train_cfg.margin_mode,
        use_ptr_stats=train_cfg.use_ptr_stats,
        use_weighted_hidden=train_cfg.use_weighted_hidden,
    )
    head_report = heads.param_bytes_report()
    backbone_params = int(sum(p.numel() for p in model.parameters()))
    head_pct = round(100.0 * float(head_report["total_params"]) / max(backbone_params, 1), 4)

    return {
        "vocab_size_before": vocab_before,
        "vocab_size_after": vocab_after,
        "zero_vocab_expansion": (vocab_before == vocab_after) and all_native_single_tokens,
        "all_native_single_tokens": all_native_single_tokens,
        "sentinel_token_ids": token_ids,
        "hidden_size": hidden_size,
        "backbone_params": backbone_params,
        "heads_param_bytes_report": head_report,
        "heads_pct_of_backbone": head_pct,
        "margin_mode": heads.margin_mode,
    }


def load_hf_backbone_cpu_and_tokenizer(
    model_name_or_path: str,
    *,
    device: torch.device,
) -> Tuple[nn.Module, Any]:
    """Load HF backbone on CPU in target dtype (BF16 on CUDA) to avoid holding idle GPU copies."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    load_kwargs: Dict[str, Any] = {}
    if device.type == "cuda":
        load_kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_kwargs["attn_implementation"] = "sdpa"
    else:
        load_kwargs["dtype"] = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        dt = load_kwargs.pop("dtype", None)
        if dt is not None:
            load_kwargs["torch_dtype"] = dt
        model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)
    _log(
        f"Loaded {model_name_or_path} on CPU (dtype={next(model.parameters()).dtype}, "
        f"params={sum(p.numel() for p in model.parameters()):,}) in {time.perf_counter() - t0:.1f}s"
    )
    return model, tokenizer


def train_ar_gbnf_lora_4b(
    base_model_cpu: nn.Module,
    tokenizer: Any,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    *,
    benchmark: BenchmarkName,
    train_cfg: PSDTrainConfig,
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train compute-matched LoRA AR+GBNF baseline with preserve_catalog_size & optional grad checkpointing."""
    t0 = time.perf_counter()
    use_amp, amp_dtype = get_amp_settings(device, train_cfg.use_amp)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    eos_id = int(getattr(tokenizer, "eos_token_id", 0) or 0)
    n_epochs = int(epochs_override) if epochs_override is not None else int(train_cfg.epochs_3a + train_cfg.epochs_3b)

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
        _format_ar_prompt_and_target_ids(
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

    optimizer = torch.optim.AdamW(
        split_decay_param_groups(lora_named, lr=train_cfg.lr_3a_lora, weight_decay=train_cfg.weight_decay)
    )
    est_n = max(1, int(len(train_samples) * (1.0 + max(0.0, train_cfg.counterfactual_ratio))))
    steps_per_ep = math.ceil(math.ceil(est_n / train_cfg.batch_size) / train_cfg.grad_accum)
    scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * n_epochs))

    history: List[Dict[str, Any]] = []
    best_seq_exact = -1.0
    best_lora_state: Optional[Dict[str, torch.Tensor]] = None

    for ep in range(1, n_epochs + 1):
        ep_t0 = time.perf_counter()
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
            _format_ar_prompt_and_target_ids(
                s,
                tokenizer,
                benchmark,
                shuffle_candidates=train_cfg.dynamic_shuffle,
                rng=rng_shuf,
                eos_id=eos_id,
            )
            for s in ep_samples
        ]
        # Batch shuffle is strictly decoupled from dynamic_shuffle (P1-1 fix)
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
        ep_rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(n_batches, 1), 4),
            "n_train_samples": len(ep_samples),
            "valid": {
                "loss_ar": round(v_loss / max(len(valid_batches), 1), 4),
                "tok_acc": round(tok_acc, 4),
                "seq_exact": round(seq_exact, 4),
            },
            "wall_sec": ep_sec,
        }
        history.append(ep_rec)
        _log(
            f"[AR+GBNF LoRA 4B {benchmark}] ep {ep}/{n_epochs} "
            f"train_loss={ep_rec['train_loss']:.4f} val_tok={tok_acc:.4f} val_seq={seq_exact:.4f} ({ep_sec}s)"
        )
        if seq_exact >= best_seq_exact:
            best_seq_exact = seq_exact
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k
            }

    if best_lora_state is not None:
        peft_model.load_state_dict(best_lora_state, strict=False)
    if train_cfg.gradient_checkpointing:
        _set_gradient_checkpointing(peft_model, False)
    fused_ar = peft_model.merge_and_unload()
    fused_ar.eval()
    del peft_model, optimizer, scheduler, best_lora_state
    cleanup_cuda()

    stats = {
        "stage": "AR_LORA",
        "epochs": n_epochs,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "best_valid_seq_exact": round(best_seq_exact, 4),
        "history": history,
    }
    return fused_ar, stats


def _eval_psd_precisions_vram_safe(
    config: ExperimentConfig,
    *,
    fused_model_cpu: nn.Module,
    fused_heads: DualExternalHeads,
    qat_model_cpu: nn.Module,
    qat_heads: DualExternalHeads,
    encoder: Any,
    tokenizer: Any,
    valid_samples: Sequence[CatalogSample],
    test_samples: Sequence[CatalogSample],
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate pointer_only + psd_{bf16,ptq_w4a16,qat_w4a16} keeping at most one 4B model on GPU."""
    use_amp, amp_dtype = get_amp_settings(device, config.train.use_amp)
    eval_dtype = amp_dtype if use_amp else torch.float32
    results: Dict[str, Any] = {}

    # 1. BF16 fused model on GPU: pointer_only + psd_bf16
    fused_gpu = fused_model_cpu.to(device=device, dtype=eval_dtype)
    fused_gpu.eval()
    fused_h_gpu = fused_heads.to(device=device, dtype=torch.float32)
    fused_h_gpu.eval()

    _log(f"[{config.experiment_name}] Evaluating pointer_only (BF16)...")
    t_ev = time.perf_counter()
    ptr_pred = PointerOnlyBaseline(
        fused_gpu,
        fused_h_gpu,
        encoder,
        benchmark=config.benchmark,
        device=device,
    )
    ptr_pred.fit_calibration_and_policy(
        valid_samples,
        fit_calibration=config.eval.fit_calibration,
        fit_policy=config.eval.fit_policy,
        tau=config.eval.tau,
    )
    results["pointer_only"] = evaluate_predictor_suite(
        config.benchmark,
        ptr_pred,
        test_samples,
        config.eval,
        precision="bf16",
    )
    _log(
        f"[{config.experiment_name}] pointer_only done in {time.perf_counter()-t_ev:.1f}s "
        f"-> id_exact={results['pointer_only']['metrics'].get('tool_id_exact_pct', results['pointer_only']['metrics'].get('element_id_exact_pct'))}%"
    )

    _log(f"[{config.experiment_name}] Evaluating psd_bf16...")
    t_ev = time.perf_counter()
    psd_bf16_pred = PSDPredictor(
        fused_gpu,
        fused_h_gpu,
        encoder,
        tokenizer,
        benchmark=config.benchmark,
        precision="bf16",
        max_stage2_steps=config.eval.max_stage2_steps,
        device=device,
    )
    psd_bf16_pred.fit_calibration_and_policy(
        valid_samples,
        fit_calibration=config.eval.fit_calibration,
        fit_policy=config.eval.fit_policy,
        tau=config.eval.tau,
    )
    results["psd_bf16"] = evaluate_predictor_suite(
        config.benchmark,
        psd_bf16_pred,
        test_samples,
        config.eval,
        precision="bf16",
    )
    _log(
        f"[{config.experiment_name}] psd_bf16 done in {time.perf_counter()-t_ev:.1f}s "
        f"-> e2e={results['psd_bf16']['metrics']['e2e_exact_pct']}% arg_em={results['psd_bf16']['arg_em_display']}"
    )

    # Offload fused BF16 back to CPU before materializing W4A16 PTQ
    fused_gpu.to("cpu")
    del ptr_pred, psd_bf16_pred
    cleanup_cuda()

    # 2. W4A16 PTQ
    _log(f"[{config.experiment_name}] Evaluating psd_ptq_w4a16...")
    t_ev = time.perf_counter()
    ptq_gpu = prepare_w4a16_eval_model(
        fused_model_cpu,
        bits=config.train.quant_bits,
        group_size=config.train.quant_group_size,
        quantize_embed=config.train.quantize_embed,
        device=device,
        eval_dtype=eval_dtype,
    )
    psd_ptq_pred = PSDPredictor(
        ptq_gpu,
        fused_h_gpu,
        encoder,
        tokenizer,
        benchmark=config.benchmark,
        precision="ptq_w4a16",
        max_stage2_steps=config.eval.max_stage2_steps,
        device=device,
    )
    psd_ptq_pred.fit_calibration_and_policy(
        valid_samples,
        fit_calibration=config.eval.fit_calibration,
        fit_policy=config.eval.fit_policy,
        tau=config.eval.tau,
    )
    results["psd_ptq_w4a16"] = evaluate_predictor_suite(
        config.benchmark,
        psd_ptq_pred,
        test_samples,
        config.eval,
        precision="ptq_w4a16",
    )
    _log(
        f"[{config.experiment_name}] psd_ptq_w4a16 done in {time.perf_counter()-t_ev:.1f}s "
        f"-> e2e={results['psd_ptq_w4a16']['metrics']['e2e_exact_pct']}% "
        f"arg_em={results['psd_ptq_w4a16']['arg_em_display']}"
    )
    del ptq_gpu, psd_ptq_pred
    cleanup_cuda()

    # 3. W4A16 Self-OPD QAT
    _log(f"[{config.experiment_name}] Evaluating psd_qat_w4a16...")
    t_ev = time.perf_counter()
    qat_h_gpu = qat_heads.to(device=device, dtype=torch.float32)
    qat_h_gpu.eval()
    qat_gpu = prepare_w4a16_eval_model(
        qat_model_cpu,
        bits=config.train.quant_bits,
        group_size=config.train.quant_group_size,
        quantize_embed=config.train.quantize_embed,
        device=device,
        eval_dtype=eval_dtype,
    )
    psd_qat_pred = PSDPredictor(
        qat_gpu,
        qat_h_gpu,
        encoder,
        tokenizer,
        benchmark=config.benchmark,
        precision="qat_w4a16",
        max_stage2_steps=config.eval.max_stage2_steps,
        device=device,
    )
    psd_qat_pred.fit_calibration_and_policy(
        valid_samples,
        fit_calibration=config.eval.fit_calibration,
        fit_policy=config.eval.fit_policy,
        tau=config.eval.tau,
    )
    results["psd_qat_w4a16"] = evaluate_predictor_suite(
        config.benchmark,
        psd_qat_pred,
        test_samples,
        config.eval,
        precision="qat_w4a16",
    )
    _log(
        f"[{config.experiment_name}] psd_qat_w4a16 done in {time.perf_counter()-t_ev:.1f}s "
        f"-> e2e={results['psd_qat_w4a16']['metrics']['e2e_exact_pct']}% "
        f"arg_em={results['psd_qat_w4a16']['arg_em_display']}"
    )
    del qat_gpu, psd_qat_pred
    cleanup_cuda()
    return results


def run_batch2_task(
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
    qat_mode: Batch2QATMode = "auto",
    save_fused_ckpt: bool = False,
) -> Dict[str, Any]:
    """Execute one canonical Batch 2 (`Qwen3-4B`) task and persist results_summary.json immediately."""
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = resolve_batch2_task_config(task_name)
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

    resolved_qat_mode = resolve_batch2_qat_mode(qat_mode, device=device)

    out_path = out_dir / task_name / "results_summary.json"
    _log(
        f"=== START BATCH 2 TASK {task_name} (benchmark={config.benchmark}, K={config.dataset.catalog_size}, "
        f"bs={config.train.batch_size}, qat_bs={config.train.qat_batch_size}, accum={config.train.grad_accum}, "
        f"grad_ckpt={config.train.gradient_checkpointing}, gc_3c_only={gc_3c_only}, "
        f"qat_mode={resolved_qat_mode}, margin_mode={config.train.margin_mode}) ==="
    )

    if task_name in ("qwen3_4b_mcp_ar", "qwen3_4b_gui_ar"):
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

        # Offload BF16 AR backbone to CPU before PTQ evaluation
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
                "qat_mode": resolved_qat_mode,
                "gc_3c_only": bool(gc_3c_only),
            },
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Full 3-stage PSD (`qwen3_4b_mcp_psd` / `qwen3_4b_gui_psd`)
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
    # CRITICAL 96GB VRAM DISCIPLINE: offload BF16 fused_model to CPU before Stage 3C QAT
    # so GPU holds only teacher (8GB BF16) + student (16GB FP32) + grads (16GB) + fused AdamW (32GB) = ~72GB!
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

    # Configure Stage 3C QAT trainer (preserving exact effective QAT batch size while maximizing throughput)
    qat_cfg = copy.deepcopy(config.train)
    if gc_3c_only or resolved_qat_mode == "bf16_sr_full":
        qat_cfg.gradient_checkpointing = True
    if qat_micro_batch_size is not None and qat_micro_batch_size > 0:
        eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
        if eff_qat % int(qat_micro_batch_size) == 0:
            qat_cfg.qat_batch_size = int(qat_micro_batch_size)
            qat_cfg.grad_accum = max(1, eff_qat // int(qat_micro_batch_size))
    qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)

    _log(
        f"[{task_name}] Stage 3C W4A16 Self-OPD QAT (mode={resolved_qat_mode}, ep={qat_cfg.epochs_3c}, "
        f"qat_bs={qat_cfg.qat_batch_size}, qat_accum={qat_cfg.grad_accum}, "
        f"grad_ckpt={qat_cfg.gradient_checkpointing})..."
    )
    qat_oom_fallback = False
    if resolved_qat_mode == "bf16_sr_full":
        try:
            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_bf16_sr(
                qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
            )
        except torch.cuda.OutOfMemoryError:
            if qat_cfg.qat_batch_size <= 1:
                raise
            cleanup_cuda()
            qat_oom_fallback = True
            fallback_bs = max(1, qat_cfg.qat_batch_size // 2)
            eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
            qat_cfg.qat_batch_size = fallback_bs
            qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
            qat_cfg.gradient_checkpointing = True
            _log(
                f"[{task_name}] Stage 3C bf16_sr_full OOM -> retrying bf16_sr_full with "
                f"qat_bs={qat_cfg.qat_batch_size}, qat_accum={qat_cfg.grad_accum}, grad_ckpt=True"
            )
            qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)
            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_bf16_sr(
                qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
            )
            s3c["oom_fallback"] = True
    else:
        try:
            qat_model_gpu, qat_heads_gpu, s3c = qat_trainer.run_stage_3c_qat(
                fused_model_cpu, fused_heads, train_samples, valid_samples
            )
        except torch.cuda.OutOfMemoryError:
            cleanup_cuda()
            qat_oom_fallback = True
            fallback_bs = max(1, qat_cfg.qat_batch_size // 2)
            eff_qat = int(qat_cfg.qat_batch_size) * int(qat_cfg.grad_accum)
            qat_cfg.qat_batch_size = fallback_bs
            qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
            qat_cfg.gradient_checkpointing = True
            _log(
                f"[{task_name}] Stage 3C standard OOM -> retrying with bf16_sr_full "
                f"(qat_bs={qat_cfg.qat_batch_size}, qat_accum={qat_cfg.grad_accum}, grad_ckpt=True)"
            )
            qat_trainer = PSDTrainer(qat_cfg, encoder, pad_id=pad_id, device=device)
            qat_model_gpu, qat_heads_gpu, s3c = run_stage_3c_qat_bf16_sr(
                qat_trainer, fused_model_cpu, fused_heads, train_samples, valid_samples
            )
            s3c["oom_fallback"] = True
            resolved_qat_mode = "bf16_sr_full"
    effective_gc_3c_only = bool(
        gc_3c_only or (bool(qat_cfg.gradient_checkpointing) and not bool(config.train.gradient_checkpointing))
    )
    _log(
        f"[{task_name}] Stage 3C ({s3c.get('qat_mode', resolved_qat_mode)}) done in {s3c['wall_sec']}s "
        f"(ptq_valid={s3c['ptq_valid']}, qat_valid={s3c['qat_valid']}, "
        f"peak_vram={_gpu_metadata(device)['peak_allocated_gb']}GB)"
    )

    qat_heads_cpu = qat_heads_gpu.to("cpu")
    qat_heads_cpu.save_safetensors(task_ckpt / "qat_heads.safetensors")
    # Convert QAT model to BF16/eval_dtype on CPU to free FP32 GPU memory before evaluation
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
            "qat_mode": resolved_qat_mode,
            "qat_optimizer": s3c.get("qat_optimizer", "AdamW (FP32 master weights, foreach=False)"),
            "gc_3c_only": bool(effective_gc_3c_only),
            "qat_oom_fallback": bool(qat_oom_fallback),
        },
    )
    _save_json(out_path, summary)
    _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
    return summary


def run_4b_probe(
    model_path: str,
    *,
    device: torch.device,
    out_path: Path,
    gradient_checkpointing: bool = True,
    qat_mode: Batch2QATMode = "auto",
) -> Dict[str, Any]:
    """Fast ~1-minute VRAM & speed probe on Qwen3-4B (Stage 3A + 3C QAT + batched PSD/AR eval)."""
    resolved_probe_qat = resolve_batch2_qat_mode(qat_mode, device=device)
    _log(
        f"=== 4B VRAM & SPEED PROBE START ({model_path} on {device}, "
        f"grad_ckpt={gradient_checkpointing}, qat_mode={resolved_probe_qat}) ==="
    )
    set_deterministic_seed(42)
    base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_path, device=device)

    cfg = resolve_batch2_task_config("qwen3_4b_mcp_psd")
    cfg.train.gradient_checkpointing = bool(gradient_checkpointing)
    sentinel_and_heads = verify_tokenizer_sentinels_and_heads_report(
        tokenizer,
        base_model_cpu,
        num_routes=len(MCP_ROUTE_LABELS),
        num_actions=len(MCP_ACTION_LABELS),
        train_cfg=cfg.train,
    )
    _log(f"[PROBE] Sentinel & heads report:\n{json.dumps(sentinel_and_heads, indent=2)}")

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
    _log(f"[PROBE] Stage 3A: {s3a['wall_sec']}s ({s3a_rec_s} rec/s), peak_vram={vram_3a}GB")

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
    _log(f"[PROBE] Stage 3B: {s3b['wall_sec']}s ({s3b_rec_s} rec/s), peak_vram={vram_3b}GB")

    # Probe Stage 3C QAT
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if resolved_probe_qat == "bf16_sr_full":
        qat_probe_cfg = copy.deepcopy(probe_train)
        qat_probe_cfg.gradient_checkpointing = True
        qat_probe_trainer = PSDTrainer(qat_probe_cfg, encoder, pad_id=pad_id, device=device)
        qat_m, qat_h, s3c = run_stage_3c_qat_bf16_sr(qat_probe_trainer, fused_cpu, heads_cpu, train_s[:16], valid_s)
    else:
        qat_m, qat_h, s3c = trainer.run_stage_3c_qat(fused_cpu, heads_cpu, train_s[:16], valid_s)
    vram_3c = _gpu_metadata(device)["peak_allocated_gb"]
    n_3c = s3c["history"][0]["n_train_samples"] if "n_train_samples" in s3c["history"][0] else int(round(16 * 1.25))
    s3c_rec_s = round(n_3c / max(s3c["wall_sec"], 1e-6), 2)
    del qat_m, qat_h
    cleanup_cuda()
    _log(f"[PROBE] Stage 3C QAT: {s3c['wall_sec']}s ({s3c_rec_s} rec/s), peak_vram={vram_3c}GB")

    # Probe batched PSD & AR eval at bs=32
    use_amp, amp_dtype = get_amp_settings(device, True)
    eval_dtype = amp_dtype if use_amp else torch.float32
    fused_gpu = fused_cpu.to(device=device, dtype=eval_dtype)
    heads_gpu = heads_cpu.to(device=device, dtype=torch.float32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    psd_pred = PSDPredictor(fused_gpu, heads_gpu, encoder, tokenizer, benchmark="bfcl_mcp", max_stage2_steps=64, device=device)
    psd_pred.fit_calibration_and_policy(valid_s)
    t_ev0 = time.perf_counter()
    psd_pred.predict_batch(test_s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    psd_ms = round((time.perf_counter() - t_ev0) * 1000.0 / len(test_s), 2)
    vram_eval_psd = _gpu_metadata(device)["peak_allocated_gb"]

    ar_pred = ARConstrainedBaseline(fused_gpu, tokenizer, benchmark="bfcl_mcp", max_id_steps=32, max_arg_steps=64, device=device)
    t_ar0 = time.perf_counter()
    ar_pred.predict_batch(test_s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ar_ms = round((time.perf_counter() - t_ar0) * 1000.0 / len(test_s), 2)
    vram_eval_ar = _gpu_metadata(device)["peak_allocated_gb"]

    del fused_gpu, heads_gpu, psd_pred, ar_pred
    cleanup_cuda()

    # Project full 4-task Batch 2 wall time & CU at G4 12.35 CU/hr
    # 2 benchmarks x (2 ep 3A + 2 ep 3B + 1 ep 3C + 4 ep AR LoRA) + (8 x 2400 PSD eval + 4 x 2400 AR eval)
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
        "mode": "probe_4b",
        "model": model_path,
        "gradient_checkpointing": bool(gradient_checkpointing),
        "qat_mode": resolved_probe_qat,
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
        "projection_batch2_g4": {
            "est_train_min": round(est_train_sec / 60.0, 1),
            "est_eval_min": round(est_eval_sec / 60.0, 1),
            "est_total_hr": round(est_total_hr, 2),
            "est_cu_at_12_35_per_hr": round(est_cu_g4, 2),
        },
    }
    _save_json(out_path, report)
    _log(f"=== 4B PROBE REPORT ===\n{json.dumps(report, indent=2)}")
    return report


def run_local_cpu_smoke_batch2(out_dir: Path) -> Dict[str, Any]:
    """Local CPU 1-step synthetic smoke test for Batch 2 runner, boundary margin, and 4B configs."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    _log("=== LOCAL CPU SMOKE PRE-FLIGHT (BATCH 2) START ===")
    set_deterministic_seed(42)
    tok = SyntheticByteTokenizer()
    tiny = make_tiny_qwen3(vocab_size=tok.vocab_size, hidden_size=64)
    dev = torch.device("cpu")

    resolved_tasks: Dict[str, Dict[str, Any]] = {}
    for t in BATCH2_TASKS:
        cfg = resolve_batch2_task_config(t)
        assert cfg.scale_tag == "4B"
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
        ar_pred = ARConstrainedBaseline(ar_fused, tok, benchmark=bm, max_id_steps=10, max_arg_steps=10, device=dev)  # type: ignore[arg-type]
        ar_ev = evaluate_predictor_suite(bm, ar_pred, splits["test"], e_cfg, precision="bf16")  # type: ignore[arg-type]

        exp_cfg = ExperimentConfig(
            experiment_name=f"smoke_batch2_{bm}",
            benchmark=bm,  # type: ignore[arg-type]
            model_name_or_path="synthetic_tiny",
            scale_tag="4B",
            dataset=ds_cfg,
            train=t_cfg,
            eval=e_cfg,
        )
        encoder = PSDTrainer.build_encoder(t_cfg, tok)
        trainer = PSDTrainer(t_cfg, encoder, pad_id=0, device=dev)
        n_rt = len(MCP_ROUTE_LABELS if bm == "bfcl_mcp" else GUI_ROUTE_LABELS)
        n_act = len(MCP_ACTION_LABELS if bm == "bfcl_mcp" else GUI_ACTION_LABELS)
        pipe = trainer.fit_full_pipeline(
            copy.deepcopy(tiny), None, splits["train"], splits["valid"], num_routes=n_rt, num_actions=n_act
        )
        assert pipe.fused_heads.margin_mode == "boundary"
        assert pipe.qat_heads.margin_mode == "boundary"

        psd_evs = _eval_psd_precisions_vram_safe(
            exp_cfg,
            fused_model_cpu=pipe.fused_model,
            fused_heads=pipe.fused_heads,
            qat_model_cpu=pipe.qat_model,
            qat_heads=pipe.qat_heads,
            encoder=encoder,
            tokenizer=tok,
            valid_samples=splits["valid"],
            test_samples=splits["test"],
            device=dev,
        )
        smoke_results["benchmarks"][bm] = {
            "ar_train_loss": ar_stats["history"][0]["train_loss"],
            "ar_bf16_e2e": ar_ev["metrics"]["e2e_exact_pct"],
            "psd_keys": sorted(psd_evs.keys()),
        }

    out_path = out_dir / "smoke_batch2_report.json"
    _save_json(out_path, smoke_results)
    _log(f"=== LOCAL CPU SMOKE (BATCH 2) PASS -> {out_path} ===")
    return smoke_results


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CUDA Batch 2 (Qwen3-4B) runner for Pointer-Slot Decoding (PSD).")
    ap.add_argument(
        "--mode",
        choices=("smoke", "probe", "task", "all"),
        default="smoke",
        help="Execution mode.",
    )
    ap.add_argument(
        "--task",
        choices=BATCH2_TASKS,
        default=None,
        help="Task name when --mode task.",
    )
    ap.add_argument(
        "--model-path",
        default=None,
        help="Local model directory or HF repo ID override (default: from YAML, i.e. Qwen/Qwen3-4B).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/content/psd_batch2/out"),
        help="Output directory for results_summary.json files.",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=Path("/content/psd_batch2/ckpts"),
        help="Directory for lightweight head checkpoints.",
    )
    ap.add_argument("--device", default="auto", help="PyTorch device (auto, cuda, cpu).")
    ap.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Optional micro-batch size override (adjusts grad_accum to preserve effective batch size).",
    )
    ap.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=False,
        help="Enable gradient checkpointing during 4B training (recommended for Stage 3C QAT).",
    )
    ap.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        default=False,
        help="Explicitly disable gradient checkpointing.",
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
        help="Optional Stage 3C micro-batch size override (adjusts Stage 3C grad_accum to preserve effective QAT batch size).",
    )
    ap.add_argument(
        "--qat-mode",
        choices=("auto", "standard", "bf16_sr_full"),
        default="auto",
        help=(
            "Stage 3C QAT strategy: auto selects bf16_sr_full on <60GB CUDA GPUs (e.g., A100-40GB) "
            "and standard FP32 AdamW (foreach=False) on >=60GB GPUs (G4/H100), with automatic "
            "OOM fallback to bf16_sr_full."
        ),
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
        run_local_cpu_smoke_batch2(args.out_dir)
        return 0

    device = get_device(args.device)
    if args.mode == "probe":
        model_id = args.model_path or "Qwen/Qwen3-4B"
        run_4b_probe(
            model_id,
            device=device,
            out_path=args.out_dir / "probe_4b_report.json",
            gradient_checkpointing=(True if grad_ckpt is None else grad_ckpt),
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
        run_batch2_task(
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
            save_fused_ckpt=bool(args.save_fused_ckpt),
        )
        return 0

    if args.mode == "all":
        model_id = args.model_path or "Qwen/Qwen3-4B"
        base_model_cpu: Optional[nn.Module] = None
        tokenizer: Optional[Any] = None
        for task_name in BATCH2_TASKS:
            out_file = args.out_dir / task_name / "results_summary.json"
            if args.resume and out_file.exists():
                _log(f"[RESUME] Skipping completed task {task_name} ({out_file})")
                continue
            if base_model_cpu is None or tokenizer is None:
                base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_id, device=device)
            run_batch2_task(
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
                save_fused_ckpt=bool(args.save_fused_ckpt),
            )
        _log("=== ALL BATCH 2 TASKS COMPLETE ===")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
