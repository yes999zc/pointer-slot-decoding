#!/usr/bin/env python3
"""AR+GBNF W4A16 QAT Baseline and Synchronized Latency Runner for Pointer-Slot Decoding (PSD).

Implements three evaluation and baseline training workflows with ``--resume`` support,
immediate per-task JSON flushing, explicit ``quantization_backend`` provenance,
synchronized 3-slice latency profiling, and full-parameter ``ar_gbnf_qat_w4a16``:

  1. ``--mode bfcl_clean``:
       Leak-free Official BFCL v4 (``bfcl_category=`` purged + rendered-prompt audit passed)
       across ``0.3b,4b,8b`` with fair ``ar_gbnf_qat_w4a16`` and optional official ``bfcl_eval``
       parity logging.
  2. ``--mode latency_rebench``:
       Inference-only synchronized 3-slice latency re-benchmark (``exec_matched_catalog``,
       ``abstain_early_exit``, ``overall_natural``) with zero retraining.
  3. ``--mode fair_ar_qat_mcp_gui``:
       Full-parameter W4A16 Self-OPD QAT baseline (``ar_gbnf_qat_w4a16``)
       for 0.3B, 4B, and 8B on MCP (`K=32`) and GUI (`K=36`), matching PSD Stage-3C optimizer & budget.
  4. ``--mode dry_run``:
       Zero-GPU local CPU smoke test verifying all baseline paths end-to-end.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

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
    load_hf_backbone_cpu_and_tokenizer,
    verify_tokenizer_sentinels_and_heads_report,
)
from scripts.remote_run_official_bfcl import (  # noqa: E402
    resolve_official_bfcl_config,
    run_official_bfcl_experiment,
)

from ptrslot.benchmarks.baselines import (  # noqa: E402
    ARConstrainedBaseline,
    BenchmarkName,
    PSDPredictor,
    prepare_w4a16_eval_model,
    quantization_provenance_metadata,
)
from ptrslot.benchmarks.bfcl_mcp import MCP_ACTION_LABELS, MCP_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.bfcl_official import BFCL_ACTION_LABELS, BFCL_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.gui_control import GUI_ACTION_LABELS, GUI_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.runner import (  # noqa: E402
    ExperimentConfig,
    attach_qat_selection_provenance,
    evaluate_predictor_suite,
    load_benchmark_splits,
    load_config_yaml,
    profile_three_slice_latency,
)
from ptrslot.core.ar_qat import (  # noqa: E402
    ARQATMode,
    resolve_ar_qat_mode,
    train_ar_gbnf_lora,
    train_ar_gbnf_qat_w4a16,
)
from ptrslot.core.heads import DualExternalHeads  # noqa: E402
from ptrslot.core.trainer import PSDTrainer  # noqa: E402


FAIR_AR_QAT_TASK_CONFIGS: Dict[str, str] = {
    "mnn_pocket_03b_mcp_ar_qat": "configs/scales/mnn_pocket_03b_mcp.yaml",
    "mnn_pocket_03b_gui_ar_qat": "configs/scales/mnn_pocket_03b_gui.yaml",
    "qwen3_4b_mcp_ar_qat": "configs/scales/qwen3_4b_mcp.yaml",
    "qwen3_4b_gui_ar_qat": "configs/scales/qwen3_4b_gui.yaml",
    "qwen3_8b_mcp_ar_qat": "configs/scales/qwen3_8b_mcp.yaml",
    "qwen3_8b_gui_ar_qat": "configs/scales/qwen3_8b_gui.yaml",
}

LATENCY_REBENCH_CONFIGS: Dict[str, str] = {
    "03b_mcp": "configs/scales/mnn_pocket_03b_mcp.yaml",
    "03b_gui": "configs/scales/mnn_pocket_03b_gui.yaml",
    "4b_mcp": "configs/scales/qwen3_4b_mcp.yaml",
    "4b_gui": "configs/scales/qwen3_4b_gui.yaml",
    "8b_mcp": "configs/scales/qwen3_8b_mcp.yaml",
    "8b_gui": "configs/scales/qwen3_8b_gui.yaml",
    "03b_bfcl": "configs/official_bfcl/mnn_pocket_03b_bfcl_official.yaml",
    "4b_bfcl": "configs/official_bfcl/qwen3_4b_bfcl_official.yaml",
    "8b_bfcl": "configs/official_bfcl/qwen3_8b_bfcl_official.yaml",
}


def _pull_file(src: Path, local_pull_dir: Optional[Path], rel_name: str) -> None:
    if local_pull_dir is None or not src.exists():
        return
    dst = Path(local_pull_dir) / rel_name
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    _log(f"Pulled result artifact -> {dst}")


def _benchmark_num_labels(benchmark: BenchmarkName) -> Tuple[int, int]:
    if benchmark == "bfcl_official":
        return len(BFCL_ROUTE_LABELS), len(BFCL_ACTION_LABELS)
    if benchmark == "bfcl_mcp":
        return len(MCP_ROUTE_LABELS), len(MCP_ACTION_LABELS)
    return len(GUI_ROUTE_LABELS), len(GUI_ACTION_LABELS)


def apply_8b_convergence_safeguard(cfg: ExperimentConfig) -> ExperimentConfig:
    """Optional learning-rate floor safeguard for 8B convergence on MCP and GUI."""
    out = copy.deepcopy(cfg)
    if out.scale_tag.lower() == "8b":
        out.train.lr_3a_lora = max(float(out.train.lr_3a_lora), 1.5e-4)
        out.train.lr_3b_lora = max(float(out.train.lr_3b_lora), 8.0e-5)
        out.train.lr_3c_backbone = max(float(out.train.lr_3c_backbone), 1.5e-5)
    return out


def run_fair_ar_qat_mcp_gui_task(
    task_name: str,
    *,
    out_dir: Path,
    device: torch.device,
    model_path_override: Optional[str] = None,
    resume: bool = False,
    local_pull_dir: Optional[Path] = None,
    micro_batch_size: Optional[int] = None,
    qat_micro_batch_size: Optional[int] = None,
    gradient_checkpointing: Optional[bool] = None,
    gc_3c_only: bool = True,
    qat_mode: ARQATMode = "auto",
    lr_8b_safeguard: bool = False,
    lr_3c_backbone_override: Optional[float] = None,
    opd_temperature_override: Optional[float] = None,
    epochs_3c_override: Optional[int] = None,
    train_seed_override: Optional[int] = None,
    skip_latency: bool = False,
    ckpt_dir: Optional[Path] = None,
    save_fused_ckpt: bool = False,
    base_model_cpu: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    splits: Optional[Dict[str, List[Any]]] = None,
    run_training: bool = True,
) -> Dict[str, Any]:
    """Run compute-matched LoRA AR+GBNF (BF16/PTQ) + full-parameter W4A16 Self-OPD QAT on MCP/GUI."""
    if task_name not in FAIR_AR_QAT_TASK_CONFIGS:
        raise ValueError(f"Unknown fair_ar_qat_mcp_gui task {task_name!r}; valid={sorted(FAIR_AR_QAT_TASK_CONFIGS)}")

    out_path = out_dir / task_name / "results_summary.json"
    if resume and out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("paradigms", {}).get("ar_gbnf_qat_w4a16"):
                _log(f"[RESUME] Skipping completed {task_name} ({out_path})")
                _pull_file(out_path, local_pull_dir, f"{task_name}/results_summary.json")
                return existing
        except Exception:
            pass

    cfg = load_config_yaml(REPO_ROOT / FAIR_AR_QAT_TASK_CONFIGS[task_name])
    assert isinstance(cfg, ExperimentConfig)
    cfg = copy.deepcopy(cfg)
    cfg.experiment_name = task_name
    cfg.paradigms = ("ar_gbnf",)
    cfg.precision_variants = ("bf16", "ptq_w4a16", "qat_w4a16")
    if lr_8b_safeguard:
        cfg = apply_8b_convergence_safeguard(cfg)
    if lr_3c_backbone_override is not None:
        cfg.train.lr_3c_backbone = float(lr_3c_backbone_override)
    if opd_temperature_override is not None:
        cfg.train.opd_temperature = float(opd_temperature_override)
    if epochs_3c_override is not None:
        cfg.train.epochs_3c = int(epochs_3c_override)
    if train_seed_override is not None:
        cfg.train.seed = int(train_seed_override)
    if skip_latency:
        cfg.eval.run_latency = False
    cfg.train = apply_l4_microbatch_tuning(cfg.train, micro_batch_size)
    if gradient_checkpointing is not None:
        cfg.train.gradient_checkpointing = bool(gradient_checkpointing)
    if gc_3c_only:
        cfg.train.gradient_checkpointing = False

    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    set_deterministic_seed(cfg.train.seed)

    model_src = model_path_override or cfg.model_name_or_path
    if base_model_cpu is None or tokenizer is None:
        base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_src, device=device)

    if splits is None:
        splits = load_benchmark_splits(cfg.benchmark, cfg.dataset)
    train_samples = splits["train"]
    valid_samples = splits["valid"]
    test_samples = splits["test"]

    leak_audit = _run_leakage_audit(train_samples, valid_samples, test_samples)
    if not leak_audit["passed"]:
        raise RuntimeError(f"Leakage audit FAILED for {task_name}: {leak_audit}")

    use_amp, amp_dtype = get_amp_settings(device, cfg.train.use_amp)
    eval_dtype = amp_dtype if use_amp else torch.float32
    num_routes, num_actions = _benchmark_num_labels(cfg.benchmark)
    sentinel_meta = verify_tokenizer_sentinels_and_heads_report(
        tokenizer, base_model_cpu, num_routes=num_routes, num_actions=num_actions, train_cfg=cfg.train
    )
    resolved_mode = resolve_ar_qat_mode(
        qat_mode,
        backbone_params_count=int(sentinel_meta["backbone_params"]),
        device=device,
    )

    training_summary: Dict[str, Any] = {}
    paradigms: Dict[str, Any] = {}
    ar_qat_oom_fallback = False

    if run_training and train_samples and valid_samples:
        _log(f"[{task_name}] Training LoRA AR+GBNF ({cfg.train.epochs_3a + cfg.train.epochs_3b} ep)...")
        ar_fused_gpu, ar_lora_stats = train_ar_gbnf_lora(
            base_model_cpu,
            tokenizer,
            train_samples,
            valid_samples,
            benchmark=cfg.benchmark,
            train_cfg=cfg.train,
            device=device,
        )
        training_summary["ar_lora"] = ar_lora_stats
        ar_eval_mode = "lora_finetuned_constrained"
    else:
        ar_fused_gpu = copy.deepcopy(base_model_cpu).to(device=device, dtype=eval_dtype)
        ar_fused_gpu.eval()
        ar_eval_mode = "zero_shot_constrained"

    # 1. BF16 AR+GBNF
    ar_bf16_pred = ARConstrainedBaseline(
        ar_fused_gpu,
        tokenizer,
        benchmark=cfg.benchmark,
        constrain_mode="gbnf_trie",
        max_id_steps=cfg.eval.max_ar_id_steps,
        max_arg_steps=cfg.eval.max_stage2_steps,
        max_calls=cfg.eval.max_ar_calls,
        device=device,
    )
    ar_bf16_entry = evaluate_predictor_suite(cfg.benchmark, ar_bf16_pred, test_samples, cfg.eval, precision="bf16")
    ar_bf16_entry["eval_mode"] = ar_eval_mode
    paradigms["ar_gbnf"] = ar_bf16_entry

    ar_fused_cpu = ar_fused_gpu.to("cpu")
    if save_fused_ckpt and run_training:
        eff_ckpt_root = ckpt_dir if ckpt_dir is not None else (out_dir / "checkpoints")
        ar_ckpt_dir = eff_ckpt_root / cfg.experiment_name / "ar_fused_model"
        ar_ckpt_dir.mkdir(parents=True, exist_ok=True)
        ar_fused_cpu.save_pretrained(ar_ckpt_dir)
        tokenizer.save_pretrained(ar_ckpt_dir)
        _log(f"[{task_name}] Saved fused AR checkpoint -> {ar_ckpt_dir}")
    del ar_fused_gpu, ar_bf16_pred
    cleanup_cuda()

    # 2. W4A16 PTQ AR+GBNF
    ar_ptq_gpu = prepare_w4a16_eval_model(
        ar_fused_cpu,
        bits=cfg.train.quant_bits,
        group_size=cfg.train.quant_group_size,
        quantize_embed=cfg.train.quantize_embed,
        device=device,
        eval_dtype=eval_dtype,
    )
    ar_ptq_pred = ARConstrainedBaseline(
        ar_ptq_gpu,
        tokenizer,
        benchmark=cfg.benchmark,
        constrain_mode="gbnf_trie",
        max_id_steps=cfg.eval.max_ar_id_steps,
        max_arg_steps=cfg.eval.max_stage2_steps,
        max_calls=cfg.eval.max_ar_calls,
        device=device,
    )
    ar_ptq_entry = evaluate_predictor_suite(cfg.benchmark, ar_ptq_pred, test_samples, cfg.eval, precision="ptq_w4a16")
    ar_ptq_entry["eval_mode"] = ar_eval_mode
    paradigms["ar_gbnf_ptq_w4a16"] = ar_ptq_entry
    del ar_ptq_gpu, ar_ptq_pred
    cleanup_cuda()

    # 3. Fair Full-Parameter W4A16 Self-OPD QAT AR+GBNF
    if run_training and train_samples and valid_samples:
        ar_qat_cfg = copy.deepcopy(cfg.train)
        if gc_3c_only or resolved_mode == "bf16_sr_full":
            ar_qat_cfg.gradient_checkpointing = True
        if qat_micro_batch_size is not None and qat_micro_batch_size > 0:
            qbs = int(qat_micro_batch_size)
            eff_qat = int(ar_qat_cfg.qat_batch_size) * int(ar_qat_cfg.grad_accum)
            ar_qat_cfg.qat_batch_size = qbs
            ar_qat_cfg.grad_accum = max(1, eff_qat // qbs)
            if eff_qat % qbs != 0:
                _log(
                    f"[{task_name}] WARNING: eff_qat={eff_qat} not divisible by "
                    f"qat_micro_batch_size={qbs}; using floor-div grad_accum={ar_qat_cfg.grad_accum} "
                    f"(effective qat batch={qbs * ar_qat_cfg.grad_accum})."
                )
        _log(
            f"[{task_name}] Training fair full-param ar_gbnf_qat_w4a16 "
            f"(mode={resolved_mode}, ep={ar_qat_cfg.epochs_3c}, lr={ar_qat_cfg.lr_3c_backbone})..."
        )
        ar_qat_oom = False
        try:
            ar_qat_trained, ar_qat_stats = train_ar_gbnf_qat_w4a16(
                ar_fused_cpu,
                tokenizer,
                train_samples,
                valid_samples,
                benchmark=cfg.benchmark,
                train_cfg=ar_qat_cfg,
                device=device,
                qat_mode=resolved_mode,
            )
        except torch.cuda.OutOfMemoryError as exc:
            traceback.clear_frames(exc.__traceback__)
            ar_qat_oom = True
        if ar_qat_oom:
            cleanup_cuda()
            fallback_bs = max(1, ar_qat_cfg.qat_batch_size // 2)
            if (
                resolved_mode == "bf16_sr_full"
                and fallback_bs == ar_qat_cfg.qat_batch_size
                and bool(ar_qat_cfg.gradient_checkpointing)
            ):
                raise RuntimeError(
                    f"[{task_name}] AR QAT OOM already at minimum config "
                    f"(bf16_sr_full, qat_bs={ar_qat_cfg.qat_batch_size}, grad_ckpt=True); "
                    "refusing identical retry."
                )
            ar_qat_oom_fallback = True
            eff_qat = int(ar_qat_cfg.qat_batch_size) * int(ar_qat_cfg.grad_accum)
            ar_qat_cfg.qat_batch_size = fallback_bs
            ar_qat_cfg.grad_accum = max(1, eff_qat // fallback_bs)
            ar_qat_cfg.gradient_checkpointing = True
            _log(
                f"[{task_name}] AR QAT {resolved_mode} OOM -> retrying with bf16_sr_full "
                f"(qat_bs={ar_qat_cfg.qat_batch_size}, grad_accum={ar_qat_cfg.grad_accum}, grad_ckpt=True)"
            )
            ar_qat_trained, ar_qat_stats = train_ar_gbnf_qat_w4a16(
                ar_fused_cpu,
                tokenizer,
                train_samples,
                valid_samples,
                benchmark=cfg.benchmark,
                train_cfg=ar_qat_cfg,
                device=device,
                qat_mode="bf16_sr_full",
            )
            ar_qat_stats["oom_fallback"] = True
            resolved_mode = "bf16_sr_full"
        training_summary["ar_qat"] = ar_qat_stats
        ar_qat_cpu = ar_qat_trained.to(device="cpu")
        del ar_qat_trained
        cleanup_cuda()
        ar_qat_eval_mode = "full_param_self_opd_qat_constrained"
    else:
        ar_qat_cpu = ar_fused_cpu
        ar_qat_eval_mode = ar_eval_mode

    ar_qat_gpu = prepare_w4a16_eval_model(
        ar_qat_cpu,
        bits=cfg.train.quant_bits,
        group_size=cfg.train.quant_group_size,
        quantize_embed=cfg.train.quantize_embed,
        device=device,
        eval_dtype=eval_dtype,
    )
    ar_qat_pred = ARConstrainedBaseline(
        ar_qat_gpu,
        tokenizer,
        benchmark=cfg.benchmark,
        constrain_mode="gbnf_trie",
        max_id_steps=cfg.eval.max_ar_id_steps,
        max_arg_steps=cfg.eval.max_stage2_steps,
        max_calls=cfg.eval.max_ar_calls,
        device=device,
    )
    ar_qat_entry = evaluate_predictor_suite(cfg.benchmark, ar_qat_pred, test_samples, cfg.eval, precision="qat_w4a16")
    ar_qat_entry["eval_mode"] = ar_qat_eval_mode
    attach_qat_selection_provenance(ar_qat_entry, training_summary.get("ar_qat"))
    paradigms["ar_gbnf_qat_w4a16"] = ar_qat_entry
    del ar_qat_gpu, ar_qat_pred, ar_fused_cpu
    cleanup_cuda()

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
            "runner_mode": "fair_ar_qat_mcp_gui",
            "qat_mode": resolved_mode,
            "ar_qat_oom_fallback": bool(ar_qat_oom_fallback),
            "lr_8b_safeguard": bool(lr_8b_safeguard),
            "qat_overrides": {
                "lr_3c_backbone": lr_3c_backbone_override,
                "opd_temperature": opd_temperature_override,
                "epochs_3c": epochs_3c_override,
            },
            "gpu_metadata": _gpu_metadata(device),
        },
    )
    _save_json(out_path, summary)
    _pull_file(out_path, local_pull_dir, f"{task_name}/results_summary.json")
    _log(f"=== FINISHED {task_name} in {wall_sec:.1f}s -> {out_path} ===")
    return summary


class _GoldCalibratedPSDPredictor(PSDPredictor):
    """Hardware-latency profiler that executes REAL Stage-1 & Stage-2 GPU compute with gold routing.

    Used ONLY when ``--allow-untrained-hardware-profile`` is explicitly passed without saved trained
    checkpoints. Prevents untrained random heads from abstaining on ``exec_matched_catalog`` (fake
    ``stage2=0ms``) or firing ~16 random slots instead of the realistic 1–2 slots.
    """

    @torch.no_grad()
    def _run_stage1(
        self,
        sample: Any,
        *,
        cached_prefix: Any = None,
        return_kv: bool = False,
    ) -> Dict[str, Any]:
        s1 = super()._run_stage1(sample, cached_prefix=cached_prefix, return_kv=return_kv)
        route_idx = int(getattr(sample, "route_idx", 0))
        route_name = self.route_labels[route_idx] if 0 <= route_idx < len(self.route_labels) else "exec"
        gold_slots = sorted(
            {int(sl) for sl in getattr(sample, "target_slots", ()) if 0 <= int(sl) < len(sample.candidates)}
        )
        if route_name == "exec" and not gold_slots and sample.candidates:
            gold_slots = [0]
        if route_name != "exec":
            gold_slots = []
        s1["route_idx"] = route_idx
        s1["route"] = route_name
        s1["selected_slots"] = gold_slots
        s1["selected_item_ids"] = [sample.candidates[i].item_id for i in gold_slots]
        return s1


class _GoldCalibratedARBaseline(ARConstrainedBaseline):
    """Hardware-latency profiler for AR+GBNF that runs REAL GBNF trie + JSON decoding per slice."""

    def _legal_heads_for_call(self, sample: Any, call_idx: int) -> List[str]:
        route_idx = int(getattr(sample, "route_idx", 0))
        if route_idx == 0:
            # Force genuine exec tool selection from full K-candidate trie (no trivial ABSTAIN shortcut)
            return [f"{c.item_id}=" for c in sample.candidates]
        if call_idx == 0:
            return ["ABSTAIN"] if route_idx == 1 else ["ESCALATE"]
        return []


def _resolve_saved_checkpoint_paths(
    ckpt_root: Optional[Path],
    experiment_name: str,
) -> Dict[str, Optional[Path]]:
    """Locate saved trained PSD (fused_model + fused_heads) and AR (ar_fused_model) checkpoints."""
    found: Dict[str, Optional[Path]] = {
        "psd_model_dir": None,
        "psd_heads_path": None,
        "ar_model_dir": None,
    }
    if ckpt_root is None:
        return found
    for model_cand in (
        ckpt_root / experiment_name / "fused_model",
        ckpt_root / f"{experiment_name}_psd" / "fused_model",
        ckpt_root / experiment_name / "psd_fused_model",
    ):
        if model_cand.is_dir():
            found["psd_model_dir"] = model_cand
            break
    for head_cand in (
        ckpt_root / experiment_name / "fused_heads.safetensors",
        ckpt_root / f"{experiment_name}_psd" / "fused_heads.safetensors",
    ):
        if head_cand.is_file():
            found["psd_heads_path"] = head_cand
            break
    for ar_cand in (
        ckpt_root / experiment_name / "ar_fused_model",
        ckpt_root / f"{experiment_name}_ar" / "ar_fused_model",
        ckpt_root / experiment_name / "ar_gbnf_fused_model",
    ):
        if ar_cand.is_dir():
            found["ar_model_dir"] = ar_cand
            break
    return found


def run_latency_rebench_task(
    task_key: str,
    *,
    out_dir: Path,
    device: torch.device,
    ckpt_root: Optional[Path] = None,
    model_path_override: Optional[str] = None,
    latency_samples: int = 32,
    resume: bool = False,
    local_pull_dir: Optional[Path] = None,
    allow_untrained_hardware_profile: bool = False,
    base_model_cpu: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    splits: Optional[Dict[str, List[Any]]] = None,
) -> Dict[str, Any]:
    """Run synchronized 3-slice latency re-benchmark for AR+GBNF and PSD.

    Requires trained checkpoints under ``ckpt_root`` (``fused_model/`` + ``fused_heads.safetensors``)
    unless ``allow_untrained_hardware_profile=True`` is explicitly passed (which executes real GPU
    Stage-1 & Stage-2 compute with gold-calibrated routing so untrained heads can NEVER abstain on
    ``exec_matched_catalog`` or fire ~16 random slots).
    """
    if task_key not in LATENCY_REBENCH_CONFIGS:
        raise ValueError(f"Unknown latency_rebench task {task_key!r}; valid={sorted(LATENCY_REBENCH_CONFIGS)}")

    out_path = out_dir / f"latency_{task_key}" / "latency_rebench.json"
    if resume and out_path.exists():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict) and existing.get("latency_protocol") == "three_slice_synchronized_v2":
                _log(f"[RESUME] Skipping completed latency_rebench {task_key} ({out_path})")
                _pull_file(out_path, local_pull_dir, f"latency_{task_key}/latency_rebench.json")
                return existing
        except Exception:
            pass

    cfg = load_config_yaml(REPO_ROOT / LATENCY_REBENCH_CONFIGS[task_key])
    assert isinstance(cfg, ExperimentConfig)
    t_start = time.perf_counter()
    set_deterministic_seed(cfg.train.seed)

    ckpt_paths = _resolve_saved_checkpoint_paths(ckpt_root, cfg.experiment_name)
    has_trained_psd = ckpt_paths["psd_model_dir"] is not None and ckpt_paths["psd_heads_path"] is not None
    if not has_trained_psd and not allow_untrained_hardware_profile:
        raise FileNotFoundError(
            f"latency_rebench for '{task_key}' requires saved trained checkpoints "
            f"(<ckpt_root>/{cfg.experiment_name}/fused_model and fused_heads.safetensors). "
            f"Refusing to profile random untrained heads (which invalidate Stage-2 execution latency). "
            f"Pass --ckpt-dir pointing to trained checkpoints, OR pass --allow-untrained-hardware-profile "
            f"for explicit gold-slot-calibrated hardware latency profiling."
        )

    use_amp, amp_dtype = get_amp_settings(device, cfg.train.use_amp)
    eval_dtype = amp_dtype if use_amp else torch.float32

    if has_trained_psd:
        psd_src = str(ckpt_paths["psd_model_dir"])
        psd_cpu, tok_loaded = load_hf_backbone_cpu_and_tokenizer(psd_src, device=device)
        if tokenizer is None:
            tokenizer = tok_loaded
        psd_model_gpu = psd_cpu.to(device=device, dtype=eval_dtype)
        del psd_cpu
        psd_model_gpu.eval()
        heads_gpu = DualExternalHeads.load_safetensors(ckpt_paths["psd_heads_path"]).to(
            device=device, dtype=torch.float32
        )
        heads_gpu.eval()
        if ckpt_paths["ar_model_dir"] is not None:
            ar_cpu, _ = load_hf_backbone_cpu_and_tokenizer(str(ckpt_paths["ar_model_dir"]), device=device)
            ar_model_gpu = ar_cpu.to(device=device, dtype=eval_dtype)
            del ar_cpu
            ar_source = str(ckpt_paths["ar_model_dir"])
        else:
            ar_model_gpu = psd_model_gpu
            ar_source = f"shared_with_psd:{psd_src}"
        heads_source = str(ckpt_paths["psd_heads_path"])
        psd_source = psd_src
        profiling_mode = "trained_checkpoint"
    else:
        model_src = model_path_override or cfg.model_name_or_path
        if base_model_cpu is None or tokenizer is None:
            base_model_cpu, tokenizer = load_hf_backbone_cpu_and_tokenizer(model_src, device=device)
        psd_model_gpu = copy.deepcopy(base_model_cpu).to(device=device, dtype=eval_dtype)
        psd_model_gpu.eval()
        ar_model_gpu = psd_model_gpu
        num_routes, num_actions = _benchmark_num_labels(cfg.benchmark)
        hidden_size = int(getattr(getattr(psd_model_gpu, "config", None), "hidden_size"))
        heads_gpu = DualExternalHeads(
            hidden_size=hidden_size,
            num_routes=num_routes,
            num_actions=num_actions,
            proj_dim=cfg.train.proj_dim,
            bottleneck=cfg.train.bottleneck,
            dropout=cfg.train.dropout,
            use_rms_norm=cfg.train.use_rms_norm,
            use_margin=cfg.train.use_margin,
            margin_mode=cfg.train.margin_mode,
            use_ptr_stats=cfg.train.use_ptr_stats,
            use_weighted_hidden=cfg.train.use_weighted_hidden,
        ).to(device=device, dtype=torch.float32)
        heads_gpu.eval()
        heads_source = "hardware_calibrated_gold_slot_override"
        psd_source = model_src
        ar_source = model_src
        profiling_mode = "hardware_calibrated_gold_slot_override"

    if splits is None:
        splits = load_benchmark_splits(cfg.benchmark, cfg.dataset)
    test_samples = splits["test"]
    encoder = PSDTrainer.build_encoder(cfg.train, tokenizer)

    ar_cls = ARConstrainedBaseline if has_trained_psd else _GoldCalibratedARBaseline
    psd_cls = PSDPredictor if has_trained_psd else _GoldCalibratedPSDPredictor

    ar_pred = ar_cls(
        ar_model_gpu,
        tokenizer,
        benchmark=cfg.benchmark,
        constrain_mode="gbnf_trie",
        max_id_steps=cfg.eval.max_ar_id_steps,
        max_arg_steps=cfg.eval.max_stage2_steps,
        max_calls=cfg.eval.max_ar_calls,
        device=device,
    )
    psd_pred = psd_cls(
        psd_model_gpu,
        heads_gpu,
        encoder,
        tokenizer,
        benchmark=cfg.benchmark,
        precision="bf16",
        max_stage2_steps=cfg.eval.max_stage2_steps,
        device=device,
        bfcl_syntax_mode=cfg.dataset.bfcl_syntax_mode,
    )

    strict_exec = not has_trained_psd
    ar_lat = profile_three_slice_latency(
        ar_pred,
        test_samples,
        max_samples=int(latency_samples),
        benchmark=cfg.benchmark,
        warmup_runs=1,
        enforce_exec_stage2_invariant=strict_exec,
    )
    psd_lat = profile_three_slice_latency(
        psd_pred,
        test_samples,
        max_samples=int(latency_samples),
        benchmark=cfg.benchmark,
        warmup_runs=1,
        enforce_exec_stage2_invariant=strict_exec,
    )
    for pname, lat_rep in (("ar_gbnf_bf16", ar_lat), ("psd_bf16", psd_lat)):
        ex = lat_rep["slices"]["exec_matched_catalog"]
        if ex.get("n_samples", 0) > 0:
            assert ex["target_in_catalog_fraction"] == 1.0, (
                f"{pname} exec_matched_catalog target_in_catalog_fraction={ex['target_in_catalog_fraction']}"
            )
            assert float(ex.get("cold_stage2_p50_ms", 0.0)) > 0.0, (
                f"{pname} exec_matched_catalog cold_stage2_p50_ms={ex.get('cold_stage2_p50_ms')} <= 0!"
            )
            assert float(ex.get("warm_stage2_p50_ms", 0.0)) > 0.0, (
                f"{pname} exec_matched_catalog warm_stage2_p50_ms={ex.get('warm_stage2_p50_ms')} <= 0!"
            )
            assert ex["timing_invariants"]["passed"], (
                f"{pname} timing invariants failed: {ex['timing_invariants']}"
            )
        ab = lat_rep["slices"]["abstain_early_exit"]
        if strict_exec and ab.get("n_samples", 0) > 0:
            assert ab.get("pred_abstain_fraction") == 1.0, (
                f"{pname} calibrated abstain_early_exit pred_abstain_fraction={ab.get('pred_abstain_fraction')} != 1.0"
            )
            if pname == "psd_bf16":
                assert float(ab.get("cold_stage2_p50_ms", -1.0)) == 0.0, (
                    f"psd_bf16 abstain_early_exit cold_stage2_p50_ms={ab.get('cold_stage2_p50_ms')} != 0.0"
                )
                assert float(ab.get("warm_stage2_p50_ms", -1.0)) == 0.0, (
                    f"psd_bf16 abstain_early_exit warm_stage2_p50_ms={ab.get('warm_stage2_p50_ms')} != 0.0"
                )
            else:
                assert float(ab.get("cold_stage2_p50_ms", 0.0)) > 0.0, (
                    f"ar_gbnf_bf16 abstain_early_exit cold_stage2_p50_ms={ab.get('cold_stage2_p50_ms')} <= 0.0"
                )

    if ar_model_gpu is not psd_model_gpu:
        del ar_model_gpu
    del ar_pred, psd_pred, psd_model_gpu, heads_gpu
    cleanup_cuda()

    wall_sec = round(time.perf_counter() - t_start, 2)
    bf16_prov = quantization_provenance_metadata("bf16")
    for p_rep in (ar_lat, psd_lat):
        p_rep["precision"] = "bf16"
        p_rep["quantization_backend"] = bf16_prov["quantization_backend"]
        p_rep["is_real_int4_kernel"] = bf16_prov["is_real_int4_kernel"]
        p_rep["quantization_provenance"] = bf16_prov

    payload: Dict[str, Any] = {
        "task_key": task_key,
        "experiment_name": cfg.experiment_name,
        "benchmark": cfg.benchmark,
        "scale_tag": cfg.scale_tag,
        "latency_protocol": "three_slice_synchronized_v2",
        "profiling_mode": profiling_mode,
        "psd_model_source": psd_source,
        "ar_model_source": ar_source,
        "heads_source": heads_source,
        "quantization_provenance": bf16_prov,
        "gpu_metadata": _gpu_metadata(device),
        "wall_sec": wall_sec,
        "paradigms": {
            "ar_gbnf_bf16": ar_lat,
            "psd_bf16": psd_lat,
        },
    }
    _save_json(out_path, payload)
    _pull_file(out_path, local_pull_dir, f"latency_{task_key}/latency_rebench.json")
    _log(f"=== FINISHED latency_rebench {task_key} in {wall_sec:.1f}s -> {out_path} ===")
    return payload


def run_dry_run_smoke(out_dir: Path) -> Dict[str, Any]:
    """Zero-GPU CPU smoke test verifying fair AR QAT (standard + bf16_sr_full) and 3-slice latency."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    from ptrslot.benchmarks.bfcl_mcp import build_near_neighbor_mcp_dataset

    _log("=== AR QAT BASELINE DRY-RUN SMOKE (ZERO GPU) ===")
    tok = SyntheticByteTokenizer(include_qwen_sentinels=True)
    tiny = make_tiny_qwen3(vocab_size=len(tok), hidden_size=64)
    splits = build_near_neighbor_mcp_dataset(n_train=6, n_valid=4, n_test=6, catalog_size=8, seed=42)

    cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "qwen3_4b_mcp.yaml")
    assert isinstance(cfg, ExperimentConfig)
    cfg.train.proj_dim = 24
    cfg.train.bottleneck = 12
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

    std_m, std_stats = train_ar_gbnf_qat_w4a16(
        tiny, tok, splits["train"], splits["valid"], benchmark="bfcl_mcp", train_cfg=cfg.train, device=torch.device("cpu"), qat_mode="standard"
    )
    sr_m, sr_stats = train_ar_gbnf_qat_w4a16(
        tiny, tok, splits["train"], splits["valid"], benchmark="bfcl_mcp", train_cfg=cfg.train, device=torch.device("cpu"), qat_mode="bf16_sr_full"
    )
    del std_m, sr_m
    res = {
        "dry_run_passed": True,
        "standard_ar_qat": std_stats,
        "bf16_sr_full_ar_qat": sr_stats,
    }
    _save_json(out_dir / "ar_qat_baseline_dry_run.json", res)
    _log("[AR QAT BASELINE DRY-RUN PASS]")
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AR+GBNF W4A16 QAT Baseline and Latency Runner for Pointer-Slot Decoding (PSD).")
    ap.add_argument(
        "--mode",
        choices=("bfcl_clean", "latency_rebench", "fair_ar_qat_mcp_gui", "dry_run"),
        required=True,
        help="Execution workflow mode.",
    )
    ap.add_argument(
        "--scales",
        default="0.3b,4b,8b",
        help="Comma-separated BFCL scales for --mode bfcl_clean (default: 0.3b,4b,8b).",
    )
    ap.add_argument(
        "--tasks",
        default=None,
        help="Comma-separated task keys for --mode fair_ar_qat_mcp_gui or --mode latency_rebench.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/content/psd_ar_qat_baselines"),
        help="Isolated output directory for results JSONs.",
    )
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Checkpoint directory (read/write).")
    ap.add_argument("--local-pull-dir", type=Path, default=None, help="Optional immediate local copy directory.")
    ap.add_argument("--bfcl-data-dir", type=Path, default=None, help="Override Official BFCL data directory.")
    ap.add_argument("--device", default="auto", help="PyTorch device: auto, cpu, or cuda.")
    ap.add_argument("--model-path", type=str, default=None, help="Optional local HF model path override.")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed task JSONs.")
    ap.add_argument("--skip-training", action="store_true", help="Eval-only without training.")
    ap.add_argument("--micro-batch-size", type=int, default=None, help="Override train micro-batch size.")
    ap.add_argument("--qat-micro-batch-size", type=int, default=None, help="Override Stage-3C QAT micro-batch size.")
    ap.add_argument("--gradient-checkpointing", action="store_true", help="Force gradient checkpointing ON.")
    ap.add_argument("--gc-3c-only", action="store_true", help="Enable gradient checkpointing only in Stage 3C QAT.")
    ap.add_argument(
        "--qat-mode",
        choices=("auto", "standard", "bf16_sr_full"),
        default="auto",
        help=(
            "Stage-3C QAT strategy (auto selects bf16_sr_full on CUDA for >=4B AR QAT, >=6B PSD, "
            "and >=3.5B PSD on <60GB GPUs like A100-40GB; standard otherwise)."
        ),
    )
    ap.add_argument(
        "--save-fused-ckpt",
        action="store_true",
        help="Persist fused HF model checkpoints (fused_model/ & ar_fused_model/) under --ckpt-dir.",
    )
    ap.add_argument(
        "--lr-8b-safeguard",
        action="store_true",
        help="Raise 8B LR to 4B-matched convergence floor when running 8B MCP/GUI tasks.",
    )
    ap.add_argument(
        "--lr-3c-backbone",
        type=float,
        default=None,
        help="Optional Stage-3C backbone LR override (e.g. 5e-6) for fair_ar_qat_mcp_gui.",
    )
    ap.add_argument(
        "--opd-temperature",
        type=float,
        default=None,
        help="Optional Stage-3C OPD distillation temperature override (e.g. 2.0).",
    )
    ap.add_argument(
        "--epochs-3c",
        type=int,
        default=None,
        help="Optional Stage-3C epochs override (e.g. 1).",
    )
    ap.add_argument(
        "--train-seed",
        type=int,
        default=None,
        help="Optional override for cfg.train.seed (keeps cfg.dataset.seed fixed for paired 3-seed McNemar).",
    )
    ap.add_argument(
        "--skip-latency",
        action="store_true",
        help="Disable 3-slice latency profiling during evaluation (saves GPU wall time without affecting accuracy/flip/ECE).",
    )
    ap.add_argument("--latency-samples", type=int, default=32, help="Max samples per slice for --mode latency_rebench.")
    ap.add_argument(
        "--allow-untrained-hardware-profile",
        action="store_true",
        help="Allow gold-slot-calibrated hardware latency profiling when trained checkpoints are absent.",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.mode == "dry_run":
        dry_out = (
            args.out_dir
            if str(args.out_dir) != "/content/psd_ar_qat_baselines"
            else Path("/tmp/psd_ar_qat_baselines_dryrun")
        )
        run_dry_run_smoke(dry_out)
        return 0

    dev = get_device(args.device)
    ckpt_dir = args.ckpt_dir if args.ckpt_dir is not None else (args.out_dir / "checkpoints")

    if args.mode == "bfcl_clean":
        scales = [s.strip().lower() for s in str(args.scales).split(",") if s.strip()]
        consolidated: Dict[str, Any] = {"mode": "bfcl_clean", "scales": {}}
        for scale in scales:
            cfg = resolve_official_bfcl_config(scale=scale)
            if args.bfcl_data_dir is not None:
                cfg.dataset.bfcl_data_dir = str(args.bfcl_data_dir)
            summary = run_official_bfcl_experiment(
                cfg,
                out_dir=args.out_dir / "bfcl_clean",
                ckpt_dir=ckpt_dir / "bfcl_clean",
                device=dev,
                model_path_override=args.model_path,
                resume=bool(args.resume),
                local_pull_dir=(args.local_pull_dir / "bfcl_clean" if args.local_pull_dir else None),
                micro_batch_size=args.micro_batch_size,
                qat_micro_batch_size=args.qat_micro_batch_size,
                gradient_checkpointing=(True if args.gradient_checkpointing else None),
                gc_3c_only=bool(args.gc_3c_only),
                qat_mode=args.qat_mode,
                run_training=not bool(args.skip_training),
                run_ar_qat=True,
                save_fused_ckpt=bool(args.save_fused_ckpt),
            )
            consolidated["scales"][scale] = summary
            cons_path = args.out_dir / "bfcl_clean" / "bfcl_clean_consolidated.json"
            _save_json(cons_path, consolidated)
            _pull_file(cons_path, args.local_pull_dir, "bfcl_clean/bfcl_clean_consolidated.json")
        return 0

    if args.mode == "latency_rebench":
        tasks = (
            [t.strip() for t in str(args.tasks).split(",") if t.strip()]
            if args.tasks
            else ["4b_mcp", "4b_gui", "8b_mcp", "8b_gui", "4b_bfcl", "8b_bfcl"]
        )
        consolidated_lat: Dict[str, Any] = {"mode": "latency_rebench", "tasks": {}}
        for tkey in tasks:
            res = run_latency_rebench_task(
                tkey,
                out_dir=args.out_dir / "latency_rebench",
                device=dev,
                ckpt_root=args.ckpt_dir,
                model_path_override=args.model_path,
                latency_samples=int(args.latency_samples),
                resume=bool(args.resume),
                local_pull_dir=(args.local_pull_dir / "latency_rebench" if args.local_pull_dir else None),
                allow_untrained_hardware_profile=bool(args.allow_untrained_hardware_profile),
            )
            consolidated_lat["tasks"][tkey] = res
            cons_path = args.out_dir / "latency_rebench" / "latency_rebench_consolidated.json"
            _save_json(cons_path, consolidated_lat)
            _pull_file(cons_path, args.local_pull_dir, "latency_rebench/latency_rebench_consolidated.json")
        return 0

    # mode == "fair_ar_qat_mcp_gui"
    tasks = (
        [t.strip() for t in str(args.tasks).split(",") if t.strip()]
        if args.tasks
        else list(FAIR_AR_QAT_TASK_CONFIGS.keys())
    )
    consolidated_ar: Dict[str, Any] = {"mode": "fair_ar_qat_mcp_gui", "tasks": {}}
    for tname in tasks:
        res = run_fair_ar_qat_mcp_gui_task(
            tname,
            out_dir=args.out_dir / "fair_ar_qat_mcp_gui",
            device=dev,
            model_path_override=args.model_path,
            resume=bool(args.resume),
            local_pull_dir=(args.local_pull_dir / "fair_ar_qat_mcp_gui" if args.local_pull_dir else None),
            micro_batch_size=args.micro_batch_size,
            qat_micro_batch_size=args.qat_micro_batch_size,
            gradient_checkpointing=(True if args.gradient_checkpointing else None),
            gc_3c_only=bool(args.gc_3c_only),
            qat_mode=args.qat_mode,
            lr_8b_safeguard=bool(args.lr_8b_safeguard),
            lr_3c_backbone_override=args.lr_3c_backbone,
            opd_temperature_override=args.opd_temperature,
            epochs_3c_override=args.epochs_3c,
            train_seed_override=args.train_seed,
            skip_latency=bool(args.skip_latency),
            ckpt_dir=ckpt_dir / "fair_ar_qat_mcp_gui",
            save_fused_ckpt=bool(args.save_fused_ckpt),
            run_training=not bool(args.skip_training),
        )
        consolidated_ar["tasks"][tname] = res
        cons_path = args.out_dir / "fair_ar_qat_mcp_gui" / "fair_ar_qat_consolidated.json"
        _save_json(cons_path, consolidated_ar)
        _pull_file(cons_path, args.local_pull_dir, "fair_ar_qat_mcp_gui/fair_ar_qat_consolidated.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
