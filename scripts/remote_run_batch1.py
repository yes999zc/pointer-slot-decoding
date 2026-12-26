#!/usr/bin/env python3
"""Reusable CUDA training & evaluation runner for Pointer-Slot Decoding (PSD) 0.3B experiments.

Supports:
  - Batch 1 (`MNN-Pocket-0.3B`) full Main Table (MCP + GUI) and Ablations A1-A4 with
    exact checkpoint reuse across shared stages (zero redundant GPU compute).
  - Real LoRA fine-tuned `ar_gbnf` baseline evaluated at BF16 and W4A16 PTQ.
  - Real Stage-1 `pointer_only` (`Kev`/`GUI-JEV`-style) and full 3-stage `psd`
    (3A -> 3B KL-anchored + LoRA merge -> 3C W4A16 Self-OPD QAT) at BF16 / PTQ / QAT.
  - Quick L4 throughput probe (`--mode probe`) before committing to the full matrix.
  - Local CPU 1-step synthetic smoke test (`--mode smoke`) for pre-flight verification.
  - Arbitrary YAML execution (`--mode config --config <path.yaml>`) for future batches.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ptrslot.benchmarks.baselines import (  # noqa: E402
    ARConstrainedBaseline,
    BenchmarkName,
    PointerOnlyBaseline,
    PSDPredictor,
    prepare_w4a16_eval_model,
)
from ptrslot.benchmarks.bfcl_mcp import MCP_ACTION_LABELS, MCP_ROUTE_LABELS  # noqa: E402
from ptrslot.benchmarks.gui_control import (  # noqa: E402
    GUI_ACTION_LABELS,
    GUI_ROUTE_LABELS,
    format_gui_action_expr,
)
from ptrslot.benchmarks.runner import (  # noqa: E402
    RESULTS_SCHEMA_VERSION,
    AblationSuiteConfig,
    DatasetConfig,
    EvalConfig,
    ExperimentConfig,
    attach_qat_selection_provenance,
    evaluate_predictor_suite,
    load_benchmark_splits,
    load_config_yaml,
)
from ptrslot.core.heads import DualExternalHeads  # noqa: E402
from ptrslot.core.schema import Candidate, CatalogSample  # noqa: E402
from ptrslot.core.trainer import (  # noqa: E402
    PSDTrainConfig,
    PSDTrainer,
    _accum_window_len,
    _get_base_lm,
    _make_cosine_scheduler,
    apply_counterfactual_augmentation,
    split_decay_param_groups,
)
from ptrslot.eval.leakage_audit import audit_split_leakage  # noqa: E402

# Canonical Batch 1 task execution plan (order respects checkpoint dependencies)
BATCH1_TASKS: Tuple[str, ...] = (
    "mnn_pocket_03b_mcp_psd",
    "mnn_pocket_03b_mcp_ar",
    "mnn_pocket_03b_gui_psd",
    "mnn_pocket_03b_gui_ar",
    "a2_route_first",
    "a2_no_margin",
    "a2_no_rms",
    "a2_lower_bound",
    "a3_freeze_stage1",
    "a3_no_kl_anchor",
    "a4_cf000_shuffle_on",
    "a4_cf025_shuffle_off",
    "a4_cf000_shuffle_off",
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{ts} UTC] {msg}", flush=True)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_amp_settings(device: torch.device, use_amp: bool = True) -> Tuple[bool, torch.dtype]:
    if device.type == "cuda" and use_amp:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return True, dtype
    return False, torch.float32


def load_hf_backbone_and_tokenizer(
    model_name_or_path: str,
    *,
    device: torch.device,
) -> Tuple[nn.Module, Any]:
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
        f"Loaded {model_name_or_path} on {device} (dtype={next(model.parameters()).dtype}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return model, tokenizer


# ---------------------------------------------------------------------------
# Real LoRA Fine-Tuned AR+GBNF Baseline (Apples-to-Apples with PSD)
# ---------------------------------------------------------------------------


def _format_ar_prompt_and_target_ids(
    sample: CatalogSample,
    tokenizer: Any,
    benchmark: BenchmarkName,
    *,
    shuffle_candidates: bool,
    rng: random.Random,
    eos_id: int,
) -> Dict[str, Any]:
    """Encode an AR+GBNF training sample with exact BPE boundary alignment to ARConstrainedBaseline."""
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

    # Match ARConstrainedBaseline._format_prefix_and_suffix prompt formatting
    from ptrslot.core.schema import escape_control_tokens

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

    route_labels = MCP_ROUTE_LABELS if benchmark == "bfcl_mcp" else GUI_ROUTE_LABELS
    gold_route = route_labels[int(sample.route_idx)]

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
            # Align with ARConstrainedBaseline: head_ids + body_ids predicted, brace injected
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


def _forward_ar_sparse_loss(
    model: nn.Module,
    batch: Sequence[Dict[str, Any]],
    *,
    pad_id: int,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, int, int, int, int]:
    """Compute causal LM cross-entropy ONLY on completion target tokens (memory-efficient)."""
    max_len = max(item["seq_len"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    for i, item in enumerate(batch):
        L = item["seq_len"]
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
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
            return torch.zeros((), device=device, dtype=torch.float32), 0, 0, 0, 0

        h_cat = torch.cat(h_list, dim=0)
        y_cat = torch.cat(y_list, dim=0)
        logits = base.lm_head(h_cat.to(amp_dtype))

    loss = F.cross_entropy(logits.float(), y_cat)
    with torch.no_grad():
        preds = torch.argmax(logits, dim=-1)
        tok_tot = int(y_cat.numel())
        tok_ok = int((preds == y_cat).sum().item())
        seq_tot = len(seq_lens)
        seq_ok = 0
        offset = 0
        for n_t in seq_lens:
            if bool((preds[offset : offset + n_t] == y_cat[offset : offset + n_t]).all().item()):
                seq_ok += 1
            offset += n_t
    return loss, tok_ok, tok_tot, seq_ok, seq_tot


def train_ar_gbnf_lora(
    base_model: nn.Module,
    tokenizer: Any,
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    *,
    benchmark: BenchmarkName,
    train_cfg: PSDTrainConfig,
    device: torch.device,
    epochs_override: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a compute-matched LoRA fine-tuned AR+GBNF baseline and merge into a fused model."""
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
    peft_model = get_peft_model(copy.deepcopy(base_model), lora_cfg).to(device)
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

        # Validation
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
            f"[AR+GBNF LoRA {benchmark}] ep {ep}/{n_epochs} "
            f"train_loss={ep_rec['train_loss']:.4f} val_tok={tok_acc:.4f} val_seq={seq_exact:.4f} ({ep_sec}s)"
        )
        if seq_exact >= best_seq_exact:
            best_seq_exact = seq_exact
            best_lora_state = {
                k: v.detach().cpu().clone() for k, v in peft_model.state_dict().items() if "lora_" in k
            }

    if best_lora_state is not None:
        peft_model.load_state_dict(best_lora_state, strict=False)
    fused_ar = peft_model.merge_and_unload()
    fused_ar.eval()
    stats = {
        "stage": "AR_LORA",
        "epochs": n_epochs,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "best_valid_seq_exact": round(best_seq_exact, 4),
        "history": history,
    }
    return fused_ar, stats


# ---------------------------------------------------------------------------
# Helpers for Config Resolution, Audits, Evaluation & JSON Persistence
# ---------------------------------------------------------------------------


def _run_leakage_audit(
    train_samples: Sequence[CatalogSample],
    valid_samples: Sequence[CatalogSample],
    test_samples: Sequence[CatalogSample],
) -> Dict[str, Any]:
    leak_tv_test = (
        audit_split_leakage(train_samples, test_samples, valid_samples=valid_samples)
        if (train_samples or valid_samples) and test_samples
        else {"passed": True, "counts": {"eval_samples": len(test_samples)}, "checks": {}}
    )
    leak_tr_val = (
        audit_split_leakage(train_samples, valid_samples)
        if train_samples and valid_samples
        else {"passed": True, "counts": {}, "checks": {}}
    )
    return {
        "passed": bool(leak_tv_test.get("passed", False) and leak_tr_val.get("passed", False)),
        "train_valid_vs_test": leak_tv_test,
        "train_vs_valid": leak_tr_val,
    }


def _save_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _is_valid_results_json(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        if path.stat().st_size <= 0:
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and bool(data.get("schema_version")) and bool(data.get("paradigms"))
    except Exception:
        return False


def _load_variant_from_suite(suite_yaml: Path, variant_name: str) -> ExperimentConfig:
    suite = load_config_yaml(suite_yaml)
    assert isinstance(suite, AblationSuiteConfig)
    for v in suite.resolve_variants():
        if v.experiment_name.endswith(f"__{variant_name}"):
            return v
    raise ValueError(f"Variant {variant_name!r} not found in {suite_yaml}")


def resolve_batch1_task_config(task_name: str, repo_root: Path = REPO_ROOT) -> ExperimentConfig:
    """Resolve any canonical Batch 1 task name into its validated ExperimentConfig."""
    scales = repo_root / "configs" / "scales"
    ablations = repo_root / "configs" / "ablations"

    if task_name in ("mnn_pocket_03b_mcp_ar", "mnn_pocket_03b_mcp_psd"):
        cfg = load_config_yaml(scales / "mnn_pocket_03b_mcp.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg
    if task_name in ("mnn_pocket_03b_gui_ar", "mnn_pocket_03b_gui_psd"):
        cfg = load_config_yaml(scales / "mnn_pocket_03b_gui.yaml")
        assert isinstance(cfg, ExperimentConfig)
        return cfg

    a2_map = {
        "a2_route_first": "route_first_causal_order",
        "a2_no_margin": "no_margin_feature",
        "a2_no_rms": "no_rms_norm",
        "a2_lower_bound": "route_first_no_margin_no_rms",
    }
    if task_name in a2_map:
        return _load_variant_from_suite(ablations / "a2_causal_margin.yaml", a2_map[task_name])

    a3_map = {
        "a3_freeze_stage1": "kl_050_qat_freeze_stage1",
        "a3_no_kl_anchor": "no_kl_anchor_bf16_ptq_qat",
    }
    if task_name in a3_map:
        return _load_variant_from_suite(ablations / "a3_kl_qat.yaml", a3_map[task_name])

    a4_map = {
        "a4_cf000_shuffle_on": "cf000_shuffle_on",
        "a4_cf025_shuffle_off": "cf025_shuffle_off",
        "a4_cf000_shuffle_off": "cf000_shuffle_off",
    }
    if task_name in a4_map:
        return _load_variant_from_suite(ablations / "a4_cf_permutation.yaml", a4_map[task_name])

    raise ValueError(f"Unknown Batch 1 task {task_name!r}; expected one of {BATCH1_TASKS}")


def _gpu_metadata(device: torch.device) -> Dict[str, Any]:
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        return {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device),
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / (1024**3), 3),
            "peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024**3), 3),
        }
    return {
        "device": str(device),
        "gpu_name": "cpu",
        "vram_gb": 0.0,
        "peak_allocated_gb": 0.0,
        "peak_reserved_gb": 0.0,
    }


def _eval_psd_precisions(
    config: ExperimentConfig,
    *,
    fused_model: nn.Module,
    fused_heads: DualExternalHeads,
    qat_model: Optional[nn.Module],
    qat_heads: Optional[DualExternalHeads],
    encoder: Any,
    tokenizer: Any,
    valid_samples: Sequence[CatalogSample],
    test_samples: Sequence[CatalogSample],
    device: torch.device,
    include_pointer_only: bool = False,
    precisions: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    use_amp, amp_dtype = get_amp_settings(device, config.train.use_amp)
    eval_dtype = amp_dtype if use_amp else None
    results: Dict[str, Any] = {}

    if include_pointer_only:
        _log(f"[{config.experiment_name}] Evaluating pointer_only (BF16)...")
        t_ev = time.perf_counter()
        ptr_pred = PointerOnlyBaseline(
            fused_model,
            fused_heads,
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

    prec_list = list(precisions) if precisions is not None else list(config.precision_variants)
    for prec in prec_list:
        _log(f"[{config.experiment_name}] Evaluating psd_{prec}...")
        t_ev = time.perf_counter()
        tmp_q_model: Optional[nn.Module] = None
        if prec == "bf16":
            eval_model = fused_model
            eval_heads = fused_heads
        elif prec == "ptq_w4a16":
            tmp_q_model = prepare_w4a16_eval_model(
                fused_model,
                bits=config.train.quant_bits,
                group_size=config.train.quant_group_size,
                quantize_embed=config.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            eval_model = tmp_q_model
            eval_heads = fused_heads
        else:
            assert qat_model is not None and qat_heads is not None
            tmp_q_model = prepare_w4a16_eval_model(
                qat_model,
                bits=config.train.quant_bits,
                group_size=config.train.quant_group_size,
                quantize_embed=config.train.quantize_embed,
                device=device,
                eval_dtype=eval_dtype,
            )
            eval_model = tmp_q_model
            eval_heads = qat_heads

        psd_pred = PSDPredictor(
            eval_model,
            eval_heads,
            encoder,
            tokenizer,
            benchmark=config.benchmark,
            precision=prec,  # type: ignore[arg-type]
            max_stage2_steps=config.eval.max_stage2_steps,
            device=device,
        )
        psd_pred.fit_calibration_and_policy(
            valid_samples,
            fit_calibration=config.eval.fit_calibration,
            fit_policy=config.eval.fit_policy,
            tau=config.eval.tau,
        )
        entry = evaluate_predictor_suite(
            config.benchmark,
            psd_pred,
            test_samples,
            config.eval,
            precision=prec,  # type: ignore[arg-type]
        )
        results[f"psd_{prec}"] = entry
        _log(
            f"[{config.experiment_name}] psd_{prec} done in {time.perf_counter()-t_ev:.1f}s "
            f"-> e2e={entry['metrics']['e2e_exact_pct']}% arg_em={entry['arg_em_display']}"
        )
        if tmp_q_model is not None:
            del tmp_q_model
            cleanup_cuda()

    return results


def _build_summary_dict(
    config: ExperimentConfig,
    *,
    splits: Mapping[str, Sequence[CatalogSample]],
    leakage_audit: Dict[str, Any],
    training_summary: Dict[str, Any],
    paradigms: Dict[str, Any],
    wall_sec: float,
    device: torch.device,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if isinstance(paradigms, dict):
        if "psd_qat_w4a16" in paradigms and isinstance(paradigms["psd_qat_w4a16"], dict):
            attach_qat_selection_provenance(paradigms["psd_qat_w4a16"], training_summary.get("stage_3c"))
        if "ar_gbnf_qat_w4a16" in paradigms and isinstance(paradigms["ar_gbnf_qat_w4a16"], dict):
            attach_qat_selection_provenance(paradigms["ar_gbnf_qat_w4a16"], training_summary.get("ar_qat"))
    out: Dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "experiment_name": config.experiment_name,
        "benchmark": config.benchmark,
        "model_name_or_path": config.model_name_or_path,
        "scale_tag": config.scale_tag,
        "ablation_axis": config.ablation_axis,
        "split_counts": {
            "train": len(splits["train"]),
            "valid": len(splits["valid"]),
            "test": len(splits["test"]),
        },
        "config": config.to_dict(),
        "leakage_audit": leakage_audit,
        "training_summary": training_summary,
        "paradigms": paradigms,
        "runtime": {
            "wall_sec": round(float(wall_sec), 2),
            **_gpu_metadata(device),
        },
    }
    if extra_meta:
        out["meta"] = extra_meta
    return out


# ---------------------------------------------------------------------------
# Checkpoint Save / Load for Exact Stage Reuse (A3)
# ---------------------------------------------------------------------------


def _save_stage3a_ckpt(ckpt_dir: Path, peft_model: nn.Module, heads: DualExternalHeads, s3a_metrics: Dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lora_sd = {k: v.detach().cpu() for k, v in peft_model.state_dict().items() if "lora_" in k}
    torch.save(lora_sd, ckpt_dir / "lora_3a.pt")
    heads.save_safetensors(ckpt_dir / "heads_3a.safetensors")
    _save_json(ckpt_dir / "s3a_metrics.json", s3a_metrics)


def _load_stage3a_ckpt(
    ckpt_dir: Path,
    base_model: nn.Module,
    trainer: PSDTrainer,
    device: torch.device,
) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
    peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)
    lora_sd = torch.load(ckpt_dir / "lora_3a.pt", map_location="cpu", weights_only=True)
    peft_model.load_state_dict(lora_sd, strict=False)
    heads = DualExternalHeads.load_safetensors(
        ckpt_dir / "heads_3a.safetensors",
        dropout=trainer.cfg.dropout,
        use_rms_norm=trainer.cfg.use_rms_norm,
        device=device,
    )
    s3a_metrics = json.loads((ckpt_dir / "s3a_metrics.json").read_text(encoding="utf-8"))
    return peft_model, heads, s3a_metrics


def _save_fused_ckpt(ckpt_dir: Path, fused_model: nn.Module, fused_heads: DualExternalHeads, meta: Dict[str, Any]) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    fused_model.save_pretrained(ckpt_dir / "fused_model")
    fused_heads.save_safetensors(ckpt_dir / "fused_heads.safetensors")
    _save_json(ckpt_dir / "fused_meta.json", meta)


def _save_and_verify_oss_ckpt_bundle(
    bundle_dir: Path,
    *,
    config: ExperimentConfig,
    tokenizer: Any,
    fused_model: nn.Module,
    fused_heads: DualExternalHeads,
    qat_model: Optional[nn.Module],
    qat_heads: Optional[DualExternalHeads],
    s3a: Dict[str, Any],
    s3b: Dict[str, Any],
    s3c: Optional[Dict[str, Any]],
    paradigms: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Save standalone BF16 fused + Stage-3C QAT models/heads with quant_meta.json and reload verification."""
    from transformers import AutoModelForCausalLM

    bundle_dir.mkdir(parents=True, exist_ok=True)
    export_dtype = torch.bfloat16

    def _export_hf_model(model: nn.Module, dst_dir: Path) -> Dict[str, torch.Tensor]:
        dst_dir.mkdir(parents=True, exist_ok=True)
        cpu_copy = copy.deepcopy(model).to(device="cpu", dtype=export_dtype)
        cpu_copy.eval()
        cpu_copy.save_pretrained(dst_dir, safe_serialization=True)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(dst_dir)
        ref_sd = {k: v.detach().cpu() for k, v in cpu_copy.state_dict().items()}
        del cpu_copy
        return ref_sd

    def _verify_hf_reload(dst_dir: Path, ref_sd: Mapping[str, torch.Tensor]) -> Dict[str, Any]:
        reloaded = AutoModelForCausalLM.from_pretrained(str(dst_dir), torch_dtype=export_dtype)
        rel_sd = reloaded.state_dict()
        missing = sorted(set(ref_sd.keys()) - set(rel_sd.keys()))
        unexpected = sorted(set(rel_sd.keys()) - set(ref_sd.keys()))
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint key mismatch in {dst_dir}: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        max_diff = 0.0
        for k, ref_t in ref_sd.items():
            rel_t = rel_sd[k]
            if tuple(rel_t.shape) != tuple(ref_t.shape):
                raise RuntimeError(f"Shape mismatch for {k} in {dst_dir}: {rel_t.shape} != {ref_t.shape}")
            if not bool(torch.isfinite(rel_t).all().item()):
                raise RuntimeError(f"Non-finite tensor detected for {k} in {dst_dir}")
            d = float((rel_t.float() - ref_t.float()).abs().max().item())
            if d > max_diff:
                max_diff = d
        n_tensors = len(rel_sd)
        del reloaded, rel_sd
        if max_diff != 0.0:
            raise RuntimeError(f"Reloaded weights in {dst_dir} differ from exported BF16 copy (max_diff={max_diff})")
        return {"verified": True, "n_tensors": n_tensors, "dtype": str(export_dtype), "reload_max_abs_diff": max_diff}

    def _verify_heads_reload(heads_path: Path, ref_heads: DualExternalHeads) -> Dict[str, Any]:
        reloaded_h = DualExternalHeads.load_safetensors(heads_path, dropout=0.0, device="cpu")
        ref_sd = {k: v.detach().cpu().float() for k, v in ref_heads.state_dict().items()}
        rel_sd = {k: v.detach().cpu().float() for k, v in reloaded_h.state_dict().items()}
        if set(ref_sd.keys()) != set(rel_sd.keys()):
            raise RuntimeError(f"Head state_dict keys mismatch in {heads_path}")
        max_diff = 0.0
        for k, ref_t in ref_sd.items():
            rel_t = rel_sd[k]
            if not bool(torch.isfinite(rel_t).all().item()):
                raise RuntimeError(f"Non-finite head tensor {k} in {heads_path}")
            d = float((rel_t - ref_t).abs().max().item())
            if d > max_diff:
                max_diff = d
        if max_diff != 0.0:
            raise RuntimeError(f"Reloaded heads in {heads_path} differ (max_diff={max_diff})")
        return {"verified": True, "n_tensors": len(rel_sd), "dtype": "torch.float32", "reload_max_abs_diff": max_diff}

    def _heads_meta_payload(
        heads: DualExternalHeads,
        stage_summary: Dict[str, Any],
        paradigm_key: str,
    ) -> Dict[str, Any]:
        cal_params = None
        if paradigms and paradigm_key in paradigms:
            cal_params = paradigms[paradigm_key].get("calibration", {}).get("fitted_params")
        return {
            "experiment_name": config.experiment_name,
            "benchmark": config.benchmark,
            "base_model": config.model_name_or_path,
            "paradigm_key": paradigm_key,
            "heads_file": "dual_heads.safetensors",
            "dtype": "float32",
            "architecture": {
                "hidden_size": heads.hidden_size,
                "proj_dim": heads.proj_dim,
                "bottleneck": heads.bottleneck,
                "num_routes": heads.num_routes,
                "num_actions": heads.num_actions,
                "use_rms_norm": heads.use_rms_norm,
                "use_margin": heads.use_margin,
                "margin_mode": heads.margin_mode,
                "use_ptr_stats": heads.use_ptr_stats,
                "use_weighted_hidden": heads.use_weighted_hidden,
                "causal_order": config.train.causal_order,
                "labeled_sentinels": config.train.labeled_sentinels,
            },
            "param_bytes_report": heads.param_bytes_report(),
            "calibration_policy": cal_params,
            "training": stage_summary,
        }

    # 1. Save & verify BF16 fused model + FP32 fused heads
    fused_model_dir = bundle_dir / "fused_model"
    fused_heads_dir = bundle_dir / "fused_heads"
    fused_heads_path = fused_heads_dir / "dual_heads.safetensors"

    fused_ref_sd = _export_hf_model(fused_model, fused_model_dir)
    fused_model_ver = _verify_hf_reload(fused_model_dir, fused_ref_sd)

    fused_heads.save_safetensors(fused_heads_path)
    _save_json(
        fused_heads_dir / "heads_meta.json",
        _heads_meta_payload(fused_heads, {"stage_3a": s3a, "stage_3b": s3b}, "psd_bf16"),
    )
    fused_heads_ver = _verify_heads_reload(fused_heads_path, fused_heads)

    report: Dict[str, Any] = {
        "bundle_dir": str(bundle_dir),
        "fused_model": {"path": str(fused_model_dir), **fused_model_ver},
        "fused_heads": {"path": str(fused_heads_dir), **fused_heads_ver},
    }

    # 2. Save & verify Stage-3C QAT model + FP32 QAT heads + quant_meta.json
    if qat_model is not None and qat_heads is not None:
        qat_model_dir = bundle_dir / "qat_fused_model"
        qat_heads_dir = bundle_dir / "qat_fused_heads"
        qat_heads_path = qat_heads_dir / "dual_heads.safetensors"

        qat_ref_sd = _export_hf_model(qat_model, qat_model_dir)
        qat_model_ver = _verify_hf_reload(qat_model_dir, qat_ref_sd)

        # Verify QAT backbone is distinct from BF16 fused backbone unless PTQ-valid floor fallback occurred
        max_qat_vs_bf16_diff = max(
            float((qat_ref_sd[k].float() - fused_ref_sd[k].float()).abs().max().item())
            for k in qat_ref_sd
        )
        fell_back = bool((s3c or {}).get("fell_back_to_ptq_valid", False))
        if (not fell_back) and max_qat_vs_bf16_diff == 0.0:
            raise RuntimeError(
                "QAT exported weights are identical to BF16 fused weights despite fell_back_to_ptq_valid=False!"
            )

        qat_heads.save_safetensors(qat_heads_path)
        qat_heads_ver = _verify_heads_reload(qat_heads_path, qat_heads)

        eval_prov = (
            paradigms.get("psd_qat_w4a16", {}).get("quantization_provenance")
            if paradigms
            else None
        ) or {
            "quantization_backend": "simulated_bf16_fake_quant",
            "is_real_int4_kernel": False,
            "weight_storage_dtype": "bfloat16_rounded_w4a16_grid",
        }
        quant_meta: Dict[str, Any] = {
            "schema_version": "psd.quant_meta.v1",
            "experiment_name": config.experiment_name,
            "benchmark": config.benchmark,
            "base_model": config.model_name_or_path,
            "quant_scheme": "zero_point_aligned_affine_w4a16",
            "quant_bits": int(config.train.quant_bits),
            "quant_group_size": int(config.train.quant_group_size),
            "quantize_embed": bool(config.train.quantize_embed),
            "quantize_lm_head": bool(config.train.quantize_embed),
            "backbone_export_dtype": "bfloat16",
            "backbone_weight_semantics": (
                "Stage-3C Self-OPD QAT-adapted backbone weights stored in BF16 (unpacked). "
                "Apply group-64 affine W4A16 quantization via ptrslot.benchmarks.baselines.prepare_w4a16_eval_model "
                "(or MLX affine / MNN 4-bit block-64 export) for W4A16 deployment."
            ),
            "heads_export_dtype": "float32",
            "heads_quantized": False,
            "eval_quantization_provenance": eval_prov,
            "stage_3c_selection": {
                "selected_checkpoint": (s3c or {}).get("selected_checkpoint"),
                "fell_back_to_ptq_valid": fell_back,
                "ptq_valid_score": (s3c or {}).get("ptq_valid_score"),
                "qat_valid_score": (s3c or {}).get("qat_valid_score"),
            },
            "max_abs_diff_vs_bf16_backbone": round(max_qat_vs_bf16_diff, 6),
        }
        _save_json(qat_model_dir / "quant_meta.json", quant_meta)
        _save_json(qat_heads_dir / "quant_meta.json", quant_meta)
        _save_json(
            qat_heads_dir / "heads_meta.json",
            _heads_meta_payload(qat_heads, {"stage_3c": s3c or {}}, "psd_qat_w4a16"),
        )
        report["qat_fused_model"] = {
            "path": str(qat_model_dir),
            "max_abs_diff_vs_bf16_backbone": round(max_qat_vs_bf16_diff, 6),
            **qat_model_ver,
        }
        report["qat_fused_heads"] = {"path": str(qat_heads_dir), **qat_heads_ver}
        del qat_ref_sd

    del fused_ref_sd
    _log(
        f"[{config.experiment_name}] Saved & verified OSS checkpoint bundle -> {bundle_dir} "
        f"(bf16 + {'qat' if qat_model is not None else 'no-qat'})"
    )
    return report


def _load_fused_ckpt(
    ckpt_dir: Path,
    trainer: PSDTrainer,
    device: torch.device,
) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
    from transformers import AutoModelForCausalLM

    use_amp, amp_dtype = get_amp_settings(device, trainer.cfg.use_amp)
    load_dtype = amp_dtype if use_amp else torch.float32
    fused_model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir / "fused_model"), torch_dtype=load_dtype).to(device)
    fused_model.eval()
    fused_heads = DualExternalHeads.load_safetensors(
        ckpt_dir / "fused_heads.safetensors",
        dropout=trainer.cfg.dropout,
        use_rms_norm=trainer.cfg.use_rms_norm,
        device=device,
    )
    meta = json.loads((ckpt_dir / "fused_meta.json").read_text(encoding="utf-8"))
    return fused_model, fused_heads, meta


# ---------------------------------------------------------------------------
# Task Execution Functions
# ---------------------------------------------------------------------------


def apply_l4_microbatch_tuning(train_cfg: PSDTrainConfig, micro_batch_size: Optional[int]) -> PSDTrainConfig:
    """Keep exact effective batch sizes for 3A/3B and 3C while adjusting micro-batch to fit GPU VRAM."""
    if micro_batch_size is None or micro_batch_size <= 0:
        return train_cfg
    tuned = copy.deepcopy(train_cfg)
    eff_bs = int(tuned.batch_size) * int(tuned.grad_accum)
    eff_qat = int(tuned.qat_batch_size) * int(tuned.grad_accum)
    mbs = int(micro_batch_size)
    if eff_bs % mbs == 0:
        new_accum = max(1, eff_bs // mbs)
        tuned.batch_size = mbs
        tuned.grad_accum = new_accum
        if eff_qat % new_accum == 0:
            tuned.qat_batch_size = max(1, eff_qat // new_accum)
        else:
            # Never let qat_batch_size * new_accum silently exceed original eff_qat on non-divisible ratios
            tuned.qat_batch_size = max(1, eff_qat // new_accum)
    return tuned


def run_batch1_task(
    task_name: str,
    *,
    model_path_override: Optional[str],
    out_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
    base_model: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    micro_batch_size: Optional[int] = None,
    save_fused_ckpt: bool = False,
    train_seed_override: Optional[int] = None,
    skip_latency: bool = False,
) -> Dict[str, Any]:
    """Execute one canonical Batch 1 task and persist its results_summary.json immediately."""
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    config = resolve_batch1_task_config(task_name)
    config.train = apply_l4_microbatch_tuning(config.train, micro_batch_size)
    if train_seed_override is not None:
        config.train.seed = int(train_seed_override)
    if skip_latency:
        config.eval.run_latency = False
    model_id = model_path_override or config.model_name_or_path
    set_deterministic_seed(config.train.seed)

    if base_model is None or tokenizer is None:
        base_model, tokenizer = load_hf_backbone_and_tokenizer(model_id, device=device)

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
    eval_dtype = amp_dtype if use_amp else None

    out_path = out_dir / task_name / "results_summary.json"
    _log(
        f"=== START TASK {task_name} (benchmark={config.benchmark}, K={config.dataset.catalog_size}, "
        f"train={len(train_samples)}, valid={len(valid_samples)}, test={len(test_samples)}) ==="
    )

    # Case 1: Fine-tuned AR+GBNF baseline (BF16 + W4A16 PTQ)
    if task_name in ("mnn_pocket_03b_mcp_ar", "mnn_pocket_03b_gui_ar"):
        ar_fused, ar_train_stats = train_ar_gbnf_lora(
            base_model,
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
            ar_fused,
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

        _log(f"[{task_name}] Evaluating ar_gbnf_ptq_w4a16 (W4A16 PTQ)...")
        ar_ptq_model = prepare_w4a16_eval_model(
            ar_fused,
            bits=config.train.quant_bits,
            group_size=config.train.quant_group_size,
            quantize_embed=config.train.quantize_embed,
            device=device,
            eval_dtype=eval_dtype,
        )
        ar_pred_ptq = ARConstrainedBaseline(
            ar_ptq_model,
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

        del ar_ptq_model, ar_fused
        cleanup_cuda()
        summary = _build_summary_dict(
            config,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary={"ar_lora": ar_train_stats},
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t_start,
            device=device,
            extra_meta={"task_name": task_name},
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Case 2: Main PSD full 3-stage (MCP or GUI) + pointer_only + checkpoint caching for A3
    if task_name in ("mnn_pocket_03b_mcp_psd", "mnn_pocket_03b_gui_psd"):
        encoder = PSDTrainer.build_encoder(config.train, tokenizer)
        trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=device)
        hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))

        heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
        peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)

        _log(f"[{task_name}] Stage 3A ({config.train.epochs_3a} ep)...")
        s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
        _log(f"[{task_name}] Stage 3A done in {s3a['wall_sec']}s (best_score={s3a['best_score']})")

        if task_name == "mnn_pocket_03b_mcp_psd":
            _save_stage3a_ckpt(ckpt_dir / "mcp_s3a", peft_model, heads, s3a)

        t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
        _log(f"[{task_name}] Stage 3B ({config.train.epochs_3b} ep, lambda_kl={config.train.lambda_kl})...")
        s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
        del t3a_m, t3a_h
        cleanup_cuda()
        _log(f"[{task_name}] Stage 3B done in {s3b['wall_sec']}s (best_score={s3b['best_score']})")

        fused_model = peft_model.merge_and_unload()
        fused_model.eval()
        fused_heads = copy.deepcopy(heads).to(device)
        fused_heads.eval()
        del peft_model, heads
        cleanup_cuda()

        if task_name == "mnn_pocket_03b_mcp_psd":
            _save_fused_ckpt(
                ckpt_dir / "mcp_fused",
                fused_model,
                fused_heads,
                {"stage_3a": s3a, "stage_3b": s3b},
            )

        _log(f"[{task_name}] Stage 3C W4A16 Self-OPD QAT ({config.train.epochs_3c} ep)...")
        qat_model, qat_heads, s3c = trainer.run_stage_3c_qat(
            fused_model, fused_heads, train_samples, valid_samples
        )
        _log(
            f"[{task_name}] Stage 3C done in {s3c['wall_sec']}s "
            f"(ptq_valid={s3c['ptq_valid']}, qat_valid={s3c['qat_valid']})"
        )

        paradigms = _eval_psd_precisions(
            config,
            fused_model=fused_model,
            fused_heads=fused_heads,
            qat_model=qat_model,
            qat_heads=qat_heads,
            encoder=encoder,
            tokenizer=tokenizer,
            valid_samples=valid_samples,
            test_samples=test_samples,
            device=device,
            include_pointer_only=True,
        )
        saved_ckpt_meta: Optional[Dict[str, Any]] = None
        if save_fused_ckpt:
            saved_ckpt_meta = _save_and_verify_oss_ckpt_bundle(
                out_dir / task_name,
                config=config,
                tokenizer=tokenizer,
                fused_model=fused_model,
                fused_heads=fused_heads,
                qat_model=qat_model,
                qat_heads=qat_heads,
                s3a=s3a,
                s3b=s3b,
                s3c=s3c,
                paradigms=paradigms,
            )
        del fused_model, fused_heads, qat_model, qat_heads
        cleanup_cuda()

        extra_meta: Dict[str, Any] = {"task_name": task_name}
        if saved_ckpt_meta is not None:
            extra_meta["saved_checkpoints"] = saved_ckpt_meta
        summary = _build_summary_dict(
            config,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary={"stage_3a": s3a, "stage_3b": s3b, "stage_3c": s3c},
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t_start,
            device=device,
            extra_meta=extra_meta,
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Case 3: A3 `freeze_stage1_in_3c=true` (exact reuse of mcp_fused!)
    if task_name == "a3_freeze_stage1":
        encoder = PSDTrainer.build_encoder(config.train, tokenizer)
        trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=device)
        fused_ckpt = ckpt_dir / "mcp_fused"
        if (fused_ckpt / "fused_heads.safetensors").exists():
            _log(f"[{task_name}] Loading cached MCP fused checkpoint from {fused_ckpt}...")
            fused_model, fused_heads, prior_meta = _load_fused_ckpt(fused_ckpt, trainer, device)
            s3a = prior_meta["stage_3a"]
            s3b = prior_meta["stage_3b"]
            reused = True
        else:
            _log(f"[{task_name}] No cached fused ckpt found; running full 3A+3B...")
            hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))
            heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
            peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)
            s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
            _save_stage3a_ckpt(ckpt_dir / "mcp_s3a", peft_model, heads, s3a)
            t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
            s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
            del t3a_m, t3a_h
            fused_model = peft_model.merge_and_unload()
            fused_model.eval()
            fused_heads = copy.deepcopy(heads).to(device)
            fused_heads.eval()
            _save_fused_ckpt(
                ckpt_dir / "mcp_fused",
                fused_model,
                fused_heads,
                {"stage_3a": s3a, "stage_3b": s3b},
            )
            del peft_model, heads
            cleanup_cuda()
            reused = False

        _log(f"[{task_name}] Stage 3C QAT with freeze_stage1_in_3c=True ({config.train.epochs_3c} ep)...")
        qat_model, qat_heads, s3c = trainer.run_stage_3c_qat(
            fused_model, fused_heads, train_samples, valid_samples
        )
        # Evaluate qat_w4a16 (and bf16/ptq if not reusing main MCP summary)
        prec_to_eval = ["qat_w4a16"] if reused else ["bf16", "ptq_w4a16", "qat_w4a16"]
        paradigms = _eval_psd_precisions(
            config,
            fused_model=fused_model,
            fused_heads=fused_heads,
            qat_model=qat_model,
            qat_heads=qat_heads,
            encoder=encoder,
            tokenizer=tokenizer,
            valid_samples=valid_samples,
            test_samples=test_samples,
            device=device,
            precisions=prec_to_eval,
        )
        # Pull shared bf16 & ptq_w4a16 from main MCP summary if available so file is self-contained
        main_mcp_psd = out_dir / "mnn_pocket_03b_mcp_psd" / "results_summary.json"
        if reused and main_mcp_psd.exists():
            m_data = json.loads(main_mcp_psd.read_text(encoding="utf-8"))
            for k in ("psd_bf16", "psd_ptq_w4a16"):
                if k in m_data.get("paradigms", {}):
                    paradigms[k] = m_data["paradigms"][k]

        del fused_model, fused_heads, qat_model, qat_heads
        cleanup_cuda()
        summary = _build_summary_dict(
            config,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary={"stage_3a": s3a, "stage_3b": s3b, "stage_3c": s3c},
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t_start,
            device=device,
            extra_meta={"task_name": task_name, "reused_mcp_fused_ckpt": reused},
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Case 4: A3 `lambda_kl=0.0` (exact reuse of mcp_s3a!)
    if task_name == "a3_no_kl_anchor":
        encoder = PSDTrainer.build_encoder(config.train, tokenizer)
        trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=device)
        s3a_ckpt = ckpt_dir / "mcp_s3a"
        if (s3a_ckpt / "lora_3a.pt").exists():
            _log(f"[{task_name}] Loading cached MCP Stage-3A checkpoint from {s3a_ckpt}...")
            peft_model, heads, s3a = _load_stage3a_ckpt(s3a_ckpt, base_model, trainer, device)
            reused = True
        else:
            _log(f"[{task_name}] No cached 3A ckpt found; running Stage 3A...")
            hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))
            heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
            peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)
            s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
            reused = False

        t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
        _log(f"[{task_name}] Stage 3B ({config.train.epochs_3b} ep, lambda_kl={config.train.lambda_kl})...")
        s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
        del t3a_m, t3a_h
        cleanup_cuda()

        fused_model = peft_model.merge_and_unload()
        fused_model.eval()
        fused_heads = copy.deepcopy(heads).to(device)
        fused_heads.eval()
        del peft_model, heads
        cleanup_cuda()

        _log(f"[{task_name}] Stage 3C QAT ({config.train.epochs_3c} ep)...")
        qat_model, qat_heads, s3c = trainer.run_stage_3c_qat(
            fused_model, fused_heads, train_samples, valid_samples
        )
        paradigms = _eval_psd_precisions(
            config,
            fused_model=fused_model,
            fused_heads=fused_heads,
            qat_model=qat_model,
            qat_heads=qat_heads,
            encoder=encoder,
            tokenizer=tokenizer,
            valid_samples=valid_samples,
            test_samples=test_samples,
            device=device,
        )
        del fused_model, fused_heads, qat_model, qat_heads
        cleanup_cuda()
        summary = _build_summary_dict(
            config,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary={"stage_3a": s3a, "stage_3b": s3b, "stage_3c": s3c},
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t_start,
            device=device,
            extra_meta={"task_name": task_name, "reused_mcp_s3a_ckpt": reused},
        )
        _save_json(out_path, summary)
        _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
        return summary

    # Case 5: A2 & A4 BF16-only ablations (3A -> 3B -> merge -> BF16 eval; skips 3C!)
    encoder = PSDTrainer.build_encoder(config.train, tokenizer)
    trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=device)
    hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))
    heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
    peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)

    _log(
        f"[{task_name}] Stage 3A ({config.train.epochs_3a} ep, order={config.train.causal_order}, "
        f"margin={config.train.use_margin}, rms={config.train.use_rms_norm}, "
        f"cf={config.train.counterfactual_ratio}, shuf={config.train.dynamic_shuffle})..."
    )
    s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
    _log(f"[{task_name}] Stage 3A done in {s3a['wall_sec']}s (best_score={s3a['best_score']})")

    t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
    _log(f"[{task_name}] Stage 3B ({config.train.epochs_3b} ep)...")
    s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
    del t3a_m, t3a_h
    cleanup_cuda()
    _log(f"[{task_name}] Stage 3B done in {s3b['wall_sec']}s (best_score={s3b['best_score']})")

    fused_model = peft_model.merge_and_unload()
    fused_model.eval()
    fused_heads = copy.deepcopy(heads).to(device)
    fused_heads.eval()
    del peft_model, heads
    cleanup_cuda()

    paradigms = _eval_psd_precisions(
        config,
        fused_model=fused_model,
        fused_heads=fused_heads,
        qat_model=None,
        qat_heads=None,
        encoder=encoder,
        tokenizer=tokenizer,
        valid_samples=valid_samples,
        test_samples=test_samples,
        device=device,
        precisions=["bf16"],
    )
    del fused_model, fused_heads
    cleanup_cuda()

    summary = _build_summary_dict(
        config,
        splits=splits,
        leakage_audit=leak_audit,
        training_summary={"stage_3a": s3a, "stage_3b": s3b},
        paradigms=paradigms,
        wall_sec=time.perf_counter() - t_start,
        device=device,
        extra_meta={"task_name": task_name},
    )
    _save_json(out_path, summary)
    _log(f"=== FINISHED {task_name} in {summary['runtime']['wall_sec']}s -> {out_path} ===")
    return summary


# ---------------------------------------------------------------------------
# L4 Speed Probe Mode
# ---------------------------------------------------------------------------


def run_l4_probe(
    model_path: str,
    *,
    device: torch.device,
    out_path: Path,
) -> Dict[str, Any]:
    """Quick 24-sample Stage-3A, 16-sample Stage-3C, and 20-sample PSD/AR eval probe on L4."""
    _log(f"=== L4 SPEED PROBE START ({model_path} on {device}) ===")
    set_deterministic_seed(42)
    base_model, tokenizer = load_hf_backbone_and_tokenizer(model_path, device=device)

    cfg = load_config_yaml(REPO_ROOT / "configs" / "scales" / "mnn_pocket_03b_mcp.yaml")
    assert isinstance(cfg, ExperimentConfig)
    probe_ds = DatasetConfig(
        source="synthetic_stress",
        n_train=160,
        n_valid=32,
        n_test=24,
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
    hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    heads = trainer.build_heads(hidden_size=hidden_size, num_routes=len(MCP_ROUTE_LABELS), num_actions=len(MCP_ACTION_LABELS)).to(device)
    peft_model = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)

    s3a = trainer.run_stage_3a(peft_model, heads, train_s, valid_s)
    n_3a = s3a["history"][0]["n_train_samples"]
    s3a_rec_s = round(n_3a / max(s3a["wall_sec"], 1e-6), 2)

    t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
    s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_s, valid_s)
    del t3a_m, t3a_h
    cleanup_cuda()
    s3b_rec_s = round(n_3a / max(s3b["wall_sec"], 1e-6), 2)

    fused = peft_model.merge_and_unload()
    fused.eval()
    del peft_model
    cleanup_cuda()

    qat_m, qat_h, s3c = trainer.run_stage_3c_qat(fused, heads, train_s[:80], valid_s)
    s3c_rec_s = round((80 * 1.25) / max(s3c["wall_sec"], 1e-6), 2)
    del qat_m, qat_h
    cleanup_cuda()

    # Probe eval throughput (24 samples PSD BF16 + 24 samples AR+GBNF)
    psd_pred = PSDPredictor(fused, heads, encoder, tokenizer, benchmark="bfcl_mcp", max_stage2_steps=48, device=device)
    psd_pred.fit_calibration_and_policy(valid_s)
    t_ev0 = time.perf_counter()
    for s in test_s:
        psd_pred.predict(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    psd_eval_s_per_sample = (time.perf_counter() - t_ev0) / len(test_s)

    ar_pred = ARConstrainedBaseline(fused, tokenizer, benchmark="bfcl_mcp", max_id_steps=32, max_arg_steps=48, device=device)
    t_ar0 = time.perf_counter()
    for s in test_s[:12]:
        ar_pred.predict(s)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ar_eval_s_per_sample = (time.perf_counter() - t_ar0) / 12.0

    # Project total 0.3B batch wall time:
    # ~57 LoRA epochs of ~2850 samples + 8 QAT epochs of ~2850 samples + evals (~28k PSD samples + ~9.6k AR samples)
    est_train_sec = (57 * 2850 / max(s3b_rec_s, 1.0)) + (8 * 2850 / max(s3c_rec_s, 1.0))
    est_eval_sec = (16 * 2400 * psd_eval_s_per_sample) + (4 * 2400 * ar_eval_s_per_sample)
    est_total_hr = (est_train_sec + est_eval_sec) / 3600.0

    report = {
        "mode": "probe",
        "model": model_path,
        "gpu": _gpu_metadata(device),
        "throughput": {
            "stage_3a_rec_per_sec": s3a_rec_s,
            "stage_3b_rec_per_sec": s3b_rec_s,
            "stage_3c_qat_rec_per_sec": s3c_rec_s,
            "psd_eval_ms_per_sample": round(psd_eval_s_per_sample * 1000.0, 2),
            "ar_eval_ms_per_sample": round(ar_eval_s_per_sample * 1000.0, 2),
        },
        "projection_batch1": {
            "est_train_min": round(est_train_sec / 60.0, 1),
            "est_eval_min": round(est_eval_sec / 60.0, 1),
            "est_total_hr": round(est_total_hr, 2),
        },
    }
    _save_json(out_path, report)
    _log(f"=== L4 SPEED PROBE REPORT ===\n{json.dumps(report, indent=2)}")
    return report


# ---------------------------------------------------------------------------
# Local CPU 1-Step Synthetic Smoke Mode (Zero GPU Pre-Flight)
# ---------------------------------------------------------------------------


def run_local_cpu_smoke(out_dir: Path) -> Dict[str, Any]:
    """Run a 1-step synthetic CPU pre-flight verifying AR+GBNF LoRA, PSD 3-stage, and task planner."""
    from tests.conftest import SyntheticByteTokenizer, make_tiny_qwen3

    _log("=== LOCAL CPU SMOKE PRE-FLIGHT START ===")
    set_deterministic_seed(42)
    tok = SyntheticByteTokenizer()
    tiny = make_tiny_qwen3(vocab_size=tok.vocab_size, hidden_size=64)
    dev = torch.device("cpu")

    # Verify every Batch 1 task resolves cleanly to a valid ExperimentConfig
    resolved_tasks = {t: resolve_batch1_task_config(t).experiment_name for t in BATCH1_TASKS}
    assert len(resolved_tasks) == len(BATCH1_TASKS)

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

    smoke_results: Dict[str, Any] = {"resolved_tasks": resolved_tasks, "benchmarks": {}}
    for bm in ("bfcl_mcp", "gui_control"):
        splits = load_benchmark_splits(bm, ds_cfg)  # type: ignore[arg-type]
        ar_fused, ar_stats = train_ar_gbnf_lora(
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

        ar_ptq = prepare_w4a16_eval_model(ar_fused, bits=4, group_size=64, quantize_embed=True, device=dev)
        ar_ptq_pred = ARConstrainedBaseline(ar_ptq, tok, benchmark=bm, max_id_steps=10, max_arg_steps=10, device=dev)  # type: ignore[arg-type]
        ar_ptq_ev = evaluate_predictor_suite(bm, ar_ptq_pred, splits["test"], e_cfg, precision="ptq_w4a16")  # type: ignore[arg-type]

        exp_cfg = ExperimentConfig(
            experiment_name=f"smoke_{bm}",
            benchmark=bm,  # type: ignore[arg-type]
            model_name_or_path="synthetic_tiny",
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
        psd_evs = _eval_psd_precisions(
            exp_cfg,
            fused_model=pipe.fused_model,
            fused_heads=pipe.fused_heads,
            qat_model=pipe.qat_model,
            qat_heads=pipe.qat_heads,
            encoder=encoder,
            tokenizer=tok,
            valid_samples=splits["valid"],
            test_samples=splits["test"],
            device=dev,
            include_pointer_only=True,
        )
        smoke_results["benchmarks"][bm] = {
            "ar_train_loss": ar_stats["history"][0]["train_loss"],
            "ar_bf16_e2e": ar_ev["metrics"]["e2e_exact_pct"],
            "ar_ptq_e2e": ar_ptq_ev["metrics"]["e2e_exact_pct"],
            "psd_keys": sorted(psd_evs.keys()),
        }

    out_path = out_dir / "smoke_report.json"
    _save_json(out_path, smoke_results)
    _log(f"=== LOCAL CPU SMOKE PASS -> {out_path} ===")
    return smoke_results


def run_generic_yaml_config(
    config_path: Path,
    *,
    variant: Optional[str],
    model_path_override: Optional[str],
    out_dir: Path,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run any YAML config in configs/scales/ or configs/ablations/ on CUDA with BF16 autocast."""
    loaded = load_config_yaml(config_path)
    configs: List[ExperimentConfig]
    if isinstance(loaded, AblationSuiteConfig):
        configs = loaded.resolve_variants()
        if variant:
            configs = [c for c in configs if c.experiment_name.endswith(f"__{variant}")]
            if not configs:
                raise ValueError(f"Variant {variant!r} not found in {config_path}")
    else:
        configs = [loaded]

    out_list: List[Dict[str, Any]] = []
    cached_model_id: Optional[str] = None
    base_model: Optional[nn.Module] = None
    tokenizer: Optional[Any] = None

    for cfg in configs:
        t0 = time.perf_counter()
        model_id = model_path_override or cfg.model_name_or_path
        if base_model is None or cached_model_id != model_id:
            base_model, tokenizer = load_hf_backbone_and_tokenizer(model_id, device=device)
            cached_model_id = model_id
        set_deterministic_seed(cfg.train.seed)
        splits = load_benchmark_splits(cfg.benchmark, cfg.dataset)
        leak_audit = _run_leakage_audit(splits["train"], splits["valid"], splits["test"])
        num_routes = len(MCP_ROUTE_LABELS if cfg.benchmark == "bfcl_mcp" else GUI_ROUTE_LABELS)
        num_actions = len(MCP_ACTION_LABELS if cfg.benchmark == "bfcl_mcp" else GUI_ACTION_LABELS)
        pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
        use_amp, amp_dtype = get_amp_settings(device, cfg.train.use_amp)
        eval_dtype = amp_dtype if use_amp else None

        training_summary: Dict[str, Any] = {}
        paradigms: Dict[str, Any] = {}

        if "ar_gbnf" in cfg.paradigms:
            ar_fused, ar_stats = train_ar_gbnf_lora(
                base_model,
                tokenizer,
                splits["train"],
                splits["valid"],
                benchmark=cfg.benchmark,
                train_cfg=cfg.train,
                device=device,
            )
            training_summary["ar_lora"] = ar_stats
            ar_pred = ARConstrainedBaseline(
                ar_fused,
                tokenizer,
                benchmark=cfg.benchmark,
                constrain_mode="gbnf_trie",
                max_id_steps=cfg.eval.max_ar_id_steps,
                max_arg_steps=cfg.eval.max_stage2_steps,
                device=device,
            )
            ar_bf16 = evaluate_predictor_suite(cfg.benchmark, ar_pred, splits["test"], cfg.eval, precision="bf16")
            ar_bf16["eval_mode"] = "lora_finetuned_constrained"
            paradigms["ar_gbnf"] = ar_bf16
            if "ptq_w4a16" in cfg.precision_variants:
                ar_ptq_m = prepare_w4a16_eval_model(
                    ar_fused,
                    bits=cfg.train.quant_bits,
                    group_size=cfg.train.quant_group_size,
                    quantize_embed=cfg.train.quantize_embed,
                    device=device,
                    eval_dtype=eval_dtype,
                )
                ar_ptq_pred = ARConstrainedBaseline(
                    ar_ptq_m,
                    tokenizer,
                    benchmark=cfg.benchmark,
                    constrain_mode="gbnf_trie",
                    max_id_steps=cfg.eval.max_ar_id_steps,
                    max_arg_steps=cfg.eval.max_stage2_steps,
                    device=device,
                )
                ar_ptq = evaluate_predictor_suite(
                    cfg.benchmark, ar_ptq_pred, splits["test"], cfg.eval, precision="ptq_w4a16"
                )
                ar_ptq["eval_mode"] = "lora_finetuned_constrained"
                paradigms["ar_gbnf_ptq_w4a16"] = ar_ptq
                del ar_ptq_m
            del ar_fused
            cleanup_cuda()

        if any(p in ("pointer_only", "psd") for p in cfg.paradigms):
            encoder = PSDTrainer.build_encoder(cfg.train, tokenizer)
            trainer = PSDTrainer(cfg.train, encoder, pad_id=pad_id, device=device)
            need_qat = ("psd" in cfg.paradigms) and ("qat_w4a16" in cfg.precision_variants)
            if need_qat:
                pipe = trainer.fit_full_pipeline(
                    copy.deepcopy(base_model),
                    None,
                    splits["train"],
                    splits["valid"],
                    num_routes=num_routes,
                    num_actions=num_actions,
                )
                fused_m, fused_h = pipe.fused_model, pipe.fused_heads
                qat_m, qat_h = pipe.qat_model, pipe.qat_heads
                training_summary.update(pipe.metrics)
            else:
                hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))
                heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions).to(device)
                peft_m = trainer.attach_single_lora(copy.deepcopy(base_model)).to(device)
                s3a = trainer.run_stage_3a(peft_m, heads, splits["train"], splits["valid"])
                t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_m, heads)
                s3b = trainer.run_stage_3b(peft_m, heads, t3a_m, t3a_h, splits["train"], splits["valid"])
                del t3a_m, t3a_h
                fused_m = peft_m.merge_and_unload()
                fused_h = heads
                qat_m = qat_h = None
                training_summary.update({"stage_3a": s3a, "stage_3b": s3b})

            psd_res = _eval_psd_precisions(
                cfg,
                fused_model=fused_m,
                fused_heads=fused_h,
                qat_model=qat_m,
                qat_heads=qat_h,
                encoder=encoder,
                tokenizer=tokenizer,
                valid_samples=splits["valid"],
                test_samples=splits["test"],
                device=device,
                include_pointer_only=("pointer_only" in cfg.paradigms),
                precisions=(list(cfg.precision_variants) if "psd" in cfg.paradigms else []),
            )
            paradigms.update(psd_res)
            del fused_m, fused_h, qat_m, qat_h
            cleanup_cuda()

        summary = _build_summary_dict(
            cfg,
            splits=splits,
            leakage_audit=leak_audit,
            training_summary=training_summary,
            paradigms=paradigms,
            wall_sec=time.perf_counter() - t0,
            device=device,
        )
        _save_json(out_dir / cfg.experiment_name / "results_summary.json", summary)
        out_list.append(summary)

    return out_list


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CUDA Batch 1 runner for Pointer-Slot Decoding (PSD).")
    ap.add_argument(
        "--mode",
        choices=("smoke", "probe", "task", "all", "config"),
        default="smoke",
        help="Execution mode: local CPU smoke, L4 speed probe, single Batch 1 task, full Batch 1, or arbitrary YAML.",
    )
    ap.add_argument("--task", choices=BATCH1_TASKS, default=None, help="Single Batch 1 task name for --mode task.")
    ap.add_argument(
        "--tasks",
        default=None,
        help="Optional comma-separated subset of Batch 1 tasks when --mode all (preserves single model load).",
    )
    ap.add_argument("--config", type=Path, default=None, help="YAML config path for --mode config.")
    ap.add_argument("--variant", default=None, help="Optional single variant name when --config is an ablation suite.")
    ap.add_argument("--model-path", default=None, help="Optional local HF snapshot directory override.")
    ap.add_argument("--out-dir", type=Path, default=Path("/content/psd_batch1_out"), help="Output JSON directory.")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/content/psd_ckpts"), help="Checkpoint cache directory.")
    ap.add_argument("--device", default="auto", help="Device: auto, cuda, cpu.")
    ap.add_argument(
        "--micro-batch-size",
        type=int,
        default=None,
        help="Optional micro-batch size override (preserves exact effective batch_size * grad_accum).",
    )
    ap.add_argument("--resume", action="store_true", help="Skip tasks whose results_summary.json already exists.")
    ap.add_argument(
        "--save-fused-ckpt",
        action="store_true",
        help="Save standalone BF16 fused_model/+fused_heads/ AND Stage-3C qat_fused_model/+qat_fused_heads/ with reload integrity check.",
    )
    ap.add_argument(
        "--train-seed",
        type=int,
        default=None,
        help="Optional override for config.train.seed (keeps config.dataset.seed fixed for paired 3-seed McNemar).",
    )
    ap.add_argument(
        "--skip-latency",
        action="store_true",
        help="Disable 3-slice latency profiling during evaluation (saves GPU wall time without affecting accuracy/flip/ECE).",
    )
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.mode == "smoke":
        run_local_cpu_smoke(args.out_dir)
        return 0

    dev = get_device(args.device)
    model_id = args.model_path or "taobao-mnn/MNN-Pocket-0.3B"

    if args.mode == "probe":
        run_l4_probe(model_id, device=dev, out_path=args.out_dir / "l4_probe.json")
        return 0

    if args.mode == "config":
        if args.config is None:
            raise SystemExit("--config is required when --mode config")
        run_generic_yaml_config(
            args.config,
            variant=args.variant,
            model_path_override=args.model_path,
            out_dir=args.out_dir,
            device=dev,
        )
        return 0

    if args.mode == "task":
        if not args.task:
            raise SystemExit("--task is required when --mode task")
        out_json = args.out_dir / args.task / "results_summary.json"
        if args.resume and _is_valid_results_json(out_json):
            _log(f"Skipping already completed task {args.task} ({out_json})")
            return 0
        run_batch1_task(
            args.task,
            model_path_override=args.model_path,
            out_dir=args.out_dir,
            ckpt_dir=args.ckpt_dir,
            device=dev,
            micro_batch_size=args.micro_batch_size,
            save_fused_ckpt=bool(args.save_fused_ckpt),
            train_seed_override=args.train_seed,
            skip_latency=bool(args.skip_latency),
        )
        return 0

    # --mode all: load base model once and run selected tasks sequentially (resume-safe)
    selected_tasks: Tuple[str, ...]
    if args.tasks:
        raw_tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
        invalid = [t for t in raw_tasks if t not in BATCH1_TASKS]
        if invalid:
            raise SystemExit(f"Unknown task(s) in --tasks: {invalid}; expected subset of {BATCH1_TASKS}")
        selected_tasks = tuple(raw_tasks)
    else:
        selected_tasks = BATCH1_TASKS

    base_model, tokenizer = load_hf_backbone_and_tokenizer(model_id, device=dev)
    for task_name in selected_tasks:
        out_json = args.out_dir / task_name / "results_summary.json"
        if args.resume and _is_valid_results_json(out_json):
            _log(f"Skipping already completed task {task_name} ({out_json})")
            continue
        run_batch1_task(
            task_name,
            model_path_override=args.model_path,
            out_dir=args.out_dir,
            ckpt_dir=args.ckpt_dir,
            device=dev,
            base_model=base_model,
            tokenizer=tokenizer,
            micro_batch_size=args.micro_batch_size,
            save_fused_ckpt=bool(args.save_fused_ckpt),
            train_seed_override=args.train_seed,
            skip_latency=bool(args.skip_latency),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
