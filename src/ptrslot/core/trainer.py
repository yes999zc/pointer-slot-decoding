"""Domain-agnostic 3-stage PyTorch trainer for Pointer-Slot Decoding (PSD).

Implements the full PSD training pipeline and supports all 4 mandatory paper ablation axes:
  - Stage 3A: Single-LoRA + DualExternalHeads with ``dynamic_shuffle`` and
    ``counterfactual_ratio`` toggles (Ablation A4), optional ``lambda_contrast``.
  - Stage 3B: Joint Stage-1 + Stage-2 AR (``lambda_ar``) + Pointer-KL anchor
    (``lambda_kl``, Ablation A3) + LoRA merge into a single fused BF16/FP32 backbone.
  - Stage 3C: W4A16 STE Self-OPD QAT (Stage-2 Top-K Reverse KL + Stage-1 KL preservation +
    ``freeze_stage1_in_3c`` toggle, Ablation A3).
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from peft import LoraConfig, get_peft_model

from ptrslot.core.heads import DualExternalHeads, MarginMode
from ptrslot.core.losses import (
    binary_bce_sum,
    binary_kl_sum,
    categorical_kl,
    multi_positive_contrastive_loss,
    topk_reverse_kl,
)
from ptrslot.core.quantization import (
    W4A16STEEmbedding,
    unwrap_model_w4a16_ste,
    wrap_model_w4a16_ste,
)
from ptrslot.core.schema import Candidate, CatalogSample, CausalPromptEncoder


@dataclass
class PSDTrainConfig:
    """YAML-serializable configuration for 3-stage Pointer-Slot Decoding training."""

    # Architecture & Ablation A2 toggles
    proj_dim: int = 256
    bottleneck: int = 28
    dropout: float = 0.15
    use_rms_norm: bool = True
    use_margin: bool = True
    margin_mode: MarginMode = "boundary"
    use_ptr_stats: bool = True
    use_weighted_hidden: bool = True
    causal_order: Literal["entity_first", "route_first"] = "entity_first"
    labeled_sentinels: bool = True

    # Single-LoRA config
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: Tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    # Data protocol & Ablation A4 toggles
    dynamic_shuffle: bool = True
    counterfactual_ratio: float = 0.25
    preserve_catalog_size: bool = True
    abstain_route_idx: int = 1
    abstain_action_idx: int = 0
    seed: int = 42

    # Stage 3A
    epochs_3a: int = 2
    lr_3a_lora: float = 2e-4
    lr_3a_heads: float = 8e-4
    lambda_contrast: float = 0.15

    # Stage 3B (Ablation A3: set lambda_kl=0.0 to ablate Pointer-KL anchoring)
    epochs_3b: int = 2
    lr_3b_lora: float = 1e-4
    lr_3b_heads: float = 3e-4
    lambda_ar: float = 0.25
    lambda_kl: float = 0.50

    # Stage 3C W4A16 Self-OPD QAT (Ablation A3)
    epochs_3c: int = 1
    lr_3c_backbone: float = 2e-5
    lr_3c_heads: float = 5e-5
    opd_topk: int = 64
    opd_temperature: float = 2.0
    freeze_stage1_in_3c: bool = False
    s1_kl_weight: Optional[float] = None
    s1_gt_weight: Optional[float] = None
    ar_gt_weight: float = 0.25
    quant_bits: int = 4
    quant_group_size: int = 64
    quantize_embed: bool = True

    # Optimization & batching
    batch_size: int = 4
    qat_batch_size: int = 2
    grad_accum: int = 1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    use_amp: bool = True
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.margin_mode not in ("boundary", "top1_top2", "none"):
            raise ValueError(
                f"Unsupported margin_mode={self.margin_mode!r}; expected 'boundary', 'top1_top2', or 'none'"
            )
        if (not self.use_ptr_stats) or (not self.use_margin) or self.margin_mode == "none":
            self.use_margin = False
            self.margin_mode = "none"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["lora_target_modules"] = list(self.lora_target_modules)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PSDTrainConfig":
        payload = dict(d)
        if "lora_target_modules" in payload and isinstance(payload["lora_target_modules"], list):
            payload["lora_target_modules"] = tuple(payload["lora_target_modules"])
        return cls(**payload)

    def to_yaml(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: Path) -> "PSDTrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
        return cls.from_dict(raw)


def apply_counterfactual_augmentation(
    samples: Sequence[CatalogSample],
    ratio: float,
    rng: random.Random,
    *,
    abstain_route_idx: int = 1,
    abstain_action_idx: int = 0,
    preserve_catalog_size: bool = True,
) -> List[CatalogSample]:
    """Generate paired target-deletion counterfactual samples at ``ratio`` (Ablation A4).

    For selected positive samples (those with non-empty ``target_slots`` and at least one
    non-target distractor candidate), appends a paired counterfactual with identical query
    and context but with all target candidates removed, targeting ``NONE`` + abstain route/action.
    When ``preserve_catalog_size=True`` (default), deleted slots are backfilled from the
    same-split candidate pool (preferring matching ``metadata["app"]`` when present) so
    counterfactual catalogs have identical length ``K`` to positive catalogs, eliminating
    catalog-length shortcuts.
    """
    out = list(samples)
    if ratio <= 0.0:
        return out
    positives = [
        s
        for s in samples
        if s.target_slots and not s.is_counterfactual and len(s.candidates) > len(set(s.target_slots))
    ]
    if not positives:
        return out
    n_add = int(round(len(positives) * float(ratio)))
    if n_add <= 0:
        return out

    pool_by_id: Dict[str, Candidate] = {}
    pool_by_app: Dict[str, Dict[str, Candidate]] = {}
    if preserve_catalog_size:
        for smp in samples:
            for c in smp.candidates:
                if c.item_id not in pool_by_id:
                    pool_by_id[c.item_id] = c
                app_tag = c.metadata.get("app")
                if app_tag is not None:
                    app_key = str(app_tag)
                    pool_by_app.setdefault(app_key, {}).setdefault(c.item_id, c)

    chosen = rng.sample(positives, k=min(n_add, len(positives)))
    for s in chosen:
        orig_k = len(s.candidates)
        tgt_set = set(s.target_slots)
        kept = [c for idx, c in enumerate(s.candidates) if idx not in tgt_set]

        if preserve_catalog_size and len(kept) < orig_k:
            used_ids = {c.item_id for c in s.candidates}
            need = orig_k - len(kept)
            app_tags = {str(c.metadata["app"]) for c in s.candidates if c.metadata.get("app") is not None}
            same_app_extras: List[Candidate] = []
            if len(app_tags) == 1:
                only_app = next(iter(app_tags))
                same_app_extras = [
                    c for cid, c in pool_by_app.get(only_app, {}).items() if cid not in used_ids
                ]
            if len(same_app_extras) >= need:
                extras = same_app_extras
            else:
                other_extras = [
                    c
                    for cid, c in pool_by_id.items()
                    if cid not in used_ids and cid not in {x.item_id for x in same_app_extras}
                ]
                rng.shuffle(other_extras)
                extras = same_app_extras + other_extras
            rng.shuffle(extras)
            kept.extend(extras[:need])

        reindexed = [
            Candidate(
                slot_id=new_idx,
                item_id=c.item_id,
                text=c.text,
                group_id=c.group_id,
                metadata=dict(c.metadata),
            )
            for new_idx, c in enumerate(kept)
        ]
        out.append(
            CatalogSample(
                sample_id=f"{s.sample_id}__cf",
                candidates=reindexed,
                query=s.query,
                context=s.context,
                target_slots=[],
                route_idx=int(abstain_route_idx),
                action_idx=int(abstain_action_idx),
                stage2_segments=[],
                system_header=s.system_header,
                is_counterfactual=True,
                metadata={**s.metadata, "counterfactual_of": s.sample_id},
            )
        )
    return out


def _remap_stage2_slot_tags(
    segments: Sequence[Tuple[str, bool]],
    old_to_new: Dict[int, int],
    slot_width: int = 2,
    item_id_to_new_slot: Optional[Dict[str, int]] = None,
) -> List[Tuple[str, bool]]:
    """Remap ``#00``-style slot tags ONLY inside immutable prefix segments (``flag=False``).

    Free-text target payloads (``flag=True``) are never modified so literal strings containing
    ``#12``-like substrings (e.g. GUI text inputs) survive dynamic candidate shuffling intact.
    For multi-call ``<s2>mcp:``, ``<s2>bfcl:``, and ``<s2>bfcl_json:[`` segments, call pairs
    are re-sorted by their new ascending ``slot_id`` to match inference-time injection order.
    """
    if not segments:
        return []
    if segments[0][1] is False and segments[0][0].endswith("<s2>bfcl_json:["):
        if item_id_to_new_slot is not None and len(segments) >= 5 and (len(segments) - 1) % 2 == 0:
            json_pairs: List[Tuple[int, str, str]] = []
            valid_json = True
            for i in range(1, len(segments), 2):
                pref_txt, pref_flag = segments[i]
                body_txt, body_flag = segments[i + 1]
                if pref_flag or not body_flag:
                    valid_json = False
                    break
                pref_core = pref_txt[2:] if pref_txt.startswith("},") else pref_txt
                try:
                    parsed_obj = json.loads(pref_core + "null}")
                    name = str(parsed_obj["name"])
                except Exception:
                    valid_json = False
                    break
                if name not in item_id_to_new_slot:
                    valid_json = False
                    break
                json_pairs.append((int(item_id_to_new_slot[name]), pref_core, body_txt))
            if valid_json and len(json_pairs) >= 2:
                json_pairs.sort(key=lambda x: x[0])
                rebuilt_json: List[Tuple[str, bool]] = [segments[0]]
                for idx, (_sid, pref_core, body_txt) in enumerate(json_pairs):
                    lead = "" if idx == 0 else "},"
                    rebuilt_json.append((f"{lead}{pref_core}", False))
                    rebuilt_json.append((body_txt, True))
                return rebuilt_json
        return list(segments)
    import re

    pat = re.compile(rf"#(\d{{{slot_width}}})")

    def _repl(m: re.Match[str]) -> str:
        old_idx = int(m.group(1))
        new_idx = old_to_new.get(old_idx, old_idx)
        return f"#{new_idx:0{slot_width}d}"

    remapped: List[Tuple[str, bool]] = [
        (text if flag else pat.sub(_repl, text), flag) for text, flag in segments
    ]

    # Re-sort independent MCP / BFCL slot calls by ascending new slot_id to match inference order
    if (
        len(remapped) >= 5
        and remapped[0][1] is False
        and (remapped[0][0].endswith("<s2>mcp:") or remapped[0][0].endswith("<s2>bfcl:"))
        and (len(remapped) - 1) % 2 == 0
    ):
        call_pairs: List[Tuple[int, str, str]] = []
        valid_pairs = True
        for i in range(1, len(remapped), 2):
            pref_txt, pref_flag = remapped[i]
            body_txt, body_flag = remapped[i + 1]
            m = pat.search(pref_txt)
            if pref_flag or not body_flag or m is None:
                valid_pairs = False
                break
            call_pairs.append((int(m.group(1)), pref_txt.lstrip(";"), body_txt))
        if valid_pairs and len(call_pairs) >= 2:
            call_pairs.sort(key=lambda x: x[0])
            rebuilt: List[Tuple[str, bool]] = [remapped[0]]
            for idx, (_sid, pref_core, body_txt) in enumerate(call_pairs):
                sep = "" if idx == 0 else ";"
                rebuilt.append((f"{sep}{pref_core}", False))
                rebuilt.append((body_txt, True))
            return rebuilt

    return remapped


def encode_training_sample(
    encoder: CausalPromptEncoder,
    sample: CatalogSample,
    *,
    include_stage2: bool,
    shuffle_candidates: bool,
    rng: random.Random,
) -> Dict[str, Any]:
    """Encode one ``CatalogSample`` into model tensors/positions with optional dynamic shuffling."""
    orig_cands = list(sample.candidates)
    order = list(range(len(orig_cands)))
    if shuffle_candidates and len(order) > 1:
        rng.shuffle(order)

    old_to_new = {old_idx: new_idx for new_idx, old_idx in enumerate(order)}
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

    enc1 = encoder.encode_stage1(
        candidates=ordered_cands,
        query=sample.query,
        context=sample.context,
        system_header=sample.system_header,
    )

    k_cand = len(ordered_cands)
    y_ptr = [0.0] * (k_cand + 1)
    mapped_targets = [old_to_new[s] for s in sample.target_slots if s in old_to_new]
    if mapped_targets:
        for sl in mapped_targets:
            y_ptr[1 + sl] = 1.0
    else:
        y_ptr[0] = 1.0

    full_ids = list(enc1.full_ids)
    s1_len = len(full_ids)
    s2_ids: List[int] = []
    s2_mask: List[int] = []
    if include_stage2 and sample.stage2_segments:
        item_id_to_new_slot = {
            str(orig_cands[old_idx].item_id): new_idx for old_idx, new_idx in old_to_new.items()
        }
        remapped_segs = (
            _remap_stage2_slot_tags(
                sample.stage2_segments,
                old_to_new,
                slot_width=encoder.slot_width,
                item_id_to_new_slot=item_id_to_new_slot,
            )
            if shuffle_candidates
            else list(sample.stage2_segments)
        )
        s2_ids, s2_mask = encoder.encode_stage2(remapped_segs, append_eos=True)
        full_ids.extend(s2_ids)

    return {
        "input_ids": full_ids,
        "s1_len": s1_len,
        "s2_ids": s2_ids,
        "s2_mask": s2_mask,
        "opt_pos": enc1.opt_end_positions,
        "dec_cand_pos": enc1.decide_cand_pos,
        "dec_route_pos": enc1.decide_route_pos,
        "y_ptr": y_ptr,
        "y_route": int(sample.route_idx),
        "y_action": int(sample.action_idx),
        "seq_len": len(full_ids),
    }


def split_decay_param_groups(
    named_params: Sequence[Tuple[str, nn.Parameter]],
    *,
    lr: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Split trainable parameters into weight-decayed (>=2D weights) and no-decay (1D norms & biases)."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not name.endswith(".bias") and name != "bias":
            decay.append(p)
        else:
            no_decay.append(p)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": float(lr), "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0})
    return groups


def _accum_window_len(step_idx: int, n_batches: int, grad_accum: int) -> int:
    """Exact micro-batch count in the current gradient accumulation window (avoids tail under-scaling)."""
    ga = max(1, int(grad_accum))
    win_start = ((step_idx - 1) // ga) * ga
    return max(1, min(ga, n_batches - win_start))


def build_epoch_batches(
    samples: Sequence[CatalogSample],
    encoder: CausalPromptEncoder,
    *,
    batch_size: int,
    include_stage2: bool,
    shuffle_candidates: bool,
    seed: int,
    shuffle_batches: bool = True,
) -> List[List[Dict[str, Any]]]:
    """Encode an epoch with strictly independent RNG streams for candidate vs batch shuffling."""
    rng_cand = random.Random(seed)
    rng_batch = random.Random(seed + 1_000_003)
    encoded = [
        encode_training_sample(
            encoder,
            s,
            include_stage2=include_stage2,
            shuffle_candidates=shuffle_candidates,
            rng=rng_cand,
        )
        for s in samples
    ]
    if shuffle_batches:
        rng_batch.shuffle(encoded)
    encoded.sort(key=lambda x: x["seq_len"])
    batches = [encoded[i : i + batch_size] for i in range(0, len(encoded), batch_size)]
    if shuffle_batches:
        rng_batch.shuffle(batches)
    return batches


def collate_encoded_batch(
    batch: Sequence[Dict[str, Any]],
    pad_id: int,
    device: torch.device,
) -> torch.Tensor:
    max_len = max(item["seq_len"] for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    for i, item in enumerate(batch):
        L = item["seq_len"]
        input_ids[i, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
    return input_ids.to(device)


def _get_base_lm(model: nn.Module) -> nn.Module:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _set_gradient_checkpointing(model: nn.Module, enabled: bool) -> None:
    if enabled:
        # Only PEFT/frozen-embedding models need an input-requires-grad hook; remove it cleanly on disable
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        emb_frozen = emb is not None and hasattr(emb, "weight") and not bool(emb.weight.requires_grad)
        if emb_frozen and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "gradient_checkpointing_enable"):
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
    else:
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "disable_input_require_grads"):
            try:
                model.disable_input_require_grads()
            except Exception:
                pass
        for mod in (model, _get_base_lm(model)):
            hook = getattr(mod, "_require_grads_hook", None)
            if hook is not None:
                try:
                    hook.remove()
                except Exception:
                    pass
                try:
                    delattr(mod, "_require_grads_hook")
                except Exception:
                    pass


def _make_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def forward_backbone_and_stage2(
    model: nn.Module,
    input_ids: torch.Tensor,
    batch: Sequence[Dict[str, Any]],
    *,
    compute_s2: bool,
    amp_dtype: torch.dtype,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Run causal LM backbone and compute sparse Stage-2 logits only on masked target tokens."""
    base = _get_base_lm(model)
    device = input_ids.device

    # Pure right-padded causal attention: valid positions < seq_len_i never attend to right padding
    out = base.model(input_ids=input_ids, attention_mask=None, use_cache=False)
    h = out.last_hidden_state  # [B, T, D]

    if not compute_s2:
        return h, None, None

    h_ar_list: List[torch.Tensor] = []
    y_ar_list: List[torch.Tensor] = []
    for i, item in enumerate(batch):
        if item["s2_ids"]:
            l1 = item["s1_len"]
            s2_ids = item["s2_ids"]
            s2_mask = item["s2_mask"]
            pred_pos = [l1 + j - 1 for j, m in enumerate(s2_mask) if m == 1]
            tgt_ids = [s2_ids[j] for j, m in enumerate(s2_mask) if m == 1]
            if pred_pos:
                h_ar_list.append(h[i, pred_pos])
                y_ar_list.append(torch.tensor(tgt_ids, dtype=torch.long, device=device))

    if not h_ar_list:
        return h, None, None

    h_ar = torch.cat(h_ar_list, dim=0)
    y_ar = torch.cat(y_ar_list, dim=0)

    emb_mod = getattr(base.model, "embed_tokens", None)
    tie_emb = bool(getattr(getattr(base, "config", None), "tie_word_embeddings", False))
    if isinstance(emb_mod, W4A16STEEmbedding) and tie_emb:
        ar_logits = emb_mod.as_linear(h_ar.to(amp_dtype))
    else:
        ar_logits = base.lm_head(h_ar.to(amp_dtype))
    return h, ar_logits, y_ar


def forward_heads_batch(
    heads: DualExternalHeads,
    h: torch.Tensor,
    batch: Sequence[Dict[str, Any]],
    *,
    detach_ptr_stats: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    ptr_list: List[torch.Tensor] = []
    rt_list: List[torch.Tensor] = []
    act_list: List[torch.Tensor] = []
    for i, item in enumerate(batch):
        h_dec_cand = h[i, item["dec_cand_pos"]]
        h_opts = h[i, item["opt_pos"]]
        h_dec_rt = h[i, item["dec_route_pos"]]
        ptr_logits = heads.pointer(h_dec_cand, h_opts)
        rt_logits, act_logits = heads.cascade(h_dec_rt, ptr_logits, h_opts, detach_ptr_stats=detach_ptr_stats)
        ptr_list.append(ptr_logits)
        rt_list.append(rt_logits)
        act_list.append(act_logits)
    return ptr_list, rt_list, act_list


@dataclass
class PSDPipelineResult:
    """Outputs of the complete 3A -> 3B -> LoRA merge -> 3C W4A16 Self-OPD QAT pipeline."""

    fused_model: nn.Module
    fused_heads: DualExternalHeads
    qat_model: nn.Module
    qat_heads: DualExternalHeads
    metrics: Dict[str, Any] = field(default_factory=dict)


class PSDTrainer:
    """Configurable 3-stage PyTorch trainer for Pointer-Slot Decoding."""

    def __init__(
        self,
        config: PSDTrainConfig,
        encoder: CausalPromptEncoder,
        *,
        pad_id: int = 0,
        device: Optional[torch.device | str] = None,
    ) -> None:
        if encoder.causal_order != config.causal_order:
            raise ValueError(
                f"CausalPromptEncoder.causal_order={encoder.causal_order!r} does not match "
                f"PSDTrainConfig.causal_order={config.causal_order!r}"
            )
        self.cfg = config
        self.encoder = encoder
        self.pad_id = int(pad_id)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        if self.device.type == "cuda" and self.cfg.use_amp:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self.use_amp = True
        else:
            self.amp_dtype = torch.float32
            self.use_amp = False

    @classmethod
    def build_encoder(
        cls,
        config: PSDTrainConfig,
        tokenizer: Any,
        *,
        sentinels: Any = None,
        slot_width: int = 2,
    ) -> CausalPromptEncoder:
        """Build a ``CausalPromptEncoder`` wired directly to ``config.causal_order``."""
        return CausalPromptEncoder(
            tokenizer,
            sentinels=sentinels,
            causal_order=config.causal_order,
            slot_width=slot_width,
            labeled_sentinels=config.labeled_sentinels,
        )

    def build_heads(
        self,
        hidden_size: int,
        num_routes: int,
        num_actions: int,
    ) -> DualExternalHeads:
        """Build ``DualExternalHeads`` wired directly to ``self.cfg`` architecture & Ablation A2 flags."""
        return DualExternalHeads(
            hidden_size=hidden_size,
            num_routes=num_routes,
            num_actions=num_actions,
            proj_dim=self.cfg.proj_dim,
            bottleneck=self.cfg.bottleneck,
            dropout=self.cfg.dropout,
            use_rms_norm=self.cfg.use_rms_norm,
            use_margin=self.cfg.use_margin,
            margin_mode=self.cfg.margin_mode,
            use_ptr_stats=self.cfg.use_ptr_stats,
            use_weighted_hidden=self.cfg.use_weighted_hidden,
        )

    def _validate_heads(self, heads: DualExternalHeads) -> None:
        """Ensure caller-supplied ``DualExternalHeads`` matches ``self.cfg`` architecture flags."""
        expected_margin = bool(self.cfg.use_margin) and bool(self.cfg.use_ptr_stats)
        expected_margin_mode: MarginMode = self.cfg.margin_mode if expected_margin else "none"
        mismatches: List[str] = []
        if heads.proj_dim != self.cfg.proj_dim:
            mismatches.append(f"proj_dim ({heads.proj_dim} != {self.cfg.proj_dim})")
        if heads.bottleneck != self.cfg.bottleneck:
            mismatches.append(f"bottleneck ({heads.bottleneck} != {self.cfg.bottleneck})")
        if heads.use_rms_norm != self.cfg.use_rms_norm:
            mismatches.append(f"use_rms_norm ({heads.use_rms_norm} != {self.cfg.use_rms_norm})")
        if heads.use_ptr_stats != self.cfg.use_ptr_stats:
            mismatches.append(f"use_ptr_stats ({heads.use_ptr_stats} != {self.cfg.use_ptr_stats})")
        if heads.use_margin != expected_margin:
            mismatches.append(f"use_margin ({heads.use_margin} != {expected_margin})")
        if heads.margin_mode != expected_margin_mode:
            mismatches.append(f"margin_mode ({heads.margin_mode!r} != {expected_margin_mode!r})")
        if heads.use_weighted_hidden != self.cfg.use_weighted_hidden:
            mismatches.append(
                f"use_weighted_hidden ({heads.use_weighted_hidden} != {self.cfg.use_weighted_hidden})"
            )
        if abs(float(heads.cascade.drop.p) - float(self.cfg.dropout)) > 1e-6:
            mismatches.append(f"dropout ({heads.cascade.drop.p} != {self.cfg.dropout})")
        if mismatches:
            raise ValueError(
                "DualExternalHeads does not match PSDTrainConfig: " + ", ".join(mismatches)
            )

    def attach_single_lora(self, base_model: nn.Module) -> nn.Module:
        """Attach ONE shared LoRA adapter across transformer layers."""
        lora_cfg = LoraConfig(
            r=self.cfg.lora_r,
            lora_alpha=self.cfg.lora_alpha,
            lora_dropout=self.cfg.lora_dropout,
            bias="none",
            target_modules=list(self.cfg.lora_target_modules),
        )
        return get_peft_model(base_model, lora_cfg)

    def _clone_frozen_teacher(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
    ) -> Tuple[nn.Module, DualExternalHeads]:
        t_model = copy.deepcopy(model).to(device=self.device, dtype=self.amp_dtype)
        t_model.eval()
        for p in t_model.parameters():
            p.requires_grad_(False)
        t_heads = copy.deepcopy(heads).to(device=self.device, dtype=torch.float32)
        t_heads.eval()
        for p in t_heads.parameters():
            p.requires_grad_(False)
        return t_model, t_heads

    @torch.no_grad()
    def evaluate(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
        valid_batches: Sequence[Sequence[Dict[str, Any]]],
        *,
        eval_stage2: bool = False,
    ) -> Dict[str, float]:
        model.eval()
        heads.eval()
        n_total = ptr_exact = rt_ok = act_ok = s2_tok_tot = s2_tok_ok = s2_seq_tot = s2_seq_ok = 0
        loss_ptr_sum = loss_rt_sum = loss_act_sum = loss_ar_sum = 0.0
        n_ar_batches = 0

        for batch in valid_batches:
            input_ids = collate_encoded_batch(batch, self.pad_id, self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                h, ar_logits, y_ar = forward_backbone_and_stage2(
                    model, input_ids, batch, compute_s2=eval_stage2, amp_dtype=self.amp_dtype
                )
            ptr_list, rt_list, act_list = forward_heads_batch(heads, h, batch, detach_ptr_stats=True)

            for i, item in enumerate(batch):
                n_total += 1
                y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=self.device)
                loss_ptr_sum += float(binary_bce_sum(ptr_list[i], y_ptr).item())
                loss_rt_sum += float(
                    F.cross_entropy(rt_list[i].unsqueeze(0), torch.tensor([item["y_route"]], device=self.device)).item()
                )
                loss_act_sum += float(
                    F.cross_entropy(act_list[i].unsqueeze(0), torch.tensor([item["y_action"]], device=self.device)).item()
                )
                probs = torch.sigmoid(ptr_list[i]).detach().cpu().tolist()
                hit_tau = float(getattr(heads.cascade, "hit_tau", 0.5))
                pred_slots = [idx for idx, p in enumerate(probs[1:]) if p >= hit_tau]
                gold_slots = [idx for idx, y in enumerate(item["y_ptr"][1:]) if y >= 0.5]
                if pred_slots == gold_slots:
                    ptr_exact += 1
                if int(torch.argmax(rt_list[i]).item()) == item["y_route"]:
                    rt_ok += 1
                if int(torch.argmax(act_list[i]).item()) == item["y_action"]:
                    act_ok += 1

            if eval_stage2 and ar_logits is not None and y_ar is not None:
                loss_ar_sum += float(F.cross_entropy(ar_logits.float(), y_ar).item())
                n_ar_batches += 1
                preds = torch.argmax(ar_logits, dim=-1)
                s2_tok_tot += int(y_ar.numel())
                s2_tok_ok += int((preds == y_ar).sum().item())
                offset = 0
                for item in batch:
                    if item["s2_ids"]:
                        n_t = sum(item["s2_mask"])
                        if n_t > 0:
                            s2_seq_tot += 1
                            if bool((preds[offset : offset + n_t] == y_ar[offset : offset + n_t]).all().item()):
                                s2_seq_ok += 1
                            offset += n_t

        res: Dict[str, float] = {
            "n": float(n_total),
            "ptr_exact": round(ptr_exact / max(n_total, 1), 4),
            "route_acc": round(rt_ok / max(n_total, 1), 4),
            "action_acc": round(act_ok / max(n_total, 1), 4),
            "loss_ptr": round(loss_ptr_sum / max(n_total, 1), 4),
            "loss_route": round(loss_rt_sum / max(n_total, 1), 4),
            "loss_action": round(loss_act_sum / max(n_total, 1), 4),
        }
        if eval_stage2:
            res["s2_tok_acc"] = round(s2_tok_ok / max(s2_tok_tot, 1), 4)
            res["s2_seq_exact"] = round(s2_seq_ok / max(s2_seq_tot, 1), 4)
            res["loss_ar"] = round(loss_ar_sum / max(n_ar_batches, 1), 4)
        return res

    def run_stage_3a(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
        train_samples: Sequence[CatalogSample],
        valid_samples: Sequence[CatalogSample],
    ) -> Dict[str, Any]:
        """Stage 3A: Single-LoRA + DualExternalHeads with dynamic shuffle & counterfactual toggles."""
        self._validate_heads(heads)
        t0 = time.perf_counter()
        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(model, True)
        valid_batches = build_epoch_batches(
            valid_samples,
            self.encoder,
            batch_size=self.cfg.batch_size,
            include_stage2=False,
            shuffle_candidates=False,
            shuffle_batches=False,
            seed=self.cfg.seed,
        )

        lora_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        head_named = list(heads.named_parameters())
        lora_params = [p for _, p in lora_named]
        head_params = [p for _, p in head_named]
        opt_groups = split_decay_param_groups(
            lora_named, lr=self.cfg.lr_3a_lora, weight_decay=self.cfg.weight_decay
        ) + split_decay_param_groups(
            head_named, lr=self.cfg.lr_3a_heads, weight_decay=self.cfg.weight_decay
        )
        optimizer = torch.optim.AdamW(opt_groups)

        n_pos = sum(1 for s in train_samples if s.target_slots)
        est_n = max(1, len(train_samples) + int(round(n_pos * max(0.0, self.cfg.counterfactual_ratio))))
        steps_per_ep = math.ceil(math.ceil(est_n / self.cfg.batch_size) / self.cfg.grad_accum)
        scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * self.cfg.epochs_3a))

        history: List[Dict[str, Any]] = []
        best_score = -1.0
        best_lora_state: Optional[Dict[str, torch.Tensor]] = None
        best_head_state: Optional[Dict[str, torch.Tensor]] = None

        for ep in range(1, self.cfg.epochs_3a + 1):
            rng_cf = random.Random(self.cfg.seed + ep * 13)
            ep_samples = apply_counterfactual_augmentation(
                train_samples,
                ratio=self.cfg.counterfactual_ratio,
                rng=rng_cf,
                abstain_route_idx=self.cfg.abstain_route_idx,
                abstain_action_idx=self.cfg.abstain_action_idx,
                preserve_catalog_size=self.cfg.preserve_catalog_size,
            )
            batches = build_epoch_batches(
                ep_samples,
                self.encoder,
                batch_size=self.cfg.batch_size,
                include_stage2=False,
                shuffle_candidates=self.cfg.dynamic_shuffle,
                seed=self.cfg.seed + ep * 17,
            )
            model.train()
            heads.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = len(batches)

            for step_idx, batch in enumerate(batches, start=1):
                input_ids = collate_encoded_batch(batch, self.pad_id, self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    h, _, _ = forward_backbone_and_stage2(
                        model, input_ids, batch, compute_s2=False, amp_dtype=self.amp_dtype
                    )
                ptr_list, rt_list, act_list = forward_heads_batch(heads, h, batch, detach_ptr_stats=True)

                l_ptr = torch.zeros((), device=self.device, dtype=torch.float32)
                l_con = torch.zeros((), device=self.device, dtype=torch.float32)
                l_rt = torch.zeros((), device=self.device, dtype=torch.float32)
                l_act = torch.zeros((), device=self.device, dtype=torch.float32)
                for i, item in enumerate(batch):
                    y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=self.device)
                    l_ptr = l_ptr + binary_bce_sum(ptr_list[i], y_ptr)
                    if self.cfg.lambda_contrast > 0.0:
                        l_con = l_con + multi_positive_contrastive_loss(ptr_list[i], y_ptr)
                    l_rt = l_rt + F.cross_entropy(
                        rt_list[i].unsqueeze(0), torch.tensor([item["y_route"]], device=self.device)
                    )
                    l_act = l_act + F.cross_entropy(
                        act_list[i].unsqueeze(0), torch.tensor([item["y_action"]], device=self.device)
                    )

                bsz = float(len(batch))
                total_l = (l_ptr + self.cfg.lambda_contrast * l_con + l_rt + l_act) / bsz
                win_len = _accum_window_len(step_idx, n_batches, self.cfg.grad_accum)
                (total_l / float(win_len)).backward()
                loss_sum += float(total_l.item())

                if step_idx % self.cfg.grad_accum == 0 or step_idx == n_batches:
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, self.cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            val = self.evaluate(model, heads, valid_batches, eval_stage2=False)
            score = val["ptr_exact"] + val["route_acc"] + val["action_acc"]
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_sum / max(n_batches, 1), 4),
                    "n_train_samples": len(ep_samples),
                    "valid": val,
                }
            )
            if score >= best_score:
                best_score = score
                best_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
                best_head_state = {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}

        if best_lora_state is not None and best_head_state is not None:
            model.load_state_dict(best_lora_state, strict=False)
            heads.load_state_dict(best_head_state)
        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(model, False)

        return {
            "stage": "3A",
            "wall_sec": round(time.perf_counter() - t0, 3),
            "best_score": round(best_score, 4),
            "history": history,
        }

    def run_stage_3b(
        self,
        model: nn.Module,
        heads: DualExternalHeads,
        teacher_3a_model: nn.Module,
        teacher_3a_heads: DualExternalHeads,
        train_samples: Sequence[CatalogSample],
        valid_samples: Sequence[CatalogSample],
    ) -> Dict[str, Any]:
        """Stage 3B: Joint Stage-1 + Stage-2 AR (lambda_ar) + Pointer-KL anchor (lambda_kl)."""
        self._validate_heads(heads)
        t0 = time.perf_counter()
        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(model, True)
        valid_batches = build_epoch_batches(
            valid_samples,
            self.encoder,
            batch_size=self.cfg.batch_size,
            include_stage2=True,
            shuffle_candidates=False,
            shuffle_batches=False,
            seed=self.cfg.seed,
        )

        lora_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        head_named = list(heads.named_parameters())
        lora_params = [p for _, p in lora_named]
        head_params = [p for _, p in head_named]
        opt_groups = split_decay_param_groups(
            lora_named, lr=self.cfg.lr_3b_lora, weight_decay=self.cfg.weight_decay
        ) + split_decay_param_groups(
            head_named, lr=self.cfg.lr_3b_heads, weight_decay=self.cfg.weight_decay
        )
        optimizer = torch.optim.AdamW(opt_groups)

        n_pos = sum(1 for s in train_samples if s.target_slots)
        est_n = max(1, len(train_samples) + int(round(n_pos * max(0.0, self.cfg.counterfactual_ratio))))
        steps_per_ep = math.ceil(math.ceil(est_n / self.cfg.batch_size) / self.cfg.grad_accum)
        scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * self.cfg.epochs_3b))

        history: List[Dict[str, Any]] = []
        best_score = -1.0
        best_lora_state: Optional[Dict[str, torch.Tensor]] = None
        best_head_state: Optional[Dict[str, torch.Tensor]] = None

        for ep in range(1, self.cfg.epochs_3b + 1):
            rng_cf = random.Random(self.cfg.seed + 100 + ep * 19)
            ep_samples = apply_counterfactual_augmentation(
                train_samples,
                ratio=self.cfg.counterfactual_ratio,
                rng=rng_cf,
                abstain_route_idx=self.cfg.abstain_route_idx,
                abstain_action_idx=self.cfg.abstain_action_idx,
                preserve_catalog_size=self.cfg.preserve_catalog_size,
            )
            batches = build_epoch_batches(
                ep_samples,
                self.encoder,
                batch_size=self.cfg.batch_size,
                include_stage2=True,
                shuffle_candidates=self.cfg.dynamic_shuffle,
                seed=self.cfg.seed + 100 + ep * 31,
            )
            model.train()
            heads.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = len(batches)

            for step_idx, batch in enumerate(batches, start=1):
                input_ids = collate_encoded_batch(batch, self.pad_id, self.device)

                t_ptr_list: Optional[List[torch.Tensor]] = None
                if self.cfg.lambda_kl > 0.0:
                    max_s1_len = max(int(item["s1_len"]) for item in batch)
                    t_input_ids = input_ids[:, :max_s1_len]
                    with torch.no_grad():
                        with torch.amp.autocast(
                            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                        ):
                            h_t, _, _ = forward_backbone_and_stage2(
                                teacher_3a_model, t_input_ids, batch, compute_s2=False, amp_dtype=self.amp_dtype
                            )
                        t_ptr_list = [
                            teacher_3a_heads.pointer(h_t[i, item["dec_cand_pos"]], h_t[i, item["opt_pos"]])
                            for i, item in enumerate(batch)
                        ]

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    h_s, ar_logits, y_ar = forward_backbone_and_stage2(
                        model, input_ids, batch, compute_s2=True, amp_dtype=self.amp_dtype
                    )
                ptr_list, rt_list, act_list = forward_heads_batch(heads, h_s, batch, detach_ptr_stats=True)

                l_s1 = torch.zeros((), device=self.device, dtype=torch.float32)
                l_kl = torch.zeros((), device=self.device, dtype=torch.float32)
                for i, item in enumerate(batch):
                    y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=self.device)
                    l_s1 = (
                        l_s1
                        + binary_bce_sum(ptr_list[i], y_ptr)
                        + F.cross_entropy(rt_list[i].unsqueeze(0), torch.tensor([item["y_route"]], device=self.device))
                        + F.cross_entropy(
                            act_list[i].unsqueeze(0), torch.tensor([item["y_action"]], device=self.device)
                        )
                    )
                    if t_ptr_list is not None:
                        l_kl = l_kl + binary_kl_sum(t_ptr_list[i], ptr_list[i], mode="forward")

                bsz = float(len(batch))
                l_s1 = l_s1 / bsz
                l_kl = l_kl / bsz
                if ar_logits is not None and y_ar is not None:
                    l_ar = F.cross_entropy(ar_logits.float(), y_ar)
                else:
                    l_ar = torch.zeros((), device=self.device, dtype=torch.float32)

                total_l = l_s1 + self.cfg.lambda_ar * l_ar + self.cfg.lambda_kl * l_kl
                win_len = _accum_window_len(step_idx, n_batches, self.cfg.grad_accum)
                (total_l / float(win_len)).backward()
                loss_sum += float(total_l.item())

                if step_idx % self.cfg.grad_accum == 0 or step_idx == n_batches:
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, self.cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            val = self.evaluate(model, heads, valid_batches, eval_stage2=True)
            score = val["ptr_exact"] + val["route_acc"] + val["action_acc"] + val.get("s2_seq_exact", 0.0)
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_sum / max(n_batches, 1), 4),
                    "valid": val,
                }
            )
            if score >= best_score:
                best_score = score
                best_lora_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}
                best_head_state = {k: v.detach().cpu().clone() for k, v in heads.state_dict().items()}

        if best_lora_state is not None and best_head_state is not None:
            model.load_state_dict(best_lora_state, strict=False)
            heads.load_state_dict(best_head_state)
        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(model, False)

        return {
            "stage": "3B",
            "wall_sec": round(time.perf_counter() - t0, 3),
            "best_score": round(best_score, 4),
            "history": history,
        }

    def run_stage_3c_qat(
        self,
        fused_model: nn.Module,
        fused_heads: DualExternalHeads,
        train_samples: Sequence[CatalogSample],
        valid_samples: Sequence[CatalogSample],
    ) -> Tuple[nn.Module, DualExternalHeads, Dict[str, Any]]:
        """Stage 3C: W4A16 STE Self-OPD QAT (Stage-2 Top-K Reverse KL + Stage-1 KL preservation)."""
        self._validate_heads(fused_heads)
        t0 = time.perf_counter()
        freeze_s1 = bool(self.cfg.freeze_stage1_in_3c)
        s1_kl_w = (
            float(self.cfg.s1_kl_weight)
            if self.cfg.s1_kl_weight is not None
            else (2.0 if freeze_s1 else 1.0)
        )
        s1_gt_w = (
            float(self.cfg.s1_gt_weight)
            if self.cfg.s1_gt_weight is not None
            else (0.15 if freeze_s1 else 0.30)
        )

        valid_batches = build_epoch_batches(
            valid_samples,
            self.encoder,
            batch_size=self.cfg.qat_batch_size,
            include_stage2=True,
            shuffle_candidates=False,
            shuffle_batches=False,
            seed=self.cfg.seed,
        )

        teacher_model, teacher_heads = self._clone_frozen_teacher(fused_model, fused_heads)

        student_model = copy.deepcopy(fused_model).to(device=self.device, dtype=torch.float32)
        for p in student_model.parameters():
            p.requires_grad_(True)
        n_wrapped = wrap_model_w4a16_ste(
            student_model,
            group_size=self.cfg.quant_group_size,
            bits=self.cfg.quant_bits,
            quantize_embed=self.cfg.quantize_embed,
        )

        student_heads = copy.deepcopy(fused_heads).to(device=self.device, dtype=torch.float32)
        for p in student_heads.parameters():
            p.requires_grad_(not freeze_s1)

        ptq_valid = self.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)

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

        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(student_model, True)

        backbone_named = list(student_model.named_parameters())
        head_named = [] if freeze_s1 else list(student_heads.named_parameters())
        backbone_params = [p for _, p in backbone_named]
        head_params = [p for _, p in head_named]
        opt_groups: List[Dict[str, Any]] = split_decay_param_groups(
            backbone_named, lr=self.cfg.lr_3c_backbone, weight_decay=self.cfg.weight_decay
        )
        if head_named:
            opt_groups.extend(
                split_decay_param_groups(
                    head_named, lr=self.cfg.lr_3c_heads, weight_decay=self.cfg.weight_decay
                )
            )
        if self.device.type == "cuda":
            try:
                optimizer = torch.optim.AdamW(opt_groups, fused=True, foreach=False)
            except (RuntimeError, TypeError):
                optimizer = torch.optim.AdamW(opt_groups, foreach=False)
        else:
            optimizer = torch.optim.AdamW(opt_groups, foreach=False)

        qat_bs = max(1, self.cfg.qat_batch_size)
        n_pos = sum(1 for s in train_samples if s.target_slots)
        est_n = max(1, len(train_samples) + int(round(n_pos * max(0.0, self.cfg.counterfactual_ratio))))
        steps_per_ep = math.ceil(math.ceil(est_n / qat_bs) / self.cfg.grad_accum)
        scheduler = _make_cosine_scheduler(optimizer, max(1, steps_per_ep * self.cfg.epochs_3c), min_ratio=0.10)
        opd_temp = max(float(self.cfg.opd_temperature), 1e-6)

        history: List[Dict[str, Any]] = []

        for ep in range(1, self.cfg.epochs_3c + 1):
            rng_cf = random.Random(self.cfg.seed + 300 + ep * 29)
            ep_samples = apply_counterfactual_augmentation(
                train_samples,
                ratio=self.cfg.counterfactual_ratio,
                rng=rng_cf,
                abstain_route_idx=self.cfg.abstain_route_idx,
                abstain_action_idx=self.cfg.abstain_action_idx,
                preserve_catalog_size=self.cfg.preserve_catalog_size,
            )
            batches = build_epoch_batches(
                ep_samples,
                self.encoder,
                batch_size=qat_bs,
                include_stage2=True,
                shuffle_candidates=self.cfg.dynamic_shuffle,
                seed=self.cfg.seed + 300 + ep * 43,
            )
            student_model.train()
            if freeze_s1:
                student_heads.eval()
            else:
                student_heads.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            n_batches = len(batches)
            ga = max(1, int(self.cfg.grad_accum))
            mid_step: Optional[int] = None
            if n_batches >= 2:
                cand_mid = ((n_batches // 2) // ga) * ga
                if cand_mid < 1:
                    cand_mid = ga
                if cand_mid < n_batches:
                    mid_step = cand_mid

            for step_idx, batch in enumerate(batches, start=1):
                input_ids = collate_encoded_batch(batch, self.pad_id, self.device)

                with torch.no_grad():
                    with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                        h_t, ar_t, _ = forward_backbone_and_stage2(
                            teacher_model, input_ids, batch, compute_s2=True, amp_dtype=self.amp_dtype
                        )
                    t_ptr, t_rt, t_act = forward_heads_batch(teacher_heads, h_t, batch, detach_ptr_stats=True)

                with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                    h_s, ar_s, y_ar = forward_backbone_and_stage2(
                        student_model, input_ids, batch, compute_s2=True, amp_dtype=self.amp_dtype
                    )
                s_ptr, s_rt, s_act = forward_heads_batch(student_heads, h_s, batch, detach_ptr_stats=True)

                l_s1_kl = torch.zeros((), device=self.device, dtype=torch.float32)
                l_s1_gt = torch.zeros((), device=self.device, dtype=torch.float32)
                for i, item in enumerate(batch):
                    y_ptr = torch.tensor(item["y_ptr"], dtype=torch.float32, device=self.device)
                    l_s1_kl = (
                        l_s1_kl
                        + binary_kl_sum(t_ptr[i], s_ptr[i], mode="forward")
                        + categorical_kl(t_rt[i], s_rt[i], mode="forward")
                        + categorical_kl(t_act[i], s_act[i], mode="forward")
                    )
                    l_s1_gt = (
                        l_s1_gt
                        + binary_bce_sum(s_ptr[i], y_ptr)
                        + F.cross_entropy(s_rt[i].unsqueeze(0), torch.tensor([item["y_route"]], device=self.device))
                        + F.cross_entropy(s_act[i].unsqueeze(0), torch.tensor([item["y_action"]], device=self.device))
                    )

                bsz = float(len(batch))
                l_s1_kl = l_s1_kl / bsz
                l_s1_gt = l_s1_gt / bsz

                if ar_s is not None and ar_t is not None and y_ar is not None:
                    l_rkl = topk_reverse_kl(ar_s, ar_t, k=self.cfg.opd_topk, temperature=opd_temp)
                    l_ar_gt = F.cross_entropy(ar_s.float(), y_ar)
                else:
                    l_rkl = torch.zeros((), device=self.device, dtype=torch.float32)
                    l_ar_gt = torch.zeros((), device=self.device, dtype=torch.float32)

                total_l = s1_kl_w * l_s1_kl + s1_gt_w * l_s1_gt + 1.0 * l_rkl + self.cfg.ar_gt_weight * l_ar_gt
                win_len = _accum_window_len(step_idx, n_batches, self.cfg.grad_accum)
                (total_l / float(win_len)).backward()
                loss_sum += float(total_l.item())

                if step_idx % self.cfg.grad_accum == 0 or step_idx == n_batches:
                    torch.nn.utils.clip_grad_norm_(backbone_params + head_params, self.cfg.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                if mid_step is not None and step_idx == mid_step:
                    val_mid = self.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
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
                        best_model_state = {
                            k: v.detach().cpu().clone() for k, v in student_model.state_dict().items()
                        }
                        best_head_state = {
                            k: v.detach().cpu().clone() for k, v in student_heads.state_dict().items()
                        }
                    student_model.train()
                    if freeze_s1:
                        student_heads.eval()
                    else:
                        student_heads.train()

            val = self.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
            score = _psd_valid_score(val)
            history.append(
                {
                    "epoch": ep,
                    "step": n_batches,
                    "train_loss": round(loss_sum / max(n_batches, 1), 4),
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

        if self.cfg.gradient_checkpointing:
            _set_gradient_checkpointing(student_model, False)

        final_valid = self.evaluate(student_model, student_heads, valid_batches, eval_stage2=True)
        n_unwrapped = unwrap_model_w4a16_ste(student_model)
        del teacher_model, teacher_heads, optimizer, scheduler, best_model_state, best_head_state
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        stats = {
            "stage": "3C_QAT",
            "qat_mode": "standard",
            "qat_optimizer": "AdamW (FP32 master weights, foreach=False)",
            "optimizer_foreach": False,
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

    def fit_full_pipeline(
        self,
        base_model: nn.Module,
        heads: Optional[DualExternalHeads],
        train_samples: Sequence[CatalogSample],
        valid_samples: Sequence[CatalogSample],
        *,
        num_routes: int = 3,
        num_actions: int = 10,
    ) -> PSDPipelineResult:
        """Run full Stage 3A -> Stage 3B -> LoRA merge -> Stage 3C W4A16 Self-OPD QAT."""
        if heads is None:
            hidden_size = int(getattr(getattr(base_model, "config", None), "hidden_size"))
            heads = self.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions)
        self._validate_heads(heads)
        peft_model = self.attach_single_lora(base_model).to(self.device)
        heads = heads.to(self.device)

        s3a = self.run_stage_3a(peft_model, heads, train_samples, valid_samples)
        t3a_model, t3a_heads = self._clone_frozen_teacher(peft_model, heads)
        s3b = self.run_stage_3b(peft_model, heads, t3a_model, t3a_heads, train_samples, valid_samples)
        del t3a_model, t3a_heads

        fused_model = peft_model.merge_and_unload()
        fused_heads = copy.deepcopy(heads)
        qat_model, qat_heads, s3c = self.run_stage_3c_qat(fused_model, fused_heads, train_samples, valid_samples)

        return PSDPipelineResult(
            fused_model=fused_model,
            fused_heads=fused_heads,
            qat_model=qat_model,
            qat_heads=qat_heads,
            metrics={"stage_3a": s3a, "stage_3b": s3b, "stage_3c": s3c},
        )
