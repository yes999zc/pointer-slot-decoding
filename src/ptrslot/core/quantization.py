"""Bit-exact PyTorch W4A16 affine STE fake-quantization wrappers (MLX/MNN grid parity).

Implements zero-point-aligned affine group quantization (default ``group_size=64, bits=4``)
matching ``mlx.core.quantize(..., mode="affine")`` to ``< 1e-8``:
  - ``fake_quant_affine`` / ``ste_fake_quant_affine``
  - ``W4A16STELinear`` & ``W4A16STEEmbedding`` (with ``as_linear()`` for tied LM heads)
  - ``wrap_model_w4a16_ste`` / ``unwrap_model_w4a16_ste`` / ``set_w4a16_ste_enabled``
  - ``quantize_tensor_affine_static`` / ``dequantize_tensor_affine_static`` / ``check_ste_static_parity``
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_tensor_affine_static(
    w: torch.Tensor,
    group_size: int = 64,
    bits: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a weight tensor on the exact zero-point-aligned affine grid.

    Returns:
        (q_int, scales, biases) where ``q_int`` has integer levels in ``[0, 2^bits - 1]``
        with shape ``[..., group_size]``, and ``scales`` / ``biases`` have shape ``[..., 1]``.
    """
    orig_shape = w.shape
    if orig_shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {orig_shape[-1]} is not divisible by group_size={group_size}")
    if not (1 <= bits <= 8):
        raise ValueError(f"Unsupported bits={bits}; expected integer in [1, 8]")

    g = w.float().reshape(-1, group_size)
    w_min = g.amin(dim=-1, keepdim=True)
    w_max = g.amax(dim=-1, keepdim=True)
    n_bins = float((1 << bits) - 1)
    raw_scale = (w_max - w_min) / n_bins
    use_max = w_max.abs() > w_min.abs()
    bi = torch.where(use_max, w_max, w_min)
    sc = torch.where(use_max, -raw_scale, raw_scale)

    # Zero-point grid alignment (matches MLX affine quantization to < 1e-8)
    nonzero = sc.abs() >= 1e-12
    safe_sc = torch.where(nonzero, sc, torch.ones_like(sc))
    k = torch.round(-bi / safe_sc)
    valid_k = nonzero & (k != 0)
    safe_k = torch.where(valid_k, k, torch.ones_like(k))
    sc = torch.where(valid_k, -bi / safe_k, sc)

    nonzero2 = sc.abs() >= 1e-12
    safe_sc2 = torch.where(nonzero2, sc, torch.ones_like(sc))
    q = torch.clamp(torch.round((g - bi) / safe_sc2), 0.0, n_bins)
    q_int = q.to(torch.uint8)
    return q_int, sc, bi


def dequantize_tensor_affine_static(
    q_int: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    orig_shape: Tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct dequantized tensor from ``(q_int, scales, biases)``."""
    nonzero = scales.abs() >= 1e-12
    deq = torch.where(nonzero, q_int.float() * scales + biases, biases)
    return deq.reshape(orig_shape).to(dtype)


_CHUNK_ROW_THRESHOLD = 16384
_CHUNK_ELEM_THRESHOLD = 32_000_000
_DEFAULT_ROW_CHUNK_SIZE = 4096


def _should_chunk_weight(
    w: torch.Tensor,
    *,
    row_threshold: int = _CHUNK_ROW_THRESHOLD,
    elem_threshold: int = _CHUNK_ELEM_THRESHOLD,
) -> bool:
    return w.ndim >= 2 and (w.shape[0] > row_threshold or w.numel() > elem_threshold)


def _compute_row_chunk_size(w: torch.Tensor, row_chunk_size: int = _DEFAULT_ROW_CHUNK_SIZE) -> int:
    if w.ndim < 2 or w.shape[0] <= 0:
        return 1
    row_elems = max(1, w.numel() // w.shape[0])
    # Cap each chunk at <= 16M elems (~64 MB FP32 tensor, <0.35 GB peak transient VRAM)
    max_rows_by_elems = max(1, 16_777_216 // row_elems)
    return max(1, min(int(row_chunk_size), max_rows_by_elems))


def fake_quant_affine(
    w: torch.Tensor,
    group_size: int = 64,
    bits: int = 4,
    *,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK_SIZE,
    force_chunked: bool = False,
) -> torch.Tensor:
    """Bit-exact affine fake quantization matching static quantize->dequantize.

    For large matrices (e.g., 8B untied ``lm_head`` / ``embed_tokens`` of shape ``[151936, 4096]``),
    processes rows in chunks so peak transient FP32 VRAM stays ``< 0.5 GB`` instead of ``~9.8 GB``.
    """
    if w.shape[-1] % group_size != 0:
        raise ValueError(f"Last dimension {w.shape[-1]} is not divisible by group_size={group_size}")
    if not (1 <= bits <= 8):
        raise ValueError(f"Unsupported bits={bits}; expected integer in [1, 8]")

    if w.ndim >= 2 and (force_chunked or _should_chunk_weight(w)):
        chunk_rows = _compute_row_chunk_size(w, row_chunk_size=row_chunk_size)
        out = torch.empty_like(w)
        n_rows = int(w.shape[0])
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            chunk = w[start:end]
            q_int, scales, biases = quantize_tensor_affine_static(chunk, group_size=group_size, bits=bits)
            out[start:end].copy_(
                dequantize_tensor_affine_static(q_int, scales, biases, tuple(chunk.shape), dtype=w.dtype)
            )
        return out

    q_int, scales, biases = quantize_tensor_affine_static(w, group_size=group_size, bits=bits)
    return dequantize_tensor_affine_static(q_int, scales, biases, tuple(w.shape), dtype=w.dtype)


class _STEFakeQuantAffineFn(torch.autograd.Function):
    """Memory-efficient STE fake-quant avoiding extra full-weight ``w + (w_q - w).detach()`` copies."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        w: torch.Tensor,
        group_size: int,
        bits: int,
        row_chunk_size: int,
        force_chunked: bool,
    ) -> torch.Tensor:
        del ctx
        return fake_quant_affine(
            w,
            group_size=group_size,
            bits=bits,
            row_chunk_size=row_chunk_size,
            force_chunked=force_chunked,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None]:  # type: ignore[override]
        del ctx
        return grad_output, None, None, None, None


def ste_fake_quant_affine(
    w: torch.Tensor,
    group_size: int = 64,
    bits: int = 4,
    *,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK_SIZE,
    force_chunked: bool = False,
) -> torch.Tensor:
    """Straight-through estimator (STE) wrapper around ``fake_quant_affine``."""
    return _STEFakeQuantAffineFn.apply(w, int(group_size), int(bits), int(row_chunk_size), bool(force_chunked))


class _ChunkedW4A16STELinearFn(torch.autograd.Function):
    """Row-chunked W4A16 STE linear op keeping huge ``lm_head`` peak transient VRAM < 0.5 GB.

    Never materializes the full quantized weight matrix ``w_q`` or saves ``w_q`` in autograd.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        group_size: int,
        bits: int,
        row_chunk_size: int,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight, bias)
        ctx.group_size = int(group_size)
        ctx.bits = int(bits)
        ctx.row_chunk_size = int(row_chunk_size)

        in_features = int(weight.shape[1])
        out_features = int(weight.shape[0])
        x_2d = x.reshape(-1, in_features)
        out_2d = torch.empty((x_2d.shape[0], out_features), device=x.device, dtype=x.dtype)
        chunk_rows = _compute_row_chunk_size(weight, row_chunk_size=row_chunk_size)

        for start in range(0, out_features, chunk_rows):
            end = min(start + chunk_rows, out_features)
            w_q_chunk = fake_quant_affine(
                weight[start:end], group_size=group_size, bits=bits, row_chunk_size=chunk_rows
            ).to(x.dtype)
            b_chunk = bias[start:end].to(x.dtype) if bias is not None else None
            out_2d[:, start:end] = F.linear(x_2d, w_q_chunk, b_chunk)

        return out_2d.reshape(*x.shape[:-1], out_features)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], None, None, None]:
        x, weight, bias = ctx.saved_tensors
        group_size = int(ctx.group_size)
        bits = int(ctx.bits)
        row_chunk_size = int(ctx.row_chunk_size)

        in_features = int(weight.shape[1])
        out_features = int(weight.shape[0])
        x_2d = x.reshape(-1, in_features)
        go_2d = grad_output.reshape(-1, out_features).to(x.dtype)
        chunk_rows = _compute_row_chunk_size(weight, row_chunk_size=row_chunk_size)

        needs_x = bool(ctx.needs_input_grad[0])
        needs_w = bool(ctx.needs_input_grad[1])
        needs_b = bool(bias is not None and ctx.needs_input_grad[2])

        grad_x_2d: Optional[torch.Tensor] = (
            torch.zeros((x_2d.shape[0], in_features), device=x.device, dtype=torch.float32) if needs_x else None
        )
        grad_w: Optional[torch.Tensor] = torch.empty_like(weight) if needs_w else None

        for start in range(0, out_features, chunk_rows):
            end = min(start + chunk_rows, out_features)
            go_chunk = go_2d[:, start:end]
            if grad_x_2d is not None:
                w_q_chunk = fake_quant_affine(
                    weight[start:end], group_size=group_size, bits=bits, row_chunk_size=chunk_rows
                ).to(x.dtype)
                grad_x_2d.add_(torch.matmul(go_chunk, w_q_chunk).float())
            if grad_w is not None:
                gw_chunk = torch.matmul(go_chunk.transpose(0, 1), x_2d)
                grad_w[start:end].copy_(gw_chunk.to(weight.dtype))

        grad_x = grad_x_2d.to(x.dtype).reshape_as(x) if grad_x_2d is not None else None
        grad_b = go_2d.sum(dim=0).to(bias.dtype) if (needs_b and bias is not None) else None
        return grad_x, grad_w, grad_b, None, None, None


def w4a16_ste_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    group_size: int = 64,
    bits: int = 4,
    row_chunk_size: int = _DEFAULT_ROW_CHUNK_SIZE,
    force_chunked: bool = False,
) -> torch.Tensor:
    """Apply W4A16 STE linear projection, auto-chunking huge vocab heads to keep transient VRAM < 0.5 GB."""
    if force_chunked or _should_chunk_weight(weight):
        return _ChunkedW4A16STELinearFn.apply(x, weight, bias, int(group_size), int(bits), int(row_chunk_size))
    w = ste_fake_quant_affine(weight, group_size=group_size, bits=bits, row_chunk_size=row_chunk_size)
    b = bias.to(x.dtype) if bias is not None else None
    return F.linear(x, w.to(x.dtype), b)


def check_ste_static_parity(
    w: torch.Tensor,
    group_size: int = 64,
    bits: int = 4,
) -> Dict[str, float | bool]:
    """Verify bit-exact parity between STE fake-quant and static quantize->dequantize."""
    w_ste = ste_fake_quant_affine(w, group_size=group_size, bits=bits)
    q_int, scales, biases = quantize_tensor_affine_static(w, group_size=group_size, bits=bits)
    w_static = dequantize_tensor_affine_static(q_int, scales, biases, tuple(w.shape), dtype=w.dtype)
    max_diff = float((w_ste.float() - w_static.float()).abs().max().item())
    return {
        "max_abs_diff": max_diff,
        "exact_match": max_diff == 0.0,
    }


class W4A16STELinear(nn.Module):
    """Drop-in wrapper for ``nn.Linear`` applying affine STE fake quantization to weights."""

    def __init__(self, linear: nn.Linear, group_size: int = 64, bits: int = 4) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.weight = linear.weight
        self.bias = linear.bias
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            b = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, self.weight.to(x.dtype), b)
        return w4a16_ste_linear(x, self.weight, self.bias, group_size=self.group_size, bits=self.bits)

    def to_linear(self) -> nn.Linear:
        lin = nn.Linear(self.in_features, self.out_features, bias=(self.bias is not None))
        lin.weight = self.weight
        lin.bias = self.bias
        return lin


class W4A16STEEmbedding(nn.Module):
    """Drop-in wrapper for ``nn.Embedding`` applying affine STE fake quantization (supports tied LM head)."""

    def __init__(self, emb: nn.Embedding, group_size: int = 64, bits: int = 4) -> None:
        super().__init__()
        self.num_embeddings = emb.num_embeddings
        self.embedding_dim = emb.embedding_dim
        self.padding_idx = emb.padding_idx
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.weight = emb.weight
        self.enabled = True

    def _quant_weight(self) -> torch.Tensor:
        return ste_fake_quant_affine(self.weight, self.group_size, self.bits) if self.enabled else self.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        w_q = self._quant_weight()
        return F.embedding(input_ids, w_q, padding_idx=self.padding_idx)

    def as_linear(self, x: torch.Tensor) -> torch.Tensor:
        """Apply tied LM head projection using the exact same STE-quantized embedding weight."""
        if not self.enabled:
            return F.linear(x, self.weight.to(x.dtype))
        return w4a16_ste_linear(x, self.weight, None, group_size=self.group_size, bits=self.bits)

    def to_embedding(self) -> nn.Embedding:
        emb = nn.Embedding(self.num_embeddings, self.embedding_dim, padding_idx=self.padding_idx)
        emb.weight = self.weight
        return emb


_DEFAULT_LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _get_inner_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        model = model.base_model.model
    return model


def wrap_model_w4a16_ste(
    model: nn.Module,
    group_size: int = 64,
    bits: int = 4,
    quantize_embed: bool = True,
    target_linear_names: Optional[Sequence[str]] = None,
    quantize_lm_head: Optional[bool] = None,
) -> int:
    """Replace quantizable transformer ``nn.Linear``, ``embed_tokens``, and ``lm_head`` with STE wrappers.

    Ensures 100% parity between Stage-3C QAT and ``prepare_w4a16_eval_model`` on both tied
    (0.3B / 4B) and untied (8B ``tie_word_embeddings=False``) backbones.
    """
    root = _get_inner_model(model)
    names = set(target_linear_names if target_linear_names is not None else _DEFAULT_LINEAR_NAMES)
    count = 0

    backbone = getattr(root, "model", root)
    if quantize_embed and hasattr(backbone, "embed_tokens"):
        emb = getattr(backbone, "embed_tokens")
        if isinstance(emb, nn.Embedding) and emb.embedding_dim % group_size == 0:
            setattr(backbone, "embed_tokens", W4A16STEEmbedding(emb, group_size=group_size, bits=bits))
            count += 1

    layers = getattr(backbone, "layers", None)
    if layers is not None:
        for layer in layers:
            for parent_attr in ("self_attn", "mlp"):
                parent = getattr(layer, parent_attr, None)
                if parent is None:
                    continue
                for child_name, child in list(parent.named_children()):
                    if child_name in names and isinstance(child, nn.Linear) and child.in_features % group_size == 0:
                        setattr(parent, child_name, W4A16STELinear(child, group_size=group_size, bits=bits))
                        count += 1
    else:
        # Generic fallback for non-standard module trees
        for _mod_name, module in list(root.named_modules()):
            for child_name, child in list(module.named_children()):
                if child_name in names and isinstance(child, nn.Linear) and child.in_features % group_size == 0:
                    setattr(module, child_name, W4A16STELinear(child, group_size=group_size, bits=bits))
                    count += 1

    # Wrap lm_head symmetrically (handles BOTH untied 8B lm_head and tied embed_tokens parity!)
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


def get_w4a16_quantized_module_names(model: nn.Module) -> Set[str]:
    """Return the exact set of qualified module names wrapped with ``W4A16STELinear`` / ``W4A16STEEmbedding``."""
    root = _get_inner_model(model)
    return {
        name
        for name, mod in root.named_modules()
        if isinstance(mod, (W4A16STELinear, W4A16STEEmbedding))
    }


def unwrap_model_w4a16_ste(model: nn.Module) -> int:
    """Unwrap all ``W4A16STELinear`` and ``W4A16STEEmbedding`` modules back to plain PyTorch layers."""
    root = _get_inner_model(model)
    count = 0
    for _mod_name, module in list(root.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, W4A16STELinear):
                setattr(module, child_name, child.to_linear())
                count += 1
            elif isinstance(child, W4A16STEEmbedding):
                setattr(module, child_name, child.to_embedding())
                count += 1
    # Re-tie weights if the HF model config specifies tied embeddings
    cfg = getattr(root, "config", None)
    if cfg is not None and getattr(cfg, "tie_word_embeddings", False) and hasattr(root, "tie_weights"):
        root.tie_weights()
    return count


def set_w4a16_ste_enabled(model: nn.Module, enabled: bool) -> None:
    """Toggle STE fake quantization on/off across all wrapped layers."""
    for mod in model.modules():
        if isinstance(mod, (W4A16STELinear, W4A16STEEmbedding)):
            mod.enabled = bool(enabled)
