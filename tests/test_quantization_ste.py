"""Tests for bit-exact PyTorch W4A16 STE fake-quantization wrappers & MLX grid parity."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from ptrslot.backends.mlx_parity import MLX_AVAILABLE, verify_pytorch_mlx_w4a16_parity
from ptrslot.core.quantization import (
    W4A16STEEmbedding,
    W4A16STELinear,
    check_ste_static_parity,
    set_w4a16_ste_enabled,
    ste_fake_quant_affine,
    unwrap_model_w4a16_ste,
    wrap_model_w4a16_ste,
)
from tests.conftest import make_tiny_qwen3


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("group_size", [32, 64])
def test_ste_vs_static_bit_exact_parity(bits: int, group_size: int) -> None:
    torch.manual_seed(bits * 100 + group_size)
    w = torch.randn(32, 128, dtype=torch.float32) * 0.25
    parity = check_ste_static_parity(w, group_size=group_size, bits=bits)
    assert parity["exact_match"] is True
    assert parity["max_abs_diff"] == 0.0


def test_ste_gradient_flow_linear_and_embedding() -> None:
    torch.manual_seed(9)
    lin = nn.Linear(64, 32, bias=True)
    ste_lin = W4A16STELinear(lin, group_size=64, bits=4)

    x = torch.randn(4, 64, requires_grad=True)
    y = ste_lin(x)
    loss = y.pow(2).mean()
    loss.backward()

    assert ste_lin.weight.grad is not None
    assert torch.isfinite(ste_lin.weight.grad).all()
    assert ste_lin.weight.grad.abs().sum().item() > 0.0
    assert x.grad is not None and x.grad.abs().sum().item() > 0.0

    # Embedding lookup + tied as_linear gradient flow
    emb = nn.Embedding(16, 64)
    ste_emb = W4A16STEEmbedding(emb, group_size=64, bits=4)
    ids = torch.tensor([[1, 3, 5]])
    h = ste_emb(ids)
    logits = ste_emb.as_linear(h)
    logits.pow(2).mean().backward()
    assert ste_emb.weight.grad is not None
    assert torch.isfinite(ste_emb.weight.grad).all()
    assert ste_emb.weight.grad.abs().sum().item() > 0.0

    # Verify raw STE identity gradient dL/dw == dL/dw_q
    w = torch.randn(8, 64, requires_grad=True)
    w_q = ste_fake_quant_affine(w, group_size=64, bits=4)
    (w_q * 2.5).sum().backward()
    assert torch.allclose(w.grad, torch.full_like(w, 2.5))


def test_wrap_and_unwrap_model_w4a16_ste() -> None:
    torch.manual_seed(3)
    model = make_tiny_qwen3(vocab_size=256, hidden_size=128)
    n_wrapped = wrap_model_w4a16_ste(model, group_size=64, bits=4, quantize_embed=True)
    # 2 layers * 7 linear projections + 1 embed_tokens + 1 lm_head = 16 (exact QAT == Eval parity)
    assert n_wrapped == 16
    assert isinstance(model.model.embed_tokens, W4A16STEEmbedding)
    assert isinstance(model.lm_head, W4A16STELinear)
    assert isinstance(model.model.layers[0].self_attn.q_proj, W4A16STELinear)

    x = torch.tensor([[1, 2, 3, 4]])
    out_q = model.model(input_ids=x).last_hidden_state
    set_w4a16_ste_enabled(model, False)
    out_fp = model.model(input_ids=x).last_hidden_state
    assert not torch.allclose(out_q, out_fp, atol=1e-5)

    n_unwrapped = unwrap_model_w4a16_ste(model)
    assert n_unwrapped == 16
    assert isinstance(model.model.embed_tokens, nn.Embedding)
    assert isinstance(model.model.layers[0].self_attn.q_proj, nn.Linear)
    # Unwrapped plain forward matches disabled STE forward
    out_plain = model.model(input_ids=x).last_hidden_state
    assert torch.allclose(out_fp, out_plain, atol=1e-6)


@pytest.mark.skipif(not MLX_AVAILABLE, reason="mlx not installed")
def test_pytorch_mlx_w4a16_grid_parity() -> None:
    torch.manual_seed(77)
    w = torch.randn(64, 128, dtype=torch.float32) * 0.1
    res = verify_pytorch_mlx_w4a16_parity(w, group_size=64, bits=4, atol=1e-5)
    assert res["passed"], f"W4A16 MLX grid parity failed: {res}"
    assert res["max_abs_diff"] < 1e-5
