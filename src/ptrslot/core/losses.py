"""Loss functions and distillation divergences for Pointer-Slot Decoding (PSD).

Includes:
  - ``binary_bce_sum``: strictly proper unweighted multi-label BCE sum (scaled by 1/4).
  - ``binary_kl_sum``: Bernoulli KL divergence supporting both ``forward`` and ``reverse`` modes.
  - ``categorical_kl``: Categorical KL divergence supporting both ``forward`` and ``reverse`` modes.
  - ``topk_reverse_kl``: Stage-2 Self-OPD Top-K reverse KL ``D_KL(p_student || p_teacher)``.
  - ``multi_positive_contrastive_loss``: auxiliary softmax-over-real-candidates loss breaking the
    ``p = 1/K`` BCE saddle point during early pointer training.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F


def binary_bce_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    scale: float = 0.25,
) -> torch.Tensor:
    """Strictly proper unweighted Bernoulli BCE summed across options, scaled by ``scale``."""
    return F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), reduction="sum"
    ) * float(scale)


def binary_kl_sum(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    mode: Literal["forward", "reverse"] = "forward",
    scale: float = 0.25,
) -> torch.Tensor:
    """Sum of Bernoulli KL across all K+1 pointer options, scaled by ``scale``.

    - ``mode="forward"``: ``D_KL(p_teacher || p_student)`` (default Stage-1 anchor)
    - ``mode="reverse"``: ``D_KL(p_student || p_teacher)``
    """
    t_l = teacher_logits.float()
    s_l = student_logits.float()
    if mode == "forward":
        p_ref = torch.sigmoid(t_l)
        log_p_ref = F.logsigmoid(t_l)
        log_1mp_ref = F.logsigmoid(-t_l)
        log_p_q = F.logsigmoid(s_l)
        log_1mp_q = F.logsigmoid(-s_l)
    elif mode == "reverse":
        p_ref = torch.sigmoid(s_l)
        log_p_ref = F.logsigmoid(s_l)
        log_1mp_ref = F.logsigmoid(-s_l)
        log_p_q = F.logsigmoid(t_l)
        log_1mp_q = F.logsigmoid(-t_l)
    else:
        raise ValueError(f"Unsupported KL mode={mode!r}; expected 'forward' or 'reverse'")

    kl = p_ref * (log_p_ref - log_p_q) + (1.0 - p_ref) * (log_1mp_ref - log_1mp_q)
    return kl.clamp(min=0.0).sum() * float(scale)


def categorical_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
    *,
    mode: Literal["forward", "reverse"] = "forward",
) -> torch.Tensor:
    """Categorical KL divergence for route/action logits (1D or batched along last dim)."""
    log_pt = F.log_softmax(teacher_logits.float(), dim=-1)
    log_ps = F.log_softmax(student_logits.float(), dim=-1)
    if mode == "forward":
        kl = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
    elif mode == "reverse":
        kl = (log_ps.exp() * (log_ps - log_pt)).sum(dim=-1)
    else:
        raise ValueError(f"Unsupported KL mode={mode!r}; expected 'forward' or 'reverse'")
    return kl.clamp(min=0.0).mean()


def topk_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    k: int = 64,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Self-OPD Top-K Reverse KL ``T^2 * D_KL(p_student(T) || p_teacher(T))`` over student's top-K tokens."""
    s_f = student_logits.float()
    t_f = teacher_logits.float()
    temp = max(float(temperature), 1e-6)
    k_eff = min(int(k), int(s_f.shape[-1]))
    _, idx = torch.topk(s_f, k=k_eff, dim=-1)
    s_top = torch.gather(s_f, -1, idx) / temp
    t_top = torch.gather(t_f, -1, idx) / temp
    log_ps = F.log_softmax(s_top, dim=-1)
    log_pt = F.log_softmax(t_top, dim=-1)
    ps = log_ps.exp()
    rkl = (ps * (log_ps - log_pt)).sum(dim=-1)
    return rkl.clamp(min=0.0).mean() * (temp * temp)


def multi_positive_contrastive_loss(
    ptr_logits: torch.Tensor,
    y_ptr: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary softmax-over-real-candidates loss breaking the ``p = 1/K`` BCE saddle point."""
    z_real = ptr_logits[1:].float()
    y_real = y_ptr[1:].float()
    pos_sum = y_real.sum()
    if pos_sum <= 0.5 or z_real.numel() < 2:
        return torch.zeros((), device=ptr_logits.device, dtype=torch.float32)
    log_sm = F.log_softmax(z_real, dim=0)
    return -(log_sm * y_real).sum() / pos_sum
