"""Optional PyTorch <-> MLX numerical parity checker on shared ``heads.safetensors`` & W4A16.

Gracefully optional: importing this module never fails when ``mlx`` is not installed.
Calling parity verification functions raises ``ImportError`` only if ``mlx`` is absent.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from safetensors import safe_open

from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.quantization import fake_quant_affine

try:
    import mlx.core as mx
    import mlx.nn as mx_nn

    MLX_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    mx = None  # type: ignore[assignment]
    mx_nn = None  # type: ignore[assignment]
    MLX_AVAILABLE = False


def _require_mlx() -> None:
    if not MLX_AVAILABLE:
        raise ImportError(
            "MLX is not installed. Install optional backend extras via `uv pip install -e '.[mlx]'`."
        )


def _mlx_rms_norm(x: Any, eps: float = 1e-6) -> Any:
    rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def run_mlx_heads_from_safetensors(
    safetensors_path: Path,
    h_decide: np.ndarray,
    h_opts: np.ndarray,
    h_route: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Evaluate ``DualExternalHeads`` purely in MLX from a shared ``heads.safetensors`` file."""
    _require_mlx()
    weights: Dict[str, Any] = {}
    meta: Dict[str, str] = {}
    with safe_open(str(safetensors_path), framework="numpy") as f:
        meta = f.metadata() or {}
        for k in f.keys():
            weights[k] = mx.array(f.get_tensor(k).astype(np.float32))

    use_rms = meta.get("head_rms_norm", "true").lower() == "true"
    use_ptr_stats = meta.get("use_ptr_stats", "true").lower() == "true"
    use_margin = meta.get("use_margin", "true").lower() == "true" and use_ptr_stats
    raw_margin_mode = meta.get("margin_mode")
    if raw_margin_mode is not None:
        margin_mode = raw_margin_mode if use_ptr_stats else "none"
        use_margin = use_margin and (margin_mode != "none")
    else:
        margin_mode = "top1_top2" if use_margin else "none"
    use_weighted = meta.get("use_weighted_hidden", "true").lower() == "true"
    hit_tau = float(meta.get("hit_tau", 0.5))

    act_w_key = "cascade.fc_tool.weight" if "cascade.fc_tool.weight" in weights else "cascade.fc_action.weight"
    act_b_key = "cascade.fc_tool.bias" if "cascade.fc_tool.bias" in weights else "cascade.fc_action.bias"

    hd = mx.array(h_decide.astype(np.float32))
    ho = mx.array(h_opts.astype(np.float32))
    hr = mx.array(h_route.astype(np.float32))
    if use_rms:
        hd = _mlx_rms_norm(hd)
        ho = _mlx_rms_norm(ho)
        hr = _mlx_rms_norm(hr)

    proj_dim = int(weights["pointer.q.weight"].shape[0])
    q_vec = hd @ weights["pointer.q.weight"].T + weights["pointer.q.bias"]
    k_mat = ho @ weights["pointer.k.weight"].T + weights["pointer.k.bias"]
    ptr_logits = (k_mat @ q_vec) / math.sqrt(proj_dim)

    parts = [hr]
    if use_ptr_stats or use_weighted:
        probs = mx.sigmoid(ptr_logits)
        p_none = probs[0:1]
        p_real = probs[1:]
        h_real = ho[1:]
        n_real = p_real.shape[0]
        if n_real == 0:
            z1 = mx.zeros((1,), dtype=mx.float32)
            max_p = margin = hit_count = z1
            h_weighted = mx.zeros((hr.shape[0],), dtype=mx.float32)
        else:
            sorted_p = mx.sort(p_real)
            top1 = sorted_p[-1:]
            top2 = sorted_p[-2:-1] if n_real >= 2 else mx.zeros((1,), dtype=mx.float32)
            max_p = top1
            if margin_mode == "boundary":
                p_np = np.asarray(p_real, dtype=np.float32)
                hits = p_np[p_np >= hit_tau]
                misses = p_np[p_np < hit_tau]
                if hits.size >= 1 and misses.size >= 1:
                    margin = mx.array([float(hits.min() - misses.max())], dtype=mx.float32)
                elif hits.size == n_real:
                    margin = mx.array([float(hits.min())], dtype=mx.float32)
                else:
                    margin = top1 - top2
            else:
                margin = top1 - top2
            hit_count = (p_real >= hit_tau).astype(mx.float32).sum(keepdims=True) / 4.0
            denom = mx.maximum(p_real.sum(), mx.array(1.0, dtype=mx.float32))
            h_weighted = (p_real[:, None] * h_real).sum(axis=0) / denom
        if use_ptr_stats:
            parts.extend([p_none, max_p])
            if use_margin:
                parts.append(margin)
            parts.append(hit_count)
        if use_weighted:
            parts.append(h_weighted)

    feat = mx.concatenate(parts, axis=0)
    x = feat @ weights["cascade.fc1.weight"].T + weights["cascade.fc1.bias"]
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.mean((x - mean) * (x - mean), axis=-1, keepdims=True)
    x = (x - mean) / mx.sqrt(var + 1e-5) * weights["cascade.norm.weight"] + weights["cascade.norm.bias"]
    x = mx_nn.gelu(x)
    route_logits = x @ weights["cascade.fc_route.weight"].T + weights["cascade.fc_route.bias"]
    action_logits = x @ weights[act_w_key].T + weights[act_b_key]
    mx.eval(ptr_logits, route_logits, action_logits)
    return {
        "ptr_logits": np.asarray(ptr_logits, dtype=np.float32),
        "route_logits": np.asarray(route_logits, dtype=np.float32),
        "action_logits": np.asarray(action_logits, dtype=np.float32),
    }


@torch.no_grad()
def verify_pytorch_mlx_head_parity(
    heads: DualExternalHeads,
    h_decide: torch.Tensor,
    h_opts: torch.Tensor,
    h_route: torch.Tensor,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    """Verify PyTorch <-> MLX numerical parity ``< atol`` via shared ``heads.safetensors``."""
    _require_mlx()
    heads_eval = heads.eval()
    pt_ptr = heads_eval.pointer(h_decide, h_opts)
    pt_route, pt_action = heads_eval.cascade(h_route, pt_ptr, h_opts, detach_ptr_stats=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        sf_path = Path(tmpdir) / "heads.safetensors"
        heads_eval.save_safetensors(sf_path, key_style="vesta")
        mlx_out = run_mlx_heads_from_safetensors(
            sf_path,
            h_decide.detach().cpu().float().numpy(),
            h_opts.detach().cpu().float().numpy(),
            h_route.detach().cpu().float().numpy(),
        )

    d_ptr = float(np.max(np.abs(pt_ptr.detach().cpu().numpy() - mlx_out["ptr_logits"])))
    d_rt = float(np.max(np.abs(pt_route.detach().cpu().numpy() - mlx_out["route_logits"])))
    d_act = float(np.max(np.abs(pt_action.detach().cpu().numpy() - mlx_out["action_logits"])))
    max_diff = max(d_ptr, d_rt, d_act)
    return {
        "max_abs_diff_ptr": d_ptr,
        "max_abs_diff_route": d_rt,
        "max_abs_diff_action": d_act,
        "max_abs_diff": max_diff,
        "atol": float(atol),
        "passed": max_diff < atol,
    }


def verify_pytorch_mlx_w4a16_parity(
    weight: torch.Tensor,
    group_size: int = 64,
    bits: int = 4,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    """Verify PyTorch ``fake_quant_affine`` matches MLX ``mx.quantize``/``mx.dequantize``."""
    _require_mlx()
    pt_deq = fake_quant_affine(weight.float(), group_size=group_size, bits=bits).cpu().numpy()
    mx_w = mx.array(weight.detach().cpu().float().numpy())
    wq, scales, biases = mx.quantize(mx_w, group_size=group_size, bits=bits, mode="affine")
    mx_deq = np.asarray(
        mx.dequantize(wq, scales, biases, group_size=group_size, bits=bits, mode="affine", dtype=mx.float32)
    )
    max_diff = float(np.max(np.abs(pt_deq - mx_deq)))
    return {
        "max_abs_diff": max_diff,
        "atol": float(atol),
        "passed": max_diff < atol,
    }
