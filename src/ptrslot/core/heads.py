"""Domain-agnostic PyTorch external FP32 heads for Pointer-Slot Decoding (PSD).

1. MultiLabelPointerHead:
   Scaled bilinear dot-product over candidate decision hidden state ``h_decide`` and
   option sentinel hidden states ``h_opts`` ([NONE, #00..#(K-1)]).
   Parameter-free unit RMS normalization neutralizes backbone outlier channels.

2. CascadeGateMLP:
   Post-pointer feature-cascade MLP predicting calibrated route and action logits from:
     - h_route (D)
     - pointer stats (optional via ``use_ptr_stats`` / ``use_margin`` / ``margin_mode`` for Ablation A2):
       p_NONE, max_p, [margin (boundary or top1_top2)], hit_count
     - h_weighted (D, optional via ``use_weighted_hidden`` for Ablation A2)

3. DualExternalHeads:
   Container with ``param_bytes_report()``, ``save_safetensors()``, and ``load_safetensors()``
   maintaining exact tensor-key and numerical parity with the reference MLX edge runtime MLX heads:
     pointer.q.weight, pointer.q.bias, pointer.k.weight, pointer.k.bias,
     cascade.fc1.weight, cascade.fc1.bias, cascade.norm.weight, cascade.norm.bias,
     cascade.fc_route.weight, cascade.fc_route.bias,
     cascade.fc_tool.weight / cascade.fc_tool.bias  (mapped cleanly <-> cascade.fc_action.*)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file as save_safetensors_torch

MarginMode = Literal["boundary", "top1_top2", "none"]
_VALID_MARGIN_MODES = ("boundary", "top1_top2", "none")


def _resolve_margin_mode(
    *,
    use_ptr_stats: bool,
    use_margin: bool,
    margin_mode: MarginMode,
) -> Tuple[bool, MarginMode]:
    if margin_mode not in _VALID_MARGIN_MODES:
        raise ValueError(
            f"Unsupported margin_mode={margin_mode!r}; expected one of {_VALID_MARGIN_MODES}"
        )
    if (not use_ptr_stats) or (not use_margin) or margin_mode == "none":
        return False, "none"
    return True, margin_mode


def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free unit RMS normalization (exact twin of MLX _rms_norm)."""
    return x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)


class MultiLabelPointerHead(nn.Module):
    """Lightweight FP32 bilinear multi-label Sigmoid pointer head."""

    def __init__(
        self,
        hidden_size: int,
        proj_dim: int = 256,
        use_rms_norm: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.use_rms_norm = bool(use_rms_norm)
        self.scale = 1.0 / math.sqrt(self.proj_dim)

        self.q = nn.Linear(self.hidden_size, self.proj_dim, bias=True)
        self.k = nn.Linear(self.hidden_size, self.proj_dim, bias=True)
        nn.init.normal_(self.q.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.q.bias)
        nn.init.normal_(self.k.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.k.bias)

    def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> torch.Tensor:
        """Compute pointer logits for unbatched ([D], [K+1, D]) or batched ([B, D], [B, K+1, D])."""
        h_d = h_decide.float()
        h_o = h_opts.float()
        if self.use_rms_norm:
            h_d = rms_norm(h_d)
            h_o = rms_norm(h_o)
        q_vec = self.q(h_d)  # [P] or [B, P]
        k_mat = self.k(h_o)  # [K+1, P] or [B, K+1, P]
        if h_d.ndim == 1:
            return (k_mat @ q_vec) * self.scale
        return torch.einsum("bkp,bp->bk", k_mat, q_vec) * self.scale


class CascadeGateMLP(nn.Module):
    """Post-pointer feature-cascade MLP for calibrated route + action routing.

    Supports Ablation A2 feature toggles and multi-slot boundary margin:
      - ``use_ptr_stats``: include pointer summary scalars (``p_none``, ``max_p``, ``margin``, ``hit_count``).
      - ``use_margin``: include margin scalar inside pointer summary scalars (``False`` maps to ``margin_mode="none"``).
      - ``margin_mode``:
          * ``"boundary"`` (default): exact separation between lowest selected candidate (``p >= hit_tau``)
            and highest unselected distractor (``p < hit_tau``); if all hit -> ``hits.min()``;
            if none hit -> fallback to ``top1 - top2``. Avoids parallel multi-slot collisions.
          * ``"top1_top2"``: legacy scalar ``p_(1) - p_(2)``.
          * ``"none"``: omit margin feature (equivalent to ``use_margin=False``).
      - ``use_weighted_hidden``: include probability-weighted real-candidate hidden state ``h_weighted``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_routes: int,
        num_actions: int,
        bottleneck: int = 28,
        dropout: float = 0.15,
        hit_tau: float = 0.5,
        use_rms_norm: bool = True,
        use_margin: bool = True,
        margin_mode: MarginMode = "boundary",
        use_ptr_stats: bool = True,
        use_weighted_hidden: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_routes = int(num_routes)
        self.num_actions = int(num_actions)
        self.bottleneck = int(bottleneck)
        self.hit_tau = float(hit_tau)
        self.use_rms_norm = bool(use_rms_norm)
        self.use_ptr_stats = bool(use_ptr_stats)
        self.use_margin, self.margin_mode = _resolve_margin_mode(
            use_ptr_stats=self.use_ptr_stats,
            use_margin=bool(use_margin),
            margin_mode=margin_mode,
        )
        self.use_weighted_hidden = bool(use_weighted_hidden)

        stat_dim = (4 if self.use_margin else 3) if self.use_ptr_stats else 0
        weighted_dim = self.hidden_size if self.use_weighted_hidden else 0
        self.in_dim = self.hidden_size + stat_dim + weighted_dim

        self.fc1 = nn.Linear(self.in_dim, self.bottleneck, bias=True)
        self.norm = nn.LayerNorm(self.bottleneck, eps=1e-5)
        self.drop = nn.Dropout(p=float(dropout))
        self.fc_route = nn.Linear(self.bottleneck, self.num_routes, bias=True)
        self.fc_action = nn.Linear(self.bottleneck, self.num_actions, bias=True)

        nn.init.normal_(self.fc1.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc_route.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc_route.bias)
        nn.init.normal_(self.fc_action.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.fc_action.bias)

    @property
    def fc_tool(self) -> nn.Linear:
        """Backward-compatible alias for ``fc_action`` (reference edge runtime parity)."""
        return self.fc_action

    def build_features(
        self,
        h_d_route: torch.Tensor,
        ptr_logits: torch.Tensor,
        h_opts: torch.Tensor,
        detach_ptr_stats: bool = True,
    ) -> torch.Tensor:
        """Assemble post-pointer cascade feature vector for a single sample."""
        h_d = h_d_route.float()
        h_o = h_opts.float()
        if self.use_rms_norm:
            h_d = rms_norm(h_d)
            h_o = rms_norm(h_o)

        parts = [h_d]
        if self.use_ptr_stats or self.use_weighted_hidden:
            logits = ptr_logits.detach().float() if detach_ptr_stats else ptr_logits.float()
            probs = torch.sigmoid(logits)
            p_none = probs[0:1]
            p_real = probs[1:]
            h_real = h_o[1:]
            n_real = p_real.shape[0]

            if n_real == 0:
                z1 = torch.zeros(1, dtype=torch.float32, device=h_d.device)
                max_p = z1
                margin = z1
                hit_count = z1
                h_weighted = torch.zeros(self.hidden_size, dtype=torch.float32, device=h_d.device)
            else:
                sorted_p, _ = torch.sort(p_real)
                top1 = sorted_p[-1:]
                top2 = sorted_p[-2:-1] if n_real >= 2 else torch.zeros(1, dtype=torch.float32, device=h_d.device)
                max_p = top1
                if self.margin_mode == "boundary":
                    hits = p_real[p_real >= self.hit_tau]
                    misses = p_real[p_real < self.hit_tau]
                    if hits.numel() >= 1 and misses.numel() >= 1:
                        margin = (hits.min() - misses.max()).unsqueeze(0)
                    elif hits.numel() == n_real:
                        margin = hits.min().unsqueeze(0)
                    else:
                        margin = top1 - top2
                else:
                    margin = top1 - top2
                hit_count = (p_real >= self.hit_tau).float().sum(dim=0, keepdim=True) / 4.0
                denom = torch.clamp(p_real.sum(), min=1.0)
                h_weighted = (p_real.unsqueeze(-1) * h_real).sum(dim=0) / denom

            if self.use_ptr_stats:
                parts.extend([p_none, max_p])
                if self.use_margin:
                    parts.append(margin)
                parts.append(hit_count)
            if self.use_weighted_hidden:
                parts.append(h_weighted)

        return torch.cat(parts, dim=0)

    def forward(
        self,
        h_d_route: torch.Tensor,
        ptr_logits: torch.Tensor,
        h_opts: torch.Tensor,
        detach_ptr_stats: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.build_features(h_d_route, ptr_logits, h_opts, detach_ptr_stats=detach_ptr_stats)
        x = F.gelu(self.norm(self.fc1(feat)), approximate="none")
        x = self.drop(x)
        return self.fc_route(x), self.fc_action(x)


class DualExternalHeads(nn.Module):
    """Container holding ``MultiLabelPointerHead`` and ``CascadeGateMLP`` (~2.04 MB at d=896).

    Safetensors key parity:
      - ``key_style="vesta"`` (default): exports ``cascade.fc_tool.{weight,bias}`` for 100%
        drop-in compatibility with the reference MLX edge runtime MLX/PyTorch loaders.
      - ``key_style="canonical"``: exports ``cascade.fc_action.{weight,bias}``.
      - ``load_safetensors()`` transparently reads BOTH styles.
    """

    def __init__(
        self,
        hidden_size: int,
        num_routes: int = 3,
        num_actions: int = 10,
        proj_dim: int = 256,
        bottleneck: int = 28,
        dropout: float = 0.15,
        hit_tau: float = 0.5,
        use_rms_norm: bool = True,
        use_margin: bool = True,
        margin_mode: MarginMode = "boundary",
        use_ptr_stats: bool = True,
        use_weighted_hidden: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_routes = int(num_routes)
        self.num_actions = int(num_actions)
        self.proj_dim = int(proj_dim)
        self.bottleneck = int(bottleneck)
        self.use_rms_norm = bool(use_rms_norm)
        self.use_ptr_stats = bool(use_ptr_stats)
        self.use_margin, self.margin_mode = _resolve_margin_mode(
            use_ptr_stats=self.use_ptr_stats,
            use_margin=bool(use_margin),
            margin_mode=margin_mode,
        )
        self.use_weighted_hidden = bool(use_weighted_hidden)

        self.pointer = MultiLabelPointerHead(
            hidden_size=self.hidden_size,
            proj_dim=self.proj_dim,
            use_rms_norm=self.use_rms_norm,
        )
        self.cascade = CascadeGateMLP(
            hidden_size=self.hidden_size,
            num_routes=self.num_routes,
            num_actions=self.num_actions,
            bottleneck=self.bottleneck,
            dropout=dropout,
            hit_tau=hit_tau,
            use_rms_norm=self.use_rms_norm,
            use_margin=self.use_margin,
            margin_mode=self.margin_mode,
            use_ptr_stats=self.use_ptr_stats,
            use_weighted_hidden=self.use_weighted_hidden,
        )

    def param_bytes_report(self) -> Dict[str, float]:
        ptr_n = sum(p.numel() for p in self.pointer.parameters())
        cas_n = sum(p.numel() for p in self.cascade.parameters())
        return {
            "pointer_params": ptr_n,
            "pointer_fp32_mb": round(ptr_n * 4 / 1e6, 3),
            "cascade_params": cas_n,
            "cascade_fp32_mb": round(cas_n * 4 / 1e6, 3),
            "total_params": ptr_n + cas_n,
            "total_fp32_mb": round((ptr_n + cas_n) * 4 / 1e6, 3),
            "num_routes": self.num_routes,
            "num_actions": self.num_actions,
        }

    def save_safetensors(
        self,
        path: Path,
        *,
        key_style: Literal["vesta", "canonical"] = "vesta",
        extra_metadata: Optional[Dict[str, str]] = None,
    ) -> None:
        """Save FP32 heads to safetensors with explicit architecture metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            out_k = k
            if key_style == "vesta" and k.startswith("cascade.fc_action."):
                out_k = k.replace("cascade.fc_action.", "cascade.fc_tool.", 1)
            tensors[out_k] = v.detach().cpu().float().contiguous()

        metadata: Dict[str, str] = {
            "head_rms_norm": "true" if self.use_rms_norm else "false",
            "use_margin": "true" if self.use_margin else "false",
            "margin_mode": self.margin_mode,
            "use_ptr_stats": "true" if self.use_ptr_stats else "false",
            "use_weighted_hidden": "true" if self.use_weighted_hidden else "false",
            "hit_tau": str(self.cascade.hit_tau),
            "hidden_size": str(self.hidden_size),
            "proj_dim": str(self.proj_dim),
            "bottleneck": str(self.bottleneck),
            "num_routes": str(self.num_routes),
            "num_actions": str(self.num_actions),
            "num_tools": str(self.num_actions),
            "action_head_key_style": key_style,
        }
        if extra_metadata:
            for mk, mv in extra_metadata.items():
                metadata[str(mk)] = str(mv)
        save_safetensors_torch(tensors, str(path), metadata=metadata)

    @classmethod
    def load_safetensors(
        cls,
        path: Path,
        *,
        dropout: float = 0.0,
        use_rms_norm: Optional[bool] = None,
        device: Optional[torch.device | str] = None,
    ) -> "DualExternalHeads":
        """Load FP32 heads from safetensors, supporting both ``fc_tool`` and ``fc_action`` keys."""
        raw_tensors: Dict[str, torch.Tensor] = {}
        file_meta: Dict[str, str] = {}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            file_meta = f.metadata() or {}
            for k in f.keys():
                norm_k = (
                    k.replace("cascade.fc_tool.", "cascade.fc_action.", 1)
                    if k.startswith("cascade.fc_tool.")
                    else k
                )
                raw_tensors[norm_k] = f.get_tensor(k).float()

        proj_dim, hidden_size = raw_tensors["pointer.q.weight"].shape
        bottleneck, in_dim = raw_tensors["cascade.fc1.weight"].shape
        num_routes = int(raw_tensors["cascade.fc_route.weight"].shape[0])
        num_actions = int(raw_tensors["cascade.fc_action.weight"].shape[0])

        def _parse_bool(key: str, default: bool) -> bool:
            val = file_meta.get(key)
            return default if val is None else (val.lower() == "true")

        resolved_rms = _parse_bool("head_rms_norm", True) if use_rms_norm is None else bool(use_rms_norm)
        # Infer ablation flags from metadata if present, otherwise from fc1 in_dim
        if "use_ptr_stats" in file_meta:
            resolved_ptr_stats = _parse_bool("use_ptr_stats", True)
            resolved_margin = _parse_bool("use_margin", True)
            resolved_weighted = _parse_bool("use_weighted_hidden", True)
        else:
            rem = int(in_dim) - int(hidden_size)
            resolved_weighted = rem >= int(hidden_size)
            stat_rem = rem - (int(hidden_size) if resolved_weighted else 0)
            resolved_ptr_stats = stat_rem > 0
            resolved_margin = stat_rem >= 4

        raw_margin_mode = file_meta.get("margin_mode")
        if raw_margin_mode is not None:
            resolved_margin_mode: MarginMode = raw_margin_mode  # type: ignore[assignment]
        else:
            # Backward compatibility: legacy safetensors checkpoints without margin_mode used top1_top2
            resolved_margin_mode = "top1_top2" if (resolved_ptr_stats and resolved_margin) else "none"

        resolved_hit_tau = float(file_meta.get("hit_tau", 0.5))
        heads = cls(
            hidden_size=int(hidden_size),
            num_routes=num_routes,
            num_actions=num_actions,
            proj_dim=int(proj_dim),
            bottleneck=int(bottleneck),
            dropout=dropout,
            hit_tau=resolved_hit_tau,
            use_rms_norm=resolved_rms,
            use_margin=resolved_margin,
            margin_mode=resolved_margin_mode,
            use_ptr_stats=resolved_ptr_stats,
            use_weighted_hidden=resolved_weighted,
        )
        heads.load_state_dict(raw_tensors, strict=True)
        if device is not None:
            heads = heads.to(device)
        heads.eval()
        return heads
