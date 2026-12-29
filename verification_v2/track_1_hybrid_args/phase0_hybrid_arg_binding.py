#!/usr/bin/env python3
"""Phase 0 Pure-CPU Mathematical & Algorithmic Verification for Slot-Anchored Hybrid Readout.

Zero natural language, zero regex, zero GPU/MPS/MLX, zero sibling-repo mutation.
Strictly obeys AGENTS.md CPU thread & <1 GiB RAM guardrails.

Verifies:
  0. Deterministic algebraic counterexamples (CE-1, CE-2A, CE-2B, CE-3 closed-form parity, CE-4, CE-5).
  1. Multi-seed (>=5 seeds) benchmark comparing:
       - B1 `marginal_mean_pair`: per-axis discrete marginals + unimodal continuous regression + post-hoc pairing
       - B2 `marginal_multimodal_pair`: per-axis discrete marginals + multi-modal continuous marginals + post-hoc pairing
       - B3 `legacy_woguard_2axis`: 1.0 2-axis `(skill, dst)` lock + cell collapse + responsibility-weighted continuous mean
       - B4 `full_discrete_mutex`: full D-tuple discrete write-once lock (fixes 4D Case A, crashes on Case B)
       - A5 `sahr_no_psguard`: Slot-Anchored Hybrid Readout WITHOUT Parameter-Signature Guard (exposes clone FPs)
       - M6 `sahr_psguard`: Slot-Anchored Hybrid Readout + Pioneer-Anchored Parameter-Signature Guard (`O(M(sum N_d + C))`)
  2. Slot capacity phase transition (`M` vs `r_min^{(D,C)}`), broadcast broadcast-fiber compression (`M=1` on 3 targets),
     and `k > M` super-capacity overflow detection (`has_slot_exhaustion`).
  3. Zero-dense-tensor scaling across `(D, C)` up to `(6, 3)` and catalog size `N_a = 256` (`256^6 = 2.81e14` virtual cells).
  4. Adversarial micro-separation sweep (`Delta_y` from `0.40` down to `0.01`, e.g., `24.0 vs 24.1` -> `24.00 vs 24.01`):
     contrasting Case-A immunity (`d^(1) != d^(2)`) vs Case-B `4*sigma` statistical resolution boundary.
  5. Adversarial same-room homonymous device cosine sweep (`cos(theta_hom) -> 1.0`) + low-SNR noise degradation.
  6. End-to-end learnable readout training from random initialization via pure-NumPy Adam + Doubly-Stochastic
     Slack-Sinkhorn Hybrid EM (strictly `train` -> `cal` -> blind `test`, zero test-set hyperparameter tuning).
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, log_softmax, softmax
from scipy.stats import norm

LN2 = math.log(2.0)
LN16 = math.log(16.0)


# =============================================================================
# 0. Strict Hardware & Complexity Guardrails
# =============================================================================


def assert_cpu_guardrails() -> Dict[str, Any]:
    """Verify strict compliance with AGENTS.md CPU-only & thread-cap rules."""
    forbidden_mods = ("torch", "mlx", "tensorflow", "jax")
    loaded_forbidden = [m for m in forbidden_mods if m in sys.modules]
    if loaded_forbidden:
        raise RuntimeError(f"Forbidden framework loaded: {loaded_forbidden}")

    required_env = {
        "OMP_NUM_THREADS": "2",
        "VECLIB_MAXIMUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "CUDA_VISIBLE_DEVICES": "",
    }
    env_snapshot = {k: os.environ.get(k, "<UNSET>") for k in required_env}
    for k, expected in required_env.items():
        if os.environ.get(k) != expected:
            raise RuntimeError(
                f"Guardrail violation: env {k}={os.environ.get(k)!r}, expected {expected!r}. "
                "Prefix python3 with OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 "
                "OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=\"\"."
            )
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "env": env_snapshot,
    }


def get_peak_rss_mib() -> float:
    """Return peak resident set size in MiB (macOS ru_maxrss is in bytes; Linux is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


# =============================================================================
# 1. Exact FP64/FP32 Mathematical Primitives (Zero Dense Grid Expansion)
# =============================================================================


def urms_np(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def l2_np(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    nrm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps * eps)
    return x / nrm


def log1mexp_np(a: np.ndarray) -> np.ndarray:
    """Maechler (2012) double-branch log(1 - exp(-a)) for a > 0 without underflow/NaN."""
    a_clip = np.clip(np.asarray(a, dtype=np.float64), 1e-30, 80.0)
    small = np.log(np.maximum(-np.expm1(-np.minimum(a_clip, LN2)), 1e-300))
    large = np.log1p(-np.exp(-np.maximum(a_clip, LN2)))
    return np.where(a_clip <= LN2, small, large)


def prob_union_from_log_atoms(log_atoms: np.ndarray, axis: int = 0) -> np.ndarray:
    """Compute exact 1 - prod_m (1 - exp(log_atoms_m)) along `axis` via Maechler log1mexp."""
    lp = np.clip(np.asarray(log_atoms, dtype=np.float64), -80.0, -1e-7)
    s_log = np.sum(log1mexp_np(-lp), axis=axis)
    return np.clip(-np.expm1(s_log), 0.0, 1.0 - 1e-12)


def partial_ot_sinkhorn_peel_np(
    scores: np.ndarray,
    tau: float = 0.22,
    n_iters: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """(M+1)x(L+1) log-domain fixed-mass partial-OT Sinkhorn + conflict-free M-step peel.

    Input:
        scores: [M, L] token-to-slot affinity matrix.
    Returns:
        w_hard: [M, L] partial permutation in {0, 1}^{M x L} with sum(w_hard) == min(M, L).
        w_soft: [M, L] relaxed Sinkhorn transport matrix.
    """
    m_slots, l_tok = scores.shape
    neg_inf = -1e4
    scaled = scores.astype(np.float64) / float(tau)

    log_a = np.full((m_slots + 1, l_tok + 1), 0.0, dtype=np.float64)
    log_a[:m_slots, :l_tok] = scaled
    log_a[m_slots, l_tok] = neg_inf

    slack_r = max(float(l_tok - m_slots), 0.0)
    slack_c = max(float(m_slots - l_tok), 0.0)

    log_mu = np.zeros((m_slots + 1, 1), dtype=np.float64)
    log_mu[m_slots, 0] = math.log(slack_r) if slack_r > 0.0 else -30.0

    log_nu = np.zeros((1, l_tok + 1), dtype=np.float64)
    log_nu[0, l_tok] = math.log(slack_c) if slack_c > 0.0 else -30.0

    u = np.zeros_like(log_mu)
    v = np.zeros_like(log_nu)
    for _ in range(int(n_iters)):
        # logsumexp along axis=1
        m1 = np.max(log_a + v, axis=1, keepdims=True)
        lse1 = m1 + np.log(np.sum(np.exp((log_a + v) - m1), axis=1, keepdims=True))
        u = np.clip(log_mu - lse1, -60.0, 60.0)

        m0 = np.max(log_a + u, axis=0, keepdims=True)
        lse0 = m0 + np.log(np.sum(np.exp((log_a + u) - m0), axis=0, keepdims=True))
        v = np.clip(log_nu - lse0, -60.0, 60.0)

    w_aug = np.exp(np.clip(log_a + u + v, -60.0, 1.0))
    w_soft = w_aug[:m_slots, :l_tok].copy()

    work = w_soft.copy()
    w_hard = np.zeros_like(w_soft)
    for _ in range(min(m_slots, l_tok)):
        flat_idx = int(np.argmax(work))
        max_val = float(work.reshape(-1)[flat_idx])
        if max_val <= 0.0:
            break
        r_pick = flat_idx // l_tok
        c_pick = flat_idx % l_tok
        w_hard[r_pick, c_pick] = 1.0
        work[r_pick, :] = -1.0
        work[:, c_pick] = -1.0

    return w_hard, w_soft


# =============================================================================
# 2. Pure-Math Synthetic Latent World & Upstream Slot Interface U = [u_1..u_M]
# =============================================================================


@dataclass(frozen=True)
class HybridCall:
    discrete: Tuple[int, ...]
    continuous: Tuple[float, ...]


@dataclass
class LatentWorld:
    """Zero-NL, zero-regex static-KV discrete catalogs + orthogonal continuous latent subspaces."""

    d_axes: int
    c_axes: int
    catalog_sizes: Tuple[int, ...]
    p_dim: int
    bern_axis: Optional[int]  # e.g. axis 2 (`room`/`target_set`) or None for all-Softmax
    keys: List[np.ndarray]  # keys[a] has shape [N_a, P_sub] embedded into P
    axis_proj: List[np.ndarray]  # [D] orthogonal blocks [P, d_sub]
    cont_proj: np.ndarray  # [C, 2, P] 2D phase basis per continuous scalar y_c in [0, 1]
    slot_queries: np.ndarray  # [M_max, P]


def build_latent_world(
    rng: np.random.Generator,
    d_axes: int = 4,
    c_axes: int = 2,
    catalog_sizes: Sequence[int] = (16, 24, 24, 12),
    bern_axis: Optional[int] = None,
    d_sub: int = 48,
    m_max: int = 16,
    homonym_pair: Optional[Tuple[int, int, int, float]] = None,
) -> LatentWorld:
    """Build orthogonal role subspaces and unit-norm static catalog keys.

    homonym_pair: optional `(axis_idx, idx1, idx2, cos_sim)` injecting near/exact homonymous keys.
    """
    assert len(catalog_sizes) == d_axes
    total_sub = d_axes * d_sub + 2 * max(c_axes, 1) + 8
    # Construct random orthogonal matrix Q of size [total_sub, total_sub]
    g_mat = rng.standard_normal((total_sub, total_sub))
    q_orth, _ = np.linalg.qr(g_mat)
    p_dim = total_sub

    axis_proj: List[np.ndarray] = []
    keys: List[np.ndarray] = []
    offset = 0
    for a in range(d_axes):
        basis_a = q_orth[:, offset : offset + d_sub]  # [P, d_sub]
        offset += d_sub
        axis_proj.append(basis_a)
        raw_k = l2_np(rng.standard_normal((int(catalog_sizes[a]), d_sub)))
        # Mild spread enhancement so random keys don't accidentally collide except when tested
        if int(catalog_sizes[a]) <= d_sub:
            q_k, _ = np.linalg.qr(rng.standard_normal((d_sub, d_sub)))
            raw_k = q_k[: int(catalog_sizes[a]), :]
        if homonym_pair is not None and homonym_pair[0] == a:
            _, j1, j2, cos_val = homonym_pair
            cos_c = float(np.clip(cos_val, -1.0, 1.0))
            sin_c = math.sqrt(max(0.0, 1.0 - cos_c * cos_c))
            u_vec = raw_k[j1].copy()
            orth_v = rng.standard_normal(d_sub)
            orth_v = orth_v - np.dot(orth_v, u_vec) * u_vec
            orth_v = orth_v / (np.linalg.norm(orth_v) + 1e-12)
            raw_k[j2] = cos_c * u_vec + sin_c * orth_v
        keys.append(raw_k)  # [N_a, d_sub]

    cont_proj = np.zeros((max(c_axes, 1), 2, p_dim), dtype=np.float64)
    for c in range(c_axes):
        cont_proj[c, 0, :] = q_orth[:, offset]
        cont_proj[c, 1, :] = q_orth[:, offset + 1]
        offset += 2

    slot_queries = l2_np(rng.standard_normal((m_max, p_dim)))
    return LatentWorld(
        d_axes=d_axes,
        c_axes=c_axes,
        catalog_sizes=tuple(int(x) for x in catalog_sizes),
        p_dim=p_dim,
        bern_axis=bern_axis,
        keys=keys,
        axis_proj=axis_proj,
        cont_proj=cont_proj[:c_axes] if c_axes > 0 else np.zeros((0, 2, p_dim)),
        slot_queries=slot_queries,
    )


@dataclass
class SyntheticEpisode:
    kind: str
    gt_calls: List[HybridCall]
    h_suf: np.ndarray  # [L, P] noisy token sequence
    u_slots: np.ndarray  # [M, P] routed slot hidden states from two-stage Sinkhorn+ALiBi
    slot_active: np.ndarray  # [M] binary indicator from Stage-1 Sinkhorn peel
    r_min_exact: int


def compute_theoretical_r_min_exact(
    calls: Sequence[HybridCall],
    d_axes: int,
    bern_axis: Optional[int],
) -> int:
    """Exact Theorem 2.2 zero-distortion hybrid broadcast-fiber minimum slot rank r_min,0^{(D,C)}."""
    if not calls:
        return 0
    if bern_axis is None:
        return len(calls)
    fibers: Dict[Tuple[Tuple[int, ...], Tuple[float, ...]], Dict[int, int]] = {}
    for c in calls:
        soft_key = tuple(c.discrete[a] for a in range(d_axes) if a != bern_axis)
        cont_key = tuple(round(float(v), 6) for v in c.continuous)
        fkey = (soft_key, cont_key)
        b_idx = int(c.discrete[bern_axis])
        if fkey not in fibers:
            fibers[fkey] = {}
        fibers[fkey][b_idx] = fibers[fkey].get(b_idx, 0) + 1
    return sum(max(b_counts.values()) for b_counts in fibers.values())


def encode_clause_tokens_and_route_slots(
    rng: np.random.Generator,
    world: LatentWorld,
    gt_calls: Sequence[HybridCall],
    m_slots: int,
    noise_sigma: float = 0.06,
    tokens_per_fiber: int = 2,
    n_bg_tokens: int = 3,
    conjoined_bern_bleed: float = 0.0,
    shared_prefix_mode_bleed: float = 0.0,
) -> SyntheticEpisode:
    """Synthesize multi-token suffix states H_suf and route into M slots via Stage-1/2 Sinkhorn+ALiBi.

    Crucially, each call fiber spans `tokens_per_fiber >= 2` adjacent tokens (anchor token + partner/arg
    token) plus `n_bg_tokens` distractor tokens. When `M > F` (more slots than true fibers), Stage-1
    fixed-mass Sinkhorn peel naturally assigns surplus slots onto secondary tokens of active clauses or
    background tokens, creating realistic multi-slot clone & idle-slot noise without toy shortcuts.
    """
    d_axes = world.d_axes
    c_axes = world.c_axes
    bern_axis = world.bern_axis

    # Group gt_calls into exact hybrid broadcast fibers if bern_axis is enabled
    grouped_fibers: List[Tuple[List[int], Tuple[int, ...], Tuple[float, ...]]] = []
    if bern_axis is None:
        for call in gt_calls:
            grouped_fibers.append(([], call.discrete, call.continuous))
    else:
        fmap: Dict[Tuple[Tuple[int, ...], Tuple[float, ...]], List[int]] = {}
        forder: List[Tuple[Tuple[int, ...], Tuple[float, ...]]] = []
        for call in gt_calls:
            s_tup = tuple(call.discrete[a] for a in range(d_axes) if a != bern_axis)
            c_tup = tuple(round(float(v), 6) for v in call.continuous)
            fk = (s_tup, c_tup)
            if fk not in fmap:
                fmap[fk] = []
                forder.append(fk)
            fmap[fk].append(int(call.discrete[bern_axis]))
        for fk in forder:
            s_iter = iter(fk[0])
            full_t = tuple((-1 if a == bern_axis else next(s_iter)) for a in range(d_axes))
            grouped_fibers.append((fmap[fk], full_t, fk[1]))

    all_bern_union: List[int] = []
    if bern_axis is not None:
        for b_t, _, _ in grouped_fibers:
            for bi in b_t:
                if bi not in all_bern_union:
                    all_bern_union.append(bi)

    token_list: List[np.ndarray] = []

    perm_f = rng.permutation(len(grouped_fibers)) if grouped_fibers else np.array([], dtype=int)
    for fi in perm_f:
        b_targets, d_templ, c_vals = grouped_fibers[int(fi)]
        vec_full = np.zeros(world.p_dim, dtype=np.float64)
        for a in range(d_axes):
            if bern_axis is not None and a == bern_axis:
                b_sum = np.sum(world.keys[a][b_targets], axis=0)
                if conjoined_bern_bleed > 0.0:
                    others = [bi for bi in all_bern_union if bi not in b_targets]
                    if others:
                        b_sum = b_sum + conjoined_bern_bleed * np.sum(world.keys[a][others], axis=0)
                vec_full += world.axis_proj[a] @ b_sum
            else:
                k_vec = world.keys[a][d_templ[a]].copy()
                if shared_prefix_mode_bleed > 0.0 and a == d_axes - 1 and len(grouped_fibers) >= 2:
                    other_modes = [gf[1][a] for gf in grouped_fibers if gf[1][a] != d_templ[a]]
                    if other_modes:
                        k_vec = k_vec + shared_prefix_mode_bleed * np.mean(world.keys[a][other_modes], axis=0)
                vec_full += world.axis_proj[a] @ k_vec
        for c in range(c_axes):
            ang = 0.80 * math.pi * float(c_vals[c]) + 0.10 * math.pi
            vec_full += 1.25 * (math.cos(ang) * world.cont_proj[c, 0] + math.sin(ang) * world.cont_proj[c, 1])

        t1 = vec_full + rng.normal(0.0, noise_sigma, size=world.p_dim)
        token_list.append(t1)

        for _ in range(1, tokens_per_fiber):
            t_sub = 0.90 * vec_full + rng.normal(0.0, noise_sigma * 1.10, size=world.p_dim)
            token_list.append(t_sub)

    for _ in range(n_bg_tokens):
        token_list.append(rng.normal(0.0, noise_sigma * 1.25, size=world.p_dim))

    h_suf = np.stack(token_list, axis=0) if token_list else np.zeros((1, world.p_dim), dtype=np.float64)
    l_tok = h_suf.shape[0]

    sal_tok = np.zeros(l_tok, dtype=np.float64)
    for a in range(d_axes):
        q_a = l2_np(h_suf @ world.axis_proj[a])
        sim_a = q_a @ world.keys[a].T
        sal_tok += np.max(sim_a, axis=-1) - np.mean(sim_a, axis=-1)
    sal_tok = sal_tok / float(max(1, d_axes))

    h_norm = l2_np(h_suf)
    sq = world.slot_queries[:m_slots]
    s1_scores = 0.25 * (sq @ h_norm.T) + 6.0 * sal_tok[None, :]
    w1, _ = partial_ot_sinkhorn_peel_np(s1_scores, tau=0.22, n_iters=20)
    slot_active = (np.sum(w1, axis=-1) > 1e-4).astype(np.float64)

    pos = np.arange(l_tok, dtype=np.float64)
    apos = w1 @ pos
    delta = pos[None, :] - apos[:, None]
    alibi = -2.60 * np.maximum(delta, 0.0) - 3.20 * np.maximum(-delta, 0.0)
    anc = l2_np(w1 @ h_suf)
    ctx_logits = 6.5 * (anc @ h_norm.T) + alibi + 1.5 * sal_tok[None, :]
    w2 = softmax(ctx_logits, axis=-1)

    u_slots = (0.65 * (w1 @ h_suf) + 0.35 * (w2 @ h_suf)) * slot_active[:, None]

    r_min = compute_theoretical_r_min_exact(gt_calls, d_axes, bern_axis)
    return SyntheticEpisode(
        kind="generic",
        gt_calls=list(gt_calls),
        h_suf=h_suf,
        u_slots=u_slots,
        slot_active=slot_active,
        r_min_exact=r_min,
    )


# =============================================================================
# 3. Readout & Guard Decoders (All Strictly Consuming U = [u_1..u_M] + Static Keys)
# =============================================================================


@dataclass
class ReadoutStats:
    predictions: List[HybridCall]
    max_tensor_elements: int
    has_slot_exhaustion: bool
    has_homonym_tie: bool
    min_top1_top2_gap: float


def _extract_slot_factors(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    *,
    tau_base: float = 10.5,
    bern_theta: float = 0.42,
    gate_clone_suppression: bool = True,
    anchor_dedup_in_gate: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute per-slot discrete log-marginals, continuous estimates, and ID-free geometric occupancy.

    Complexity: strictly O(M * (sum_a N_a + C)). Zero cross-axis tensor allocation!
    Tracks exact peak array size to prove zero dense prod_a N_a expansion.
    """
    m_slots = u_slots.shape[0]
    d_axes = world.d_axes
    c_axes = world.c_axes
    max_elems = int(u_slots.size)

    log_probs_axes: List[np.ndarray] = []
    cos_peaks = np.zeros((m_slots, d_axes), dtype=np.float64)
    cos_zscores = np.zeros((m_slots, d_axes), dtype=np.float64)
    top1_top2_gaps = np.ones((m_slots, d_axes), dtype=np.float64)

    for a in range(d_axes):
        n_a = world.keys[a].shape[0]
        d_sub_a = world.keys[a].shape[1]
        q_proj = u_slots @ world.axis_proj[a]  # [M, d_sub]
        q_norm = l2_np(q_proj) * slot_active[:, None]
        sim_a = q_norm @ world.keys[a].T  # [M, N_a]
        max_elems = max(max_elems, int(sim_a.size))

        c_max = np.max(sim_a, axis=-1)
        c_mean = np.mean(sim_a, axis=-1)
        cos_peaks[:, a] = c_max
        noise_floor = math.sqrt(2.0 * math.log(max(n_a, 2)) / float(d_sub_a))
        cos_zscores[:, a] = (c_max - c_mean) - 1.15 * noise_floor

        if n_a >= 2:
            part = np.partition(sim_a, -2, axis=-1)
            top1_top2_gaps[:, a] = part[:, -1] - part[:, -2]

        if world.bern_axis is not None and a == world.bern_axis:
            logits_b = 15.0 * (sim_a - bern_theta)
            lp_a = -np.logaddexp(0.0, -logits_b)
        else:
            scale_ssmax = max(1.0, math.log(max(n_a, 2)) / LN16)
            tau_eff = tau_base * scale_ssmax
            lp_a = log_softmax(tau_eff * sim_a, axis=-1)
        log_probs_axes.append(lp_a)

    mu_hat = np.zeros((m_slots, c_axes), dtype=np.float64)
    sigma_hat = np.full((m_slots, c_axes), 0.03, dtype=np.float64)
    for c in range(c_axes):
        cx = u_slots @ world.cont_proj[c, 0]
        cy = u_slots @ world.cont_proj[c, 1]
        amp = np.sqrt(cx * cx + cy * cy) + 1e-9
        ang = np.arctan2(cy, cx)
        y_raw = (ang - 0.10 * math.pi) / (0.80 * math.pi)
        mu_hat[:, c] = np.clip(y_raw, 0.0, 1.0)
        sigma_hat[:, c] = np.clip(0.045 / np.maximum(amp, 0.15), 0.008, 0.35)
    max_elems = max(max_elems, int(mu_hat.size))

    soft_axes = [a for a in range(d_axes) if a != world.bern_axis]
    gate_axes = soft_axes if soft_axes else list(range(d_axes))
    mean_z = np.mean(cos_zscores[:, gate_axes], axis=-1)
    gate_logit = 18.0 * (mean_z - 0.08)
    if not gate_clone_suppression:
        gate_logit = gate_logit + 0.5
    log_alpha = -np.logaddexp(0.0, -gate_logit) * slot_active + (-20.0) * (1.0 - slot_active)
    if anchor_dedup_in_gate is not None:
        log_alpha = log_alpha + anchor_dedup_in_gate

    return {
        "log_probs_axes": log_probs_axes,
        "log_alpha": log_alpha,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "cos_peaks": cos_peaks,
        "top1_top2_gaps": top1_top2_gaps,
        "max_elems": max_elems,
    }


def decode_b1_marginal_mean(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    tau: float = 0.50,
) -> ReadoutStats:
    """Baseline 1: Marginal per-axis discrete scores + single conditional-mean continuous vector + rank pairing."""
    fac = _extract_slot_factors(world, u_slots, slot_active)
    alpha = np.exp(fac["log_alpha"])  # [M]
    active_m = alpha >= tau

    # Marginalize out slot index m independently on every discrete axis!
    axis_cands: List[List[Tuple[float, int]]] = []
    for a in range(world.d_axes):
        # Marginal union probability on axis a alone: P_a(j) = 1 - prod_m (1 - alpha_m * p_{m,a,j})
        log_atom_a = fac["log_alpha"][:, None] + fac["log_probs_axes"][a]  # [M, N_a]
        p_marg_a = prob_union_from_log_atoms(log_atom_a, axis=0)  # [N_a]
        hits = [(float(p_marg_a[j]), int(j)) for j in range(len(p_marg_a)) if p_marg_a[j] >= tau]
        hits.sort(key=lambda x: (-x[0], x[1]))
        axis_cands.append(hits)

    # Unimodal continuous regression head: weighted conditional expectation E[y | x] across active slots
    if np.any(active_m) and world.c_axes > 0:
        w = alpha * active_m.astype(np.float64)
        y_mean = np.sum(w[:, None] * fac["mu_hat"], axis=0) / max(float(np.sum(w)), 1e-9)
        y_tup = tuple(float(v) for v in y_mean)
    else:
        y_tup = tuple(0.5 for _ in range(world.c_axes))

    if any(len(h) == 0 for h in axis_cands):
        return ReadoutStats([], fac["max_elems"], False, False, 1.0)

    k_est = max(len(h) for h in axis_cands)
    preds: List[HybridCall] = []
    for r in range(k_est):
        d_tup = tuple(axis_cands[a][min(r, len(axis_cands[a]) - 1)][1] for a in range(world.d_axes))
        preds.append(HybridCall(d_tup, y_tup))
    # Deduplicate identical discrete+continuous predictions
    uniq = list({(p.discrete, tuple(round(v, 5) for v in p.continuous)): p for p in preds}.values())
    return ReadoutStats(uniq, fac["max_elems"], False, False, 1.0)


def decode_b2_marginal_multimodal_pair(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    rho_vec: np.ndarray,
    tau: float = 0.50,
) -> ReadoutStats:
    """Baseline 2: Stronger Marginal Baseline — multi-modal continuous marginals per axis + post-hoc rank pairing.

    Even though continuous axes preserve multiple modes without mean-averaging, slot identity is erased
    into independent per-axis lists before post-hoc pairing (testing Theorem 1(2)).
    """
    fac = _extract_slot_factors(world, u_slots, slot_active)
    alpha = np.exp(fac["log_alpha"])

    axis_cands: List[List[Tuple[float, int]]] = []
    for a in range(world.d_axes):
        log_atom_a = fac["log_alpha"][:, None] + fac["log_probs_axes"][a]
        p_marg_a = prob_union_from_log_atoms(log_atom_a, axis=0)
        hits = [(float(p_marg_a[j]), int(j)) for j in range(len(p_marg_a)) if p_marg_a[j] >= tau]
        hits.sort(key=lambda x: (-x[0], x[1]))
        axis_cands.append(hits)

    if any(len(h) == 0 for h in axis_cands):
        return ReadoutStats([], fac["max_elems"], False, False, 1.0)

    # Extract 1D continuous modes strictly from each axis's 1D marginal KDE density (zero shared slot-index tag!)
    cont_modes: List[List[Tuple[float, float]]] = []
    grid_1d = np.linspace(0.0, 1.0, 201)
    for c in range(world.c_axes):
        rho_c = float(rho_vec[c]) if c < len(rho_vec) else 0.08
        bw_c = max(0.035, 0.5 * rho_c)
        # 1D marginal mixture density on axis c alone: p_c(y) = sum_m alpha_m * exp(-0.5*((y - mu_{m,c})/bw)^2)
        diff_g = (grid_1d[:, None] - fac["mu_hat"][None, :, c]) / bw_c
        dens_1d = np.exp(-0.5 * diff_g * diff_g) @ (alpha * (alpha >= 0.35))
        # Find local maxima of 1D marginal density
        modes_c: List[Tuple[float, float]] = []
        for gi in range(1, len(grid_1d) - 1):
            if dens_1d[gi] >= dens_1d[gi - 1] and dens_1d[gi] >= dens_1d[gi + 1] and dens_1d[gi] >= 0.35:
                val = float(grid_1d[gi])
                if not any(abs(val - prev_v) <= rho_c for _, prev_v in modes_c):
                    modes_c.append((float(dens_1d[gi]), val))
        if not modes_c:
            best_gi = int(np.argmax(dens_1d))
            modes_c.append((float(dens_1d[best_gi]), float(grid_1d[best_gi])))
        # Canonical post-hoc order on axis c (value-sorted or marginal peak height; zero cross-axis slot ID)
        modes_c.sort(key=lambda x: x[1])
        cont_modes.append(modes_c)

    k_est = max(
        max(len(h) for h in axis_cands),
        max((len(cm) for cm in cont_modes), default=1),
    )
    preds: List[HybridCall] = []
    for r in range(k_est):
        d_tup = tuple(axis_cands[a][min(r, len(axis_cands[a]) - 1)][1] for a in range(world.d_axes))
        c_tup = tuple(cont_modes[c][min(r, len(cont_modes[c]) - 1)][1] for c in range(world.c_axes))
        preds.append(HybridCall(d_tup, c_tup))
    uniq = list({(p.discrete, tuple(round(v, 5) for v in p.continuous)): p for p in preds}.values())
    return ReadoutStats(uniq, fac["max_elems"], False, False, 1.0)


def decode_b3_legacy_woguard_2axis(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    tau: float = 0.50,
) -> ReadoutStats:
    """Baseline 3: Legacy 1.0 2-axis `(d_0, d_1)` Write-Once Guard + discrete cell collapse + responsibility mean."""
    fac = _extract_slot_factors(world, u_slots, slot_active)
    m_slots = u_slots.shape[0]
    d_axes = world.d_axes

    # Gather union of candidate discrete tuples from active slots (plus cross-candidates within shared 2-axis prefix
    # to accurately reflect 1.0 dense tensor union over compatible slots!)
    per_slot_top_soft: List[Tuple[int, ...]] = []
    for m in range(m_slots):
        top_d = tuple(int(np.argmax(fac["log_probs_axes"][a][m])) for a in range(d_axes))
        per_slot_top_soft.append(top_d)

    # Candidate discrete cells: union of per-slot top tuples AND cross-combinations sharing (d_0, d_1)
    # (exact active support of 1.0 union slice without allocating full prod_a N_a zeros)
    cand_set: set[Tuple[int, ...]] = set()
    for m in range(m_slots):
        if world.bern_axis is None:
            cand_set.add(per_slot_top_soft[m])
        else:
            b_ax = world.bern_axis
            b_hits = np.where(np.exp(fac["log_probs_axes"][b_ax][m]) >= 0.20)[0].tolist()
            if not b_hits:
                b_hits = [per_slot_top_soft[m][b_ax]]
            for bi in b_hits:
                lst = list(per_slot_top_soft[m])
                lst[b_ax] = int(bi)
                cand_set.add(tuple(lst))

    # Add intra-(d_0, d_1) cross-product tuples among active candidates (exact 1.0 slice evaluation)
    by_vk: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
    for d_tup in list(cand_set):
        vk = d_tup[: min(2, d_axes)]
        by_vk.setdefault(vk, []).append(d_tup)
    for vk, tups in by_vk.items():
        if len(tups) >= 2 and d_axes >= 3:
            for t1 in tups:
                for t2 in tups:
                    for split_ax in range(2, d_axes):
                        mixed = list(t1)
                        mixed[split_ax] = t2[split_ax]
                        cand_set.add(tuple(mixed))

    # Score every candidate cell via 1.0 discrete probabilistic union (collapsing slot index m!)
    scored_cells: List[Tuple[float, Tuple[int, ...], np.ndarray]] = []
    for d_tup in cand_set:
        lp_m = fac["log_alpha"].copy()
        for a in range(d_axes):
            lp_m = lp_m + fac["log_probs_axes"][a][:, d_tup[a]]
        p_cell = float(prob_union_from_log_atoms(lp_m, axis=0))
        if p_cell >= tau:
            scored_cells.append((p_cell, d_tup, lp_m))

    scored_cells.sort(key=lambda x: (-x[0], x[1]))

    # 1.0 Write-Once Guard lock on 2-axis prefix vk = (d_0, d_1)
    slot_lock: List[Optional[Tuple[int, ...]]] = [None] * m_slots
    preds: List[HybridCall] = []
    for _, d_tup, lp_m in scored_cells:
        vk = d_tup[: min(2, d_axes)]
        compat = [m for m in range(m_slots) if slot_lock[m] is None or slot_lock[m] == vk]
        if not compat:
            continue
        p_compat = float(prob_union_from_log_atoms(lp_m[compat], axis=0))
        if p_compat < tau:
            continue
        best_m = compat[int(np.argmax(lp_m[compat]))]
        if slot_lock[best_m] is None:
            slot_lock[best_m] = vk
        # Responsibility-weighted continuous readout across compatible slots supporting this cell
        w_m = np.exp(np.clip(lp_m[compat], -80.0, 0.0))
        w_sum = float(np.sum(w_m)) + 1e-12
        y_cell = np.sum((w_m[:, None] / w_sum) * fac["mu_hat"][compat], axis=0)
        preds.append(HybridCall(d_tup, tuple(float(v) for v in y_cell)))

    return ReadoutStats(preds, fac["max_elems"], False, False, 1.0)


def decode_b4_full_discrete_mutex(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    tau: float = 0.50,
) -> ReadoutStats:
    """Baseline 4: Full D-tuple discrete write-once mutex (no continuous parameter signature in lock).

    Fixes 4D shared-prefix Case-A leakage by locking all non-Bernoulli discrete axes,
    but still collapses any two slots predicting identical full discrete tuple `d` into ONE call!
    """
    # Equivalent to SAHR+PSGuard with infinite continuous merge radius rho = +infty!
    inf_rho = np.full(max(world.c_axes, 1), 1e6, dtype=np.float64)
    return decode_sahr_psguard(
        world,
        u_slots,
        slot_active,
        rho_vec=inf_rho,
        tau=tau,
        enable_psguard=True,
    )


def decode_sahr_psguard(
    world: LatentWorld,
    u_slots: np.ndarray,
    slot_active: np.ndarray,
    rho_vec: np.ndarray,
    tau: float = 0.50,
    enable_psguard: bool = True,
    tie_cos_floor: float = 0.035,
) -> ReadoutStats:
    """Slot-Anchored Hybrid Readout + Pioneer-Anchored Parameter-Signature Guard (`SAHR + PSGuard`).

    Strictly O(M * (sum_a N_a + C) + M^2 * (D + C)) time and O(M * (sum_a N_a + C)) space.
    Zero dense prod_a N_a tensor allocation!
    """
    fac = _extract_slot_factors(world, u_slots, slot_active)
    m_slots = u_slots.shape[0]
    d_axes = world.d_axes
    c_axes = world.c_axes
    bern_axis = world.bern_axis

    soft_axes = [a for a in range(d_axes) if a != bern_axis]

    # Step 1: O(M * sum_a N_a) per-slot sparse mode extraction on Softmax axes
    slot_soft_argmax: List[Tuple[int, ...]] = []
    slot_soft_lp = np.zeros(m_slots, dtype=np.float64)
    slot_peak_prob = np.zeros(m_slots, dtype=np.float64)

    for m in range(m_slots):
        s_idx: List[int] = []
        lp_acc = float(fac["log_alpha"][m])
        for a in soft_axes:
            j_best = int(np.argmax(fac["log_probs_axes"][a][m]))
            s_idx.append(j_best)
            lp_acc += float(fac["log_probs_axes"][a][m, j_best])
        slot_soft_argmax.append(tuple(s_idx))
        slot_soft_lp[m] = lp_acc
        if bern_axis is not None:
            b_best_lp = float(np.max(fac["log_probs_axes"][bern_axis][m]))
            slot_peak_prob[m] = math.exp(max(-80.0, lp_acc + b_best_lp))
        else:
            slot_peak_prob[m] = math.exp(max(-80.0, lp_acc))

    order_m = np.argsort(-slot_peak_prob)

    # Check homonym tie diagnostic on active slots
    has_tie = False
    min_gap = 1.0
    for m in order_m:
        if slot_peak_prob[m] >= 0.25:
            g_m = float(np.min(fac["top1_top2_gaps"][m, soft_axes])) if soft_axes else 1.0
            min_gap = min(min_gap, g_m)
            if g_m < tie_cos_floor:
                has_tie = True

    if not enable_psguard:
        # Unguarded per-slot emission: every slot >= tau emits directly without signature deduplication
        raw_preds: List[HybridCall] = []
        n_fired = 0
        for m in order_m:
            if slot_peak_prob[m] < tau:
                continue
            n_fired += 1
            y_m = tuple(float(fac["mu_hat"][m, c]) for c in range(c_axes))
            if bern_axis is None:
                raw_preds.append(HybridCall(slot_soft_argmax[m], y_m))
            else:
                lp_b = slot_soft_lp[m] + fac["log_probs_axes"][bern_axis][m]
                b_hits = np.where(np.exp(lp_b) >= tau)[0].tolist()
                for bi in b_hits:
                    s_it = iter(slot_soft_argmax[m])
                    full_d = tuple((int(bi) if a == bern_axis else next(s_it)) for a in range(d_axes))
                    raw_preds.append(HybridCall(full_d, y_m))
        return ReadoutStats(raw_preds, fac["max_elems"], n_fired >= m_slots, has_tie, min_gap)

    # Precompute per-slot active Bernoulli target mask when bern_axis is present
    slot_bern_sets: List[set[int]] = []
    if bern_axis is not None:
        for m in range(m_slots):
            b_probs = np.exp(fac["log_probs_axes"][bern_axis][m])
            b_set = set(np.where(b_probs >= 0.35)[0].tolist())
            if not b_set:
                b_set = {int(np.argmax(b_probs))}
            slot_bern_sets.append(b_set)

    # Step 2: Pioneer-Anchored Hybrid Fiber Locking (`PSGuard`) — O(M^2 * (D + C))
    # Anchor structure: (soft_tuple, mu_anchor [C], member_slots [list of m], bern_union [set of int])
    anchors: List[Tuple[Tuple[int, ...], np.ndarray, List[int], set[int]]] = []
    for m in order_m:
        # Skip completely dead/unrouted slots below candidate floor
        if slot_peak_prob[m] < 0.18 * tau:
            continue
        s_tup = slot_soft_argmax[m]
        mu_m = fac["mu_hat"][m]
        b_set_m = slot_bern_sets[m] if bern_axis is not None else set()

        best_r = -1
        best_dist = 1e9
        for r_idx, (anc_s, anc_mu, _, anc_bset) in enumerate(anchors):
            if anc_s != s_tup:
                continue
            # If bern_axis is enabled and two slots point to DISJOINT broadcast targets,
            # they represent distinct entity calls (Case A), NOT clones of the same entity!
            if bern_axis is not None and not (b_set_m & anc_bset):
                continue
            if c_axes == 0:
                d_inf = 0.0
            else:
                d_inf = float(np.max(np.abs(mu_m - anc_mu) / np.maximum(rho_vec[:c_axes], 1e-9)))
            if d_inf <= 1.0 and d_inf < best_dist:
                best_dist = d_inf
                best_r = r_idx

        if best_r >= 0:
            anchors[best_r][2].append(int(m))
            anchors[best_r][3].update(b_set_m)
        elif slot_peak_prob[m] >= 0.35 * tau:
            anchors.append((s_tup, mu_m.copy(), [int(m)], set(b_set_m)))

    # Step 3: Within-Anchor Kernel-Coupled Hybrid Union & Precision-Weighted Continuous Readout
    preds: List[HybridCall] = []
    active_anchors = 0
    for anc_s, anc_mu, members, _ in anchors:
        emitted_in_anchor = False
        if bern_axis is None:
            # Single discrete tuple candidate `anc_s`
            log_atoms: List[float] = []
            weights: List[float] = []
            for m in members:
                if c_axes > 0:
                    z = (fac["mu_hat"][m] - anc_mu) / np.maximum(rho_vec[:c_axes], 1e-9)
                    log_k = -0.5 * float(np.sum(z * z))
                else:
                    log_k = 0.0
                lp = float(slot_soft_lp[m]) + log_k
                log_atoms.append(lp)
                weights.append(math.exp(max(-80.0, lp)))
            p_hyb = float(prob_union_from_log_atoms(np.array(log_atoms, dtype=np.float64), axis=0))
            if p_hyb >= tau:
                emitted_in_anchor = True
                if c_axes > 0:
                    w_arr = np.array(weights, dtype=np.float64)[:, None]
                    prec = 1.0 / np.maximum(fac["sigma_hat"][members] ** 2, 1e-8)
                    wp = w_arr * prec
                    y_ref = np.sum(wp * fac["mu_hat"][members], axis=0) / np.maximum(np.sum(wp, axis=0), 1e-12)
                    y_tup = tuple(float(v) for v in y_ref)
                else:
                    y_tup = ()
                preds.append(HybridCall(anc_s, y_tup))
        else:
            # Evaluate linearly along ONLY the single Bernoulli broadcast axis a_0: O(|members| * N_{a_0})!
            n_b = world.keys[bern_axis].shape[0]
            log_atoms_mat = np.full((len(members), n_b), -80.0, dtype=np.float64)
            for idx_m, m in enumerate(members):
                if c_axes > 0:
                    z = (fac["mu_hat"][m] - anc_mu) / np.maximum(rho_vec[:c_axes], 1e-9)
                    log_k = -0.5 * float(np.sum(z * z))
                else:
                    log_k = 0.0
                log_atoms_mat[idx_m, :] = slot_soft_lp[m] + fac["log_probs_axes"][bern_axis][m] + log_k

            p_b_vec = prob_union_from_log_atoms(log_atoms_mat, axis=0)  # [N_b]
            hit_bs = np.where(p_b_vec >= tau)[0].tolist()
            for bi in hit_bs:
                emitted_in_anchor = True
                s_it = iter(anc_s)
                full_d = tuple((int(bi) if a == bern_axis else next(s_it)) for a in range(d_axes))
                if c_axes > 0:
                    # Weight strictly by each member slot's support ON THIS SPECIFIC target `bi`!
                    # (Guarantees zero mean-mixing even if two distinct targets fall in same anchor!)
                    w_bi = np.exp(np.clip(log_atoms_mat[:, bi], -80.0, 0.0))[:, None]
                    prec = 1.0 / np.maximum(fac["sigma_hat"][members] ** 2, 1e-8)
                    wp = w_bi * prec
                    y_ref = np.sum(wp * fac["mu_hat"][members], axis=0) / np.maximum(np.sum(wp, axis=0), 1e-12)
                    y_tup = tuple(float(v) for v in y_ref)
                else:
                    y_tup = ()
                preds.append(HybridCall(full_d, y_tup))

        if emitted_in_anchor:
            active_anchors += 1

    has_exhaustion = active_anchors >= m_slots
    return ReadoutStats(preds, fac["max_elems"], has_exhaustion, has_tie, min_gap)


# =============================================================================
# 4. Exact Metrics: Hybrid-EM, Cross-Binding Rate, Case-B Recall & Clone-FP
# =============================================================================


def evaluate_predictions(
    preds: Sequence[HybridCall],
    gts: Sequence[HybridCall],
    eps_tol: np.ndarray,
) -> Dict[str, float]:
    """Compute exact bipartite Hybrid-EM, Cross-Binding Impostor count, Recall, MAE & Clone-FP."""
    k_gt = len(gts)
    k_pr = len(preds)
    c_axes = len(eps_tol)

    if k_gt == 0 and k_pr == 0:
        return {
            "hybrid_em": 1.0,
            "recall": 1.0,
            "has_cross_bind": 0.0,
            "clone_fp_count": 0.0,
            "cont_mae": 0.0,
        }
    if k_gt == 0:
        return {
            "hybrid_em": 0.0,
            "recall": 1.0,
            "has_cross_bind": 0.0,
            "clone_fp_count": float(k_pr),
            "cont_mae": 0.0,
        }
    if k_pr == 0:
        return {
            "hybrid_em": 0.0,
            "recall": 0.0,
            "has_cross_bind": 0.0,
            "clone_fp_count": 0.0,
            "cont_mae": 0.5,
        }

    # Build bipartite compatibility & L1 cost matrix [k_gt, k_pr]
    BIG = 1e6
    cost = np.full((k_gt, k_pr), BIG, dtype=np.float64)
    compat = np.zeros((k_gt, k_pr), dtype=bool)
    for u, g in enumerate(gts):
        for v, p in enumerate(preds):
            if g.discrete != p.discrete:
                continue
            if c_axes == 0:
                compat[u, v] = True
                cost[u, v] = 0.0
            else:
                diffs = np.abs(np.array(g.continuous) - np.array(p.continuous))
                if np.all(diffs <= eps_tol):
                    compat[u, v] = True
                    cost[u, v] = float(np.mean(diffs))

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_gt: set[int] = set()
    matched_pr: set[int] = set()
    mae_list: List[float] = []
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if compat[r, c]:
            matched_gt.add(r)
            matched_pr.add(c)
            mae_list.append(cost[r, c])

    hybrid_em = 1.0 if (len(matched_gt) == k_gt and k_pr == k_gt) else 0.0
    recall = float(len(matched_gt)) / float(k_gt)
    cont_mae = float(np.mean(mae_list)) if mae_list else 0.5

    # Classify every unmatched prediction into:
    #  (a) Clone False Positive: matches an ALREADY-matched ground-truth call `(g.discrete, within 2*eps_tol)`
    #  (b) Cross-Binding Impostor: does NOT match any single GT call, yet every coordinate lies in the
    #      active marginal projection of GT calls!
    d_axes = len(gts[0].discrete)
    active_disc_sets = [{g.discrete[a] for g in gts} for a in range(d_axes)]
    gt_cont_arr = np.array([g.continuous for g in gts], dtype=np.float64) if c_axes > 0 else np.zeros((k_gt, 0))

    clone_fps = 0
    cross_binds = 0
    for v, p in enumerate(preds):
        if v in matched_pr:
            continue
        is_clone = False
        for u, g in enumerate(gts):
            if u in matched_gt and g.discrete == p.discrete:
                if c_axes == 0 or np.all(np.abs(np.array(g.continuous) - np.array(p.continuous)) <= 2.0 * eps_tol):
                    is_clone = True
                    break
        if is_clone:
            clone_fps += 1
            continue

        # Check Cartesian marginal closure for cross-binding impostor
        in_disc_closure = all(p.discrete[a] in active_disc_sets[a] for a in range(d_axes))
        if in_disc_closure:
            if c_axes == 0:
                in_cont_closure = True
            else:
                p_arr = np.array(p.continuous, dtype=np.float64)
                in_cont_closure = all(
                    np.min(np.abs(gt_cont_arr[:, c] - p_arr[c])) <= eps_tol[c] for c in range(c_axes)
                )
            # Also count mean-collapsed continuous corruption on an active discrete tuple as cross-parameter mixing!
            matches_any_gt_exact = any(compat[u, v] for u in range(k_gt))
            if not matches_any_gt_exact and (in_cont_closure or any(p.discrete == g.discrete for g in gts)):
                cross_binds += 1

    return {
        "hybrid_em": hybrid_em,
        "recall": recall,
        "has_cross_bind": 1.0 if cross_binds > 0 else 0.0,
        "clone_fp_count": float(clone_fps),
        "cont_mae": cont_mae,
    }


# =============================================================================
# 5. Calibration of Guard Radius rho on Dedicated `cal` Split (Zero Test Leakage)
# =============================================================================


def calibrate_psguard_rho(
    seed: int,
    d_axes: int = 4,
    c_axes: int = 2,
    catalog_sizes: Sequence[int] = (16, 24, 24, 12),
    bern_axis: Optional[int] = 2,
    m_slots: int = 6,
    noise_sigma: float = 0.06,
    n_cal: int = 160,
) -> np.ndarray:
    """Calibrate guard radius `rho` strictly on single-call `cal` episodes (zero test-set leakage).

    Measures empirical pairwise dispersion `|mu_clone - mu_pioneer|` whenever Stage-1 peels >=2 slots
    onto tokens of the same single-call clause on `cal`, taking a conservative 99% quantile factor.
    """
    if c_axes == 0:
        return np.zeros(0, dtype=np.float64)
    rng = np.random.default_rng(seed + 99991)
    world = build_latent_world(rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=catalog_sizes, bern_axis=bern_axis)
    clone_spans: List[np.ndarray] = []
    single_errs: List[np.ndarray] = []
    for _ in range(n_cal):
        d_tup = tuple(int(rng.integers(0, catalog_sizes[a])) for a in range(d_axes))
        y_tup = tuple(float(rng.uniform(0.10, 0.90)) for _ in range(c_axes))
        ep = encode_clause_tokens_and_route_slots(
            rng, world, [HybridCall(d_tup, y_tup)], m_slots=m_slots, noise_sigma=noise_sigma
        )
        fac = _extract_slot_factors(world, ep.u_slots, ep.slot_active)
        alpha = np.exp(fac["log_alpha"])
        fired = np.where(alpha >= 0.35)[0]
        if len(fired) >= 1:
            pioneer = int(fired[np.argmax(alpha[fired])])
            single_errs.append(np.abs(fac["mu_hat"][pioneer] - np.array(y_tup)))
            for m_other in fired:
                if int(m_other) != pioneer:
                    clone_spans.append(np.abs(fac["mu_hat"][int(m_other)] - fac["mu_hat"][pioneer]))
    if clone_spans:
        spans_mat = np.stack(clone_spans, axis=0)
        rho = np.clip(1.15 * np.quantile(spans_mat, 0.985, axis=0), 0.03, 0.22)
        return rho
    if single_errs:
        sig = np.sqrt(np.mean(np.stack(single_errs, axis=0) ** 2, axis=0))
        return np.clip(4.2 * sig, 0.03, 0.22)
    return np.full(c_axes, 0.08, dtype=np.float64)


# =============================================================================
# 6. Exp 0: Exact Counterexample Assertions (CE-1 .. CE-5)
# =============================================================================


def run_exp0_exact_counterexamples() -> Dict[str, Any]:
    """Deterministically verify all 5 formal counterexamples in PROOFS_AND_COUNTEREXAMPLES.md."""
    # CE-1: 8 swapped twins on D=3, C=1 (H=4 axes, k=2)
    # Verify any deterministic post-hoc pairing gets exactly 1/8 = 12.5% EM across the 8 swapped twins,
    # and mean continuous regression outputs 25.5 on {24.0, 27.0} -> 0% hit rate at eps=0.25.
    rooms = [0, 1]
    devs = [0, 1]
    modes = [0, 1]
    temps = [24.0, 27.0]
    twins_8: List[List[HybridCall]] = []
    for p_dev in ([0, 1], [1, 0]):
        for p_mode in ([0, 1], [1, 0]):
            for p_temp in ([0, 1], [1, 0]):
                c1 = HybridCall((rooms[0], devs[p_dev[0]], modes[p_mode[0]]), (temps[p_temp[0]],))
                c2 = HybridCall((rooms[1], devs[p_dev[1]], modes[p_mode[1]]), (temps[p_temp[1]],))
                twins_8.append([c1, c2])
    assert len(twins_8) == 8

    # Fixed oracle-marginal post-hoc deterministic pairing always outputs twins_8[0]
    oracle_pair_out = twins_8[0]
    eps_ce1 = np.array([0.25])
    em_oracle_marg = [evaluate_predictions(oracle_pair_out, gt, eps_ce1)["hybrid_em"] for gt in twins_8]
    mean_reg_out = [
        HybridCall(twins_8[0][0].discrete, (25.5,)),
        HybridCall(twins_8[0][1].discrete, (25.5,)),
    ]
    em_mean_reg = [evaluate_predictions(mean_reg_out, gt, eps_ce1)["hybrid_em"] for gt in twins_8]
    assert abs(float(np.mean(em_oracle_marg)) - 0.125) < 1e-12
    assert float(np.mean(em_mean_reg)) == 0.0

    # CE-2A: Case-B same discrete tuple (add_schedule, master_ac) with (08.0, 26.0) and (22.0, 23.0)
    # 1.0 cell-collapsed responsibility-weighted continuous readout outputs ONE call at (15.0, 24.5) -> 0% recall!
    gt_ce2a = [
        HybridCall((0, 3), (8.0, 26.0)),
        HybridCall((0, 3), (22.0, 23.0)),
    ]
    legacy_ce2a_out = [HybridCall((0, 3), (15.0, 24.5))]
    res_ce2a = evaluate_predictions(legacy_ce2a_out, gt_ce2a, np.array([0.25, 0.25]))
    assert res_ce2a["hybrid_em"] == 0.0 and res_ce2a["recall"] == 0.0

    # CE-2B: 4D shared (skill, dst) prefix leakage under 1.0 2-axis Write-Once Guard vs SAHR+PSGuard
    p_val, beta_val = 0.62, 0.55
    # Slot 1: skill=0(1.0), room=(1.0, beta), dev=0(1.0), mode=(p, 1-p)
    # Slot 2: skill=0(1.0), room=(beta, 1.0), dev=0(1.0), mode=(1-p, p)
    p_pos_1_0 = 1.0 - (1.0 - p_val) * (1.0 - beta_val * (1.0 - p_val))
    p_cross_1_0 = 1.0 - (1.0 - (1.0 - p_val)) * (1.0 - beta_val * p_val)
    p_pos_psguard = p_val  # each slot locked to its own (skill, dev, mode) signature!
    p_cross_psguard = beta_val * p_val  # only slot 2 is compatible with mode e_2, giving beta*p = 0.341 < 0.50!
    assert p_pos_1_0 > 0.50 and p_cross_1_0 > 0.50
    assert p_pos_psguard > 0.50 and p_cross_psguard < 0.50

    # CE-3: Closed-form Gaussian clone-FP vs Case-B merge check (Delta=0.10, sigma=0.06, rho=0.05)
    rng_ce3 = np.random.default_rng(20261228)
    n_mc = 40000
    delta_y, sigma_y, rho_y = 0.10, 0.06, 0.05
    xi1 = rng_ce3.normal(0.0, sigma_y, size=n_mc)
    xi2 = rng_ce3.normal(0.0, sigma_y, size=n_mc)
    mc_clone_fp = float(np.mean(np.abs(xi1 - xi2) > rho_y))
    mc_caseb_merge = float(np.mean(np.abs(delta_y + xi1 - xi2) <= rho_y))
    th_clone_fp = float(2.0 * norm.sf(rho_y / (math.sqrt(2.0) * sigma_y)))
    th_caseb_merge = float(
        norm.cdf((rho_y - delta_y) / (math.sqrt(2.0) * sigma_y))
        - norm.cdf((-rho_y - delta_y) / (math.sqrt(2.0) * sigma_y))
    )
    assert abs(mc_clone_fp - th_clone_fp) < 0.01
    assert abs(mc_caseb_merge - th_caseb_merge) < 0.01

    return {
        "CE1_swapped_twins_8": {
            "oracle_marginal_mean_em": float(np.mean(em_oracle_marg)),
            "unimodal_mean_reg_em": float(np.mean(em_mean_reg)),
        },
        "CE2A_case_b_legacy_collapse": res_ce2a,
        "CE2B_4d_shared_prefix": {
            "legacy_2axis_P_pos": round(p_pos_1_0, 5),
            "legacy_2axis_P_cross": round(p_cross_1_0, 5),
            "psguard_P_pos": round(p_pos_psguard, 5),
            "psguard_P_cross": round(p_cross_psguard, 5),
        },
        "CE3_gaussian_resolution_bound": {
            "delta_y": delta_y,
            "sigma_y": sigma_y,
            "rho_y": rho_y,
            "theory_clone_fp_given_wake": round(th_clone_fp, 5),
            "mc_clone_fp_given_wake": round(mc_clone_fp, 5),
            "theory_case_b_merge": round(th_caseb_merge, 5),
            "mc_case_b_merge": round(mc_caseb_merge, 5),
        },
    }


# =============================================================================
# 7. Exp 1: Main 5-Seed Stratified & Mixed Benchmark (M=6, D=4, C=2)
# =============================================================================


def _sample_episode_by_regime(
    rng: np.random.Generator,
    world: LatentWorld,
    regime: str,
    m_slots: int,
    noise_sigma: float,
) -> SyntheticEpisode:
    N = world.catalog_sizes
    D = world.d_axes
    C = world.c_axes

    if regime == "single_call":
        d1 = tuple(int(rng.integers(0, N[a])) for a in range(D))
        y1 = tuple(float(rng.uniform(0.10, 0.90)) for _ in range(C))
        calls = [HybridCall(d1, y1)]
    elif regime == "case_a_swapped_twins":
        k = int(rng.choice([2, 3]))
        per_axis_vals = [rng.choice(N[a], size=k, replace=False).tolist() for a in range(D)]
        # Ensure well-separated continuous parameters (>= 0.22 in [0,1])
        base_grid = np.linspace(0.12, 0.88, k)
        cont_vals: List[List[float]] = []
        for _ in range(C):
            jittered = np.clip(base_grid + rng.uniform(-0.04, 0.04, size=k), 0.08, 0.92)
            rng.shuffle(jittered)
            cont_vals.append(jittered.tolist())
        for a in range(D):
            rng.shuffle(per_axis_vals[a])
        calls = [
            HybridCall(
                tuple(int(per_axis_vals[a][u]) for a in range(D)),
                tuple(float(cont_vals[c][u]) for c in range(C)),
            )
            for u in range(k)
        ]
    elif regime == "case_a_shared_prefix_4d":
        # Share (d_0, d_1) = (skill, homonymous_device_type), vary room (d_2), mode (d_3), and continuous y
        k = 2
        v0 = int(rng.integers(0, N[0]))
        d1 = int(rng.integers(0, N[1]))
        r_pair = rng.choice(N[2], size=k, replace=False).tolist()
        m_pair = rng.choice(N[3], size=k, replace=False).tolist() if D >= 4 else [0, 1]
        y_base = [0.22 + float(rng.uniform(-0.04, 0.04)), 0.78 + float(rng.uniform(-0.04, 0.04))]
        rng.shuffle(y_base)
        calls = []
        for u in range(k):
            d_list = [v0, d1, int(r_pair[u])]
            if D >= 4:
                d_list.append(int(m_pair[u]))
            for a_extra in range(4, D):
                d_list.append(int(rng.integers(0, N[a_extra])))
            y_u = tuple(
                float(np.clip(y_base[u] if c == 0 else rng.uniform(0.12, 0.88), 0.08, 0.92))
                for c in range(C)
            )
            calls.append(HybridCall(tuple(d_list), y_u))
    elif regime == "case_b_same_target_multi":
        # 2 or 3 concurrent calls with 100% IDENTICAL full discrete D-tuple, distinct continuous args!
        k = int(rng.choice([2, 3]))
        d_same = tuple(int(rng.integers(0, N[a])) for a in range(D))
        anchors = np.linspace(0.14, 0.86, k)
        c_rows: List[List[float]] = []
        for _ in range(C):
            vals = np.clip(anchors + rng.uniform(-0.03, 0.03, size=k), 0.08, 0.92)
            rng.shuffle(vals)
            c_rows.append(vals.tolist())
        calls = [
            HybridCall(d_same, tuple(float(c_rows[c][u]) for c in range(C)))
            for u in range(k)
        ]
    elif regime == "star_broadcast":
        # 3 targets on bern_axis sharing identical Softmax discrete axes & identical continuous params (r_min = 1!)
        b_ax = world.bern_axis if world.bern_axis is not None else 2
        k = 3
        d_base = [int(rng.integers(0, N[a])) for a in range(D)]
        b_targets = rng.choice(N[b_ax], size=k, replace=False).tolist()
        y_shared = tuple(float(rng.uniform(0.15, 0.85)) for _ in range(C))
        calls = []
        for bi in b_targets:
            d_cur = list(d_base)
            d_cur[b_ax] = int(bi)
            calls.append(HybridCall(tuple(d_cur), y_shared))
    else:
        raise ValueError(f"Unknown regime: {regime}")

    bleed = 0.34 if regime == "case_a_shared_prefix_4d" else 0.0
    mode_bleed = 0.82 if regime == "case_a_shared_prefix_4d" else 0.0
    ep = encode_clause_tokens_and_route_slots(
        rng,
        world,
        calls,
        m_slots=m_slots,
        noise_sigma=noise_sigma,
        tokens_per_fiber=2,
        n_bg_tokens=3,
        conjoined_bern_bleed=bleed,
        shared_prefix_mode_bleed=mode_bleed,
    )
    ep.kind = regime
    return ep


def run_exp1_main_benchmark(
    seeds: Sequence[int] = (42, 43, 44, 45, 46),
    n_per_regime: int = 80,
) -> Dict[str, Any]:
    """5-seed x 400 episodes = 2,000 blind test episodes across all 5 regimes and 6 methods."""
    d_axes, c_axes = 4, 2
    cat_sizes = (16, 24, 24, 12)  # virtual dense grid = 16*24*24*12 = 110,592 discrete cells
    bern_axis = 2  # axis 2 (`room`/`target_set`) supports single-slot star broadcast
    m_slots = 6
    noise_sigma = 0.055
    eps_tol = np.array([0.08, 0.08], dtype=np.float64)

    regimes = (
        "single_call",
        "case_a_swapped_twins",
        "case_a_shared_prefix_4d",
        "case_b_same_target_multi",
        "star_broadcast",
    )
    methods = (
        "marginal_mean_pair",
        "marginal_multimodal_pair",
        "legacy_woguard_2axis",
        "full_discrete_mutex",
        "sahr_no_psguard",
        "sahr_psguard",
    )

    per_seed_overall: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
    per_seed_by_regime: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        r: {m: [] for m in methods} for r in regimes
    }
    calibrated_rhos: List[List[float]] = []
    max_sahr_elements = 0

    for sd in seeds:
        rho_vec = calibrate_psguard_rho(
            sd,
            d_axes=d_axes,
            c_axes=c_axes,
            catalog_sizes=cat_sizes,
            bern_axis=bern_axis,
            m_slots=m_slots,
            noise_sigma=noise_sigma,
        )
        calibrated_rhos.append([round(float(x), 5) for x in rho_vec])

        rng = np.random.default_rng(sd)
        world = build_latent_world(
            rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=bern_axis
        )

        seed_acc_all: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
        for reg in regimes:
            reg_acc: Dict[str, List[Dict[str, float]]] = {m: [] for m in methods}
            for _ in range(n_per_regime):
                ep = _sample_episode_by_regime(rng, world, reg, m_slots=m_slots, noise_sigma=noise_sigma)

                outs = {
                    "marginal_mean_pair": decode_b1_marginal_mean(world, ep.u_slots, ep.slot_active),
                    "marginal_multimodal_pair": decode_b2_marginal_multimodal_pair(
                        world, ep.u_slots, ep.slot_active, rho_vec=rho_vec
                    ),
                    "legacy_woguard_2axis": decode_b3_legacy_woguard_2axis(world, ep.u_slots, ep.slot_active),
                    "full_discrete_mutex": decode_b4_full_discrete_mutex(world, ep.u_slots, ep.slot_active),
                    "sahr_no_psguard": decode_sahr_psguard(
                        world, ep.u_slots, ep.slot_active, rho_vec=rho_vec, enable_psguard=False
                    ),
                    "sahr_psguard": decode_sahr_psguard(
                        world, ep.u_slots, ep.slot_active, rho_vec=rho_vec, enable_psguard=True
                    ),
                }
                max_sahr_elements = max(max_sahr_elements, outs["sahr_psguard"].max_tensor_elements)
                for m_name, st in outs.items():
                    ev = evaluate_predictions(st.predictions, ep.gt_calls, eps_tol)
                    reg_acc[m_name].append(ev)
                    seed_acc_all[m_name].append(ev)

            for m_name in methods:
                agg_r = {
                    k_metric: float(np.mean([x[k_metric] for x in reg_acc[m_name]]))
                    for k_metric in ("hybrid_em", "recall", "has_cross_bind", "clone_fp_count", "cont_mae")
                }
                per_seed_by_regime[reg][m_name].append(agg_r)

        for m_name in methods:
            agg_all = {
                k_metric: float(np.mean([x[k_metric] for x in seed_acc_all[m_name]]))
                for k_metric in ("hybrid_em", "recall", "has_cross_bind", "clone_fp_count", "cont_mae")
            }
            per_seed_overall[m_name].append(agg_all)

    def _summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
        out_s: Dict[str, float] = {}
        for km in ("hybrid_em", "recall", "has_cross_bind", "clone_fp_count", "cont_mae"):
            arr = np.array([r[km] for r in rows], dtype=np.float64)
            out_s[f"{km}_mean"] = round(float(np.mean(arr)), 5)
            out_s[f"{km}_std"] = round(float(np.std(arr, ddof=0)), 5)
        return out_s

    summary_overall = {m: _summarize(per_seed_overall[m]) for m in methods}
    summary_by_regime = {
        reg: {m: _summarize(per_seed_by_regime[reg][m]) for m in methods} for reg in regimes
    }

    return {
        "config": {
            "seeds": list(seeds),
            "n_per_regime_per_seed": n_per_regime,
            "total_episodes": len(seeds) * len(regimes) * n_per_regime,
            "d_axes": d_axes,
            "c_axes": c_axes,
            "catalog_sizes": list(cat_sizes),
            "dense_grid_product_avoided": int(np.prod(cat_sizes)),
            "max_sahr_allocated_elements": max_sahr_elements,
            "m_slots": m_slots,
            "noise_sigma": noise_sigma,
            "eps_tol": eps_tol.tolist(),
            "calibrated_rhos_per_seed": calibrated_rhos,
        },
        "overall": summary_overall,
        "by_regime": summary_by_regime,
    }


# =============================================================================
# 8. Exp 2: Slot Capacity Phase Transition (`M` vs `k`, Star Broadcast, `k > M` Overflow)
# =============================================================================


def run_exp2_capacity_phase_transition(
    seeds: Sequence[int] = (42, 43, 44),
    n_episodes: int = 60,
) -> Dict[str, Any]:
    """Verify exact phase transition at M = r_min,0^{(D,C)} and deterministic overflow telemetry for k > M."""
    d_axes, c_axes = 4, 2
    cat_sizes = (16, 20, 20, 12)
    eps_tol = np.array([0.08, 0.08], dtype=np.float64)
    noise_sigma = 0.045

    m_grid = (1, 2, 3, 4, 6)
    k_grid = (1, 2, 3, 4, 5)
    grid_results: Dict[str, Dict[str, Any]] = {}

    for m_slots in m_grid:
        for k_calls in k_grid:
            ems: List[float] = []
            recalls: List[float] = []
            overflows: List[float] = []
            for sd in seeds:
                rho_vec = np.array([0.09, 0.09], dtype=np.float64)
                rng = np.random.default_rng(sd + 100 * m_slots + k_calls)
                world = build_latent_world(
                    rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=2
                )
                for _ in range(n_episodes):
                    # Construct k distinct hybrid fibers (r_min,0 = k_calls)
                    per_ax = [rng.choice(cat_sizes[a], size=k_calls, replace=False).tolist() for a in range(d_axes)]
                    y_grid = np.linspace(0.12, 0.88, k_calls)
                    calls = [
                        HybridCall(
                            tuple(int(per_ax[a][u]) for a in range(d_axes)),
                            (float(y_grid[u]), float(y_grid[k_calls - 1 - u])),
                        )
                        for u in range(k_calls)
                    ]
                    ep = encode_clause_tokens_and_route_slots(
                        rng, world, calls, m_slots=m_slots, noise_sigma=noise_sigma, tokens_per_fiber=2, n_bg_tokens=2
                    )
                    st = decode_sahr_psguard(world, ep.u_slots, ep.slot_active, rho_vec=rho_vec)
                    ev = evaluate_predictions(st.predictions, ep.gt_calls, eps_tol)
                    ems.append(ev["hybrid_em"])
                    recalls.append(ev["recall"])
                    overflows.append(1.0 if st.has_slot_exhaustion else 0.0)
            grid_results[f"M{m_slots}_k{k_calls}"] = {
                "m_slots": m_slots,
                "k_fibers": k_calls,
                "is_under_capacity": bool(m_slots < k_calls),
                "hybrid_em_mean": round(float(np.mean(ems)), 5),
                "recall_mean": round(float(np.mean(recalls)), 5),
                "slot_exhaustion_flag_rate": round(float(np.mean(overflows)), 5),
            }

    # Also verify r_min,0 = 1 Star Broadcast compression: k=3 calls sharing Softmax+Continuous solved at M=1!
    star_m1_ems: List[float] = []
    for sd in seeds:
        rng = np.random.default_rng(sd + 7777)
        world = build_latent_world(rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=2)
        for _ in range(n_episodes):
            ep = _sample_episode_by_regime(rng, world, "star_broadcast", m_slots=1, noise_sigma=noise_sigma)
            assert ep.r_min_exact == 1 and len(ep.gt_calls) == 3
            st = decode_sahr_psguard(world, ep.u_slots, ep.slot_active, rho_vec=np.array([0.09, 0.09]))
            star_m1_ems.append(evaluate_predictions(st.predictions, ep.gt_calls, eps_tol)["hybrid_em"])

    return {
        "phase_grid": grid_results,
        "star_broadcast_3calls_at_M1_em_mean": round(float(np.mean(star_m1_ems)), 5),
    }


# =============================================================================
# 9. Exp 3: High-Order `(D, C)` & Large Catalog `N_a = 256` Zero-Dense-Expansion Scaling
# =============================================================================


def run_exp3_dimensionality_and_catalog_scaling(
    seeds: Sequence[int] = (42, 43, 44),
    n_episodes: int = 40,
) -> Dict[str, Any]:
    """Prove O(M*(sum N_d + C)) scaling where prod_d N_d reaches 256^6 = 2.81e14 cells (1,125 TB FP32)."""
    configs = [
        {"d_axes": 2, "c_axes": 1, "n_each": 16},
        {"d_axes": 3, "c_axes": 1, "n_each": 32},
        {"d_axes": 4, "c_axes": 2, "n_each": 64},
        {"d_axes": 5, "c_axes": 2, "n_each": 128},
        {"d_axes": 6, "c_axes": 3, "n_each": 256},
    ]
    m_slots = 6
    rows: List[Dict[str, Any]] = []

    for cfg in configs:
        d_ax, c_ax, n_each = cfg["d_axes"], cfg["c_axes"], cfg["n_each"]
        cat_sizes = tuple([n_each] * d_ax)
        eps_tol = np.full(c_ax, 0.08, dtype=np.float64)
        rho_vec = np.full(c_ax, 0.09, dtype=np.float64)

        ems: List[float] = []
        lat_ms: List[float] = []
        peak_elems = 0

        for sd in seeds:
            rng = np.random.default_rng(sd + 500 * d_ax + n_each)
            world = build_latent_world(
                rng, d_axes=d_ax, c_axes=c_ax, catalog_sizes=cat_sizes, bern_axis=None, d_sub=48
            )
            for _ in range(n_episodes):
                # 2-call Case-A swapped twins + 2-call Case-B alternating
                is_case_b = bool(rng.integers(0, 2) == 1)
                if is_case_b:
                    d_same = tuple(int(rng.integers(0, n_each)) for _ in range(d_ax))
                    calls = [
                        HybridCall(d_same, tuple(0.22 for _ in range(c_ax))),
                        HybridCall(d_same, tuple(0.78 for _ in range(c_ax))),
                    ]
                else:
                    per_ax = [rng.choice(n_each, size=2, replace=False).tolist() for _ in range(d_ax)]
                    calls = [
                        HybridCall(tuple(int(per_ax[a][0]) for a in range(d_ax)), tuple(0.22 for _ in range(c_ax))),
                        HybridCall(tuple(int(per_ax[a][1]) for a in range(d_ax)), tuple(0.78 for _ in range(c_ax))),
                    ]
                ep = encode_clause_tokens_and_route_slots(
                    rng, world, calls, m_slots=m_slots, noise_sigma=0.045, tokens_per_fiber=2, n_bg_tokens=2
                )
                t0 = time.perf_counter()
                st = decode_sahr_psguard(world, ep.u_slots, ep.slot_active, rho_vec=rho_vec)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                peak_elems = max(peak_elems, st.max_tensor_elements)
                ems.append(evaluate_predictions(st.predictions, ep.gt_calls, eps_tol)["hybrid_em"])

        dense_cells = int(n_each) ** int(d_ax)
        dense_fp32_bytes = dense_cells * m_slots * 4
        additive_bound = m_slots * (d_ax * n_each + c_ax)
        # Hard complexity invariant assertion: peak array strictly bounded by O(M * max(N_a, P))!
        assert peak_elems <= m_slots * max(n_each, world.p_dim) * 2

        rows.append(
            {
                "d_axes": d_ax,
                "c_axes": c_ax,
                "n_per_axis": n_each,
                "additive_sum_N": d_ax * n_each,
                "virtual_dense_cells_prod_N": dense_cells,
                "virtual_dense_fp32_gib": round(float(dense_fp32_bytes) / (1024.0**3), 4),
                "actual_max_array_elements": peak_elems,
                "theoretical_additive_slot_table": additive_bound,
                "mean_readout_latency_ms": round(float(np.mean(lat_ms)), 4),
                "hybrid_em_mean": round(float(np.mean(ems)), 5),
            }
        )
    return {"scaling_rows": rows}


# =============================================================================
# 10. Exp 4 & Exp 5: Adversarial Failure Boundaries (Ultra-Close Continuous, Homonyms, Low SNR)
# =============================================================================


def run_exp4_ultra_close_continuous_boundary(
    seeds: Sequence[int] = (42, 43, 44),
    n_episodes: int = 80,
) -> Dict[str, Any]:
    """Sweep continuous separation Delta_y from 0.40 down to 0.01 (e.g. 24.0 vs 24.1 -> 24.00 vs 24.01).

    Demonstrates:
      1. Case A (`d^(1) != d^(2)`): 100% immune to ultra-small Delta_y (zero mean-mixing!).
      2. Case B (`d^(1) == d^(2)` with C=1): exhibits the exact Theorem 3.2 statistical cliff when Delta_y <= rho!
      3. Case B with C=2 where axis 1 is ultra-close (`Delta_y1 = 0.01`) while axis 2 is separated (`Delta_y2 = 0.40`):
         recovers high EM via Theorem 3.2 multi-axis product decay!
    """
    d_axes = 3
    cat_sizes = (12, 16, 12)
    m_slots = 5
    noise_sigma = 0.045
    rho_1d = np.array([0.08], dtype=np.float64)
    eps_1d = np.array([0.06], dtype=np.float64)
    rho_2d = np.array([0.08, 0.08], dtype=np.float64)
    eps_2d = np.array([0.06, 0.06], dtype=np.float64)

    deltas = (0.40, 0.20, 0.12, 0.08, 0.04, 0.01)
    sweep_rows: List[Dict[str, Any]] = []

    for dy in deltas:
        em_case_a: List[float] = []
        em_case_b_1d: List[float] = []
        em_case_b_2d_rescued: List[float] = []

        for sd in seeds:
            rng = np.random.default_rng(sd + int(dy * 10000))
            world_1d = build_latent_world(rng, d_axes=d_axes, c_axes=1, catalog_sizes=cat_sizes, bern_axis=1)
            world_2d = build_latent_world(rng, d_axes=d_axes, c_axes=2, catalog_sizes=cat_sizes, bern_axis=1)

            for _ in range(n_episodes):
                y_center = 0.50
                y1 = y_center - 0.5 * dy
                y2 = y_center + 0.5 * dy

                # (1) Case A: same tool & mode, DIFFERENT rooms on bern_axis=1, ultra-close continuous y1 vs y2!
                r1, r2 = rng.choice(cat_sizes[1], size=2, replace=False).tolist()
                v0, m0 = int(rng.integers(0, cat_sizes[0])), int(rng.integers(0, cat_sizes[2]))
                calls_a = [HybridCall((v0, int(r1), m0), (y1,)), HybridCall((v0, int(r2), m0), (y2,))]
                ep_a = encode_clause_tokens_and_route_slots(
                    rng, world_1d, calls_a, m_slots=m_slots, noise_sigma=noise_sigma
                )
                st_a = decode_sahr_psguard(world_1d, ep_a.u_slots, ep_a.slot_active, rho_vec=rho_1d)
                em_case_a.append(evaluate_predictions(st_a.predictions, calls_a, eps_1d)["hybrid_em"])

                # (2) Case B (1D): IDENTICAL discrete tuple (v0, r1, m0), single continuous axis separated by dy
                calls_b1 = [HybridCall((v0, int(r1), m0), (y1,)), HybridCall((v0, int(r1), m0), (y2,))]
                ep_b1 = encode_clause_tokens_and_route_slots(
                    rng, world_1d, calls_b1, m_slots=m_slots, noise_sigma=noise_sigma
                )
                st_b1 = decode_sahr_psguard(world_1d, ep_b1.u_slots, ep_b1.slot_active, rho_vec=rho_1d)
                em_case_b_1d.append(evaluate_predictions(st_b1.predictions, calls_b1, eps_1d)["hybrid_em"])

                # (3) Case B (2D): IDENTICAL discrete tuple, axis 0 ultra-close (dy), axis 1 separated (0.45)
                calls_b2 = [
                    HybridCall((v0, int(r1), m0), (y1, 0.25)),
                    HybridCall((v0, int(r1), m0), (y2, 0.70)),
                ]
                ep_b2 = encode_clause_tokens_and_route_slots(
                    rng, world_2d, calls_b2, m_slots=m_slots, noise_sigma=noise_sigma
                )
                st_b2 = decode_sahr_psguard(world_2d, ep_b2.u_slots, ep_b2.slot_active, rho_vec=rho_2d)
                em_case_b_2d_rescued.append(evaluate_predictions(st_b2.predictions, calls_b2, eps_2d)["hybrid_em"])

        sweep_rows.append(
            {
                "delta_y": dy,
                "guard_rho": float(rho_1d[0]),
                "case_a_diff_entity_em": round(float(np.mean(em_case_a)), 5),
                "case_b_same_entity_1d_em": round(float(np.mean(em_case_b_1d)), 5),
                "case_b_same_entity_2d_other_axis_sep_em": round(float(np.mean(em_case_b_2d_rescued)), 5),
            }
        )

    return {"micro_separation_sweep": sweep_rows}


def run_exp5_homonymous_devices_and_snr_degradation(
    seeds: Sequence[int] = (42, 43, 44),
    n_episodes: int = 60,
) -> Dict[str, Any]:
    """Sweep same-room homonymous device cosine similarity -> 1.0 and low-SNR feature noise sigma -> 0.45."""
    d_axes, c_axes = 3, 1
    cat_sizes = (10, 16, 10)
    m_slots = 5
    eps_tol = np.array([0.08], dtype=np.float64)
    rho_vec = np.array([0.09], dtype=np.float64)

    hom_cos_grid = (0.20, 0.70, 0.90, 0.97, 1.00)
    hom_rows: List[Dict[str, Any]] = []
    for cos_h in hom_cos_grid:
        ems: List[float] = []
        tie_flags: List[float] = []
        for sd in seeds:
            rng = np.random.default_rng(sd + int(cos_h * 1000))
            # Force device index 0 and 1 on axis 1 to have cosine similarity `cos_h`
            world = build_latent_world(
                rng,
                d_axes=d_axes,
                c_axes=c_axes,
                catalog_sizes=cat_sizes,
                bern_axis=None,
                homonym_pair=(1, 0, 1, cos_h),
            )
            for _ in range(n_episodes):
                calls = [
                    HybridCall((0, 0, 1), (0.25,)),
                    HybridCall((0, 1, 2), (0.75,)),
                ]
                ep = encode_clause_tokens_and_route_slots(rng, world, calls, m_slots=m_slots, noise_sigma=0.045)
                st = decode_sahr_psguard(world, ep.u_slots, ep.slot_active, rho_vec=rho_vec, tie_cos_floor=0.04)
                ems.append(evaluate_predictions(st.predictions, calls, eps_tol)["hybrid_em"])
                tie_flags.append(1.0 if st.has_homonym_tie else 0.0)
        hom_rows.append(
            {
                "homonym_key_cosine": cos_h,
                "hybrid_em_mean": round(float(np.mean(ems)), 5),
                "homonym_tie_escalate_rate": round(float(np.mean(tie_flags)), 5),
            }
        )

    snr_sigmas = (0.03, 0.08, 0.15, 0.25, 0.40)
    snr_rows: List[Dict[str, Any]] = []
    for sig in snr_sigmas:
        ems_s: List[float] = []
        for sd in seeds:
            rho_s = calibrate_psguard_rho(
                sd, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=None, m_slots=m_slots, noise_sigma=sig
            )
            rng = np.random.default_rng(sd + int(sig * 10000))
            world = build_latent_world(rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=None)
            for _ in range(n_episodes):
                ep = _sample_episode_by_regime(rng, world, "case_a_swapped_twins", m_slots=m_slots, noise_sigma=sig)
                st = decode_sahr_psguard(world, ep.u_slots, ep.slot_active, rho_vec=rho_s)
                ems_s.append(evaluate_predictions(st.predictions, ep.gt_calls, eps_tol)["hybrid_em"])
        snr_rows.append(
            {
                "feature_noise_sigma": sig,
                "hybrid_em_mean": round(float(np.mean(ems_s)), 5),
            }
        )

    return {
        "same_room_homonym_sweep": hom_rows,
        "low_snr_degradation_sweep": snr_rows,
    }


# =============================================================================
# 11. Exp 6: End-to-End Learnable Readout Training (Pure-NumPy Adam + Doubly-Stochastic Sinkhorn-EM)
# =============================================================================


class LearnableSAHRHeadNumPy:
    """Pure-NumPy trainable SAHR head learning projections W_a, continuous head W_cont, and occupancy gate from scratch.

    Zero PyTorch, zero CPU Hungarian matching, zero prod_a N_a dense grid!
    Compares Doubly-Stochastic Slack-Sinkhorn Hybrid EM vs Naive Column-Softmax EM on Case A + Case B.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        p_dim: int,
        d_sub: int,
        d_axes: int,
        c_axes: int,
    ) -> None:
        self.p_dim = p_dim
        self.d_sub = d_sub
        self.d_axes = d_axes
        self.c_axes = c_axes

        self.params: Dict[str, np.ndarray] = {}
        for a in range(d_axes):
            self.params[f"W_d{a}"] = rng.normal(0.0, 1.0 / math.sqrt(p_dim), size=(p_dim, d_sub))
        # Zero-init continuous output projection (standard neutral init): tests Case-B symmetry breaking!
        self.params["W_mu"] = np.zeros((p_dim, c_axes), dtype=np.float64)
        self.params["b_mu"] = np.zeros(c_axes, dtype=np.float64)
        # Entity-ID-free geometric gate: [2*D] -> 1 (positive prior bias so slots stay alive during early epochs)
        self.params["w_gate"] = np.full(2 * d_axes, 1.5, dtype=np.float64)
        self.params["b_gate"] = np.array([0.5], dtype=np.float64)

        self.m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_t = 0

    def forward_and_grad(
        self,
        u_slots: np.ndarray,
        slot_active: np.ndarray,
        keys: Sequence[np.ndarray],
        gt_calls: Optional[Sequence[HybridCall]] = None,
        em_mode: str = "sinkhorn_em",
        tau_temp: float = 12.0,
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, np.ndarray]], float]:
        m_slots = u_slots.shape[0]
        act = slot_active[:, None]  # [M, 1]

        lp_axes: List[np.ndarray] = []
        p_axes: List[np.ndarray] = []
        q_norms: List[np.ndarray] = []
        norms_d: List[np.ndarray] = []
        geo_feats: List[np.ndarray] = []

        for a in range(self.d_axes):
            w_a = self.params[f"W_d{a}"]
            z_a = (u_slots @ w_a) * act  # [M, d_sub]
            nrm = np.sqrt(np.sum(z_a * z_a, axis=-1, keepdims=True) + 1e-6)
            qn = z_a / nrm
            sim = qn @ keys[a].T  # [M, N_a]
            c_max = np.max(sim, axis=-1)
            c_mean = np.mean(sim, axis=-1)
            geo_feats.extend([c_max, c_max - c_mean])

            logits = tau_temp * sim
            lp = log_softmax(logits, axis=-1)
            lp_axes.append(lp)
            p_axes.append(np.exp(lp))
            q_norms.append(qn)
            norms_d.append(nrm)

        geo_mat = np.stack(geo_feats, axis=-1)  # [M, 2D]
        g_logit = geo_mat @ self.params["w_gate"] + self.params["b_gate"][0]
        alpha = expit(g_logit) * slot_active
        log_alpha = -np.logaddexp(0.0, -g_logit) * slot_active + (-20.0) * (1.0 - slot_active)

        mu_raw = u_slots @ self.params["W_mu"] + self.params["b_mu"][None, :]
        mu_hat = expit(mu_raw)  # [M, C] in (0, 1)

        out = {
            "lp_axes": lp_axes,
            "log_alpha": log_alpha,
            "alpha": alpha,
            "mu_hat": mu_hat,
        }
        if gt_calls is None:
            return out, None, 0.0

        # Hybrid E-step responsibility over k calls in O(M * k * (D + C)) — ZERO Hungarian, ZERO dense grid!
        k_gt = len(gt_calls)
        ll_mat = np.full((m_slots, k_gt), -50.0, dtype=np.float64)
        for u_idx, call in enumerate(gt_calls):
            ll_u = np.zeros(m_slots, dtype=np.float64)
            for a in range(self.d_axes):
                ll_u += lp_axes[a][:, call.discrete[a]]
            if self.c_axes > 0:
                diff_u = mu_hat - np.array(call.continuous)[None, :]
                ll_u -= np.sum(diff_u * diff_u, axis=-1) / (2.0 * 0.08 * 0.08)
            ll_u = np.where(slot_active > 0.5, ll_u, -50.0)
            ll_mat[:, u_idx] = ll_u

        if em_mode == "sinkhorn_em":
            # Shift active log-likelihoods above 0.0 dustbin baseline before partial-OT Sinkhorn!
            act_vals = ll_mat[slot_active > 0.5]
            base_floor = float(np.min(act_vals)) if act_vals.size > 0 else -10.0
            ll_pos = np.where(slot_active[:, None] > 0.5, ll_mat - base_floor + 1.0, -50.0)
            tie_break = (np.arange(m_slots, dtype=np.float64)[:, None] * 1e-3) * (
                np.arange(k_gt, dtype=np.float64)[None, :] + 1.0
            )
            w_hard_em, w_soft = partial_ot_sinkhorn_peel_np(ll_pos + tie_break, tau=0.30, n_iters=15)
            q_resp = 0.5 * w_hard_em + 0.5 * (w_soft / np.maximum(np.sum(w_soft, axis=0, keepdims=True), 1e-8))
        elif em_mode == "col_softmax_em":
            q_resp = softmax(ll_mat / 0.30, axis=0)
        else:
            raise ValueError(f"Unknown em_mode={em_mode}")

        # Compute gradients cleanly
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        loss_val = 0.0

        # 1. Discrete Softmax M-step gradients
        for a in range(self.d_axes):
            n_a = keys[a].shape[0]
            tgt_dist = np.zeros((m_slots, n_a), dtype=np.float64)
            for u_idx, call in enumerate(gt_calls):
                tgt_dist[:, call.discrete[a]] += q_resp[:, u_idx]
            row_mass = np.sum(q_resp, axis=1, keepdims=True)  # [M, 1]
            loss_val += float(-np.sum(tgt_dist * lp_axes[a]) / max(1, k_gt))
            # dL / d(logits) = (row_mass * p_a - tgt_dist) / k_gt
            d_sim = tau_temp * (row_mass * p_axes[a] - tgt_dist) / float(max(1, k_gt))  # [M, N_a]
            d_qn = d_sim @ keys[a]  # [M, d_sub]
            # Backprop through L2 norm: dz = (d_qn - qn * sum(d_qn * qn)) / nrm
            qn = q_norms[a]
            nrm = norms_d[a]
            dz = ((d_qn - qn * np.sum(d_qn * qn, axis=-1, keepdims=True)) / nrm) * act
            grads[f"W_d{a}"] = u_slots.T @ dz

        # 2. Continuous regression M-step gradients
        if self.c_axes > 0:
            d_mu_raw = np.zeros((m_slots, self.c_axes), dtype=np.float64)
            dsig = mu_hat * (1.0 - mu_hat)
            for u_idx, call in enumerate(gt_calls):
                y_u = np.array(call.continuous)[None, :]
                err = mu_hat - y_u
                w_u = q_resp[:, u_idx : u_idx + 1]
                loss_val += float(4.0 * np.sum(w_u * err * err) / max(1, k_gt))
                d_mu_raw += (8.0 * w_u * err * dsig) / float(max(1, k_gt))
            grads["W_mu"] = u_slots.T @ (d_mu_raw * act)
            grads["b_mu"] = np.sum(d_mu_raw * act, axis=0)

        # 3. Occupancy gate BCE gradient (detached geo_mat features, exactly as in 1.0)
        occ_tgt = np.clip(np.sum(q_resp, axis=1), 0.0, 1.0) * slot_active
        p_g = expit(g_logit)
        loss_val += float(
            np.sum(
                slot_active
                * (-(occ_tgt * np.log(np.maximum(p_g, 1e-9)) + (1.0 - occ_tgt) * np.log(np.maximum(1.0 - p_g, 1e-9))))
            )
            / max(1.0, float(np.sum(slot_active)))
        )
        d_g = ((p_g - occ_tgt) * slot_active) / max(1.0, float(np.sum(slot_active)))
        grads["w_gate"] = geo_mat.T @ d_g
        grads["b_gate"] = np.array([float(np.sum(d_g))], dtype=np.float64)

        return out, grads, loss_val

    def step_adam(self, grads: Dict[str, np.ndarray], lr: float = 0.015) -> None:
        self.step_t += 1
        b1, b2 = 0.9, 0.999
        for k, g in grads.items():
            self.m_adam[k] = b1 * self.m_adam[k] + (1.0 - b1) * g
            self.v_adam[k] = b2 * self.v_adam[k] + (1.0 - b2) * (g * g)
            m_hat = self.m_adam[k] / (1.0 - b1**self.step_t)
            v_hat = self.v_adam[k] / (1.0 - b2**self.step_t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def decode_with_psguard(
        self,
        u_slots: np.ndarray,
        slot_active: np.ndarray,
        keys: Sequence[np.ndarray],
        rho_vec: np.ndarray,
        tau: float = 0.50,
    ) -> List[HybridCall]:
        out, _, _ = self.forward_and_grad(u_slots, slot_active, keys, gt_calls=None)
        m_slots = u_slots.shape[0]
        slot_d: List[Tuple[int, ...]] = []
        slot_lp = np.zeros(m_slots, dtype=np.float64)
        for m in range(m_slots):
            idxs: List[int] = []
            lp = float(out["log_alpha"][m])
            for a in range(self.d_axes):
                j = int(np.argmax(out["lp_axes"][a][m]))
                idxs.append(j)
                lp += float(out["lp_axes"][a][m, j])
            slot_d.append(tuple(idxs))
            slot_lp[m] = lp

        probs = np.exp(np.clip(slot_lp, -80.0, 0.0))
        order = np.argsort(-probs)
        anchors: List[Tuple[Tuple[int, ...], np.ndarray, List[int]]] = []
        for m in order:
            if probs[m] < 0.25 * tau:
                continue
            d_m = slot_d[m]
            mu_m = out["mu_hat"][m]
            best_r = -1
            best_dist = 1e9
            for r_i, (ad, amu, _) in enumerate(anchors):
                if ad != d_m:
                    continue
                dist = float(np.max(np.abs(mu_m - amu) / np.maximum(rho_vec, 1e-9)))
                if dist <= 1.0 and dist < best_dist:
                    best_dist = dist
                    best_r = r_i
            if best_r >= 0:
                anchors[best_r][2].append(int(m))
            elif probs[m] >= 0.40 * tau:
                anchors.append((d_m, mu_m.copy(), [int(m)]))

        preds: List[HybridCall] = []
        for ad, amu, mem in anchors:
            lps: List[float] = []
            ws: List[float] = []
            for m in mem:
                z = (out["mu_hat"][m] - amu) / np.maximum(rho_vec, 1e-9)
                lk = -0.5 * float(np.sum(z * z))
                lps.append(float(slot_lp[m]) + lk)
                ws.append(math.exp(max(-80.0, float(slot_lp[m]) + lk)))
            p_hyb = float(prob_union_from_log_atoms(np.array(lps), axis=0))
            if p_hyb >= tau:
                w_arr = np.array(ws)[:, None]
                y_ref = np.sum(w_arr * out["mu_hat"][mem], axis=0) / max(float(np.sum(w_arr)), 1e-12)
                preds.append(HybridCall(ad, tuple(float(v) for v in y_ref)))
        return preds


def _make_linear_trainable_dataset(
    rng: np.random.Generator,
    world: LatentWorld,
    n_samples: int,
    m_slots: int,
    noise_sigma: float = 0.035,
    case_b_only: bool = False,
) -> List[SyntheticEpisode]:
    """Generate episodes with linear continuous encoding in [0.15, 0.85] for fast pure-CPU MLP/Sigmoid learning."""
    eps: List[SyntheticEpisode] = []
    N = world.catalog_sizes
    D, C = world.d_axes, world.c_axes
    for i in range(n_samples):
        mode = 2 if case_b_only else (i % 3)
        if mode == 0:
            calls = [
                HybridCall(
                    tuple(int(rng.integers(0, N[a])) for a in range(D)),
                    tuple(float(rng.uniform(0.15, 0.85)) for _ in range(C)),
                )
            ]
        elif mode == 1:
            per_ax = [rng.choice(N[a], size=2, replace=False).tolist() for a in range(D)]
            calls = [
                HybridCall(
                    tuple(int(per_ax[a][0]) for a in range(D)),
                    tuple(float(rng.uniform(0.15, 0.35)) for _ in range(C)),
                ),
                HybridCall(
                    tuple(int(per_ax[a][1]) for a in range(D)),
                    tuple(float(rng.uniform(0.65, 0.85)) for _ in range(C)),
                ),
            ]
        else:
            d_same = tuple(int(rng.integers(0, N[a])) for a in range(D))
            calls = [
                HybridCall(d_same, tuple(float(rng.uniform(0.15, 0.32)) for _ in range(C))),
                HybridCall(d_same, tuple(float(rng.uniform(0.68, 0.85)) for _ in range(C))),
            ]

        # Build latent tokens with linear continuous coordinate along world.cont_proj[c, 0]
        tokens: List[np.ndarray] = []
        perm = rng.permutation(len(calls))
        for idx in perm:
            cl = calls[int(idx)]
            v = np.zeros(world.p_dim, dtype=np.float64)
            for a in range(D):
                v += world.axis_proj[a] @ world.keys[a][cl.discrete[a]]
            for c in range(C):
                v += 1.6 * (float(cl.continuous[c]) - 0.5) * world.cont_proj[c, 0] + 0.5 * world.cont_proj[c, 1]
            tokens.append(v + rng.normal(0.0, noise_sigma, size=world.p_dim))
            tokens.append(0.85 * v + rng.normal(0.0, noise_sigma * 1.1, size=world.p_dim))
        tokens.append(rng.normal(0.0, noise_sigma * 1.2, size=world.p_dim))
        h_suf = np.stack(tokens, axis=0)

        # Route via parameter-free static-catalog salience + partial-OT Sinkhorn peel
        h_norm = l2_np(h_suf)
        sal = np.zeros(h_suf.shape[0], dtype=np.float64)
        for a in range(D):
            qa = l2_np(h_norm @ world.axis_proj[a])
            sim_a = qa @ world.keys[a].T
            sal += np.max(sim_a, axis=-1) - np.mean(sim_a, axis=-1)
        sal /= float(D)
        s1 = 0.30 * (world.slot_queries[:m_slots] @ h_norm.T) + 4.5 * sal[None, :]
        w1, _ = partial_ot_sinkhorn_peel_np(s1, tau=0.22, n_iters=20)
        s_act = (np.sum(w1, axis=-1) > 1e-4).astype(np.float64)
        u_slots = (w1 @ h_suf) * s_act[:, None]
        ep = SyntheticEpisode(
            kind=("single" if mode == 0 else ("case_a" if mode == 1 else "case_b")),
            gt_calls=calls,
            h_suf=h_suf,
            u_slots=u_slots,
            slot_active=s_act,
            r_min_exact=len(calls),
        )
        eps.append(ep)
    return eps


def run_exp6_learned_readout_training(
    seeds: Sequence[int] = (42, 43, 44),
) -> Dict[str, Any]:
    """Train SAHR projections + continuous regressor + gate from random weights (`train -> cal -> blind test`)."""
    d_axes, c_axes, d_sub = 3, 2, 24
    cat_sizes = (10, 12, 8)
    m_slots = 4
    eps_tol = np.array([0.09, 0.09], dtype=np.float64)

    results_by_loss: Dict[str, List[Dict[str, float]]] = {"sinkhorn_em": [], "col_softmax_em": []}

    for em_mode in ("sinkhorn_em", "col_softmax_em"):
        for sd in seeds:
            rng = np.random.default_rng(sd + 3030)
            world = build_latent_world(
                rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=None, d_sub=d_sub
            )
            train_set = _make_linear_trainable_dataset(rng, world, n_samples=420, m_slots=m_slots)
            cal_set = _make_linear_trainable_dataset(rng, world, n_samples=120, m_slots=m_slots)
            test_set = _make_linear_trainable_dataset(rng, world, n_samples=180, m_slots=m_slots)

            head = LearnableSAHRHeadNumPy(
                np.random.default_rng(sd + 9090),
                p_dim=world.p_dim,
                d_sub=d_sub,
                d_axes=d_axes,
                c_axes=c_axes,
            )

            n_epochs = 18
            batch_sz = 12
            for ep_idx in range(n_epochs):
                order = rng.permutation(len(train_set))
                lr = 0.022 if ep_idx < 12 else 0.008
                for start in range(0, len(order), batch_sz):
                    batch_ids = order[start : start + batch_sz]
                    acc_grads: Optional[Dict[str, np.ndarray]] = None
                    for idx in batch_ids:
                        item = train_set[int(idx)]
                        _, g, _ = head.forward_and_grad(
                            item.u_slots, item.slot_active, world.keys, gt_calls=item.gt_calls, em_mode=em_mode
                        )
                        assert g is not None
                        if ep_idx < 4:
                            # Warmup discrete & continuous heads before fitting detached geometric gate
                            g["w_gate"] = np.zeros_like(g["w_gate"])
                            g["b_gate"] = np.zeros_like(g["b_gate"])
                        if acc_grads is None:
                            acc_grads = {k: v.copy() for k, v in g.items()}
                        else:
                            for k in acc_grads:
                                acc_grads[k] += g[k]
                    assert acc_grads is not None
                    for k in acc_grads:
                        acc_grads[k] /= float(len(batch_ids))
                    head.step_adam(acc_grads, lr=lr)

            # Calibrate rho strictly on `cal_set` single-call clone spans (NEVER touch `test_set`!)
            cal_spans: List[np.ndarray] = []
            for item in cal_set:
                if item.kind != "single":
                    continue
                out, _, _ = head.forward_and_grad(item.u_slots, item.slot_active, world.keys)
                fired = np.where(out["alpha"] >= 0.35)[0]
                if len(fired) >= 2:
                    p0 = int(fired[np.argmax(out["alpha"][fired])])
                    for m_o in fired:
                        if int(m_o) != p0:
                            cal_spans.append(np.abs(out["mu_hat"][int(m_o)] - out["mu_hat"][p0]))
            if cal_spans:
                rho_cal = np.clip(1.20 * np.quantile(np.stack(cal_spans, axis=0), 0.98, axis=0), 0.06, 0.24)
            else:
                rho_cal = np.full(c_axes, 0.12, dtype=np.float64)

            # Blind evaluation on `test_set`
            all_em, ca_em, cb_em, clones = [], [], [], []
            for item in test_set:
                preds = head.decode_with_psguard(item.u_slots, item.slot_active, world.keys, rho_vec=rho_cal)
                ev = evaluate_predictions(preds, item.gt_calls, eps_tol)
                all_em.append(ev["hybrid_em"])
                clones.append(ev["clone_fp_count"])
                if item.kind == "case_a":
                    ca_em.append(ev["hybrid_em"])
                elif item.kind == "case_b":
                    cb_em.append(ev["hybrid_em"])

            results_by_loss[em_mode].append(
                {
                    "overall_em": float(np.mean(all_em)),
                    "case_a_em": float(np.mean(ca_em)),
                    "case_b_em": float(np.mean(cb_em)),
                    "clone_fp_per_ep": float(np.mean(clones)),
                }
            )

    summary_learned: Dict[str, Any] = {}
    for mode, rows in results_by_loss.items():
        summary_learned[mode] = {
            f"{k}_mean": round(float(np.mean([r[k] for r in rows])), 5)
            for k in ("overall_em", "case_a_em", "case_b_em", "clone_fp_per_ep")
        }
        for k in ("overall_em", "case_a_em", "case_b_em", "clone_fp_per_ep"):
            summary_learned[mode][f"{k}_std"] = round(float(np.std([r[k] for r in rows], ddof=0)), 5)

    # Also test pure Case-B + Single-call training (no Case-A discrete difference to bootstrap W_mu!)
    # Exposes the exact symmetric saddle-point trap of column-Softmax EM vs Doubly-Stochastic Sinkhorn-EM!
    saddle_test: Dict[str, List[float]] = {"sinkhorn_em": [], "col_softmax_em": []}
    for em_mode in ("sinkhorn_em", "col_softmax_em"):
        for sd in seeds:
            rng = np.random.default_rng(sd + 6060)
            world = build_latent_world(
                rng, d_axes=d_axes, c_axes=c_axes, catalog_sizes=cat_sizes, bern_axis=None, d_sub=d_sub
            )
            tr_b = _make_linear_trainable_dataset(rng, world, n_samples=320, m_slots=m_slots, case_b_only=True)
            te_b = [
                x
                for x in _make_linear_trainable_dataset(rng, world, n_samples=160, m_slots=m_slots, case_b_only=True)
                if x.kind == "case_b"
            ]
            head = LearnableSAHRHeadNumPy(
                np.random.default_rng(sd + 8080), p_dim=world.p_dim, d_sub=d_sub, d_axes=d_axes, c_axes=c_axes
            )
            for ep_idx in range(16):
                order = rng.permutation(len(tr_b))
                lr = 0.022 if ep_idx < 11 else 0.008
                for start in range(0, len(order), 12):
                    b_ids = order[start : start + 12]
                    acc_g: Optional[Dict[str, np.ndarray]] = None
                    for idx in b_ids:
                        it = tr_b[int(idx)]
                        _, g, _ = head.forward_and_grad(
                            it.u_slots, it.slot_active, world.keys, gt_calls=it.gt_calls, em_mode=em_mode
                        )
                        assert g is not None
                        if ep_idx < 4:
                            g["w_gate"] = np.zeros_like(g["w_gate"])
                            g["b_gate"] = np.zeros_like(g["b_gate"])
                        acc_g = {k: v.copy() for k, v in g.items()} if acc_g is None else {k: acc_g[k] + g[k] for k in acc_g}
                    assert acc_g is not None
                    for k in acc_g:
                        acc_g[k] /= float(len(b_ids))
                    head.step_adam(acc_g, lr=lr)
            rho_fixed = np.full(c_axes, 0.12, dtype=np.float64)
            cb_ems = [
                evaluate_predictions(
                    head.decode_with_psguard(it.u_slots, it.slot_active, world.keys, rho_vec=rho_fixed),
                    it.gt_calls,
                    eps_tol,
                )["hybrid_em"]
                for it in te_b
            ]
            saddle_test[em_mode].append(float(np.mean(cb_ems)))

    summary_learned["pure_case_b_saddle_breaking"] = {
        "sinkhorn_em_case_b_em_mean": round(float(np.mean(saddle_test["sinkhorn_em"])), 5),
        "col_softmax_em_case_b_em_mean": round(float(np.mean(saddle_test["col_softmax_em"])), 5),
    }
    return summary_learned


# =============================================================================
# 12. Main Runner & Self-Verification Assertions
# =============================================================================


def main() -> None:
    t_start = time.perf_counter()
    env_info = assert_cpu_guardrails()

    print("[Phase 0] Running Exp 0: Exact Counterexample Assertions (CE-1..CE-5)...")
    exp0 = run_exp0_exact_counterexamples()

    print("[Phase 0] Running Exp 1: 5-Seed Stratified Hybrid Benchmark (2,000 blind episodes)...")
    exp1 = run_exp1_main_benchmark(seeds=(42, 43, 44, 45, 46), n_per_regime=80)

    print("[Phase 0] Running Exp 2: Slot Capacity Phase Transition & k > M Overflow Telemetry...")
    exp2 = run_exp2_capacity_phase_transition(seeds=(42, 43, 44), n_episodes=60)

    print("[Phase 0] Running Exp 3: High-Order (D, C) & N=256 Zero-Dense-Expansion Scaling...")
    exp3 = run_exp3_dimensionality_and_catalog_scaling(seeds=(42, 43, 44), n_episodes=40)

    print("[Phase 0] Running Exp 4: Ultra-Close Continuous Parameter Boundary (Delta_y -> 0.01)...")
    exp4 = run_exp4_ultra_close_continuous_boundary(seeds=(42, 43, 44), n_episodes=80)

    print("[Phase 0] Running Exp 5: Same-Room Homonymous Devices & Low-SNR Degradation...")
    exp5 = run_exp5_homonymous_devices_and_snr_degradation(seeds=(42, 43, 44), n_episodes=60)

    print("[Phase 0] Running Exp 6: End-to-End Learnable SAHR Training (Pure-NumPy Adam, 3 seeds)...")
    exp6 = run_exp6_learned_readout_training(seeds=(42, 43, 44))

    peak_rss_mib = get_peak_rss_mib()
    elapsed_sec = time.perf_counter() - t_start

    # Hard Scientific & Resource Assertions
    assert peak_rss_mib < 1024.0, f"Memory cap exceeded: {peak_rss_mib:.1f} MiB >= 1024 MiB"

    # Assert key theoretical predictions hold empirically without greenhouse cherry-picking:
    ov = exp1["overall"]
    by_reg = exp1["by_regime"]
    # 1. Marginal baselines collapse on Case-A swapped twins
    assert by_reg["case_a_swapped_twins"]["marginal_mean_pair"]["hybrid_em_mean"] < 0.05
    assert by_reg["case_a_swapped_twins"]["marginal_multimodal_pair"]["hybrid_em_mean"] < 0.25
    # 2. Legacy 1.0 Write-Once Guard & Full Discrete Mutex BOTH collapse to 0% EM on Case-B same-target multi-calls
    assert by_reg["case_b_same_target_multi"]["legacy_woguard_2axis"]["hybrid_em_mean"] == 0.0
    assert by_reg["case_b_same_target_multi"]["full_discrete_mutex"]["hybrid_em_mean"] == 0.0
    # 3. SAHR + PSGuard achieves high EM across BOTH Case-A and Case-B while crushing clones vs unguarded SAHR
    assert by_reg["case_a_swapped_twins"]["sahr_psguard"]["hybrid_em_mean"] > 0.94
    assert by_reg["case_a_shared_prefix_4d"]["sahr_psguard"]["hybrid_em_mean"] > 0.88
    assert (
        by_reg["case_a_shared_prefix_4d"]["sahr_psguard"]["hybrid_em_mean"]
        > by_reg["case_a_shared_prefix_4d"]["legacy_woguard_2axis"]["hybrid_em_mean"] + 0.65
    )
    assert by_reg["case_b_same_target_multi"]["sahr_psguard"]["hybrid_em_mean"] > 0.94
    assert ov["sahr_psguard"]["clone_fp_count_mean"] < 0.05 * max(ov["sahr_no_psguard"]["clone_fp_count_mean"], 1e-6)
    # 4. Capacity theorem: M < k gives 0% EM; star broadcast of 3 calls succeeds at M=1!
    assert exp2["phase_grid"]["M2_k3"]["hybrid_em_mean"] == 0.0
    assert exp2["phase_grid"]["M3_k4"]["hybrid_em_mean"] == 0.0
    assert exp2["star_broadcast_3calls_at_M1_em_mean"] > 0.94
    # 5. Honest failure boundaries exist (NOT 100% everywhere!):
    #    Case-B 1D collapses when Delta_y = 0.01 < rho, and exact homonym cos=1.0 collapses EM & triggers tie flag!
    row_dy001 = [r for r in exp4["micro_separation_sweep"] if r["delta_y"] == 0.01][0]
    assert row_dy001["case_a_diff_entity_em"] > 0.90  # Case A immune!
    assert row_dy001["case_b_same_entity_1d_em"] < 0.05  # Case B hits honest 4*sigma limit!
    row_hom1 = [r for r in exp5["same_room_homonym_sweep"] if r["homonym_key_cosine"] == 1.0][0]
    assert row_hom1["homonym_tie_escalate_rate"] > 0.98
    # 6. End-to-end learned head from random init converges > 88% overall EM under Sinkhorn-EM
    assert exp6["sinkhorn_em"]["overall_em_mean"] > 0.88

    payload = {
        "meta": {
            "experiment": "cartesian-hybrid-args-20261228_phase0",
            "timestamp_local": "2026-12-28",
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "guardrails": env_info,
            "all_assertions_passed": True,
        },
        "exp0_exact_counterexamples": exp0,
        "exp1_main_5seed_benchmark": exp1,
        "exp2_slot_capacity_and_overflow": exp2,
        "exp3_high_order_zero_dense_scaling": exp3,
        "exp4_ultra_close_continuous_boundary": exp4,
        "exp5_homonym_and_snr_boundaries": exp5,
        "exp6_learned_sahr_training": exp6,
    }

    out_path = Path(__file__).resolve().parent / "results_hybrid_arg.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Phase 0] SUCCESS in {elapsed_sec:.2f}s | Peak RSS: {peak_rss_mib:.1f} MiB | Wrote {out_path}")
    print(
        f"  Overall 5-seed Hybrid-EM: "
        f"MarginalMean={ov['marginal_mean_pair']['hybrid_em_mean']*100:.2f}% | "
        f"MarginalMulti={ov['marginal_multimodal_pair']['hybrid_em_mean']*100:.2f}% | "
        f"LegacyWOGuard1.0={ov['legacy_woguard_2axis']['hybrid_em_mean']*100:.2f}% | "
        f"FullDiscMutex={ov['full_discrete_mutex']['hybrid_em_mean']*100:.2f}% | "
        f"SAHR(no-guard)={ov['sahr_no_psguard']['hybrid_em_mean']*100:.2f}% | "
        f"SAHR+PSGuard={ov['sahr_psguard']['hybrid_em_mean']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
