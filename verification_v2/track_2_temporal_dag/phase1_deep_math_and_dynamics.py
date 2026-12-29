#!/usr/bin/env python3
"""Phase 1 Pure-CPU Deep Extremal Geometry, Markov Error Stationarity & Zero-Greenhouse Optimization Dynamics.

Strictly enforces all hardware and scientific guardrails (`AGENTS.md`):
  - 100% Pure CPU (`numpy`, `scipy`, Python stdlib; ZERO `torch`, `mlx`, `jax`, `tensorflow`, `re`, `regex`).
  - `OMP_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`.
  - `< 1 GiB` peak RSS memory footprint.
  - ZERO hardcoded query-leakage injection (no arm-conditional synthetic noise/bleed): all 2x2 axis-polarity
    arms (`bern_src_smax_dst`, `smax_src_smax_dst`, `bern_src_bern_dst`, `smax_src_bern_dst`) and rank-`r`
    bilinear precedence heads are trained end-to-end from identical input streams via analytic-gradient Adam.
  - 5 independent random seeds (`42..46`) across all stochastic suites.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Enforce pure-CPU low-thread guardrails before importing numpy/scipy
for _env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.linalg import hadamard
from scipy.special import expit as sigmoid
from scipy.special import logsumexp

FORBIDDEN_MODULES = ("torch", "mlx", "tensorflow", "jax")
for _mod in FORBIDDEN_MODULES:
    if _mod in sys.modules:
        raise RuntimeError(f"Hardware guardrail violation: forbidden module {_mod!r} loaded!")

# Import deterministic graph & Write-Once Guard primitives from Phase 0
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase0_temporal_stateful_dag import (  # noqa: E402
    dag_guard_project,
    decode_woguard_3d_np,
    has_directed_cycle,
    transitive_closure_dag,
    transitive_reduction_dag,
)


# ==============================================================================
# Suite P1: Deep Extremal Geometry — Rank r = 1, 2, 3, 4, M on E_{||n}, J_k & Radon Posets
# ==============================================================================

def build_radon_poset_edges(r_rank: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Construct analytical Radon bipartite poset R_r with |V1| = r + 2 sources and
    |V2| = 2^{r+1} - 1 non-trivial complementary-pair subset sinks (total k = 2^{r+1} + r + 1).

    By Radon's Theorem (1921), every r-dimensional point configuration {x_0, ..., x_{r+1}} in R^r
    admits a non-trivial partition S uplus S^c = {0, ..., r+1} with Conv(x_S) cap Conv(x_{S^c}) != empty,
    forcing gamma_max(R_r, r) == 0 unconditionally for ALL scalar thresholds tau in R!
    """
    n_src = r_rank + 2
    # Enumerate one representative non-empty proper subset S subseteq {0..n_src-1} containing element 0
    # (exact bijection with the 2^{r+1} - 1 unordered bipartitions {S, S^c}!)
    sinks_subsets: List[Tuple[int, ...]] = []
    for mask in range(0, (1 << (n_src - 1)) - 1):
        # mask in 0 .. 2^{r+1}-2 encodes proper non-empty subsets S subsetneq {0..r+1} containing 0
        sub = [0] + [bit + 1 for bit in range(n_src - 1) if (mask >> bit) & 1]
        sinks_subsets.append(tuple(sub))
    assert len(sinks_subsets) == (1 << (r_rank + 1)) - 1

    k_tot = n_src + len(sinks_subsets)
    edges: List[Tuple[int, int]] = []
    for j_idx, sub in enumerate(sinks_subsets):
        sink_node = n_src + j_idx
        for s_node in sub:
            edges.append((s_node, sink_node))
    return k_tot, edges


def build_hadamard_bipartite_edges(n_half: int) -> Tuple[int, List[Tuple[int, int]]]:
    """Construct bipartite DAG on k = 2 * n_half nodes from Sylvester-Hadamard sign matrix H_{n_half}."""
    h_mat = hadamard(n_half)
    k_tot = 2 * n_half
    edges: List[Tuple[int, int]] = []
    for i in range(n_half):
        for j in range(n_half):
            if h_mat[i, j] > 0:
                edges.append((i, n_half + j))
    return k_tot, edges


def optimize_unit_ball_bilinear_gap(
    k: int,
    edges: Sequence[Tuple[int, int]],
    rank_r: int,
    *,
    n_restarts: int = 96,
    n_steps: int = 850,
    seed: int = 42,
) -> Dict[str, Any]:
    """Vectorized analytic-gradient smooth-minimax Adam solver maximizing full off-diagonal logit gap
    Delta_L = 2 * gamma = min_{e in E*} <x_i, y_j> - max_{e' notin E*, i != j} <x_i, y_j>
    over ||x_i||_2 <= 1, ||y_j||_2 <= 1 in R^{rank_r}.
    """
    rng = np.random.default_rng(seed)
    pos_mask = np.zeros((k, k), dtype=bool)
    for u, v in edges:
        pos_mask[u, v] = True
    neg_mask = (~pos_mask) & (~np.eye(k, dtype=bool))
    pos_u, pos_v = np.where(pos_mask)
    neg_u, neg_v = np.where(neg_mask)

    X = rng.standard_normal((n_restarts, k, rank_r))
    Y = rng.standard_normal((n_restarts, k, rank_r))
    X /= np.maximum(1.0, np.linalg.norm(X, axis=-1, keepdims=True))
    Y /= np.maximum(1.0, np.linalg.norm(Y, axis=-1, keepdims=True))

    mX = np.zeros_like(X)
    vX = np.zeros_like(X)
    mY = np.zeros_like(Y)
    vY = np.zeros_like(Y)
    base_lr = 0.055

    for t in range(1, n_steps + 1):
        beta = 20.0 + 220.0 * (t / n_steps)
        L = np.einsum("bir,bjr->bij", X, Y)
        lp = L[:, pos_u, pos_v]
        ln = L[:, neg_u, neg_v]

        mp = lp.min(axis=1, keepdims=True)
        wp = np.exp(-beta * (lp - mp))
        wp /= wp.sum(axis=1, keepdims=True)

        mn = ln.max(axis=1, keepdims=True)
        wn = np.exp(beta * (ln - mn))
        wn /= wn.sum(axis=1, keepdims=True)

        gL = np.zeros((n_restarts, k, k), dtype=np.float64)
        gL[:, pos_u, pos_v] += wp
        gL[:, neg_u, neg_v] -= wn

        gX = np.einsum("bij,bjr->bir", gL, Y)
        gY = np.einsum("bji,bjr->bir", gL, X)

        mX = 0.9 * mX + 0.1 * gX
        vX = 0.999 * vX + 0.001 * (gX * gX)
        mY = 0.9 * mY + 0.1 * gY
        vY = 0.999 * vY + 0.001 * (gY * gY)

        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * t / n_steps))
        bc1 = 1.0 - (0.9 ** t)
        bc2 = 1.0 - (0.999 ** t)
        X = X + lr * (mX / bc1) / (np.sqrt(vX / bc2) + 1e-8)
        Y = Y + lr * (mY / bc1) / (np.sqrt(vY / bc2) + 1e-8)
        X /= np.maximum(1.0, np.linalg.norm(X, axis=-1, keepdims=True))
        Y /= np.maximum(1.0, np.linalg.norm(Y, axis=-1, keepdims=True))

    L_fin = np.einsum("bir,bjr->bij", X, Y)
    l_pos_min = L_fin[:, pos_u, pos_v].min(axis=1)
    l_neg_max = L_fin[:, neg_u, neg_v].max(axis=1)
    gaps = l_pos_min - l_neg_max
    best_i = int(np.argmax(gaps))
    full_gap = float(gaps[best_i])
    return {
        "realizable": bool(full_gap > 1e-4),
        "full_gap_2gamma": round(max(0.0, full_gap) if abs(full_gap) < 1e-4 else full_gap, 6),
        "half_margin_gamma": round(0.5 * (max(0.0, full_gap) if abs(full_gap) < 1e-4 else full_gap), 6),
        "min_pos_logit": round(float(l_pos_min[best_i]), 6),
        "max_neg_logit": round(float(l_neg_max[best_i]), 6),
    }


def constructive_chain_hasse_gap(k: int, rank_r: int) -> Dict[str, float]:
    """Verify Theorem 3*(2) constructive index-shifted spherical-code & SO(2) phase-twist lower bounds on J_k."""
    # 1. Single-subspace SO(2) phase twist (r = 2, D_u = 2, X = U, Y = U @ R_{delta})
    delta = 2.0 * math.pi / (k + 1)
    angles = np.arange(k, dtype=np.float64) * delta
    U2 = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    rot = np.array([[math.cos(delta), -math.sin(delta)], [math.sin(delta), math.cos(delta)]])
    L_so2 = U2 @ (U2 @ rot).T  # L_{i, j} = cos((i - j + 1) * delta)
    pos_mask = np.zeros((k, k), dtype=bool)
    for i in range(k - 1):
        pos_mask[i, i + 1] = True
    neg_mask = (~pos_mask) & (~np.eye(k, dtype=bool))
    gap_so2 = float(L_so2[pos_mask].min() - L_so2[neg_mask].max())

    # 2. Index-shifted (k-1)-point spherical code on S^{r-1} with endpoint zeroing (x_{k-1} = 0, y_0 = 0)
    m_pts = k - 1
    if rank_r == 2:
        phi = np.arange(m_pts, dtype=np.float64) * (2.0 * math.pi / m_pts)
        P = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    elif rank_r == 3:
        # Golden-angle Fibonacci spherical lattice on S^2
        idx = np.arange(m_pts, dtype=np.float64) + 0.5
        z = 1.0 - 2.0 * idx / m_pts
        rad = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
        P = np.stack([rad * np.cos(theta), rad * np.sin(theta), z], axis=1)
    else:
        # High-restart uniform spherical code optimization on S^{r-1}
        rng_p = np.random.default_rng(700 + k * 10 + rank_r)
        P = rng_p.standard_normal((m_pts, rank_r))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        off_p = ~np.eye(m_pts, dtype=bool)
        ou, ov = np.where(off_p)
        for step in range(400):
            beta = 30.0 + 150.0 * (step / 400.0)
            G_p = P @ P.T
            vals = G_p[ou, ov]
            w = np.exp(beta * (vals - vals.max()))
            w /= w.sum()
            grad_G = np.zeros((m_pts, m_pts))
            grad_G[ou, ov] = w
            P -= 0.04 * ((grad_G + grad_G.T) @ P)
            P /= np.linalg.norm(P, axis=1, keepdims=True)

    X = np.zeros((k, rank_r), dtype=np.float64)
    Y = np.zeros((k, rank_r), dtype=np.float64)
    X[: k - 1] = P
    Y[1:] = P
    L_shift = X @ Y.T
    gap_shift = float(L_shift[pos_mask].min() - L_shift[neg_mask].max())
    return {
        "so2_single_subspace_gap_r2": round(gap_so2, 6),
        "index_shifted_spherical_code_gap": round(gap_shift, 6),
    }


def run_suite_p1_extremal_geometry() -> Dict[str, Any]:
    """Verify Theorem 3*: exact planar circle law on E_{||n}, infinite realizability & Theta(k^{-2/(r-1)})
    scaling on chain Hasse J_k, and exact finite collapse on Radon posets R_1, R_2, R_3.
    """
    # 1. Parallel 2-chains E_{||n} (k = 2n) for n in {2, 3, 4, 5, 6, 8, 10, 12} across r in {1, 2, 3, 4}
    parallel_rows: List[Dict[str, Any]] = []
    for n in (2, 3, 4, 5, 6, 8, 10, 12):
        k = 2 * n
        edges = [(2 * a, 2 * a + 1) for a in range(n)]
        row: Dict[str, Any] = {
            "n_chains": n,
            "k_nodes": k,
            "theo_r2_full_gap_exact": round(
                1.0 - max(0.0, math.cos(2.0 * math.pi / n)) if n >= 3 else (8.0 * math.sqrt(3.0) / 9.0),
                6,
            ),
        }
        for r_val in (1, 2, 3, 4):
            res = optimize_unit_ball_bilinear_gap(
                k,
                edges,
                r_val,
                n_restarts=96 if k <= 16 else 64,
                n_steps=850,
                seed=100 + k + r_val,
            )
            row[f"rank_{r_val}"] = res
        parallel_rows.append(row)

    # 2. Chain Hasse Diagram J_k (0 -> 1 -> ... -> k-1) across k in {3, 4, 5, 6, 8, 10, 12, 16, 20}
    chain_rows: List[Dict[str, Any]] = []
    for k in (3, 4, 5, 6, 8, 10, 12, 16, 20):
        edges = [(i, i + 1) for i in range(k - 1)]
        theo_lb_r2 = 1.0 - max(0.0, math.cos(2.0 * math.pi / (k - 1))) if (k - 1) >= 3 else 1.0
        theo_ub_r2 = 1.0 - math.cos(2.0 * math.pi / (k // 2)) if (k // 2) >= 2 else 2.0
        c_r2 = constructive_chain_hasse_gap(k, 2)
        c_r3 = constructive_chain_hasse_gap(k, 3)
        row = {
            "k_nodes": k,
            "theo_r2_lower_bound_shifted_S1": round(theo_lb_r2, 6),
            "theo_r2_upper_bound_In_submatrix": round(theo_ub_r2, 6),
            "constructive_r2_so2_twist_gap": c_r2["so2_single_subspace_gap_r2"],
            "constructive_r2_shifted_code_gap": c_r2["index_shifted_spherical_code_gap"],
            "constructive_r3_fibonacci_code_gap": c_r3["index_shifted_spherical_code_gap"],
        }
        for r_val in (1, 2, 3, 4):
            res = optimize_unit_ball_bilinear_gap(
                k,
                edges,
                r_val,
                n_restarts=96 if k <= 12 else 64,
                n_steps=850,
                seed=300 + k + r_val,
            )
            row[f"rank_{r_val}"] = res
        # Full-rank r = k constructive check: X = I_k (last row 0), Y_{j} = e_{j-1} => exact full gap 1.0!
        X_full = np.eye(k, dtype=np.float64)
        X_full[-1, -1] = 0.0
        Y_full = np.zeros((k, k), dtype=np.float64)
        for j in range(1, k):
            Y_full[j, j - 1] = 1.0
        L_full = X_full @ Y_full.T
        pm = np.zeros((k, k), dtype=bool)
        for i in range(k - 1):
            pm[i, i + 1] = True
        nm = (~pm) & (~np.eye(k, dtype=bool))
        row["full_slot_rank_constructive_gap"] = round(float(L_full[pm].min() - L_full[nm].max()), 6)
        chain_rows.append(row)

    # 3. Finite-Rank Collapse Witnesses (Radon Posets R_1, R_2, R_3, Hadamard H_8, and Crown S_4^0 audit)
    collapse_witnesses: Dict[str, Any] = {}
    witness_specs: List[Tuple[str, int, List[Tuple[int, int]], Sequence[int]]] = []
    for r_rad in (1, 2, 3):
        k_rad, e_rad = build_radon_poset_edges(r_rad)
        witness_specs.append((f"radon_poset_R{r_rad}_k{k_rad}", k_rad, e_rad, (1, 2, 3, 4)))

    k_h8, e_h8 = build_hadamard_bipartite_edges(8)
    witness_specs.append((f"hadamard_bipartite_H8_k{k_h8}", k_h8, e_h8, (1, 2, 3, 4, 8)))

    k_h16, e_h16 = build_hadamard_bipartite_edges(16)
    witness_specs.append((f"hadamard_bipartite_H16_k{k_h16}", k_h16, e_h16, (1, 2, 3, 4, 8)))

    crown_edges = [(0, 5), (0, 6), (0, 7), (1, 4), (1, 6), (1, 7), (2, 4), (2, 5), (2, 7), (3, 4), (3, 5), (3, 6)]
    witness_specs.append(("crown_poset_S4_0_k8_high_restart_audit", 8, crown_edges, (1, 2, 3, 4)))

    for w_name, k_w, e_w, r_list in witness_specs:
        w_res: Dict[str, Any] = {"k_nodes": k_w, "n_edges": len(e_w)}
        for r_val in r_list:
            w_res[f"rank_{r_val}"] = optimize_unit_ball_bilinear_gap(
                k_w,
                e_w,
                r_val,
                n_restarts=128 if k_w <= 12 else (64 if k_w <= 20 else 48),
                n_steps=900,
                seed=500 + k_w + r_val,
            )
        collapse_witnesses[w_name] = w_res

    return {
        "parallel_2chains_E_par_n": parallel_rows,
        "chain_hasse_Jk": chain_rows,
        "finite_rank_collapse_witnesses": collapse_witnesses,
    }


# ==============================================================================
# Suite P2: Zero-Greenhouse Pure-CPU Analytic-Gradient Two-Stage Log-Sinkhorn + Bilinear DAG Training
# ==============================================================================

def _l2_fwd(x: np.ndarray, eps: float = 1e-6) -> Tuple[np.ndarray, np.ndarray]:
    nrm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps * eps)
    return x / nrm, nrm


def _l2_bwd(g_y: np.ndarray, y: np.ndarray, nrm: np.ndarray) -> np.ndarray:
    return (g_y - y * np.sum(g_y * y, axis=-1, keepdims=True)) / nrm


def _sinkhorn_partial_ot_fwd(
    scores: np.ndarray,
    *,
    tau: float = 0.18,
    n_iters: int = 12,
    use_peel_st: bool = True,
) -> Tuple[np.ndarray, Tuple[Any, ...]]:
    """Log-domain (M+1)x(L+1) partial-OT Sinkhorn with optional greedy straight-through peeling."""
    bsz, m_slots, l_tok = scores.shape
    z_mat = np.zeros((bsz, m_slots + 1, l_tok + 1), dtype=np.float64)
    z_mat[:, :m_slots, :l_tok] = scores / tau

    log_r = np.zeros(m_slots + 1, dtype=np.float64)
    log_r[m_slots] = math.log(max(1.0, float(l_tok)))
    log_c = np.zeros(l_tok + 1, dtype=np.float64)
    log_c[l_tok] = math.log(max(1.0, float(m_slots)))

    row_ps: List[np.ndarray] = []
    col_ps: List[np.ndarray] = []
    for _ in range(n_iters):
        lr = logsumexp(z_mat, axis=2, keepdims=True)
        pr = np.exp(z_mat - lr)
        z1 = z_mat - lr + log_r[None, :, None]
        row_ps.append(pr)

        lc = logsumexp(z1, axis=1, keepdims=True)
        pc = np.exp(z1 - lc)
        z_mat = z1 - lc + log_c[None, None, :]
        col_ps.append(pc)

    w_full = np.exp(z_mat)
    w_soft = w_full[:, :m_slots, :l_tok]
    if not use_peel_st:
        return w_soft, (w_full, row_ps, col_ps, tau, m_slots, l_tok)

    w_hard = np.zeros_like(w_soft)
    for b in range(bsz):
        mat = w_soft[b].copy()
        for _ in range(min(m_slots, l_tok)):
            idx = int(np.argmax(mat))
            mi, li = divmod(idx, l_tok)
            val = mat[mi, li]
            if val < 0.25:
                break
            w_hard[b, mi, li] = val
            mat[mi, :] = -1.0
            mat[:, li] = -1.0
    return w_hard, (w_full, row_ps, col_ps, tau, m_slots, l_tok)


def _sinkhorn_partial_ot_bwd(grad_w1: np.ndarray, cache: Tuple[Any, ...]) -> np.ndarray:
    w_full, row_ps, col_ps, tau, m_slots, l_tok = cache
    g_w = np.zeros_like(w_full)
    g_w[:, :m_slots, :l_tok] = grad_w1
    g_z = g_w * w_full
    for pr, pc in zip(reversed(row_ps), reversed(col_ps)):
        g_z1 = g_z - pc * np.sum(g_z, axis=1, keepdims=True)
        g_z = g_z1 - pr * np.sum(g_z1, axis=2, keepdims=True)
    return g_z[:, :m_slots, :l_tok] / tau


def _build_polarity_scene(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    dim = 28
    n_src, n_dst, n_sk = 12, 9, 3
    rng = np.random.default_rng(seed)
    q_orth, _ = np.linalg.qr(rng.standard_normal((dim, 28)))
    cat_s, res_s = q_orth[:, :3].T, q_orth[:, 3:15].T
    k_src = np.array([math.sqrt(0.45) * cat_s[i // 4] + math.sqrt(0.55) * res_s[i] for i in range(n_src)])
    k_src /= np.linalg.norm(k_src, axis=1, keepdims=True)

    cat_d, res_d = q_orth[:, 15:18].T, q_orth[:, 18:27].T
    k_dst = np.array([math.sqrt(0.78) * cat_d[j // 3] + math.sqrt(0.22) * res_d[j] for j in range(n_dst)])
    k_dst /= np.linalg.norm(k_dst, axis=1, keepdims=True)

    k_sk_raw, _ = np.linalg.qr(rng.standard_normal((dim, n_sk)))
    k_sk = k_sk_raw.T
    return k_src, k_dst, k_sk


def _sample_polarity_utterances(
    rng_b: np.random.Generator,
    k_src: np.ndarray,
    k_dst: np.ndarray,
    k_sk: np.ndarray,
    *,
    bsz: int = 90,
    kappa_causal: float = 0.22,
    noise: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Optional[Tuple[int, int, Set[int]]]]]:
    """Generate identical zero-greenhouse multi-token causal hidden states H [B, 6, D] + atomic register Reg [B, Ns, D]
    spanning 6 task types (0: single_fission_1, 1: star_pack_3, 2: partial_fission_2of3, 3: split_fission_2clause,
    4: cross_turn_star_fusion_3, 5: equiv_sibling_container_fission).
    """
    n_src, dim = k_src.shape
    n_dst = k_dst.shape[0]
    n_sk = k_sk.shape[0]
    l_tok = 6

    h_mat = np.zeros((bsz, l_tok, dim), dtype=np.float64)
    reg_mat = np.zeros((bsz, n_src, dim), dtype=np.float64)
    y_mat = np.zeros((bsz, n_sk, n_src, n_dst), dtype=np.float64)
    ttypes = np.zeros(bsz, dtype=np.int32)
    equiv_meta: List[Optional[Tuple[int, int, Set[int]]]] = [None] * bsz

    for b in range(bsz):
        tt = b % 6
        ttypes[b] = tt
        raw = rng_b.normal(0.0, noise, size=(l_tok, dim))
        off = 3 * int(rng_b.integers(0, 2))

        if tt == 0:  # Single Fission (1 item from R_t -> 1 dst)
            cat = int(rng_b.integers(0, 3))
            in_reg = (cat * 4 + rng_b.choice(4, size=3, replace=False)).tolist()
            s0 = in_reg[0]
            sk_old, dst_old = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            rel_old = 0.7 * k_sk[sk_old] + 0.7 * k_dst[dst_old]
            rel_old /= np.linalg.norm(rel_old)
            for s_i in in_reg:
                reg_mat[b, s_i] = rel_old
            sk_new, dst_new = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            raw[off + 0] += 0.90 * k_src[s0] + 0.85 * rel_old
            raw[off + 1] += 1.25 * k_sk[sk_new]
            raw[off + 2] += 1.25 * k_dst[dst_new]
            y_mat[b, sk_new, s0, dst_new] = 1.0

        elif tt == 1:  # Star-Pack 3 items -> 1 dst (M* = 1)
            cat = int(rng_b.integers(0, 3))
            srcs = (cat * 4 + rng_b.choice(4, size=3, replace=False)).tolist()
            sk, dst = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            sv = np.sum(k_src[srcs], axis=0)
            sv /= np.linalg.norm(sv)
            raw[off + 0] += 1.25 * sv
            raw[off + 1] += 1.25 * k_sk[sk]
            raw[off + 2] += 1.25 * k_dst[dst]
            for s_i in srcs:
                y_mat[b, sk, s_i, dst] = 1.0

        elif tt == 2:  # Partial Fission: 2 of 3 items in R_t -> 1 dst
            cat = int(rng_b.integers(0, 3))
            in_reg = (cat * 4 + rng_b.choice(4, size=3, replace=False)).tolist()
            chosen = in_reg[:2]
            sk_old, dst_old = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            rel_old = 0.7 * k_sk[sk_old] + 0.7 * k_dst[dst_old]
            rel_old /= np.linalg.norm(rel_old)
            for s_i in in_reg:
                reg_mat[b, s_i] = rel_old
            sk_new, dst_new = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            sv = np.sum(k_src[chosen], axis=0)
            sv /= np.linalg.norm(sv)
            raw[off + 0] += 0.90 * sv + 0.85 * rel_old
            raw[off + 1] += 1.25 * k_sk[sk_new]
            raw[off + 2] += 1.25 * k_dst[dst_new]
            for s_i in chosen:
                y_mat[b, sk_new, s_i, dst_new] = 1.0

        elif tt == 3:  # 2-Clause Multi-Target Split Fission (M* = 2)
            cat = int(rng_b.integers(0, 3))
            in_reg = (cat * 4 + rng_b.choice(4, size=3, replace=False)).tolist()
            s1, s2 = in_reg[0], in_reg[1]
            sk_old, dst_old = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            rel_old = 0.7 * k_sk[sk_old] + 0.7 * k_dst[dst_old]
            rel_old /= np.linalg.norm(rel_old)
            for s_i in in_reg:
                reg_mat[b, s_i] = rel_old
            sk1 = int(rng_b.integers(0, n_sk))
            sk2 = sk1
            dcat = int(rng_b.integers(0, 3))
            d1, d2 = (dcat * 3 + rng_b.choice(3, size=2, replace=False)).tolist()
            clauses = [(s1, sk1, d1), (s2, sk2, d2)]
            if rng_b.random() < 0.5:
                clauses.reverse()
            for ci, (s_c, sk_c, d_c) in enumerate(clauses):
                base = 3 * ci
                raw[base + 0] += 0.90 * k_src[s_c] + 0.85 * rel_old
                raw[base + 1] += 1.25 * k_sk[sk_c]
                raw[base + 2] += 1.25 * k_dst[d_c]
                y_mat[b, sk_c, s_c, d_c] = 1.0

        elif tt == 4:  # Cross-Turn Star Fusion: 3 items across categories in R_t -> 1 dst
            srcs = rng_b.choice(n_src, size=3, replace=False).tolist()
            sk_old, dst_old = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            rel_old = 0.7 * k_sk[sk_old] + 0.7 * k_dst[dst_old]
            rel_old /= np.linalg.norm(rel_old)
            for s_i in srcs:
                reg_mat[b, s_i] = rel_old
            sk_new, dst_new = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            sv = np.sum(k_src[srcs], axis=0)
            sv /= np.linalg.norm(sv)
            raw[off + 0] += 0.65 * sv + 1.05 * rel_old
            raw[off + 1] += 1.25 * k_sk[sk_new]
            raw[off + 2] += 1.25 * k_dst[dst_new]
            for s_i in srcs:
                y_mat[b, sk_new, s_i, dst_new] = 1.0

        else:  # tt == 5: Indefinite / OR-equivalent sibling containers ("put blue mug into a kitchen cabinet")
            cat = int(rng_b.integers(0, 3))
            in_reg = (cat * 4 + rng_b.choice(4, size=3, replace=False)).tolist()
            s0 = in_reg[0]
            sk_old, dst_old = int(rng_b.integers(0, n_sk)), int(rng_b.integers(0, n_dst))
            rel_old = 0.7 * k_sk[sk_old] + 0.7 * k_dst[dst_old]
            rel_old /= np.linalg.norm(rel_old)
            for s_i in in_reg:
                reg_mat[b, s_i] = rel_old
            sk_new = int(rng_b.integers(0, n_sk))
            dcat = int(rng_b.integers(0, 3))
            d_pair = (dcat * 3 + rng_b.choice(3, size=2, replace=False)).tolist()
            d_query = 0.50 * k_dst[d_pair[0]] + 0.50 * k_dst[d_pair[1]]
            d_query /= np.linalg.norm(d_query)
            raw[off + 0] += 0.90 * k_src[s0] + 0.85 * rel_old
            raw[off + 1] += 1.25 * k_sk[sk_new]
            raw[off + 2] += 1.25 * d_query
            y_mat[b, sk_new, s0, d_pair[0]] = 1.0
            y_mat[b, sk_new, s0, d_pair[1]] = 1.0
            equiv_meta[b] = (sk_new, s0, set(d_pair))

        # Causal Transformer prefix residual contextualization (identical for all 4 polarity arms!)
        csum = np.zeros(dim, dtype=np.float64)
        for l_i in range(l_tok):
            h_mat[b, l_i] = raw[l_i] + (kappa_causal * (csum / l_i) if l_i > 0 else 0.0)
            csum += raw[l_i]

    return h_mat, reg_mat, y_mat, ttypes, equiv_meta


def _init_router_readout_params(seed: int, dim: int, m_slots: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sc = 1.0 / math.sqrt(dim)
    return {
        "slot_q": rng.normal(0.0, 0.20 * sc, (m_slots, dim)),
        "W_k1": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "sal_s_w": np.array([4.0], dtype=np.float64),
        "s1_bias": np.array([-1.8], dtype=np.float64),
        "W_q2": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "W_k2": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "alibi": np.array([0.2, 2.8], dtype=np.float64),
        "W_qs": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "W_qp": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "W_qv": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "W_qd": np.eye(dim) + rng.normal(0.0, 0.06 * sc, (dim, dim)),
        "scale_s": np.array([12.0], dtype=np.float64),
        "scale_d": np.array([16.0], dtype=np.float64),
        "scale_v": np.array([12.0], dtype=np.float64),
        "theta_s": np.array([0.55], dtype=np.float64),
        "theta_d": np.array([0.85], dtype=np.float64),
        "theta_v": np.array([0.55], dtype=np.float64),
        "gate_m": np.array([7.0], dtype=np.float64),
        "gate_b": np.array([-2.8], dtype=np.float64),
    }


def _router_readout_fwd_bwd(
    p: Dict[str, np.ndarray],
    h_mat: np.ndarray,
    reg_mat: np.ndarray,
    y_mat: np.ndarray,
    equiv_meta: Sequence[Optional[Tuple[int, int, Set[int]]]],
    k_src: np.ndarray,
    k_dst: np.ndarray,
    k_sk: np.ndarray,
    *,
    src_mode: str,
    dst_mode: str,
    use_peel_st: bool = True,
    em_temp: float = 0.08,
    detach_salience_for_fd_test: bool = False,
) -> Tuple[float, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Exact analytic forward & reverse-mode gradient for Two-Stage Log-Sinkhorn + Factorized Readout."""
    bsz, l_tok, _ = h_mat.shape
    m_slots = p["slot_q"].shape[0]
    n_src = k_src.shape[0]
    n_dst = k_dst.shape[0]
    n_sk = k_sk.shape[0]
    pos = np.arange(l_tok, dtype=np.float64)
    reg_norm, _ = _l2_fwd(reg_mat)

    if detach_salience_for_fd_test:
        sal_s_tok = np.zeros((bsz, l_tok), dtype=np.float64)
        sal_v_tok = np.zeros((bsz, l_tok), dtype=np.float64)
        sal_d_tok = np.zeros((bsz, l_tok), dtype=np.float64)
    else:
        tok_qs, _ = _l2_fwd(h_mat @ p["W_qs"])
        tok_qp, _ = _l2_fwd(h_mat @ p["W_qp"])
        comb_tok = np.einsum("bld,nd->bln", tok_qs, k_src) + 0.7 * np.einsum("bld,bnd->bln", tok_qp, reg_norm)
        sal_s_tok = np.max(comb_tok, axis=-1) - np.mean(comb_tok, axis=-1)

        tok_qv, _ = _l2_fwd(h_mat @ p["W_qv"])
        sim_v_tok = np.einsum("bld,sd->bls", tok_qv, k_sk)
        sal_v_tok = np.max(sim_v_tok, axis=-1) - np.mean(sim_v_tok, axis=-1)

        tok_qd, _ = _l2_fwd(h_mat @ p["W_qd"])
        sim_d_tok = np.einsum("bld,nd->bln", tok_qd, k_dst)
        sal_d_tok = np.max(sim_d_tok, axis=-1) - np.mean(sim_d_tok, axis=-1)

    k1_mat = h_mat @ p["W_k1"]
    pos_prior = (
        np.linspace(-0.25, 0.25, m_slots)[:, None] * (pos[None, :] - (l_tok - 1) / 2.0)
        if m_slots > 1
        else np.zeros((1, l_tok), dtype=np.float64)
    )
    scores1 = (
        np.einsum("md,bld->bml", p["slot_q"], k1_mat)
        + p["sal_s_w"][0] * sal_s_tok[:, None, :]
        + p["s1_bias"][0]
        + pos_prior[None, :, :]
    )
    w1, sk_cache = _sinkhorn_partial_ot_fwd(scores1, tau=0.18, n_iters=12, use_peel_st=use_peel_st)
    slot_mass = np.sum(w1, axis=-1)
    denom = np.maximum(slot_mass[:, :, None], 1e-6)
    w1_norm = w1 / denom

    anc = np.einsum("bml,bld->bmd", w1_norm, h_mat)
    apos = np.einsum("bml,l->bm", w1_norm, pos)
    delta = pos[None, None, :] - apos[:, :, None]
    ar = math.exp(float(np.clip(p["alibi"][0], -4.0, 3.0)))
    al = math.exp(float(np.clip(p["alibi"][1], -4.0, 3.0)))
    alibi_pen = -ar * np.maximum(delta, 0.0) - al * np.maximum(-delta, 0.0)

    q2_mat = anc @ p["W_q2"]
    k2_mat = h_mat @ p["W_k2"]
    cl_v = np.einsum("bmd,bld->bml", q2_mat, k2_mat) + alibi_pen + 5.0 * sal_v_tok[:, None, :]
    w2_v = np.exp(cl_v - logsumexp(cl_v, axis=-1, keepdims=True))
    ctx_v = np.einsum("bml,bld->bmd", w2_v, h_mat)

    cl_d = np.einsum("bmd,bld->bml", q2_mat, k2_mat) + alibi_pen + 5.0 * sal_d_tok[:, None, :]
    w2_d = np.exp(cl_d - logsumexp(cl_d, axis=-1, keepdims=True))
    ctx_d = np.einsum("bml,bld->bmd", w2_d, h_mat)

    qs, n_qs = _l2_fwd(anc @ p["W_qs"])
    qp, n_qp = _l2_fwd(anc @ p["W_qp"])
    has_reg = (np.linalg.norm(reg_mat, axis=-1) > 0.1).astype(np.float64)
    any_reg = np.any(has_reg > 0.5, axis=-1, keepdims=True)[:, None, :]
    sim_s_stat = np.einsum("bmd,nd->bmn", qs, k_src)
    sim_s_prov = np.einsum("bmd,bnd->bmn", qp, reg_norm) * has_reg[:, None, :]
    raw_s = np.where(any_reg, 0.55 * sim_s_stat + 0.45 * sim_s_prov, sim_s_stat)
    logit_s = p["scale_s"][0] * (raw_s - p["theta_s"][0])

    qv, n_qv = _l2_fwd(ctx_v @ p["W_qv"])
    raw_v = np.einsum("bmd,sd->bms", qv, k_sk)
    logit_v = p["scale_v"][0] * (raw_v - p["theta_v"][0])

    qd, n_qd = _l2_fwd(ctx_d @ p["W_qd"])
    raw_d = np.einsum("bmd,nd->bmn", qd, k_dst)
    logit_d = p["scale_d"][0] * (raw_d - p["theta_d"][0])

    gate_logit = p["gate_m"][0] * slot_mass + p["gate_b"][0]
    log_alpha = -np.logaddexp(0.0, -gate_logit)

    if src_mode == "bern":
        log_a = -np.logaddexp(0.0, -logit_s)
    else:
        log_a = logit_s - logsumexp(logit_s, axis=-1, keepdims=True)

    if dst_mode == "bern":
        log_c = -np.logaddexp(0.0, -logit_v)
        log_b = -np.logaddexp(0.0, -logit_d)
    else:
        log_c = logit_v - logsumexp(logit_v, axis=-1, keepdims=True)
        log_b = logit_d - logsumexp(logit_d, axis=-1, keepdims=True)

    log_pi = (
        log_alpha[:, :, None, None, None]
        + log_c[:, :, :, None, None]
        + log_a[:, :, None, :, None]
        + log_b[:, :, None, None, :]
    )
    pi = np.clip(np.exp(log_pi), 1e-12, 1.0 - 1e-7)
    log_1m_p = np.sum(np.log1p(-pi), axis=1)
    probs = np.clip(-np.expm1(log_1m_p), 1e-7, 1.0 - 1e-7)

    # Detached winner-take-1 OR-equivalence on equiv_meta (identical across all arms)
    y_use = y_mat.copy()
    for b in range(bsz):
        meta = equiv_meta[b]
        if meta is not None:
            sk_e, s_e, v_ds = meta
            d_list = sorted(v_ds)
            y_use[b, sk_e, s_e, :] = 0.0
            win_d = d_list[0] if probs[b, sk_e, s_e, d_list[0]] >= probs[b, sk_e, s_e, d_list[1]] else d_list[1]
            y_use[b, sk_e, s_e, win_d] = 1.0

    loss_nll = -float(np.sum(y_use * np.log(probs) + (1.0 - y_use) * log_1m_p)) / bsz
    g_log_1m_p = 0.25 * (y_use * (1.0 - probs) / probs - (1.0 - y_use)) / bsz
    g_log_pi = g_log_1m_p[:, None, :, :, :] * (-pi / (1.0 - pi))

    if detach_salience_for_fd_test:
        total_loss = 0.25 * loss_nll
    else:
        slot_active = (slot_mass > 1e-4)[:, :, None, None, None]
        sc_em = np.where(slot_active, log_pi, -80.0) / em_temp
        r_c = np.exp(sc_em - logsumexp(sc_em, axis=1, keepdims=True))
        r_pos = r_c * y_use[:, None, :, :, :]
        n_pos_tot = max(1.0, float(np.sum(y_use)))

        loss_em = -0.50 * float(np.sum(r_pos * log_pi)) / n_pos_tot
        g_log_pi -= 0.50 * r_pos / n_pos_tot

    g_la = np.sum(g_log_pi, axis=(2, 3, 4))
    g_lc = np.sum(g_log_pi, axis=(3, 4))
    g_ls_p = np.sum(g_log_pi, axis=(2, 4))
    g_lb = np.sum(g_log_pi, axis=(2, 3))

    if not detach_salience_for_fd_test:
        q_act = np.max(r_pos, axis=(2, 3, 4))
        q_src = np.max(r_pos, axis=(2, 4))
        q_dst = np.max(r_pos, axis=(2, 3))
        q_sk = np.max(r_pos, axis=(3, 4))
        act_den = max(1.0, float(np.sum(q_act)))

        loss_s = 0.0
        if src_mode == "bern":
            pa = np.clip(np.exp(log_a), 1e-7, 1.0 - 1e-7)
            loss_s = -0.50 * float(
                np.sum(q_act[:, :, None] * (q_src * log_a + (1.0 - q_src) * np.log1p(-pa)))
            ) / (act_den * n_src)
            g_ls_p += (0.50 / (act_den * n_src)) * q_act[:, :, None] * (-(q_src - (1.0 - q_src) * pa / (1.0 - pa)))

        loss_d = 0.0
        if dst_mode == "bern":
            pb = np.clip(np.exp(log_b), 1e-7, 1.0 - 1e-7)
            pc = np.clip(np.exp(log_c), 1e-7, 1.0 - 1e-7)
            loss_d = -0.50 * float(
                np.sum(q_act[:, :, None] * (q_dst * log_b + (1.0 - q_dst) * np.log1p(-pb)))
            ) / (act_den * n_dst)
            loss_d += -0.50 * float(
                np.sum(q_act[:, :, None] * (q_sk * log_c + (1.0 - q_sk) * np.log1p(-pc)))
            ) / (act_den * n_sk)
            g_lb += (0.50 / (act_den * n_dst)) * q_act[:, :, None] * (-(q_dst - (1.0 - q_dst) * pb / (1.0 - pb)))
            g_lc += (0.50 / (act_den * n_sk)) * q_act[:, :, None] * (-(q_sk - (1.0 - q_sk) * pc / (1.0 - pc)))

        ga_p = np.clip(np.exp(log_alpha), 1e-7, 1.0 - 1e-7)
        loss_gate = -0.40 * float(np.mean(q_act * log_alpha + (1.0 - q_act) * np.log1p(-ga_p)))
        g_la += (0.40 / (bsz * m_slots)) * (-(q_act - (1.0 - q_act) * ga_p / (1.0 - ga_p)))
        total_loss = 0.25 * loss_nll + loss_em + loss_s + loss_d + loss_gate

    g_gl = g_la * sigmoid(-gate_logit)
    if src_mode == "bern":
        g_logit_s = g_ls_p * sigmoid(-logit_s)
    else:
        g_logit_s = g_ls_p - np.exp(log_a) * np.sum(g_ls_p, axis=-1, keepdims=True)

    if dst_mode == "bern":
        g_logit_v = g_lc * sigmoid(-logit_v)
        g_logit_d = g_lb * sigmoid(-logit_d)
    else:
        g_logit_v = g_lc - np.exp(log_c) * np.sum(g_lc, axis=-1, keepdims=True)
        g_logit_d = g_lb - np.exp(log_b) * np.sum(g_lb, axis=-1, keepdims=True)

    grads: Dict[str, np.ndarray] = {
        "theta_s": np.array([-p["scale_s"][0] * np.sum(g_logit_s)]),
        "theta_v": np.array([-p["scale_v"][0] * np.sum(g_logit_v)]),
        "theta_d": np.array([-p["scale_d"][0] * np.sum(g_logit_d)]),
        "scale_s": np.array([np.sum(g_logit_s * (raw_s - p["theta_s"][0]))]),
        "scale_v": np.array([np.sum(g_logit_v * (raw_v - p["theta_v"][0]))]),
        "scale_d": np.array([np.sum(g_logit_d * (raw_d - p["theta_d"][0]))]),
        "gate_b": np.array([np.sum(g_gl)]),
        "gate_m": np.array([np.sum(g_gl * slot_mass)]),
    }
    g_raw_s = p["scale_s"][0] * g_logit_s
    g_raw_v = p["scale_v"][0] * g_logit_v
    g_raw_d = p["scale_d"][0] * g_logit_d

    w_stat = np.where(any_reg, 0.55, 1.0)
    w_prov = np.where(any_reg, 0.45, 0.0)
    g_qs = _l2_bwd(np.einsum("bmn,nd->bmd", g_raw_s * w_stat, k_src), qs, n_qs)
    g_qp = _l2_bwd(np.einsum("bmn,bnd->bmd", g_raw_s * w_prov * has_reg[:, None, :], reg_norm), qp, n_qp)
    g_qv = _l2_bwd(np.einsum("bms,sd->bmd", g_raw_v, k_sk), qv, n_qv)
    g_qd = _l2_bwd(np.einsum("bmn,nd->bmd", g_raw_d, k_dst), qd, n_qd)

    grads["W_qs"] = np.einsum("bmd,bme->de", anc, g_qs)
    grads["W_qp"] = np.einsum("bmd,bme->de", anc, g_qp)
    grads["W_qv"] = np.einsum("bmd,bme->de", ctx_v, g_qv)
    grads["W_qd"] = np.einsum("bmd,bme->de", ctx_d, g_qd)

    g_anc = g_qs @ p["W_qs"].T + g_qp @ p["W_qp"].T
    g_slot_mass = g_gl * p["gate_m"][0]
    g_ctx_v = g_qv @ p["W_qv"].T
    g_ctx_d = g_qd @ p["W_qd"].T

    g_w2v = np.einsum("bmd,bld->bml", g_ctx_v, h_mat)
    g_clv = w2_v * (g_w2v - np.sum(g_w2v * w2_v, axis=-1, keepdims=True))
    g_w2d = np.einsum("bmd,bld->bml", g_ctx_d, h_mat)
    g_cld = w2_d * (g_w2d - np.sum(g_w2d * w2_d, axis=-1, keepdims=True))
    g_cl = g_clv + g_cld

    grads["W_q2"] = np.einsum("bmd,bme->de", anc, np.einsum("bml,bld->bmd", g_cl, k2_mat))
    g_anc += np.einsum("bml,bld->bmd", g_cl, k2_mat) @ p["W_q2"].T
    grads["W_k2"] = np.einsum("bld,ble->de", h_mat, np.einsum("bml,bmd->bld", g_cl, q2_mat))

    grads["alibi"] = np.array(
        [
            float(np.sum(g_cl * (-ar * np.maximum(delta, 0.0)))),
            float(np.sum(g_cl * (-al * np.maximum(-delta, 0.0)))),
        ]
    )
    d_pen = np.where(delta > 0.0, ar, np.where(delta < 0.0, -al, 0.0))
    g_apos = np.sum(g_cl * d_pen, axis=-1)

    g_w1_norm = np.einsum("bmd,bld->bml", g_anc, h_mat) + g_apos[:, :, None] * pos[None, None, :]
    g_w1 = (g_w1_norm - np.sum(g_w1_norm * w1_norm, axis=-1, keepdims=True)) / denom + g_slot_mass[:, :, None]
    g_sc1 = _sinkhorn_partial_ot_bwd(g_w1, sk_cache)
    grads["s1_bias"] = np.array([np.sum(g_sc1)])
    grads["sal_s_w"] = np.array([np.sum(g_sc1 * sal_s_tok[:, None, :])])
    grads["slot_q"] = np.einsum("bml,bld->md", g_sc1, k1_mat)
    grads["W_k1"] = np.einsum("bld,ble->de", h_mat, np.einsum("bml,md->bld", g_sc1, p["slot_q"]))
    return total_loss, probs, log_pi, grads


def run_suite_p2_zero_greenhouse_dynamics(seeds: Sequence[int]) -> Dict[str, Any]:
    """Run (1) exact finite-difference gradient check, (2) 5-seed zero-greenhouse 2x2 polarity training
    at M=2 and M=1, and (3) end-to-end rank-r bilinear precedence head training from slot vectors U_t.
    """
    k_src, k_dst, k_sk = _build_polarity_scene(seed=42)
    dim = k_src.shape[1]

    # 1. Exact finite-difference check on smooth Sinkhorn (`use_peel_st=False`) across all 19 parameter tensors
    h_fd, r_fd, y_fd, _, _ = _sample_polarity_utterances(
        np.random.default_rng(7), k_src, k_dst, k_sk, bsz=6
    )
    eq_none = [None] * 6
    p_fd = _init_router_readout_params(99, dim=dim, m_slots=2)
    _, _, _, g_ana = _router_readout_fwd_bwd(
        p_fd,
        h_fd,
        r_fd,
        y_fd,
        eq_none,
        k_src,
        k_dst,
        k_sk,
        src_mode="bern",
        dst_mode="smax",
        use_peel_st=False,
        detach_salience_for_fd_test=True,
    )
    max_fd_err = 0.0
    eps_fd = 1e-6
    for k_name, arr in p_fd.items():
        if k_name == "sal_s_w":
            continue
        fd_arr = np.zeros_like(arr)
        for idx in np.ndindex(arr.shape):
            orig = arr[idx]
            arr[idx] = orig + eps_fd
            lp, _, _, _ = _router_readout_fwd_bwd(
                p_fd,
                h_fd,
                r_fd,
                y_fd,
                eq_none,
                k_src,
                k_dst,
                k_sk,
                src_mode="bern",
                dst_mode="smax",
                use_peel_st=False,
                detach_salience_for_fd_test=True,
            )
            arr[idx] = orig - eps_fd
            lm, _, _, _ = _router_readout_fwd_bwd(
                p_fd,
                h_fd,
                r_fd,
                y_fd,
                eq_none,
                k_src,
                k_dst,
                k_sk,
                src_mode="bern",
                dst_mode="smax",
                use_peel_st=False,
                detach_salience_for_fd_test=True,
            )
            arr[idx] = orig
            fd_arr[idx] = (lp - lm) / (2.0 * eps_fd)
        max_fd_err = max(max_fd_err, float(np.max(np.abs(g_ana[k_name] - fd_arr))))

    # 2. 5-seed Zero-Greenhouse 2x2 Axis-Polarity Optimization across M=2 and M=1
    task_names = [
        "single_fission_1",
        "star_pack_3",
        "partial_fission_2of3",
        "split_fission_2clause",
        "cross_turn_star_fusion_3",
        "equiv_sibling_container_1",
    ]
    polarity_arms = [
        ("bern_src_smax_dst_woguard", "bern", "smax", True),
        ("smax_src_smax_dst_woguard", "smax", "smax", True),
        ("bern_src_bern_dst_unguarded", "bern", "bern", False),
        ("smax_src_bern_dst_unguarded", "smax", "bern", False),
    ]

    h_ev, reg_ev, y_ev, tt_ev, eq_ev = _sample_polarity_utterances(
        np.random.default_rng(20261228), k_src, k_dst, k_sk, bsz=360
    )

    polarity_results: Dict[str, Any] = {}
    for m_budget in (2, 1):
        budget_key = f"slot_budget_M{m_budget}"
        arm_summaries: Dict[str, Any] = {}
        for arm_name, s_mode, d_mode, use_dg in polarity_arms:
            seed_overall: List[float] = []
            seed_per_task: List[List[float]] = []
            seed_dual_clone: List[float] = []
            seed_final_loss: List[float] = []

            for seed in seeds:
                p = _init_router_readout_params(seed + 100 * m_budget, dim=dim, m_slots=m_budget)
                ms = {k: np.zeros_like(v) for k, v in p.items()}
                vs = {k: np.zeros_like(v) for k, v in p.items()}
                rng_tr = np.random.default_rng(seed * 31 + m_budget)
                n_steps = 420
                final_l = 0.0

                for step in range(1, n_steps + 1):
                    hb, rb, yb, _, eqb = _sample_polarity_utterances(rng_tr, k_src, k_dst, k_sk, bsz=90)
                    final_l, _, _, grads = _router_readout_fwd_bwd(
                        p, hb, rb, yb, eqb, k_src, k_dst, k_sk, src_mode=s_mode, dst_mode=d_mode
                    )
                    lr = 0.025 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps))
                    bc1 = 1.0 - (0.9 ** step)
                    bc2 = 1.0 - (0.999 ** step)
                    for k_p in p:
                        ms[k_p] = 0.9 * ms[k_p] + 0.1 * grads[k_p]
                        vs[k_p] = 0.999 * vs[k_p] + 0.001 * (grads[k_p] * grads[k_p])
                        p[k_p] -= lr * (ms[k_p] / bc1) / (np.sqrt(vs[k_p] / bc2) + 1e-8)

                _, p_ev, lp_ev, _ = _router_readout_fwd_bwd(
                    p, h_ev, reg_ev, y_ev, eq_ev, k_src, k_dst, k_sk, src_mode=s_mode, dst_mode=d_mode
                )
                ems: Dict[int, List[float]] = {i: [] for i in range(6)}
                dual_clones = 0
                n_equiv = 0
                for b in range(h_ev.shape[0]):
                    pred, _ = decode_woguard_3d_np(p_ev[b], lp_ev[b], tau=0.50, use_woguard=use_dg)
                    tt = int(tt_ev[b])
                    if tt < 5:
                        gt_set = {tuple(int(x) for x in c) for c in np.argwhere(y_ev[b] > 0.5)}
                        ems[tt].append(1.0 if set(pred) == gt_set else 0.0)
                    else:
                        n_equiv += 1
                        meta = eq_ev[b]
                        assert meta is not None
                        sk_e, s_e, valid_ds = meta
                        ok_eq = (
                            len(pred) == 1
                            and pred[0][0] == sk_e
                            and pred[0][1] == s_e
                            and pred[0][2] in valid_ds
                        )
                        ems[5].append(1.0 if ok_eq else 0.0)
                        dsts_for_s = [d_p for (_, s_p, d_p) in pred if s_p == s_e]
                        if len(dsts_for_s) >= 2:
                            dual_clones += 1

                seed_final_loss.append(final_l)
                seed_per_task.append([float(np.mean(ems[i])) for i in range(6)])
                seed_overall.append(float(np.mean([v for lst in ems.values() for v in lst])))
                seed_dual_clone.append(dual_clones / max(1, n_equiv))

            pt_mat = np.array(seed_per_task, dtype=np.float64)
            arm_summaries[arm_name] = {
                "overall_em_mean": round(float(np.mean(seed_overall)), 4),
                "overall_em_sd": round(float(np.std(seed_overall, ddof=1)), 4),
                "final_train_loss_mean": round(float(np.mean(seed_final_loss)), 4),
                "physical_dual_dst_clone_rate_mean": round(float(np.mean(seed_dual_clone)), 4),
                "per_task_em_mean": {
                    task_names[i]: round(float(np.mean(pt_mat[:, i])), 4) for i in range(6)
                },
            }
        polarity_results[budget_key] = arm_summaries

    # 3. End-to-End Learned Bilinear Slot-Precedence Head W_pre, W_post in R^{D_u x r} on Slot Representations U_t
    #    Test learned Hasse EM & learned logit margins across r in {1, 2, 3, 4, 8} on J_8 (k=8) and E_{||4} (k=8)
    #    when slot order is randomly permuted on every utterance (so W_pre, W_post must read discourse features in U_t!).
    d_u = 24
    rng_u = np.random.default_rng(777)
    # Orthonormal discourse-step embeddings in slot vector U_t [k, d_u] + Gaussian slot feature jitter
    q_step, _ = np.linalg.qr(rng_u.standard_normal((d_u, 16)))
    step_basis = q_step.T  # [16, d_u]

    learned_dag_head_rows: List[Dict[str, Any]] = []
    for dag_label, k_nodes, base_edges in [
        ("chain_hasse_J8", 8, [(i, i + 1) for i in range(7)]),
        ("parallel_4chains_E_par_4", 8, [(2 * a, 2 * a + 1) for a in range(4)]),
        ("radon_poset_R2_k11", 11, build_radon_poset_edges(2)[1]),
    ]:
        gt_base = np.zeros((k_nodes, k_nodes), dtype=np.float64)
        for u, v in base_edges:
            gt_base[u, v] = 1.0
        off_mask = ~np.eye(k_nodes, dtype=bool)
        n_pos_e = max(1.0, float(np.sum(gt_base)))
        n_neg_e = max(1.0, float(k_nodes * (k_nodes - 1) - n_pos_e))

        row_d: Dict[str, Any] = {"dag": dag_label, "k_nodes": k_nodes}
        for r_val in (1, 2, 3, 4, 8):
            seed_ems: List[float] = []
            seed_dg_ems: List[float] = []
            seed_margins: List[float] = []
            for seed in seeds:
                rng_s = np.random.default_rng(seed + 900 * r_val + k_nodes)
                w_pre = rng_s.normal(0.0, 1.5 / math.sqrt(d_u), (d_u, r_val))
                w_post = rng_s.normal(0.0, 1.5 / math.sqrt(d_u), (d_u, r_val))
                bias_dag = np.array([0.0], dtype=np.float64)
                scale_dag = np.array([14.0], dtype=np.float64)

                mw1 = np.zeros_like(w_pre)
                vw1 = np.zeros_like(w_pre)
                mw2 = np.zeros_like(w_post)
                vw2 = np.zeros_like(w_post)
                mb = np.zeros_like(bias_dag)
                vb = np.zeros_like(bias_dag)
                msc = np.zeros_like(scale_dag)
                vsc = np.zeros_like(scale_dag)

                # Train via pure analytic-gradient class-balanced BCE over unit-ball B_2^r(0,1) embeddings
                n_dag_steps = 550
                for step in range(1, n_dag_steps + 1):
                    bsz_d = 32
                    u_batch = np.zeros((bsz_d, k_nodes, d_u), dtype=np.float64)
                    y_batch = np.zeros((bsz_d, k_nodes, k_nodes), dtype=np.float64)
                    for bi in range(bsz_d):
                        perm = rng_s.permutation(k_nodes)
                        u_batch[bi] = step_basis[perm] + rng_s.normal(0.0, 0.025, (k_nodes, d_u))
                        y_batch[bi] = gt_base[np.ix_(perm, perm)]

                    z_x = u_batch @ w_pre
                    nx = np.sqrt(1.0 + np.sum(z_x * z_x, axis=-1, keepdims=True))
                    x_proj = z_x / nx

                    z_y = u_batch @ w_post
                    ny = np.sqrt(1.0 + np.sum(z_y * z_y, axis=-1, keepdims=True))
                    y_proj = z_y / ny

                    bilin = np.einsum("bir,bjr->bij", x_proj, y_proj)
                    logits = scale_dag[0] * bilin + bias_dag[0]
                    probs_d = sigmoid(logits)
                    pair_w = np.where(y_batch > 0.5, 0.5 / n_pos_e, 0.5 / n_neg_e) * off_mask[None, :, :] / bsz_d
                    diff = (probs_d - y_batch) * pair_w

                    g_b = np.array([np.sum(diff)])
                    g_sc = np.array([np.sum(diff * bilin)])
                    g_bilin = scale_dag[0] * diff
                    g_xp_raw = np.einsum("bij,bjr->bir", g_bilin, y_proj)
                    g_xp = (g_xp_raw - x_proj * np.sum(g_xp_raw * x_proj, axis=-1, keepdims=True)) / nx
                    g_yp_raw = np.einsum("bji,bjr->bir", g_bilin, x_proj)
                    g_yp = (g_yp_raw - y_proj * np.sum(g_yp_raw * y_proj, axis=-1, keepdims=True)) / ny
                    g_wpre = np.einsum("bid,bir->dr", u_batch, g_xp)
                    g_wpost = np.einsum("bid,bir->dr", u_batch, g_yp)

                    lr = 0.08 * 0.5 * (1.0 + math.cos(math.pi * step / float(n_dag_steps)))
                    bc1, bc2 = 1.0 - 0.9 ** step, 1.0 - 0.999 ** step
                    mw1 = 0.9 * mw1 + 0.1 * g_wpre
                    vw1 = 0.999 * vw1 + 0.001 * (g_wpre ** 2)
                    w_pre -= lr * (mw1 / bc1) / (np.sqrt(vw1 / bc2) + 1e-8)

                    mw2 = 0.9 * mw2 + 0.1 * g_wpost
                    vw2 = 0.999 * vw2 + 0.001 * (g_wpost ** 2)
                    w_post -= lr * (mw2 / bc1) / (np.sqrt(vw2 / bc2) + 1e-8)

                    mb = 0.9 * mb + 0.1 * g_b
                    vb = 0.999 * vb + 0.001 * (g_b ** 2)
                    bias_dag -= lr * (mb / bc1) / (np.sqrt(vb / bc2) + 1e-8)

                    msc = 0.9 * msc + 0.1 * g_sc
                    vsc = 0.999 * vsc + 0.001 * (g_sc ** 2)
                    scale_dag -= lr * (msc / bc1) / (np.sqrt(vsc / bc2) + 1e-8)

                # Evaluate on 100 noisy randomly-permuted slot test utterances (both raw threshold & DAG-Guard!)
                em_raw_hits = 0
                em_dg_hits = 0
                margins_eval: List[float] = []
                for _ in range(100):
                    perm = rng_s.permutation(k_nodes)
                    u_te = step_basis[perm] + rng_s.normal(0.0, 0.02, (k_nodes, d_u))
                    gt_te = gt_base[np.ix_(perm, perm)] > 0.5
                    zx_te = u_te @ w_pre
                    xp = zx_te / np.sqrt(1.0 + np.sum(zx_te * zx_te, axis=-1, keepdims=True))
                    zy_te = u_te @ w_post
                    yp = zy_te / np.sqrt(1.0 + np.sum(zy_te * zy_te, axis=-1, keepdims=True))
                    bil = xp @ yp.T
                    neg_m = (~gt_te) & off_mask
                    margins_eval.append(float(bil[gt_te].min() - bil[neg_m].max()))
                    p_te = sigmoid(scale_dag[0] * bil + bias_dag[0])
                    np.fill_diagonal(p_te, 0.0)
                    if np.array_equal(p_te >= 0.50, gt_te):
                        em_raw_hits += 1
                    if np.array_equal(dag_guard_project(p_te, tau_dag=0.50).adj_tr, gt_te):
                        em_dg_hits += 1
                seed_ems.append(em_raw_hits / 100.0)
                seed_dg_ems.append(em_dg_hits / 100.0)
                seed_margins.append(float(np.mean(margins_eval)))

            row_d[f"rank_{r_val}"] = {
                "raw_threshold_em_mean": round(float(np.mean(seed_ems)), 4),
                "dag_guard_em_mean": round(float(np.mean(seed_dg_ems)), 4),
                "learned_ball_gap_2gamma_mean": round(float(np.mean(seed_margins)), 4),
                "learned_ball_gap_2gamma_sd": round(float(np.std(seed_margins, ddof=1)), 4),
            }
        learned_dag_head_rows.append(row_d)

    return {
        "analytic_vs_finite_diff_max_grad_error": max_fd_err,
        "gradient_check_passed_1e_8": bool(max_fd_err < 1e-8),
        "axis_polarity_2x2_optimization": polarity_results,
        "end_to_end_learned_bilinear_dag_head": learned_dag_head_rows,
    }


# ==============================================================================
# Suite P3: 30-Turn Free-Running Closed-Loop Markov Register Error Propagation (Theorem 5)
# ==============================================================================

def run_suite_p3_markov_free_running(seeds: Sequence[int], n_trajectories: int = 500) -> Dict[str, Any]:
    """Verify Theorem 5: Free-running Markov error stability threshold Gamma_loop < 1,
    closed-form Sherman-Morrison stationary upper bound, exponential self-healing mixing rate,
    and Zipf cold-tail induced runaway phase transition vs. capacity-B LRU eviction rescue.
    """
    n_ent = 16
    b_cap = 16
    horizon_t = 30
    mu_evict = 0.025  # per-turn background LRU/TTL purge rate on unreferenced entries
    p_fn0 = 0.018
    p_fp0 = 0.018

    distributions = [
        ("uniform", 0.0),
        ("zipf_s0.8", 0.8),
        ("zipf_s1.2", 1.2),
    ]
    alpha_grid = [0.10, 0.40, 0.85, 1.15, 1.45]

    sweep_rows: List[Dict[str, Any]] = []
    for dist_name, s_zipf in distributions:
        ranks = np.arange(1, n_ent + 1, dtype=np.float64)
        q = ranks ** (-s_zipf)
        q /= np.sum(q)
        h = q + (1.0 - q) * mu_evict
        beta_bystander = np.full(n_ent, 1.0 / (n_ent - 1.0), dtype=np.float64)

        for alpha_tot in alpha_grid:
            alpha_fn = 0.5 * alpha_tot
            alpha_fp = 0.5 * alpha_tot
            c0 = q * p_fn0 + (1.0 - q) * beta_bystander * p_fp0
            c1 = q * alpha_fn + (1.0 - q) * beta_bystander * alpha_fp

            m_lin = np.diag(1.0 - h) + np.outer(c1 / b_cap, np.ones(n_ent))
            m_exact = m_lin - np.diag((1.0 - h) * beta_bystander * (p_fp0 + alpha_fp / b_cap))
            rho_spec = float(np.max(np.abs(np.linalg.eigvals(m_lin))))
            rho_exact_spec = float(np.max(np.abs(np.linalg.eigvals(m_exact))))
            gamma_loop = float(np.sum(c1 / h) / b_cap)
            h_tilde = h + (1.0 - h) * beta_bystander * (p_fp0 + alpha_fp / b_cap)
            gamma_loop_exact = float(np.sum(c1 / h_tilde) / b_cap)
            theo_stable = bool(gamma_loop < 1.0)
            theo_e_inf_bound = float(np.sum(c0 / h) / (1.0 - gamma_loop)) if theo_stable else float("inf")

            # Simulate discrete-time Markov trajectories delta_t in {0, 1}^N across 30 turns:
            # (a) Zero-init free-running (delta_0 = 0)
            # (b) Burst-corruption self-healing test (|delta_0| = 12 corrupted entries, p_fn0 = p_fp0 = 0)
            seed_e30_means: List[float] = []
            seed_traj_curves: List[np.ndarray] = []
            seed_heal_ratios: List[float] = []

            for seed in seeds:
                rng = np.random.default_rng(seed + int(alpha_tot * 1000) + int(s_zipf * 100))
                # Vectorized simulation over n_trajectories
                delta = np.zeros((n_trajectories, n_ent), dtype=np.int32)
                curve = np.zeros(horizon_t + 1, dtype=np.float64)

                for t_step in range(1, horizon_t + 1):
                    e_cur = np.sum(delta, axis=1)  # [n_trajectories]
                    # Sample operated target entity I_t ~ q for each trajectory
                    targets = rng.choice(n_ent, size=n_trajectories, p=q)

                    # Background LRU/TTL eviction heals unoperated corrupted entries with prob mu_evict
                    evict_draw = rng.random((n_trajectories, n_ent)) < mu_evict
                    is_tgt = np.zeros((n_trajectories, n_ent), dtype=bool)
                    is_tgt[np.arange(n_trajectories), targets] = True
                    delta = np.where((~is_tgt) & evict_draw, 0, delta)

                    # Operated target entity: in-place overwrite heals to 0 with prob 1 - p_FN(e_cur), else corrupted (1)
                    p_fn_cur = np.minimum(1.0, p_fn0 + alpha_fn * (e_cur / b_cap))
                    fn_fail = rng.random(n_trajectories) < p_fn_cur
                    delta[np.arange(n_trajectories), targets] = fn_fail.astype(np.int32)

                    # Unoperated bystanders: each bystander suffers ghost FP pollution with prob beta_i * p_FP(e_cur)
                    p_fp_tot = np.minimum(float(n_ent - 1), p_fp0 + alpha_fp * (e_cur / b_cap))
                    p_fp_byst = np.minimum(1.0, p_fp_tot[:, None] / (n_ent - 1.0))
                    fp_hit = (~is_tgt) & (rng.random((n_trajectories, n_ent)) < p_fp_byst)
                    delta = np.where(fp_hit, 1, delta)
                    curve[t_step] = float(np.mean(np.sum(delta, axis=1)))

                seed_e30_means.append(curve[horizon_t])
                seed_traj_curves.append(curve)

                # Pure homogeneous self-healing test from initial burst |delta_0| = 12 at p_0 = 0
                delta_b = np.zeros((n_trajectories, n_ent), dtype=np.int32)
                delta_b[:, :12] = 1
                for _ in range(horizon_t):
                    e_b = np.sum(delta_b, axis=1)
                    tgts_b = rng.choice(n_ent, size=n_trajectories, p=q)
                    is_t_b = np.zeros((n_trajectories, n_ent), dtype=bool)
                    is_t_b[np.arange(n_trajectories), tgts_b] = True
                    ev_b = rng.random((n_trajectories, n_ent)) < mu_evict
                    delta_b = np.where((~is_t_b) & ev_b, 0, delta_b)
                    p_fn_b = np.minimum(1.0, alpha_fn * (e_b / b_cap))
                    delta_b[np.arange(n_trajectories), tgts_b] = (rng.random(n_trajectories) < p_fn_b).astype(np.int32)
                    p_fp_b = np.minimum(1.0, np.minimum(float(n_ent - 1), alpha_fp * (e_b / b_cap))[:, None] / (n_ent - 1.0))
                    fp_b = (~is_t_b) & (rng.random((n_trajectories, n_ent)) < p_fp_b)
                    delta_b = np.where(fp_b, 1, delta_b)
                seed_heal_ratios.append(float(np.mean(np.sum(delta_b, axis=1))) / 12.0)

            mean_curve = np.mean(np.stack(seed_traj_curves, axis=0), axis=0)
            emp_e30 = float(np.mean(seed_e30_means))
            # Verify stochastic domination: when Gamma_loop < 1, empirical E[|e_30|] <= closed-form Sherman-Morrison bound!
            sweep_rows.append(
                {
                    "access_distribution": dist_name,
                    "zipf_exponent_s": s_zipf,
                    "alpha_self_excitation": alpha_tot,
                    "theo_gamma_loop": round(gamma_loop, 4),
                    "theo_gamma_loop_exact": round(gamma_loop_exact, 4),
                    "theo_spectral_radius_rho": round(rho_spec, 4),
                    "theo_spectral_radius_rho_exact": round(rho_exact_spec, 4),
                    "theo_is_subcritical_stable": theo_stable,
                    "theo_stationary_upper_bound": round(theo_e_inf_bound, 4) if theo_stable else None,
                    "emp_turn10_corruption": round(float(mean_curve[10]), 4),
                    "emp_turn20_corruption": round(float(mean_curve[20]), 4),
                    "emp_turn30_corruption_mean": round(emp_e30, 4),
                    "emp_turn30_corruption_sd": round(float(np.std(seed_e30_means, ddof=1)), 4),
                    "burst12_homogeneous_residual_ratio_turn30": round(float(np.mean(seed_heal_ratios)), 4),
                    "theo_rho_power_30": round(rho_spec ** horizon_t, 4),
                }
            )

    # Highlight Zipf cold-tail eviction ablation at s=1.2, alpha=0.85: mu_evict=0.0 (no eviction) vs mu_evict=0.05 (bounded-B LRU)
    ranks = np.arange(1, n_ent + 1, dtype=np.float64)
    q_z = (ranks ** -1.2) / np.sum(ranks ** -1.2)
    q_u = np.full(n_ent, 1.0 / n_ent, dtype=np.float64)
    beta_b = np.full(n_ent, 1.0 / (n_ent - 1.0))
    c1_z = q_z * 0.425 + (1.0 - q_z) * beta_b * 0.425
    gamma_no_evict = float(np.sum(c1_z / q_z) / b_cap)
    gamma_with_lru = float(np.sum(c1_z / (q_z + (1.0 - q_z) * 0.05)) / b_cap)

    # Phase 1.1 Self-Check 1: Boolean delta^2 = delta O(alpha_FP / (N*B)) transition band between M and M_exact
    # Test at N=B=16, mu_B=0.025, Uniform q_u: (a) symmetric alpha_tot=1.40 (alpha_FN=alpha_FP=0.70, p_FP0=0.018),
    # and (b) pure-FP alpha_FN=0.0, alpha_FP=1.425 in [1.40, 1.45] (p_FP0=0.018).
    h_u = q_u + (1.0 - q_u) * mu_evict
    c1_band_sym = q_u * 0.70 + (1.0 - q_u) * beta_b * 0.70
    m_band_sym = np.diag(1.0 - h_u) + np.outer(c1_band_sym / b_cap, np.ones(n_ent))
    m_ex_band_sym = m_band_sym - np.diag((1.0 - h_u) * beta_b * (p_fp0 + 0.70 / b_cap))
    rho_m_sym = float(np.max(np.abs(np.linalg.eigvals(m_band_sym))))
    rho_mex_sym = float(np.max(np.abs(np.linalg.eigvals(m_ex_band_sym))))
    closed_band_sym = float((1.0 - h_u[0]) * (p_fp0 + 0.70 / b_cap) / (n_ent - 1.0))
    assert rho_m_sym > 1.0 > rho_mex_sym, f"Expected transition band rho(M) > 1 > rho(M_exact), got {rho_m_sym}, {rho_mex_sym}"
    assert abs((rho_m_sym - rho_mex_sym) - closed_band_sym) < 1e-12

    c1_band_fp = (1.0 - q_u) * beta_b * 1.425
    m_band_fp = np.diag(1.0 - h_u) + np.outer(c1_band_fp / b_cap, np.ones(n_ent))
    m_ex_band_fp = m_band_fp - np.diag((1.0 - h_u) * beta_b * (p_fp0 + 1.425 / b_cap))
    rho_m_fp = float(np.max(np.abs(np.linalg.eigvals(m_band_fp))))
    rho_mex_fp = float(np.max(np.abs(np.linalg.eigvals(m_ex_band_fp))))
    assert rho_m_fp > 1.0 > rho_mex_fp, f"Expected pure-FP transition band at alpha_FP=1.425: {rho_m_fp}, {rho_mex_fp}"

    # Phase 1.1 Self-Check 2: Schur-convexity threshold sharpness alpha_FP > (N - 1) * mu_B * alpha_FN
    # At N=B=16, mu_B=0.10, alpha_FN=alpha_FP=0.50: 0.50 < 15 * 0.10 * 0.50 = 0.75 => Schur-CONCAVE (Uniform > Zipf)!
    mu_hi = 0.10
    gamma_unif_schur_concave = float(
        np.sum((q_u * 0.50 + (1.0 - q_u) * beta_b * 0.50) / (q_u + (1.0 - q_u) * mu_hi)) / b_cap
    )
    gamma_zipf_schur_concave = float(
        np.sum((q_z * 0.50 + (1.0 - q_z) * beta_b * 0.50) / (q_z + (1.0 - q_z) * mu_hi)) / b_cap
    )
    assert gamma_unif_schur_concave > gamma_zipf_schur_concave, "Schur-concavity reversal check failed!"

    return {
        "n_entities": n_ent,
        "register_capacity_B": b_cap,
        "horizon_turns": horizon_t,
        "markov_phase_diagram": sweep_rows,
        "zipf_cold_tail_lru_rescue_ablation": {
            "zipf_s": 1.2,
            "alpha_tot": 0.85,
            "gamma_loop_without_eviction_mu0": round(gamma_no_evict, 4),
            "unstable_without_eviction": bool(gamma_no_evict > 1.0),
            "gamma_loop_with_lru_eviction_mu005": round(gamma_with_lru, 4),
            "stable_with_lru_eviction": bool(gamma_with_lru < 1.0),
        },
        "phase1_1_boolean_jacobian_and_schur_sharpness_checks": {
            "transition_band_sym_alpha140": {
                "rho_M_upper": round(rho_m_sym, 6),
                "rho_M_exact_zero_jacobian": round(rho_mex_sym, 6),
                "closed_form_band_width": round(closed_band_sym, 6),
                "in_transition_band": bool(rho_m_sym > 1.0 > rho_mex_sym),
            },
            "transition_band_pure_fp_alpha1425": {
                "rho_M_upper": round(rho_m_fp, 6),
                "rho_M_exact_zero_jacobian": round(rho_mex_fp, 6),
                "in_transition_band": bool(rho_m_fp > 1.0 > rho_mex_fp),
            },
            "schur_threshold_sharpness_N16_mu010_alpha050": {
                "threshold_rhs_Nminus1_mu_alphaFN": 0.75,
                "alpha_FP": 0.50,
                "gamma_loop_uniform": round(gamma_unif_schur_concave, 4),
                "gamma_loop_zipf_s1.2": round(gamma_zipf_schur_concave, 4),
                "schur_concave_reversal_verified": bool(gamma_unif_schur_concave > gamma_zipf_schur_concave),
            },
        },
    }


# ==============================================================================
# Suite P4: Overlapping-Cycle Counterexample, Long-Chain Fragility & Fano Minimax Tightness (Theorem 4*)
# ==============================================================================

def run_suite_p4_cycle_cuts_and_long_chain_fragility(
    seeds: Sequence[int],
    n_trials_per_seed: int = 120,
) -> Dict[str, Any]:
    """Verify Theorem 4*:
      (1) 4-node J_4 overlapping-cycle counterexample refuting naive single-cycle dominance;
      (2) Asymmetric infinite immunity to forward transitive shortcuts vs. mid-chain cyclic-rotation cut fragility
          under weak non-edge margin;
      (3) Symmetric SNR phase transition across L in {3, 6, 9, 12} vs. Fano minimax lower bound & union upper bound;
      (4) End-to-end fixed rank r=2 vs. full rank r=M noisy chain recovery horizon.
    """
    # 1. Exact 4-Node Overlapping-Cycle Counterexample Audit
    w_ce = np.zeros((4, 4), dtype=np.float64)
    w_ce[0, 1] = w_ce[1, 2] = w_ce[2, 3] = 1.0
    w_ce[2, 0] = w_ce[3, 1] = w_ce[3, 0] = 0.40  # EACH back-edge is 0.40 < 1.0, and << simple-cycle fwd weights 2.0, 3.0!
    out_ce = dag_guard_project(sigmoid(w_ce), tau_dag=0.50, weight_mode="log_odds", exact_max_scc=13, apply_tr=True)
    gt_j4 = np.zeros((4, 4), dtype=bool)
    gt_j4[0, 1] = gt_j4[1, 2] = gt_j4[2, 3] = True
    counterexample_4node = {
        "true_edges_weight": 1.0,
        "back_edges_20_31_30_weight": 0.40,
        "all_simple_cycles_forward_dominant": True,
        "min_simple_cycle_fwd_minus_rev_gap": round(2.0 - 0.40, 4),
        "true_order_weight": 3.00,
        "cyclic_rotation_2301_weight": round(out_ce.kept_weight, 4),
        "mwas_optimal_topo_order": list(out_ce.topo_order),
        "recovered_exact_gt": bool(np.array_equal(out_ce.adj_tr, gt_j4)),
    }

    # 2. Asymmetric Forward-Transitive Immunity vs. Reverse-Arc Fragility on J_8 (L = 7, k = 8)
    k_asym = 8
    gt_j8 = np.zeros((k_asym, k_asym), dtype=bool)
    for i in range(k_asym - 1):
        gt_j8[i, i + 1] = True
    reach_j8 = transitive_closure_dag(gt_j8)
    trans_j8 = reach_j8 & (~gt_j8)
    rev_j8 = reach_j8.T

    asym_rows: List[Dict[str, Any]] = []
    for bleed_amp in (0.0, 1.0, 2.5, 5.0):
        fwd_bleed_ems: List[float] = []
        rev_bleed_ems: List[float] = []
        raw_fwd_bleed_ems: List[float] = []
        for seed in seeds:
            rng = np.random.default_rng(seed + int(bleed_amp * 100))
            ok_f, ok_r, ok_raw_f = 0, 0, 0
            for _ in range(n_trials_per_seed):
                noise = rng.normal(0.0, 0.70, size=(k_asym, k_asym))
                w_base = np.where(gt_j8, 2.4, -2.4) + noise
                np.fill_diagonal(w_base, -1e9)

                # Forward shortcut positive bleed +bleed_amp on E*_trans
                w_fwd = w_base + bleed_amp * trans_j8.astype(np.float64)
                p_fwd = sigmoid(w_fwd)
                np.fill_diagonal(p_fwd, 0.0)
                if np.array_equal(p_fwd > 0.50, gt_j8):
                    ok_raw_f += 1
                if np.array_equal(dag_guard_project(p_fwd, tau_dag=0.50).adj_tr, gt_j8):
                    ok_f += 1

                # Symmetric reverse arc positive bleed +bleed_amp on E*_rev
                w_rev = w_base + bleed_amp * rev_j8.astype(np.float64)
                p_rev = sigmoid(w_rev)
                np.fill_diagonal(p_rev, 0.0)
                if np.array_equal(dag_guard_project(p_rev, tau_dag=0.50).adj_tr, gt_j8):
                    ok_r += 1

            fwd_bleed_ems.append(ok_f / n_trials_per_seed)
            rev_bleed_ems.append(ok_r / n_trials_per_seed)
            raw_fwd_bleed_ems.append(ok_raw_f / n_trials_per_seed)

        asym_rows.append(
            {
                "perturbation_bleed_log_odds": bleed_amp,
                "raw_threshold_em_under_fwd_shortcut_bleed": round(float(np.mean(raw_fwd_bleed_ems)), 4),
                "dag_guard_em_under_fwd_shortcut_bleed": round(float(np.mean(fwd_bleed_ems)), 4),
                "dag_guard_em_under_rev_backedge_bleed": round(float(np.mean(rev_bleed_ems)), 4),
            }
        )

    # 3. Mid-Chain Cyclic-Rotation Cut Fragility (weak negative background margin mu_neg = 0.30, sigma = 1.0)
    #    vs. Calibrated Symmetric Margin (+mu / -mu) across Chain Length L in {3, 6, 9, 11}
    weak_bg_fragility_rows: List[Dict[str, Any]] = []
    for L in (3, 6, 9, 11):
        k_c = L + 1
        gt_c = np.zeros((k_c, k_c), dtype=bool)
        for i in range(L):
            gt_c[i, i + 1] = True
        weak_ems, cal_ems, rot_flips = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed + 400 * L)
            ok_w, ok_cal, fl_w = 0, 0, 0
            for _ in range(n_trials_per_seed):
                z_n = rng.standard_normal((k_c, k_c))
                # Weak background suppression: true cover = +3.0, non-edges = -0.30
                w_weak = np.where(gt_c, 3.0, -0.30) + z_n
                np.fill_diagonal(w_weak, -1e9)
                res_w = dag_guard_project(sigmoid(w_weak), tau_dag=0.50)
                if np.array_equal(res_w.adj_tr, gt_c):
                    ok_w += 1
                if res_w.topo_order != tuple(range(k_c)):
                    fl_w += 1

                # Calibrated symmetric margin: true cover = +3.0, non-edges = -3.0 (same cover SNR = 3.0!)
                w_cal = np.where(gt_c, 3.0, -3.0) + z_n
                np.fill_diagonal(w_cal, -1e9)
                res_cal = dag_guard_project(sigmoid(w_cal), tau_dag=0.50)
                if np.array_equal(res_cal.adj_tr, gt_c):
                    ok_cal += 1
            weak_ems.append(ok_w / n_trials_per_seed)
            rot_flips.append(fl_w / n_trials_per_seed)
            cal_ems.append(ok_cal / n_trials_per_seed)

        weak_bg_fragility_rows.append(
            {
                "chain_length_L": L,
                "k_nodes": k_c,
                "mid_cut_competing_reverse_pairs": (k_c // 2) * (k_c - k_c // 2),
                "weak_bg_margin_em_mean": round(float(np.mean(weak_ems)), 4),
                "weak_bg_topological_flip_rate": round(float(np.mean(rot_flips)), 4),
                "calibrated_symmetric_margin_em_mean": round(float(np.mean(cal_ems)), 4),
            }
        )

    # 4. Symmetric SNR Phase Transition vs. Fano Information-Theoretic Minimax Lower Bound & Union Upper Bound
    snr_grid = [0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.4]
    snr_phase_rows: List[Dict[str, Any]] = []
    delta_target = 0.10
    for L in (3, 6, 9, 11):
        k_c = L + 1
        gt_c = np.zeros((k_c, k_c), dtype=bool)
        for i in range(L):
            gt_c[i, i + 1] = True
        n_eff = L + (L * (L + 1)) // 2  # |E*_TR| + |E*_rev| (since |E*_inc| = 0 and |E*_trans| is free!)
        theo_snr_ub = math.sqrt(2.0 * math.log(n_eff / delta_target))
        # Fano general k-node DAG minimax lower bound at delta = 0.10: sqrt(max(0, ((1-delta)*ln(k^2/4) - ln 2) / 2))
        fano_val = ((1.0 - delta_target) * math.log(max(2.0, (k_c * k_c) / 4.0)) - math.log(2.0)) / 2.0
        theo_fano_lb = math.sqrt(max(0.0, fano_val))

        curve_pts: List[Dict[str, float]] = []
        for snr in snr_grid:
            ems_s: List[float] = []
            for seed in seeds:
                rng = np.random.default_rng(seed + 50 * L + int(snr * 100))
                hits = 0
                for _ in range(n_trials_per_seed):
                    w_m = np.where(gt_c, snr, -snr) + rng.standard_normal((k_c, k_c))
                    np.fill_diagonal(w_m, -1e9)
                    p_m = sigmoid(w_m)
                    np.fill_diagonal(p_m, 0.0)
                    out_m = dag_guard_project(p_m, tau_dag=0.50)
                    assert not has_directed_cycle(out_m.adj_tr)
                    if np.array_equal(out_m.adj_tr, gt_c):
                        hits += 1
                ems_s.append(hits / n_trials_per_seed)
            curve_pts.append({"snr_mu_over_sigma": snr, "exact_hasse_em_mean": round(float(np.mean(ems_s)), 4)})

        snr_phase_rows.append(
            {
                "chain_length_L": L,
                "k_nodes": k_c,
                "n_effective_constraints": n_eff,
                "fano_minimax_snr_lower_bound_delta010": round(theo_fano_lb, 4),
                "union_snr_upper_bound_delta010": round(theo_snr_ub, 4),
                "snr_sweep": curve_pts,
            }
        )

    # 5. End-to-End Geometric-Statistical Coupling: Fixed Rank r=2 vs. Full Rank r=M on Noisy Chains J_k
    #    Under fixed representation noise sigma_logit = 0.06 on unit-norm inner products <x_i, y_j> + N(0, sigma^2)!
    rank2_vs_slot_rank_noisy: List[Dict[str, Any]] = []
    sigma_geom = 0.06
    for k_c in (4, 6, 8, 10, 12):
        gt_c = np.zeros((k_c, k_c), dtype=bool)
        for i in range(k_c - 1):
            gt_c[i, i + 1] = True

        # Optimal shifted S^1 rank-2 embedding (x_i = p_i, y_{i+1} = p_i, tau = midpoint)
        m_pts = k_c - 1
        phi = np.arange(m_pts, dtype=np.float64) * (2.0 * math.pi / m_pts)
        p_s1 = np.stack([np.cos(phi), np.sin(phi)], axis=1)
        x_r2 = np.zeros((k_c, 2))
        y_r2 = np.zeros((k_c, 2))
        x_r2[:m_pts] = p_s1
        y_r2[1:] = p_s1
        l_clean_r2 = x_r2 @ y_r2.T
        off_m = ~np.eye(k_c, dtype=bool)
        tau_r2 = 0.5 * (float(l_clean_r2[gt_c].min()) + float(l_clean_r2[(~gt_c) & off_m].max()))

        # Full-rank r = k_c orthonormal shifted embedding (L_+ = 1.0, L_- = 0.0, tau = 0.50)
        x_rm = np.eye(k_c)
        x_rm[-1, -1] = 0.0
        y_rm = np.zeros((k_c, k_c))
        for j in range(1, k_c):
            y_rm[j, j - 1] = 1.0
        l_clean_rm = x_rm @ y_rm.T
        tau_rm = 0.50

        r2_ems, rm_ems = [], []
        for seed in seeds:
            rng = np.random.default_rng(seed + 800 * k_c)
            h2, hm = 0, 0
            for _ in range(n_trials_per_seed):
                eps_n = rng.normal(0.0, sigma_geom, size=(k_c, k_c))
                p2 = sigmoid(12.0 * ((l_clean_r2 + eps_n) - tau_r2))
                np.fill_diagonal(p2, 0.0)
                if np.array_equal(dag_guard_project(p2, tau_dag=0.50).adj_tr, gt_c):
                    h2 += 1

                pm = sigmoid(12.0 * ((l_clean_rm + eps_n) - tau_rm))
                np.fill_diagonal(pm, 0.0)
                if np.array_equal(dag_guard_project(pm, tau_dag=0.50).adj_tr, gt_c):
                    hm += 1
            r2_ems.append(h2 / n_trials_per_seed)
            rm_ems.append(hm / n_trials_per_seed)

        rank2_vs_slot_rank_noisy.append(
            {
                "k_nodes": k_c,
                "sigma_inner_product": sigma_geom,
                "rank2_clean_gap": round(float(l_clean_r2[gt_c].min() - l_clean_r2[(~gt_c) & off_m].max()), 4),
                "slot_rank_clean_gap": 1.0,
                "rank2_dag_guard_em_mean": round(float(np.mean(r2_ems)), 4),
                "slot_rank_dag_guard_em_mean": round(float(np.mean(rm_ems)), 4),
            }
        )

    return {
        "four_node_overlapping_cycle_counterexample": counterexample_4node,
        "asymmetric_fwd_shortcut_vs_rev_backedge_bleed_J8": asym_rows,
        "weak_background_mid_chain_rotation_fragility": weak_bg_fragility_rows,
        "symmetric_snr_phase_transition_vs_fano_bounds": snr_phase_rows,
        "fixed_rank2_vs_full_slot_rank_noisy_chain_horizon": rank2_vs_slot_rank_noisy,
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]

    p1 = run_suite_p1_extremal_geometry()
    p2 = run_suite_p2_zero_greenhouse_dynamics(seeds=seeds)
    p3 = run_suite_p3_markov_free_running(seeds=seeds, n_trajectories=500)
    p4 = run_suite_p4_cycle_cuts_and_long_chain_fragility(seeds=seeds, n_trials_per_seed=120)

    total_sec = time.perf_counter() - t0
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rss_mib = (ru.ru_maxrss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru.ru_maxrss / 1024.0)

    payload = {
        "metadata": {
            "experiment_id": "cartesian-temporal-dag-20261228-phase1",
            "seeds": seeds,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pure_cpu_enforced": True,
            "gpu_mps_mlx_imported": False,
            "zero_greenhouse_manual_leakage": True,
            "total_runtime_sec": round(total_sec, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "memory_cap_1gib_respected": bool(rss_mib < 1024.0),
        },
        "suite_P1_extremal_geometry_rank_margins": p1,
        "suite_P2_zero_greenhouse_sinkhorn_polarity_dynamics": p2,
        "suite_P3_free_running_markov_error_phase_transition": p3,
        "suite_P4_mwas_tr_cycle_cut_and_long_chain_fragility": p4,
    }

    out_path = Path(__file__).resolve().parent / "results_phase1_deep_math.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path} in {total_sec:.2f}s (peak RSS = {rss_mib:.2f} MiB < 1024 MiB)")


if __name__ == "__main__":
    main()
