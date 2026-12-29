#!/usr/bin/env python3
"""
Phase 0 Pure-CPU Mathematical & Empirical Verification:
Zero-SGD Sparse MoE Expert Carving, Polysemantic Separation,
Frequency/Norm Top-K Counterexample, and Submodular Log-Det Hybrid Water-Filling.

Strict Hardware & Epistemic Discipline:
- 100% Pure CPU NumPy/SciPy (OMP/BLAS threads capped at 2, CUDA_VISIBLE_DEVICES="").
- Zero GPU / MPS / MLX / PyTorch / JAX imports.
- Strict calibration vs. held-out test split isolation (zero test-label leakage).
- 5 random seeds: [42, 43, 44, 45, 46]; K_exp = 256, k_act = 8, d = 256.
"""

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import heapq
import itertools
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


SEEDS: List[int] = [42, 43, 44, 45, 46]
K_EXP: int = 256
K_ACT: int = 8
D_MODEL: int = 256
KEEP_RATIOS: List[float] = [0.03, 0.10, 0.20, 1.00]
# Integer expert budgets per layer for K_exp = 256 matching Qwen4 probe (8, 26, 51, 256)
KEEP_COUNTS: Dict[str, int] = {
    "0.03": 8,
    "0.10": 26,
    "0.20": 51,
    "1.00": 256,
}


def get_peak_rss_mib() -> float:
    """Return peak resident set size of current process in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def haar_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    """Sample an n x n Haar-distributed orthogonal matrix via QR with sign fix."""
    z = rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def build_polysemantic_frames(
    rng: np.random.Generator,
    d: int = 256,
    r_logic: int = 16,
    r_fact: int = 240,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct orthonormal logic basis U_L (d x r_logic), orthogonal complement frame
    U_F_orth (d x r_fact) in U_logic^perp, and unit-norm Parseval tight frame
    Q_logic (r_logic x r_fact) satisfying Q_logic @ Q_logic.T = (r_fact / r_logic) * I_{r_logic}.
    For any eta in [0, 1], V_F(eta) = sqrt(1 - eta) * U_F_orth + sqrt(eta) * (U_L @ Q_logic)
    has exact unit-norm columns and exact logic projection energy fraction eta.
    """
    assert r_logic + r_fact <= d, "Require r_logic + r_fact <= d for orthogonal complement frame"
    assert r_fact % r_logic == 0, "Require r_fact divisible by r_logic for exact block-orthogonal tight frame"

    full_basis = haar_orthogonal(rng, d)
    u_logic = full_basis[:, :r_logic]  # (d, r_logic)
    u_perp = full_basis[:, r_logic : r_logic + r_fact]  # (d, r_fact)
    u_f_orth = u_perp @ haar_orthogonal(rng, r_fact)  # (d, r_fact), orthonormal columns

    n_blocks = r_fact // r_logic
    blocks = [haar_orthogonal(rng, r_logic) for _ in range(n_blocks)]
    q_logic = np.concatenate(blocks, axis=1)  # (r_logic, r_fact), unit columns, Q Q^T = n_blocks * I
    return u_logic, u_f_orth, q_logic


def make_vf_matrix(
    u_logic: np.ndarray,
    u_f_orth: np.ndarray,
    q_logic: np.ndarray,
    eta: float,
) -> np.ndarray:
    """Return V_F(eta) in R^{d x r_fact} with controlled polysemantic overlap eta in [0, 1]."""
    c_orth = math.sqrt(max(0.0, 1.0 - eta))
    c_logic = math.sqrt(max(0.0, eta))
    return c_orth * u_f_orth + c_logic * (u_logic @ q_logic)


def build_near_neighbor_prototypes(
    u_logic: np.ndarray,
    n_classes: int = 16,
    sibling_angle_deg: float = 36.0,
) -> np.ndarray:
    """
    Construct N = 2M unit-norm near-neighbor tool prototypes in U_logic.
    Each pair (2m, 2m+1) sits in an orthogonal 2D plane separated by sibling_angle_deg.
    """
    r_logic = u_logic.shape[1]
    assert n_classes % 2 == 0 and n_classes <= r_logic
    half_rad = math.radians(sibling_angle_deg / 2.0)
    c_val, s_val = math.cos(half_rad), math.sin(half_rad)

    w_local = np.zeros((n_classes, r_logic), dtype=np.float64)
    for m in range(n_classes // 2):
        w_local[2 * m, 2 * m] = c_val
        w_local[2 * m, 2 * m + 1] = s_val
        w_local[2 * m + 1, 2 * m] = c_val
        w_local[2 * m + 1, 2 * m + 1] = -s_val
    return w_local @ u_logic.T  # (n_classes, d), unit norm


# ============================================================================
# Expert Carving Selectors (Strictly Calibration-Only, Zero Test Leakage)
# ============================================================================

def score_frequency_and_weight_norm(
    cal_act_idx: np.ndarray,
    cal_act_w: np.ndarray,
    cal_act_f: np.ndarray,
    k_exp: int = K_EXP,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-expert empirical activation frequency and router_weight * output_l2_norm
    strictly on calibration samples.
    - cal_act_idx: (n_cal, k_act) int
    - cal_act_w:   (n_cal, k_act) float
    - cal_act_f:   (n_cal, k_act, d) float
    """
    n_cal = cal_act_idx.shape[0]
    freq_counts = np.zeros(k_exp, dtype=np.float64)
    wn_sums = np.zeros(k_exp, dtype=np.float64)

    f_norms = np.linalg.norm(cal_act_f, axis=-1)  # (n_cal, k_act)
    weighted_norms = cal_act_w * f_norms

    flat_idx = cal_act_idx.ravel()
    np.add.at(freq_counts, flat_idx, 1.0)
    np.add.at(wn_sums, flat_idx, weighted_norms.ravel())

    return freq_counts / float(n_cal), wn_sums / float(n_cal)


def estimate_discriminative_factors_on_cal(
    cal_act_idx: np.ndarray,
    cal_act_w: np.ndarray,
    cal_act_f: np.ndarray,
    cal_labels: np.ndarray,
    n_classes: int,
    k_exp: int = K_EXP,
    cal_subspace: np.ndarray = None,
    fixed_within_sq: float = None,
) -> Tuple[np.ndarray, float]:
    """
    Estimate whitened low-rank between-class Fisher factors V_e in R^{d x r_sub}
    such that Sigma_e^{disc} = V_e @ V_e.T >= 0 strictly from (X_cal, Y_cal),
    using Lemma 2.2 U-statistic finite-sample variance debiasing inside the
    calibration class-centroid subspace (100% blind to test data and true prototypes).

    Returns:
      factors: (k_exp, d, r_sub) float64
      sigma_within_sq: scalar isotropic within-class residual variance estimate on cal
    """
    n_cal, k_act_local, d = cal_act_f.shape
    gated_f = cal_act_w[:, :, None] * cal_act_f  # (n_cal, k_act, d)

    class_counts = np.bincount(cal_labels, minlength=n_classes).astype(np.float64)
    safe_counts = np.maximum(class_counts, 1.0)
    priors = class_counts / float(n_cal)

    # Estimate calibration class-centroid subspace purely from calibration layer/network outputs
    full_cal_out = np.sum(gated_f, axis=1)  # (n_cal, d)
    class_full_means = np.zeros((n_classes, d), dtype=np.float64)
    np.add.at(class_full_means, cal_labels, full_cal_out)
    class_full_means /= safe_counts[:, None]

    if cal_subspace is None:
        global_mean = np.sum(class_full_means * priors[:, None], axis=0, keepdims=True)
        centered_full = (class_full_means - global_mean) * np.sqrt(priors[:, None])
        _, _, vt = np.linalg.svd(centered_full, full_matrices=False)
        u_sub = vt.T  # (d, r_sub) where r_sub <= n_classes
    else:
        u_sub = cal_subspace

    r_sub = u_sub.shape[1]

    # Within-class residual variance in the calibration subspace
    if fixed_within_sq is None:
        proj_full = full_cal_out @ u_sub  # (n_cal, r_sub)
        proj_means = class_full_means @ u_sub  # (n_classes, r_sub)
        residuals = proj_full - proj_means[cal_labels]
        sigma_within_sq = float(np.mean(residuals ** 2)) + 1e-6
    else:
        sigma_within_sq = float(fixed_within_sq)

    # Project active gated expert vectors onto calibration subspace: (n_cal, k_act, r_sub)
    gated_sub = np.einsum("nkd,dr->nkr", gated_f, u_sub)

    class_sums = np.zeros((k_exp, n_classes, r_sub), dtype=np.float64)
    class_outer_sums = np.zeros((k_exp, n_classes, r_sub, r_sub), dtype=np.float64)

    for slot in range(k_act_local):
        e_slot = cal_act_idx[:, slot]
        vecs = gated_sub[:, slot, :]  # (n_cal, r_sub)
        np.add.at(class_sums, (e_slot, cal_labels), vecs)
        outers = vecs[:, :, None] * vecs[:, None, :]  # (n_cal, r_sub, r_sub)
        np.add.at(class_outer_sums, (e_slot, cal_labels), outers)

    mu_ec = class_sums / safe_counts[None, :, None]  # (k_exp, n_classes, r_sub)
    mu_bar = np.sum(mu_ec * priors[None, :, None], axis=1, keepdims=True)
    centered = mu_ec - mu_bar  # (k_exp, n_classes, r_sub)

    # Plug-in between-class covariance S_{B,e}
    s_between = np.einsum("c,ecr,ecs->ers", priors, centered, centered)  # (k_exp, r_sub, r_sub)

    # Exact Lemma 2.2 U-statistic finite-sample variance bias: sum_c [pi_c(1 - pi_c)/n_c] * C_hat_{e,c}
    denom_c = np.maximum(safe_counts - 1.0, 1.0)
    mean_outers = safe_counts[None, :, None, None] * (mu_ec[:, :, :, None] * mu_ec[:, :, None, :])
    c_hat_ec = (class_outer_sums - mean_outers) / denom_c[None, :, None, None]
    bias_weights = (priors * (1.0 - priors)) / safe_counts  # (n_classes,)
    s_bias = np.einsum("c,ecrs->ers", bias_weights, c_hat_ec)

    debiased = 0.5 * ((s_between - s_bias) + np.swapaxes(s_between - s_bias, -1, -2))
    eigvals, eigvecs = np.linalg.eigh(debiased)  # batched (k_exp, r_sub), (k_exp, r_sub, r_sub)
    pos_scaled = np.maximum(eigvals, 0.0) / sigma_within_sq
    v_sub = eigvecs * np.sqrt(pos_scaled)[:, None, :]  # (k_exp, r_sub, r_sub)

    # Lift back to R^d: V_e = u_sub @ v_sub[e] -> (k_exp, d, r_sub)
    factors = np.einsum("dr,erk->edk", u_sub, v_sub).copy()
    return factors, sigma_within_sq


def lazy_greedy_logdet_carving(
    factors: np.ndarray,
    budget: int,
    gamma: float = 16.0,
) -> Tuple[List[int], float, int, float]:
    """
    Minoux (1978) Accelerated Lazy Greedy maximization of:
        F(S) = ln det(I_d + gamma * sum_{e in S} V_e V_e^T)
    using Sylvester's determinant identity:
        Delta(e | S) = ln det(I_r + gamma * V_e^T M(S)^{-1} V_e)
    and rank-r Woodbury updates of P = M(S)^{-1}.

    Returns:
      selected: ordered list of chosen expert indices (|selected| = budget)
      obj_val:  exact final objective F(selected)
      n_evals:  total marginal oracle evaluations performed
      online_ub: Krause et al. (2008) posterior submodular upper bound on F(OPT)
    """
    k_exp, d, r = factors.shape
    if budget <= 0:
        return [], 0.0, 0, 0.0
    budget = min(int(budget), int(k_exp))

    p_inv = np.eye(d, dtype=np.float64)
    eye_r = np.eye(r, dtype=np.float64)

    def marginal_gain(e_idx: int) -> float:
        v = factors[e_idx]  # (d, r)
        pv = p_inv @ v  # (d, r)
        gram = eye_r + gamma * (v.T @ pv)  # (r, r)
        _, ld = np.linalg.slogdet(gram)
        return max(0.0, float(ld))

    # Step 1: evaluate singleton gains Delta(e | empty)
    heap: List[Tuple[float, int, int]] = []
    for e in range(k_exp):
        g0 = marginal_gain(e)
        # Max-heap via (-upper_bound, tie_break_index, step_evaluated)
        heapq.heappush(heap, (-g0, e, 0))
    n_evals = k_exp

    selected: List[int] = []
    obj_val = 0.0

    for step in range(1, budget + 1):
        while True:
            neg_ub, e_cand, last_step = heapq.heappop(heap)
            if last_step == step - 1:
                best_gain = -neg_ub
                best_e = e_cand
                break
            fresh_gain = marginal_gain(e_cand)
            n_evals += 1
            next_neg_ub = heap[0][0] if heap else 0.0
            if -fresh_gain <= next_neg_ub + 1e-15:
                best_gain = fresh_gain
                best_e = e_cand
                break
            heapq.heappush(heap, (-fresh_gain, e_cand, step - 1))

        selected.append(best_e)
        obj_val += best_gain

        # Rank-r Woodbury update of P = M(S)^{-1}
        v_star = factors[best_e]
        pv_star = p_inv @ v_star  # (d, r)
        inner = eye_r + gamma * (v_star.T @ pv_star)
        inner_inv_pv_t = np.linalg.solve(inner, pv_star.T)  # (r, d)
        p_inv = p_inv - gamma * (pv_star @ inner_inv_pv_t)
        p_inv = 0.5 * (p_inv + p_inv.T)

    # Compute Krause-Singh-Guestrin online posterior upper bound on F(S_OPT):
    # F(S_OPT) <= F(S_LG) + sum_{e in Top_budget(remaining)} Delta(e | S_LG)
    rem_gains = [marginal_gain(item[1]) for item in heap]
    rem_gains.sort(reverse=True)
    online_ub = obj_val + float(sum(rem_gains[:budget]))
    return selected, float(obj_val), int(n_evals), float(online_ub)


def naive_greedy_logdet_carving(
    factors: np.ndarray,
    budget: int,
    gamma: float = 16.0,
) -> Tuple[List[int], float, int]:
    """Reference O(B * K_exp * d^3) direct slogdet greedy for exact equivalence audit."""
    k_exp, d, _ = factors.shape
    sigmas = gamma * np.einsum("edr,efr->edf", factors, factors)  # (k_exp, d, d)
    m_cur = np.eye(d, dtype=np.float64)
    cur_ld = 0.0
    selected: List[int] = []
    remaining = set(range(k_exp))
    n_evals = 0

    for _ in range(budget):
        best_e = -1
        best_gain = -1.0
        for e in sorted(remaining):
            _, ld = np.linalg.slogdet(m_cur + sigmas[e])
            n_evals += 1
            gain = max(0.0, float(ld) - cur_ld)
            if gain > best_gain + 1e-13:
                best_gain = gain
                best_e = e
        selected.append(best_e)
        remaining.remove(best_e)
        m_cur = m_cur + sigmas[best_e]
        _, cur_ld_np = np.linalg.slogdet(m_cur)
        cur_ld = float(cur_ld_np)

    return selected, cur_ld, n_evals


# ============================================================================
# Exact Closed-Form Water-Filling Solvers (Theorem 3.2 & Corollary 3.3)
# ============================================================================

def solve_spectral_water_filling(
    gains: np.ndarray,
    betas: np.ndarray,
    p_bar: float,
) -> Tuple[np.ndarray, float]:
    """
    Exact finite-breakpoint KKT solver for Theorem 3.2:
        max_{p in [0,1]^L} sum_l int_0^{p_l} ln(1 + g_l * exp(-beta_l * u)) du
        s.t. (1/L) sum_l p_l = p_bar
    Closed-form solution: p_l*(tau) = clip_{[0,1]}((ln g_l - ln tau) / beta_l).
    Solved exactly in O(L log L) via sorting the 2L piecewise-linear breakpoints
    {ln g_l - beta_l, ln g_l}_{l=1}^L (zero iterative root-finding error).
    """
    g = np.asarray(gains, dtype=np.float64)
    b = np.asarray(betas, dtype=np.float64)
    n_layers = g.shape[0]
    if p_bar <= 0.0:
        return np.zeros(n_layers, dtype=np.float64), float(np.max(g))
    if p_bar >= 1.0:
        return np.ones(n_layers, dtype=np.float64), float(np.min(g * np.exp(-b)))

    target_sum = float(n_layers) * float(p_bar)
    ln_g = np.log(g)
    # Breakpoints in x = ln(tau):
    # For x >= ln_g[l]: p_l = 0
    # For ln_g[l] - b[l] < x < ln_g[l]: p_l = (ln_g[l] - x) / b[l]
    # For x <= ln_g[l] - b[l]: p_l = 1
    bps = np.unique(np.concatenate([ln_g - b, ln_g]))
    bps.sort()  # ascending in x = ln(tau); sum_p(x) is strictly decreasing in x

    def eval_sum(x_val: float) -> float:
        p_vec = np.clip((ln_g - x_val) / b, 0.0, 1.0)
        return float(np.sum(p_vec))

    # Locate exact linear segment [bps[i], bps[i+1]] containing target_sum
    ln_tau = float(bps[0])
    for i in range(len(bps) - 1):
        x_lo, x_hi = float(bps[i]), float(bps[i + 1])
        s_lo, s_hi = eval_sum(x_lo), eval_sum(x_hi)
        if s_hi <= target_sum <= s_lo + 1e-14:
            x_mid = 0.5 * (x_lo + x_hi)
            # Determine active interior set on (x_lo, x_hi)
            sat_one = (ln_g - b) >= x_mid
            active = (~sat_one) & (ln_g > x_mid)
            rem = target_sum - float(np.sum(sat_one))
            denom = float(np.sum(1.0 / b[active]))
            if denom > 0.0:
                ln_tau = (float(np.sum(ln_g[active] / b[active])) - rem) / denom
            else:
                ln_tau = x_mid
            break

    p_opt = np.clip((ln_g - ln_tau) / b, 0.0, 1.0)
    return p_opt, float(math.exp(ln_tau))


def solve_shannon_bandwidth_water_filling(
    weights: np.ndarray,
    gammas: np.ndarray,
    p_bar: float,
) -> Tuple[np.ndarray, float]:
    """
    Exact finite-breakpoint KKT solver for Corollary 3.3:
        max_{p in [0,1]^L} sum_l w_l * ln(1 + gamma_l * p_l)
        s.t. (1/L) sum_l p_l = p_bar
    Closed-form: p_l*(mu) = clip_{[0,1]}(w_l * mu - 1 / gamma_l).
    """
    w = np.asarray(weights, dtype=np.float64)
    gam = np.asarray(gammas, dtype=np.float64)
    n_layers = w.shape[0]
    target_sum = float(n_layers) * float(p_bar)

    # Breakpoints in mu > 0: p_l = 0 at mu = 1/(w_l*gam_l), p_l = 1 at mu = (1 + 1/gam_l)/w_l
    bps = np.unique(np.concatenate([1.0 / (w * gam), (1.0 + 1.0 / gam) / w]))
    bps.sort()

    def eval_sum(mu_val: float) -> float:
        return float(np.sum(np.clip(w * mu_val - 1.0 / gam, 0.0, 1.0)))

    mu_star = float(bps[0])
    for i in range(len(bps) - 1):
        m_lo, m_hi = float(bps[i]), float(bps[i + 1])
        s_lo, s_hi = eval_sum(m_lo), eval_sum(m_hi)
        if s_lo - 1e-14 <= target_sum <= s_hi + 1e-14:
            m_mid = 0.5 * (m_lo + m_hi)
            sat_one = (w * m_mid - 1.0 / gam) >= 1.0
            active = (~sat_one) & ((w * m_mid - 1.0 / gam) > 0.0)
            rem = target_sum - float(np.sum(sat_one))
            denom = float(np.sum(w[active]))
            if denom > 0.0:
                mu_star = (rem + float(np.sum(1.0 / gam[active]))) / denom
            else:
                mu_star = m_mid
            break

    p_opt = np.clip(w * mu_star - 1.0 / gam, 0.0, 1.0)
    return p_opt, mu_star


def spectral_utility_integral(p_vec: np.ndarray, gains: np.ndarray, betas: np.ndarray) -> float:
    """High-accuracy Gauss-Legendre quadrature of sum_l int_0^{p_l} ln(1 + g_l e^{-beta_l u}) du."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    total = 0.0
    for p_l, g_l, b_l in zip(p_vec, gains, betas):
        if p_l <= 0.0:
            continue
        u = 0.5 * p_l * (nodes + 1.0)
        integrand = np.log1p(g_l * np.exp(-b_l * u))
        total += 0.5 * p_l * float(np.sum(weights * integrand))
    return total


def round_layer_budgets_exact(p_vec: np.ndarray, k_exp: int, total_budget: int) -> List[int]:
    """Convert continuous layer retention ratios p_vec in [0,1]^L to integer expert counts summing to total_budget."""
    raw = np.clip(p_vec * float(k_exp), 0.0, float(k_exp))
    floors = np.floor(raw).astype(int)
    diff = total_budget - int(np.sum(floors))
    fracs = raw - floors
    if diff > 0:
        order = np.argsort(-fracs)
        for idx in order:
            if diff == 0:
                break
            if floors[idx] < k_exp:
                floors[idx] += 1
                diff -= 1
    elif diff < 0:
        order = np.argsort(fracs)
        for idx in order:
            if diff == 0:
                break
            if floors[idx] > 0:
                floors[idx] -= 1
                diff += 1
    assert int(np.sum(floors)) == total_budget
    return [int(x) for x in floors]


def estimate_layer_gain_and_decay_from_cal(factors_layer: np.ndarray, m_fit: int = 44) -> Tuple[float, float]:
    """
    Data-driven estimation of (g_hat, beta_hat) strictly from calibration singleton Fisher traces
    without touching ground-truth layer simulation parameters.
    Fits ln(snr_(m)) ~ ln(g_hat) - beta_hat * u_m on the unified full-layer quantile axis
    u_m = (m + 0.5) / K_EXP in [0, 1].
    """
    gamma_ref = 16.0
    snrs = gamma_ref * np.sum(factors_layer ** 2, axis=(1, 2))
    snrs_sorted = np.sort(snrs)[::-1]
    noise_floor = float(np.median(snrs_sorted[128:]))
    top_vals = snrs_sorted[:m_fit] - noise_floor
    # Fit strictly above noise floor to avoid fitting dead zero-Fisher tail
    valid = top_vals > max(2e-3, 0.015 * float(snrs_sorted[0]))
    if int(np.sum(valid)) < 5:
        valid = snrs_sorted[:m_fit] > 1e-4
        top_vals = np.maximum(snrs_sorted[:m_fit], 1e-6)
    if int(np.sum(valid)) < 4:
        return float(max(snrs_sorted[0], 1e-3)), 12.0

    u_layer = (np.arange(m_fit, dtype=np.float64) + 0.5) / float(factors_layer.shape[0])
    y_log = np.log(np.maximum(top_vals[valid], 1e-8))
    x_u = u_layer[valid]
    slope, intercept = np.polyfit(x_u, y_log, 1)
    beta_hat = float(np.clip(-slope, 0.5, 80.0))
    g_hat = float(np.clip(math.exp(intercept), 1e-4, 1e5))
    return g_hat, beta_hat


# ============================================================================
# Forward-Pass Evaluation Metrics (Routing EM, Pairwise Margin, Off-Diag, Gen KL)
# ============================================================================

def evaluate_routing_and_generation(
    h_full: np.ndarray,
    h_carved: np.ndarray,
    labels: np.ndarray,
    prototypes: np.ndarray,
    w_vocab: np.ndarray,
) -> Dict[str, float]:
    """
    Evaluate held-out test set metrics comparing carved residual h_carved vs unpruned h_full:
      - routing_em: fraction where argmax_c <h_carved, w_c> == true label
      - strict_pos_margin_rate: fraction where min_{c != y} <h_carved, w_y - w_c> > 1e-7
      - pairwise_margin: mean normalized directional margin min_{c != y} <h_carved, (w_y - w_c)/||w_y - w_c||>
      - off_diag_cos: mean off-diagonal cosine similarity across candidate prototypes after residual projection
      - gen_kl_nats: mean vocabulary KL(P_V(. | h_full) || P_V(. | h_carved)) in nats
    """
    n_samples = h_full.shape[0]
    n_classes = prototypes.shape[0]

    logits_route = h_carved @ prototypes.T  # (n_samples, n_classes)
    preds = np.argmax(logits_route, axis=1)
    routing_em = float(np.mean(preds == labels))

    # Pairwise directional margins (memory-lean O(N^2) prototype distance table)
    proto_diffs = prototypes[:, None, :] - prototypes[None, :, :]  # (N, N, d)
    proto_dists = np.linalg.norm(proto_diffs, axis=-1)  # (N, N)
    safe_dists = np.where(proto_dists > 1e-12, proto_dists, 1.0)
    raw_gaps = logits_route[np.arange(n_samples), labels][:, None] - logits_route
    dir_margins = raw_gaps / safe_dists[labels]
    # Mask self-comparison c == y
    dir_margins[np.arange(n_samples), labels] = np.inf
    min_dir_margin = np.min(dir_margins, axis=1)
    pairwise_margin = float(np.mean(min_dir_margin))
    strict_pos_rate = float(np.mean(min_dir_margin > 1e-6))

    # Off-diagonal inter-class representation aliasing cosine (mirroring Qwen4 L19 off_diag_mean_cos):
    # Mean off-diagonal cosine similarity across the N carved class mean representations
    cls_counts = np.maximum(np.bincount(labels, minlength=n_classes).astype(np.float64), 1.0)
    cls_means = np.zeros((n_classes, h_carved.shape[1]), dtype=np.float64)
    np.add.at(cls_means, labels, h_carved)
    cls_means /= cls_counts[:, None]
    cls_norms = np.linalg.norm(cls_means, axis=1, keepdims=True)
    valid_cls = (cls_norms[:, 0] > 1e-12)
    normed_means = np.where(cls_norms > 1e-12, cls_means / np.maximum(cls_norms, 1e-12), 0.0)
    cos_mat = normed_means @ normed_means.T
    off_mask = ~np.eye(n_classes, dtype=bool)
    if int(np.sum(valid_cls)) >= 2:
        off_diag_cos = float(np.mean(cos_mat[off_mask]))
    else:
        off_diag_cos = 0.0

    # Vocabulary-level autoregressive KL(P_full || P_carved)
    lm_logits_full = h_full @ w_vocab.T  # (n_samples, V)
    lm_logits_carved = h_carved @ w_vocab.T  # (n_samples, V)
    log_p_full = log_softmax(lm_logits_full, axis=1)
    p_full = np.exp(log_p_full)
    log_p_carved = log_softmax(lm_logits_carved, axis=1)
    kl_per_sample = np.sum(p_full * (log_p_full - log_p_carved), axis=1)
    gen_kl_nats = float(np.mean(np.maximum(kl_per_sample, 0.0)))

    return {
        "routing_em": routing_em,
        "strict_pos_margin_rate": strict_pos_rate,
        "pairwise_margin": pairwise_margin,
        "off_diag_cos": off_diag_cos,
        "gen_kl_nats": gen_kl_nats,
    }


def apply_zero_sgd_carving_mask(
    h0: np.ndarray,
    act_idx: np.ndarray,
    act_w: np.ndarray,
    act_f: np.ndarray,
    kept_experts: List[int],
) -> np.ndarray:
    """Strict post-softmax zeroing mask: zero dropped experts, no re-routing, frozen h0."""
    keep_mask = np.zeros(K_EXP, dtype=np.float64)
    if len(kept_experts) > 0:
        keep_mask[np.asarray(kept_experts, dtype=int)] = 1.0
    slot_mask = keep_mask[act_idx]  # (n_samples, k_act)
    return h0 + np.sum((act_w * slot_mask)[:, :, None] * act_f, axis=1)


# ============================================================================
# Suite 1: Theorem 1 Separation Window & Polysemantic Overlap (eta) Sweep
# ============================================================================

def run_suite1_separation_and_eta_sweep() -> Dict:
    """
    Verify Theorem 1 across 5 seeds (42..46) on K_exp=256, k_act=8, d=256:
      - r_logic = 16, r_fact = 240, N = 16 near-neighbor tools, V = 2048 vocabulary
      - K_logic = 16 (p_0 = 0.0625), K_fact = 240 (p_{F,0} = 0.9375)
      - Exact total factual variance sigma_fact^2 = 5.40^2 = 29.16 (decomposed orthogonally across
        k_F = 6 active coordinate blocks of 40 dims each for the coherent token signal a_tok = 1.60
        plus residual isotropic Gaussian variance sigma_fact^2 - a_tok^2 = 26.60)
      - Sweep eta in [0.00, 0.02, 0.08, 0.25, 0.60, 0.90] and p in [0.03, 0.0625, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
    """
    etas = [0.00, 0.02, 0.08, 0.25, 0.60, 0.90]
    p_grid = [0.03, 0.0625, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]
    r_logic, r_fact = 16, 240
    n_classes, vocab_size = 16, 2048
    n_cal, n_test = 640, 640

    a_logic = 2.50
    sigma_0 = 0.09
    delta_min = 2.0 * math.sin(math.radians(18.0))  # sibling_angle = 36 deg -> 0.618034
    delta_err_tol = 0.05
    tau_n_delta = math.sqrt(2.0 * math.log((n_classes - 1) / delta_err_tol))
    mu_0 = 0.5 * a_logic * delta_min
    w_fact_tot = 0.75   # 6 active factual slots * 0.125
    k_f_act = 6
    block_len = r_fact // k_f_act  # 240 // 6 = 40 exact orthogonal dims per active factual slot
    a_tok = 1.60
    # Exact total factual L2 variance sigma_fact_eff^2 = sigma_lat^2 + a_tok^2 = 29.16
    sigma_fact_eff = 5.40
    sigma_lat_eff = math.sqrt(sigma_fact_eff ** 2 - a_tok ** 2)
    g_slot = w_fact_tot / float(k_f_act)  # 0.125
    # Each slot gated output g_slot * z_lat[s] has variance (sigma_lat_eff^2 / k_f_act) across r_fact dims
    per_fact_lat_std = (sigma_lat_eff / math.sqrt(float(k_f_act))) / g_slot

    eta_crit_theory = (r_logic / (sigma_fact_eff ** 2)) * ((mu_0 ** 2) / (tau_n_delta ** 2) - (sigma_0 ** 2))

    per_eta_results: Dict[str, Dict] = {}
    emp_fact_vars: List[float] = []

    for eta in etas:
        eta_key = f"{eta:.2f}"
        seed_records: Dict[str, List[Dict[str, float]]] = {f"{p:.4f}": [] for p in p_grid}

        for seed in SEEDS:
            rng = np.random.Generator(np.random.PCG64(seed * 1009 + int(round(eta * 100))))
            u_logic, u_f_orth, q_logic = build_polysemantic_frames(rng, D_MODEL, r_logic, r_fact)
            vf_mat = make_vf_matrix(u_logic, u_f_orth, q_logic, eta)  # (256, 240)
            prototypes = build_near_neighbor_prototypes(u_logic, n_classes, sibling_angle_deg=36.0)

            # Vocabulary token unembeddings in U_logic^perp aligned with clean factual dictionary
            a_tilde = rng.standard_normal((vocab_size, r_fact))
            a_tilde /= np.linalg.norm(a_tilde, axis=1, keepdims=True)
            # Calibrate LM logit scale so unpruned target logit gap L_0 ~ ln(V-1) + 3.4 (~96.7% top-1 prob)
            l0_target = math.log(vocab_size - 1) + 3.40
            c_orth = math.sqrt(max(1.0 - eta, 0.08))
            w_vocab = (l0_target / (c_orth * a_tok)) * (a_tilde @ u_f_orth.T)  # (V, 256)

            def sample_split(n_samples: int):
                y_cls = rng.integers(0, n_classes, size=n_samples)
                v_tok = rng.integers(0, vocab_size, size=n_samples)
                act_idx = np.zeros((n_samples, K_ACT), dtype=np.int64)
                act_w = np.full((n_samples, K_ACT), 1.0 / float(K_ACT), dtype=np.float64)
                act_f = np.zeros((n_samples, K_ACT, D_MODEL), dtype=np.float64)

                # Intrinsic pre-pruning logic noise
                z_noise = rng.standard_normal((n_samples, r_logic)) * sigma_0
                h0 = z_noise @ u_logic.T
                fact_norms_sq = np.zeros(n_samples, dtype=np.float64)

                for i in range(n_samples):
                    c_i = int(y_cls[i])
                    dom = c_i // 2
                    # 2 dedicated domain logic experts (indices 2*dom, 2*dom + 1 in 0..15)
                    l_e0, l_e1 = 2 * dom, 2 * dom + 1
                    act_idx[i, 0] = l_e0
                    act_idx[i, 1] = l_e1
                    dom_vec = 0.5 * (prototypes[2 * dom] + prototypes[2 * dom + 1])
                    sib_vec = 0.5 * (prototypes[2 * dom] - prototypes[2 * dom + 1]) * (1.0 if c_i % 2 == 0 else -1.0)
                    act_f[i, 0] = (a_logic / 0.125) * dom_vec
                    act_f[i, 1] = (a_logic / 0.125) * sib_vec

                    # 6 encyclopedic factual experts sampled uniformly without replacement from 16..255
                    f_exps = rng.choice(np.arange(16, K_EXP), size=k_f_act, replace=False)
                    act_idx[i, 2:] = f_exps

                    tok_dir = a_tilde[v_tok[i]]  # unit vector in R^{240}
                    z_lat = rng.standard_normal((k_f_act, r_fact)) * (per_fact_lat_std / math.sqrt(float(r_fact)))
                    # Partition coherent token signal across 6 orthogonal 40-dim blocks so sum_s g_slot * tok_blocks[s] == a_tok * tok_dir
                    # and dropping m slots yields exact variance (m / k_f_act) * (sigma_lat_eff^2 + a_tok^2) == (m / k_f_act) * sigma_fact_eff^2!
                    tok_blocks = np.zeros((k_f_act, r_fact), dtype=np.float64)
                    for s_blk in range(k_f_act):
                        lo_b, hi_b = s_blk * block_len, (s_blk + 1) * block_len
                        tok_blocks[s_blk, lo_b:hi_b] = (a_tok / g_slot) * tok_dir[lo_b:hi_b]

                    f_vecs = (z_lat + tok_blocks) @ vf_mat.T  # (6, 256)
                    act_f[i, 2:] = f_vecs

                    fact_sum = np.sum(act_w[i, 2:, None] * f_vecs, axis=0)
                    fact_norms_sq[i] = float(np.sum(fact_sum ** 2))
                    poly_leak = u_logic @ (u_logic.T @ fact_sum)
                    h0[i] -= poly_leak

                h_full = apply_zero_sgd_carving_mask(h0, act_idx, act_w, act_f, list(range(K_EXP)))
                return h0, act_idx, act_w, act_f, y_cls, h_full, float(np.mean(fact_norms_sq))

            _, cal_idx, cal_w, cal_f, cal_y, _, _ = sample_split(n_cal)
            test_h0, test_idx, test_w, test_f, test_y, test_h_full, test_fvar = sample_split(n_test)
            emp_fact_vars.append(test_fvar)

            factors, _ = estimate_discriminative_factors_on_cal(cal_idx, cal_w, cal_f, cal_y, n_classes, K_EXP)
            ranked_lg, _, _, _ = lazy_greedy_logdet_carving(factors, K_EXP, gamma=16.0)

            for p in p_grid:
                b_keep = max(1, int(round(p * K_EXP)))
                s_keep = ranked_lg[:b_keep]
                h_carved = apply_zero_sgd_carving_mask(test_h0, test_idx, test_w, test_f, s_keep)
                metrics = evaluate_routing_and_generation(test_h_full, h_carved, test_y, prototypes, w_vocab)
                metrics["logic_core_recall"] = float(len(set(s_keep).intersection(set(range(16))))) / 16.0
                seed_records[f"{p:.4f}"].append(metrics)

        summary_by_p = {}
        for p_key, recs in seed_records.items():
            summary_by_p[p_key] = {
                k: {
                    "mean": float(np.mean([r[k] for r in recs])),
                    "std": float(np.std([r[k] for r in recs], ddof=1)),
                }
                for k in recs[0].keys()
            }
        per_eta_results[eta_key] = summary_by_p

    return {
        "eta_crit_analytical": float(eta_crit_theory),
        "theoretical_sigma_fact_sq": float(sigma_fact_eff ** 2),
        "empirical_sigma_fact_sq_mean": float(np.mean(emp_fact_vars)),
        "p0_logic_core_fraction": 16.0 / 256.0,
        "etas": etas,
        "p_grid": p_grid,
        "results_by_eta": per_eta_results,
    }


# ============================================================================
# Suite 2: Theorem 2 Explicit Analytical Counterexample (5 Seeds)
# ============================================================================

def run_suite2_frequency_topk_counterexample() -> Dict:
    """
    Verify Theorem 2 / Counterexample 2.1 across 5 seeds (42..46):
      - K_exp = 256 (52 format boilerplate + 8 domain-sibling specialists + 196 rare tail)
      - 2-token prompt calibration (Token 1 = syntax/schema boilerplate, Token 2 = intent routing tap),
        mirroring MoERoutingAccumulator token-level accumulation in token-level MoE routing calibration
      - k_act = 8, uniform router gate 1/8, identical unit expert output norm A_0 = 1.0
      - Calibration (n_cal = 1200 prompts = 2400 tokens) and held-out test (n_test = 640 prompts)
        drawn i.i.d. from identical prompt distribution!
    """
    n_classes = 16
    vocab_size = 512
    n_cal_prompts, n_test_prompts = 1200, 640
    a_0 = 1.0
    theta_rad = math.radians(35.0)

    seed_runs = []
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed * 2027 + 17))
        basis = haar_orthogonal(rng, D_MODEL)
        u_fmt = basis[:, :52]        # (256, 52)
        v_disc = basis[:, 52:60]     # (256, 8)
        u_tail = basis[:, 60:256]    # (256, 196)

        u_boiler = np.sum(u_fmt, axis=1) / math.sqrt(52.0)
        prototypes = np.zeros((n_classes, D_MODEL), dtype=np.float64)
        for m in range(8):
            prototypes[2 * m] = math.cos(theta_rad) * u_boiler + math.sin(theta_rad) * v_disc[:, m]
            prototypes[2 * m + 1] = math.cos(theta_rad) * u_boiler - math.sin(theta_rad) * v_disc[:, m]

        w_vocab = rng.standard_normal((vocab_size, D_MODEL)) * 0.5

        def sample_counterexample_prompts(n_prompts: int):
            y_cls = rng.integers(0, n_classes, size=n_prompts)
            # Token 1 (syntax prefix) + Token 2 (intent routing tap)
            tok1_idx = np.zeros((n_prompts, K_ACT), dtype=np.int64)
            tok1_w = np.full((n_prompts, K_ACT), 1.0 / float(K_ACT), dtype=np.float64)
            tok1_f = np.zeros((n_prompts, K_ACT, D_MODEL), dtype=np.float64)

            tap_idx = np.zeros((n_prompts, K_ACT), dtype=np.int64)
            tap_w = np.full((n_prompts, K_ACT), 1.0 / float(K_ACT), dtype=np.float64)
            tap_f = np.zeros((n_prompts, K_ACT, D_MODEL), dtype=np.float64)
            h0 = np.zeros((n_prompts, D_MODEL), dtype=np.float64)

            for i in range(n_prompts):
                # Token 1: syntax/schema prefix token (all 8 slots format w.p. 0.98, else tail)
                if rng.random() < 0.98:
                    c_fmt1 = rng.choice(52, size=8, replace=False)
                    tok1_idx[i] = c_fmt1
                    tok1_f[i] = a_0 * u_fmt[:, c_fmt1].T
                else:
                    c_tail1 = rng.choice(196, size=8, replace=False)
                    tok1_idx[i] = 60 + c_tail1
                    tok1_f[i] = a_0 * u_tail[:, c_tail1].T

                # Token 2: intent routing tap token (1 specialist + 7 format w.p. 0.98, else 7 tail)
                c_i = int(y_cls[i])
                dom = c_i // 2
                s_sign = 1.0 if (c_i % 2 == 0) else -1.0

                spec_e = 52 + dom
                tap_idx[i, 0] = spec_e
                tap_f[i, 0] = s_sign * a_0 * v_disc[:, dom]

                if rng.random() < 0.98:
                    chosen_fmt = rng.choice(52, size=7, replace=False)
                    tap_idx[i, 1:] = chosen_fmt
                    tap_f[i, 1:] = a_0 * u_fmt[:, chosen_fmt].T
                else:
                    chosen_tail = rng.choice(196, size=7, replace=False)
                    tap_idx[i, 1:] = 60 + chosen_tail
                    tap_f[i, 1:] = a_0 * u_tail[:, chosen_tail].T

            all_tok_idx = np.concatenate([tok1_idx, tap_idx], axis=0)
            all_tok_w = np.concatenate([tok1_w, tap_w], axis=0)
            all_tok_f = np.concatenate([tok1_f, tap_f], axis=0)
            h_full_tap = apply_zero_sgd_carving_mask(h0, tap_idx, tap_w, tap_f, list(range(K_EXP)))
            return h0, all_tok_idx, all_tok_w, all_tok_f, tap_idx, tap_w, tap_f, y_cls, h_full_tap

        _, cal_all_idx, cal_all_w, cal_all_f, cal_tap_idx, cal_tap_w, cal_tap_f, cal_y, _ = (
            sample_counterexample_prompts(n_cal_prompts)
        )
        test_h0, _, _, _, test_tap_idx, test_tap_w, test_tap_f, test_y, test_h_full = (
            sample_counterexample_prompts(n_test_prompts)
        )

        # Standard MoE token-level calibration accumulators (Frequency & Router-Weight * Norm)
        freq_scores, wn_scores = score_frequency_and_weight_norm(cal_all_idx, cal_all_w, cal_all_f, K_EXP)
        # Discriminative Log-Det scored strictly on calibration routing tap + cal labels
        factors, _ = estimate_discriminative_factors_on_cal(cal_tap_idx, cal_tap_w, cal_tap_f, cal_y, n_classes, K_EXP)

        order_freq = list(np.argsort(-freq_scores))
        order_wn = list(np.argsort(-wn_scores))
        order_logdet, _, _, _ = lazy_greedy_logdet_carving(factors, 60, gamma=32.0)

        run_entry: Dict[str, Dict] = {
            "empirical_min_fmt_freq": float(np.min(freq_scores[:52])),
            "empirical_max_disc_freq": float(np.max(freq_scores[52:60])),
            "by_ratio": {},
        }
        disc_set = set(range(52, 60))

        for r_str, b_keep in KEEP_COUNTS.items():
            if b_keep == K_EXP:
                s_map = {
                    "frequency_topk": list(range(K_EXP)),
                    "weight_norm_topk": list(range(K_EXP)),
                    "submodular_logdet": list(range(K_EXP)),
                }
            else:
                s_map = {
                    "frequency_topk": order_freq[:b_keep],
                    "weight_norm_topk": order_wn[:b_keep],
                    "submodular_logdet": order_logdet[:b_keep],
                }
            run_entry["by_ratio"][r_str] = {}
            for m_name, s_keep in s_map.items():
                h_carved = apply_zero_sgd_carving_mask(test_h0, test_tap_idx, test_tap_w, test_tap_f, s_keep)
                met = evaluate_routing_and_generation(test_h_full, h_carved, test_y, prototypes, w_vocab)
                met["specialist_recall"] = float(len(set(s_keep).intersection(disc_set))) / 8.0
                run_entry["by_ratio"][r_str][m_name] = met

        seed_runs.append(run_entry)

    agg_by_ratio: Dict[str, Dict] = {}
    for r_str in KEEP_COUNTS.keys():
        agg_by_ratio[r_str] = {}
        for m_name in ["frequency_topk", "weight_norm_topk", "submodular_logdet"]:
            keys = seed_runs[0]["by_ratio"][r_str][m_name].keys()
            agg_by_ratio[r_str][m_name] = {
                k: {
                    "mean": float(np.mean([sr["by_ratio"][r_str][m_name][k] for sr in seed_runs])),
                    "std": float(np.std([sr["by_ratio"][r_str][m_name][k] for sr in seed_runs], ddof=1)),
                }
                for k in keys
            }

    return {
        "analytical_fmt_freq": 147.0 / 1040.0,
        "analytical_disc_freq": 65.0 / 1040.0,
        "empirical_min_fmt_freq_mean": float(np.mean([sr["empirical_min_fmt_freq"] for sr in seed_runs])),
        "empirical_max_disc_freq_mean": float(np.mean([sr["empirical_max_disc_freq"] for sr in seed_runs])),
        "summary_by_ratio": agg_by_ratio,
        "per_seed": seed_runs,
    }


# ============================================================================
# Suite 3: Realistic 8-Layer Hybrid MoE Benchmark (5 Seeds, 3%/10%/20%/100%)
# ============================================================================

def run_suite3_hybrid_multilayer_moe_benchmark() -> Dict:
    """
    5-seed 8-layer Hybrid MoE benchmark (K_exp=256, k_act=8, d=256 per layer; 2048 total experts):
      - 3:1 Hybrid layout mirroring Qwen3-Next / Qwen4 block structure:
          linear_attention layers: [0, 1, 2, 4, 5, 6] (g_L = 0.45, beta_L = 22.0 on full-layer quantile u = m/256)
          full_attention layers:   [3, 7]             (g_F = 3.20, beta_F = 9.5 on full-layer quantile u = m/256)
          -> True analytical p_skip = 0.25 * ln(3.20 / 0.45) / 9.5 = 0.051623 (5.16%), cleanly separating
             3% (true linear-layer skipping, p_L* = 0) from 10% and 20% (interior water-filling, p_L* > 0)!
      - Each layer has:
          * 44 high-frequency boilerplate/syntax experts (indices 0..43, Zipfian traffic, high output norm, zero class Fisher)
          * 80 domain/slot discriminative experts (indices 44..123, 10 tiers x 8 domains, decaying as sqrt(g_l)*exp(-0.5*beta_l*(m/256)))
          * 132 polysemantic encyclopedic experts (indices 124..255, eta = 0.18, driving V = 2048 vocabulary LM head)
      - Compare 4 zero-SGD methods strictly fitted on cal (n_cal = 960) and evaluated on held-out test (n_test = 640):
          1. frequency_topk_uniform
          2. weight_norm_topk_uniform
          3. submodular_logdet_uniform
          4. submodular_logdet_water_filling (data-driven cal estimation of (g_hat_l, beta_hat_l) -> Theorem 3.2 closed-form allocation)
    """
    n_layers = 8
    layer_types = ["linear", "linear", "linear", "full", "linear", "linear", "linear", "full"]
    true_gains = np.array([3.20 if t == "full" else 0.45 for t in layer_types], dtype=np.float64)
    true_betas = np.array([9.50 if t == "full" else 22.00 for t in layer_types], dtype=np.float64)
    m_disc = 80  # 10 tiers * 8 domains -> indices 44..123

    r_logic, r_fact = 16, 240
    n_classes, vocab_size = 16, 2048
    eta_poly = 0.18
    n_cal, n_test = 960, 640

    methods = [
        "frequency_topk_uniform",
        "weight_norm_topk_uniform",
        "submodular_logdet_uniform",
        "submodular_logdet_water_filling",
    ]

    seed_results = []
    lazy_audit_records = []

    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed * 4099 + 73))
        u_logic, u_f_orth, q_logic = build_polysemantic_frames(rng, D_MODEL, r_logic, r_fact)
        vf_mat = make_vf_matrix(u_logic, u_f_orth, q_logic, eta_poly)
        prototypes = build_near_neighbor_prototypes(u_logic, n_classes, sibling_angle_deg=36.0)

        a_tilde = rng.standard_normal((vocab_size, r_fact))
        a_tilde /= np.linalg.norm(a_tilde, axis=1, keepdims=True)
        l0_target = math.log(vocab_size - 1) + 3.50
        c_orth = math.sqrt(1.0 - eta_poly)
        w_vocab = (l0_target / (c_orth * 2.20)) * (a_tilde @ u_f_orth.T)

        # Build per-layer structural parameters on unified full-layer quantile axis u_m = m / K_EXP
        layer_params = []
        for l_idx in range(n_layers):
            g_l = float(true_gains[l_idx])
            b_l = float(true_betas[l_idx])
            boiler_dirs = u_f_orth[:, rng.choice(r_fact, size=44, replace=False)].T  # (44, 256)
            fmt_probs = 1.0 / ((np.arange(1, 45, dtype=np.float64)) ** 0.55)
            fmt_probs /= np.sum(fmt_probs)

            # Unified full-layer quantile horizontal axis u_m = m / K_EXP (eliminating 8x m/32 vs m/256 mismatch!)
            disc_amps = np.sqrt(g_l) * np.exp(-0.5 * b_l * (np.arange(m_disc, dtype=np.float64) / float(K_EXP)))
            layer_params.append({
                "g_l": g_l,
                "b_l": b_l,
                "boiler_dirs": boiler_dirs,
                "fmt_probs": fmt_probs,
                "disc_amps": disc_amps,
            })

        def simulate_multilayer_split(n_samples: int):
            y_cls = rng.integers(0, n_classes, size=n_samples)
            v_tok = rng.integers(0, vocab_size, size=n_samples)
            layers_data = []
            h_total_full = np.zeros((n_samples, D_MODEL), dtype=np.float64)

            for l_idx in range(n_layers):
                lp = layer_params[l_idx]
                act_idx = np.zeros((n_samples, K_ACT), dtype=np.int64)
                act_w = np.zeros((n_samples, K_ACT), dtype=np.float64)
                act_f = np.zeros((n_samples, K_ACT, D_MODEL), dtype=np.float64)
                # Per-layer intrinsic noise in U_logic
                h0 = (rng.standard_normal((n_samples, r_logic)) * 0.115) @ u_logic.T

                for i in range(n_samples):
                    c_i = int(y_cls[i])
                    dom = c_i // 2
                    s_sign = 1.0 if (c_i % 2 == 0) else -1.0
                    dom_vec = 0.5 * (prototypes[2 * dom] + prototypes[2 * dom + 1])
                    sib_vec = 0.5 * (prototypes[2 * dom] - prototypes[2 * dom + 1]) * s_sign

                    # 3 boilerplate slots (from 0..43) with higher router gate mass and larger L2 norm
                    fmt_e = rng.choice(44, size=3, replace=False, p=lp["fmt_probs"])
                    act_idx[i, 0:3] = fmt_e
                    act_w[i, 0:3] = 0.165  # sum = 0.495
                    act_f[i, 0:3] = 2.40 * lp["boiler_dirs"][fmt_e]

                    # 2 discriminative slots chosen uniformly from the 10 domain-matched experts {dom + 8*t : t=0..9} inside 44..123
                    cand_modes = dom + 8 * np.arange(10, dtype=np.int64)
                    picked_m = rng.choice(cand_modes, size=2, replace=False)
                    act_idx[i, 3:5] = 44 + picked_m
                    act_w[i, 3:5] = 0.085  # sum = 0.170
                    for slot_offset, m_val in enumerate(picked_m):
                        amp = float(lp["disc_amps"][m_val])
                        tier = int(m_val // 8)
                        if tier % 2 == 0:
                            vec = 0.35 * dom_vec + 0.95 * sib_vec
                        else:
                            vec = 0.85 * dom_vec + 0.55 * sib_vec
                        vec = vec / max(np.linalg.norm(vec), 1e-12)
                        act_f[i, 3 + slot_offset] = (1.65 * amp / 0.085) * (0.35 * vec)

                    # 3 polysemantic encyclopedic slots (from 124..255, 132 experts)
                    fact_e = 124 + rng.choice(132, size=3, replace=False)
                    act_idx[i, 5:8] = fact_e
                    act_w[i, 5:8] = 0.335 / 3.0

                    tok_dir = a_tilde[v_tok[i]]
                    z_lat = rng.standard_normal((3, r_fact)) * (1.85 / math.sqrt(float(r_fact)))
                    f_vecs = (z_lat + (2.20 / (float(n_layers) * 0.335)) * tok_dir[None, :]) @ vf_mat.T
                    act_f[i, 5:8] = f_vecs

                    fact_sum = np.sum(act_w[i, 5:8, None] * f_vecs, axis=0)
                    h0[i] -= u_logic @ (u_logic.T @ fact_sum)

                h_l_full = apply_zero_sgd_carving_mask(h0, act_idx, act_w, act_f, list(range(K_EXP)))
                h_total_full += h_l_full
                layers_data.append((h0, act_idx, act_w, act_f))

            return layers_data, y_cls, h_total_full

        cal_layers, cal_y, cal_h_full = simulate_multilayer_split(n_cal)
        test_layers, test_y, test_h_full = simulate_multilayer_split(n_test)

        # Estimate global calibration class-centroid subspace and network residual variance strictly on (cal_h_full, cal_y)
        cal_counts = np.bincount(cal_y, minlength=n_classes).astype(np.float64)
        cal_safe_counts = np.maximum(cal_counts, 1.0)
        cal_priors = cal_counts / float(n_cal)
        cal_net_means = np.zeros((n_classes, D_MODEL), dtype=np.float64)
        np.add.at(cal_net_means, cal_y, cal_h_full)
        cal_net_means /= cal_safe_counts[:, None]
        cal_global_mean = np.sum(cal_net_means * cal_priors[:, None], axis=0, keepdims=True)
        _, _, vt_net = np.linalg.svd(
            (cal_net_means - cal_global_mean) * np.sqrt(cal_priors[:, None]),
            full_matrices=False,
        )
        cal_net_subspace = vt_net.T  # (256, 16)
        proj_cal_net = cal_h_full @ cal_net_subspace
        proj_cal_means = cal_net_means @ cal_net_subspace
        cal_net_within_sq = float(np.mean((proj_cal_net - proj_cal_means[cal_y]) ** 2)) / float(n_layers) + 1e-6

        # Calibration scoring per layer (strictly on cal!)
        freq_orders, wn_orders, lg_orders = [], [], []
        online_ratios_b26 = []
        g_hats = np.zeros(n_layers, dtype=np.float64)
        b_hats = np.zeros(n_layers, dtype=np.float64)

        for l_idx in range(n_layers):
            _, c_idx, c_w, c_f = cal_layers[l_idx]
            f_sc, wn_sc = score_frequency_and_weight_norm(c_idx, c_w, c_f, K_EXP)
            factors_l, _ = estimate_discriminative_factors_on_cal(
                c_idx,
                c_w,
                c_f,
                cal_y,
                n_classes,
                K_EXP,
                cal_subspace=cal_net_subspace,
                fixed_within_sq=cal_net_within_sq,
            )

            freq_orders.append(list(np.argsort(-f_sc)))
            wn_orders.append(list(np.argsort(-wn_sc)))

            # Audit Lazy Greedy vs Naive Greedy exactness on seed 42, layer 3 (full_attention), B = 26
            t0 = time.perf_counter()
            lg_full_order, _, _, _ = lazy_greedy_logdet_carving(factors_l, K_EXP, gamma=16.0)
            t_lg_all = time.perf_counter() - t0
            lg_orders.append(lg_full_order)

            sel_26, obj_26, evals_26, ub_26 = lazy_greedy_logdet_carving(factors_l, 26, gamma=16.0)
            online_ratios_b26.append(float(obj_26 / max(ub_26, 1e-12)))

            if seed == 42 and l_idx == 3:
                t_lg0 = time.perf_counter()
                sel_lg_chk, obj_lg_chk, evals_lg_chk, ub_lg_chk = lazy_greedy_logdet_carving(factors_l, 26, gamma=16.0)
                dt_lg = time.perf_counter() - t_lg0

                t_nv0 = time.perf_counter()
                sel_nv_chk, obj_nv_chk, evals_nv_chk = naive_greedy_logdet_carving(factors_l, 26, gamma=16.0)
                dt_nv = time.perf_counter() - t_nv0

                lazy_audit_records.append({
                    "seed": 42,
                    "layer": 3,
                    "budget": 26,
                    "exact_set_match": sel_lg_chk == sel_nv_chk,
                    "abs_obj_diff": abs(obj_lg_chk - obj_nv_chk),
                    "lazy_evals": evals_lg_chk,
                    "naive_evals": evals_nv_chk,
                    "eval_reduction_factor": float(evals_nv_chk) / float(max(evals_lg_chk, 1)),
                    "wall_speedup_factor": float(dt_nv) / float(max(dt_lg, 1e-9)),
                    "online_posterior_opt_ratio_lb": float(obj_lg_chk / max(ub_lg_chk, 1e-12)),
                    "full_256_sort_sec": float(t_lg_all),
                })

            gh, bh = estimate_layer_gain_and_decay_from_cal(factors_l)
            g_hats[l_idx] = gh
            b_hats[l_idx] = bh

        # Evaluate all 4 methods across 3% / 10% / 20% / 100% on held-out test
        seed_entry: Dict[str, Dict] = {
            "cal_estimated_gains": [float(x) for x in g_hats],
            "cal_estimated_betas": [float(x) for x in b_hats],
            "mean_online_submodular_opt_lb_b26": float(np.mean(online_ratios_b26)),
            "by_ratio": {},
        }

        for r_str, b_unif in KEEP_COUNTS.items():
            tot_budget = n_layers * b_unif
            p_eff = float(b_unif) / float(K_EXP)
            if b_unif == K_EXP:
                wf_budgets = [K_EXP] * n_layers
            else:
                p_wf, _ = solve_spectral_water_filling(g_hats, b_hats, p_eff)
                wf_budgets = round_layer_budgets_exact(p_wf, K_EXP, tot_budget)

            seed_entry["by_ratio"][r_str] = {
                "total_expert_budget": tot_budget,
                "water_filling_layer_counts": wf_budgets,
                "full_attn_mean_kept": float(np.mean([wf_budgets[3], wf_budgets[7]])),
                "linear_attn_mean_kept": float(np.mean([wf_budgets[i] for i in [0, 1, 2, 4, 5, 6]])),
                "methods": {},
            }

            for m_name in methods:
                h_sum_carved = np.zeros_like(test_h_full)
                for l_idx in range(n_layers):
                    t_h0, t_idx, t_w, t_f = test_layers[l_idx]
                    if m_name == "frequency_topk_uniform":
                        s_l = freq_orders[l_idx][:b_unif]
                    elif m_name == "weight_norm_topk_uniform":
                        s_l = wn_orders[l_idx][:b_unif]
                    elif m_name == "submodular_logdet_uniform":
                        s_l = lg_orders[l_idx][:b_unif]
                    elif m_name == "submodular_logdet_water_filling":
                        s_l = lg_orders[l_idx][: wf_budgets[l_idx]]
                    else:
                        raise ValueError(m_name)
                    h_sum_carved += apply_zero_sgd_carving_mask(t_h0, t_idx, t_w, t_f, s_l)

                met = evaluate_routing_and_generation(test_h_full, h_sum_carved, test_y, prototypes, w_vocab)
                seed_entry["by_ratio"][r_str]["methods"][m_name] = met

        seed_results.append(seed_entry)

    # Aggregate 5-seed statistics
    summary_by_ratio: Dict[str, Dict] = {}
    for r_str in KEEP_COUNTS.keys():
        summary_by_ratio[r_str] = {
            "full_attn_mean_kept": float(np.mean([sr["by_ratio"][r_str]["full_attn_mean_kept"] for sr in seed_results])),
            "linear_attn_mean_kept": float(np.mean([sr["by_ratio"][r_str]["linear_attn_mean_kept"] for sr in seed_results])),
            "methods": {},
        }
        for m_name in methods:
            m_keys = seed_results[0]["by_ratio"][r_str]["methods"][m_name].keys()
            summary_by_ratio[r_str]["methods"][m_name] = {
                k: {
                    "mean": float(np.mean([sr["by_ratio"][r_str]["methods"][m_name][k] for sr in seed_results])),
                    "std": float(np.std([sr["by_ratio"][r_str]["methods"][m_name][k] for sr in seed_results], ddof=1)),
                }
                for k in m_keys
            }

    return {
        "architecture": {
            "n_layers": n_layers,
            "layer_types": layer_types,
            "k_exp_per_layer": K_EXP,
            "k_act_per_token": K_ACT,
            "d_model": D_MODEL,
            "n_classes": n_classes,
            "vocab_size": vocab_size,
            "eta_polysemantic": eta_poly,
        },
        "lazy_greedy_equivalence_audit": lazy_audit_records[0],
        "mean_online_submodular_opt_lb_b26": float(
            np.mean([sr["mean_online_submodular_opt_lb_b26"] for sr in seed_results])
        ),
        "summary_by_ratio": summary_by_ratio,
        "per_seed": seed_results,
    }


# ============================================================================
# Suite 4: Closed-Form Water-Filling vs Numerical Convex Solver & Exact Brute-Force Submodularity
# ============================================================================

def run_suite4_water_filling_and_exact_combinatorial_audit() -> Dict:
    """
    1. Verify closed-form Spectral-Decay Water-Filling (Theorem 3.2) and Shannon Bandwidth
       Water-Filling (Corollary 3.3) against SciPy SLSQP numerical solver to < 1e-9 accuracy,
       including the disjoint-interval dual plateau instance (g=[100,1], beta=[1,1], p_bar=0.5).
    2. Brute-force combinatorial maximization over all C(12, 4) = 495 subsets across 5 seeds
       to verify Lazy Greedy >= (1 - 1/e) * OPT and exact submodularity diminishing returns.
    """
    # 1:3 Hybrid layout (L = 8) matching Suite 3 unified full-layer quantile scale
    gains = np.array([0.45, 0.45, 0.45, 3.20, 0.45, 0.45, 0.45, 3.20], dtype=np.float64)
    betas = np.array([22.00, 22.00, 22.00, 9.50, 22.00, 22.00, 22.00, 9.50], dtype=np.float64)
    p_skip_theory = 0.25 * math.log(3.20 / 0.45) / 9.50  # rho_F * ln(g_F/g_L) / beta_F = 0.051623

    wf_records = []
    for p_bar in [0.03, 0.05, 0.10, 0.20, 0.35, 0.50]:
        p_cf, tau_wf = solve_spectral_water_filling(gains, betas, p_bar)
        u_cf = spectral_utility_integral(p_cf, gains, betas)
        u_unif = spectral_utility_integral(np.full(8, p_bar), gains, betas)

        # Numerical SLSQP benchmark
        def neg_obj(p_x: np.ndarray) -> float:
            return -spectral_utility_integral(p_x, gains, betas)

        def neg_grad(p_x: np.ndarray) -> np.ndarray:
            return -np.log1p(gains * np.exp(-betas * p_x))

        res = minimize(
            neg_obj,
            x0=np.full(8, p_bar),
            jac=neg_grad,
            bounds=[(0.0, 1.0)] * 8,
            constraints=[{"type": "eq", "fun": lambda x: float(np.mean(x) - p_bar)}],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 500},
        )
        max_dev = float(np.max(np.abs(p_cf - res.x)))
        wf_records.append({
            "p_bar": p_bar,
            "tau_wf": tau_wf,
            "p_full_closed_form": float(p_cf[3]),
            "p_linear_closed_form": float(p_cf[0]),
            "utility_water_filling": u_cf,
            "utility_uniform": u_unif,
            "strict_utility_gain": u_cf - u_unif,
            "relative_utility_gain_pct": 100.0 * (u_cf - u_unif) / max(u_unif, 1e-12),
            "max_abs_diff_vs_slsqp": max_dev,
        })

    # Disjoint active-interval dual plateau self-check: L=2, (g1,b1)=(100,1), (g2,b2)=(1,1), p_bar=0.5
    g_plat = np.array([100.0, 1.0], dtype=np.float64)
    b_plat = np.array([1.0, 1.0], dtype=np.float64)
    p_plat, tau_plat_mid = solve_spectral_water_filling(g_plat, b_plat, 0.50)
    tau_min_plat, tau_max_plat = 1.0, 100.0 / math.e
    plateau_grid_taus = np.linspace(tau_min_plat, tau_max_plat, 11)
    max_plat_primal_dev = max(
        float(np.max(np.abs(np.clip((np.log(g_plat) - math.log(t_val)) / b_plat, 0.0, 1.0) - np.array([1.0, 0.0]))))
        for t_val in plateau_grid_taus
    )
    dual_plateau_check = {
        "gains": [100.0, 1.0],
        "betas": [1.0, 1.0],
        "p_bar": 0.5,
        "unique_primal_p_star": [float(x) for x in p_plat],
        "tau_interval": [tau_min_plat, tau_max_plat],
        "solver_selected_tau": tau_plat_mid,
        "max_primal_dev_across_tau_interval": max_plat_primal_dev,
    }

    # Shannon Bandwidth Water-Filling check (Corollary 3.3)
    w_bw = np.array([4.0, 4.0, 4.0, 16.0, 4.0, 4.0, 4.0, 16.0], dtype=np.float64)
    gam_bw = np.array([2.5, 2.5, 2.5, 18.0, 2.5, 2.5, 2.5, 18.0], dtype=np.float64)
    p_sh, mu_sh = solve_shannon_bandwidth_water_filling(w_bw, gam_bw, 0.10)
    res_sh = minimize(
        lambda x: -float(np.sum(w_bw * np.log1p(gam_bw * x))),
        x0=np.full(8, 0.10),
        jac=lambda x: -(w_bw * gam_bw) / (1.0 + gam_bw * x),
        bounds=[(0.0, 1.0)] * 8,
        constraints=[{"type": "eq", "fun": lambda x: float(np.mean(x) - 0.10)}],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    shannon_max_dev = float(np.max(np.abs(p_sh - res_sh.x)))

    # Brute-force combinatorial check over K_small = 12 experts, d_small = 16, r_e = 3, budget = 4 across 5 seeds
    bf_ratios = []
    submod_violations = 0
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed * 7919 + 5))
        fac_small = rng.standard_normal((12, 16, 3)) * 0.45
        _, obj_lg_s, _, _ = lazy_greedy_logdet_carving(fac_small, 4, gamma=4.0)

        sig_small = 4.0 * np.einsum("edr,efr->edf", fac_small, fac_small)
        eye16 = np.eye(16, dtype=np.float64)
        best_opt = -1.0
        for comb in itertools.combinations(range(12), 4):
            m_c = eye16 + np.sum(sig_small[list(comb)], axis=0)
            _, ld_c = np.linalg.slogdet(m_c)
            if float(ld_c) > best_opt:
                best_opt = float(ld_c)
        bf_ratios.append(float(obj_lg_s / best_opt))

        # Random 200 subset triples A subseteq B, j notin B diminishing-returns check
        for _ in range(200):
            perm = rng.permutation(12)
            j_el = int(perm[0])
            sz_a = int(rng.integers(0, 5))
            sz_b = int(rng.integers(sz_a, 9))
            set_a = list(perm[1 : 1 + sz_a])
            set_b = list(perm[1 : 1 + sz_b])
            m_a = eye16 + (np.sum(sig_small[set_a], axis=0) if sz_a > 0 else 0.0)
            m_b = eye16 + (np.sum(sig_small[set_b], axis=0) if sz_b > 0 else 0.0)
            _, fa = np.linalg.slogdet(m_a)
            _, faj = np.linalg.slogdet(m_a + sig_small[j_el])
            _, fb = np.linalg.slogdet(m_b)
            _, fbj = np.linalg.slogdet(m_b + sig_small[j_el])
            if (float(faj - fa) + 1e-12) < float(fbj - fb):
                submod_violations += 1

    return {
        "p_skip_analytical": p_skip_theory,
        "spectral_water_filling_sweeps": wf_records,
        "dual_plateau_check": dual_plateau_check,
        "shannon_bandwidth_slsqp_max_dev": shannon_max_dev,
        "combinatorial_bruteforce_12choose4": {
            "theoretical_lower_bound_1_minus_1_over_e": 1.0 - 1.0 / math.e,
            "finite_k4_lower_bound": 1.0 - (0.75 ** 4),
            "empirical_greedy_over_opt_ratios": bf_ratios,
            "min_empirical_ratio": float(np.min(bf_ratios)),
            "submodularity_violations_out_of_1000": submod_violations,
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "experiments" / "results_moe_carving.json"

    print("[Phase 0] Running Suite 1: Separation Window & Polysemantic Overlap Sweep (5 seeds)...")
    suite1 = run_suite1_separation_and_eta_sweep()

    print("[Phase 0] Running Suite 2: Explicit Frequency/Weight*Norm Top-K Counterexample (5 seeds)...")
    suite2 = run_suite2_frequency_topk_counterexample()

    print("[Phase 0] Running Suite 3: 8-Layer Hybrid MoE Carving & Water-Filling Benchmark (5 seeds)...")
    suite3 = run_suite3_hybrid_multilayer_moe_benchmark()

    print("[Phase 0] Running Suite 4: Water-Filling Closed-Form vs SLSQP & Brute-Force Submodularity...")
    suite4 = run_suite4_water_filling_and_exact_combinatorial_audit()

    elapsed_sec = time.perf_counter() - t_start
    peak_rss_mib = get_peak_rss_mib()
    assert peak_rss_mib < 1024.0, f"Memory budget exceeded: {peak_rss_mib:.2f} MiB >= 1024 MiB"

    payload = {
        "metadata": {
            "project": "cartesian-moe-carving-theory-20261228",
            "phase": "Phase 0 Pure-Mathematical & Pure-CPU Verification",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "seeds": SEEDS,
            "k_exp": K_EXP,
            "k_act": K_ACT,
            "d_model": D_MODEL,
            "keep_ratios": KEEP_RATIOS,
            "keep_counts": KEEP_COUNTS,
            "env_threads": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            "elapsed_sec": round(elapsed_sec, 4),
            "peak_rss_mib": round(peak_rss_mib, 3),
        },
        "suite1_separation_and_eta_sweep": suite1,
        "suite2_frequency_topk_counterexample": suite2,
        "suite3_hybrid_multilayer_benchmark": suite3,
        "suite4_water_filling_and_submodularity": suite4,
    }

    raw_json = json.dumps(payload, indent=2, sort_keys=False)
    out_path.write_text(raw_json + "\n", encoding="utf-8")
    sha256_hex = hashlib.sha256(out_path.read_bytes()).hexdigest()

    print(f"[Phase 0] Completed in {elapsed_sec:.2f}s | Peak RSS: {peak_rss_mib:.2f} MiB (< 1024 MiB)")
    print(f"[Phase 0] Wrote {out_path} (SHA-256: {sha256_hex})")


if __name__ == "__main__":
    main()
