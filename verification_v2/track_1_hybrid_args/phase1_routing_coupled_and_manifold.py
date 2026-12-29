#!/usr/bin/env python3
"""Phase 1 Pure-Mathematical Verification & End-to-End 4D Manifold Dynamics Suite.

Strictly pure-CPU NumPy / SciPy / SymPy validation of Phase 1 theorems:
  - P1_exp0: SymPy symbolic + SciPy quadrature dual check of Theorem 4.1 & Theorem 4.2
             (Gaussian + Beta Chernoff/Bhattacharyya additivity) and central finite-difference
             verification of analytical gradients through the Two-Stage (M+1)x(L+1) Log-Sinkhorn
             + Asymmetric-ALiBi Slot Router and D=4 x (R^1 x S^1) SAHR readout head.
  - P1_exp1: Statistical decision benchmark of H_clone vs H_dual across Delta/sigma in [0, 6],
             verifying how the Routing-Output Neyman-Pearson test shatters the 4-sigma output-only
             wall and matches the Kailath-Bhattacharyya error-exponent bound.
  - P1_exp2: Exact bitmask-DP combinatorial verification of circular S^1 Helly breakdown (CE-6A),
             odd-cycle chromatic gap (CE-6B), R^1 poset comparability perfection, product-manifold
             R^1 x S^1 cut bounds (Theorem 5.2), and global uniqueness + zero antipodal collapse
             of chordal/geodesic Frechet barycenters for rho_theta < pi/2 (Theorem 5.3 & CE-7).
  - P1_exp3: Zero-handcrafted-interference 5-seed end-to-end training dynamics of upstream slot
             routing + downstream D=4 (3 Softmax + 1 Bernoulli broadcast) x (R^1 x S^1) manifold
             heads, where all cross-clause interference emerges organically from uniform token
             contextual self-attention smoothing.

Hardware Discipline:
  - 100% pure CPU (OMP/BLAS threads <= 2, CUDA_VISIBLE_DEVICES="", zero GPU/MPS/MLX).
  - Single-process peak RSS < 1024 MiB.
"""

from __future__ import annotations

import json
import math
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy import integrate, special, stats
import sympy as sp


REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = REPO_ROOT / "experiments" / "results_phase1_manifold.json"


# ==============================================================================
# Core Numerical & Geodesic Primitives
# ==============================================================================


def get_peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, x)


def log_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, -x)


def log1m_sigmoid(x: np.ndarray) -> np.ndarray:
    return -np.logaddexp(0.0, x)


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    res = x_max + np.log(np.sum(np.exp(x - x_max), axis=axis, keepdims=True) + 1e-30)
    if not keepdims:
        res = np.squeeze(res, axis=axis)
    return res


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x_shift)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-30)


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x - logsumexp(x, axis=axis, keepdims=True)


def log1mexp_maechler(x: np.ndarray) -> np.ndarray:
    """Maechler (2012) numerically accurate log(1 - exp(-|x|)) for x >= 0."""
    z = np.maximum(x, 1e-18)
    ln2 = math.log(2.0)
    return np.where(z <= ln2, np.log(-np.expm1(-z) + 1e-30), np.log1p(-np.exp(-z) + 1e-30))


def wrap_angle(theta: np.ndarray | float) -> np.ndarray | float:
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


def circ_dist(theta1: np.ndarray | float, theta2: np.ndarray | float) -> np.ndarray | float:
    return np.abs(wrap_angle(np.asarray(theta1) - np.asarray(theta2)))


def bhattacharyya_simplex(w1: np.ndarray, w2: np.ndarray) -> float:
    p = np.maximum(w1, 0.0)
    q = np.maximum(w2, 0.0)
    p = p / (np.sum(p) + 1e-15)
    q = q / (np.sum(q) + 1e-15)
    return float(np.clip(np.sum(np.sqrt(p * q)), 1e-7, 1.0 - 1e-7))


# ==============================================================================
# P1_exp1 Helpers: Closed-Form Chernoff / Bhattacharyya & NP Decision Rules
# ==============================================================================


def closed_form_chernoff_joint(
    delta: float,
    sigma: float,
    alpha0: float,
    beta0: float,
    alpha1: float,
    beta1: float,
    s: float = 0.5,
) -> Dict[str, float]:
    c_cont = 0.25 * s * (1.0 - s) * (delta**2) / (sigma**2)
    log_b0 = special.betaln(alpha0, beta0)
    log_b1 = special.betaln(alpha1, beta1)
    log_bs = special.betaln((1.0 - s) * alpha0 + s * alpha1, (1.0 - s) * beta0 + s * beta1)
    c_route = float(-log_bs + (1.0 - s) * log_b0 + s * log_b1)
    return {
        "c_cont": float(c_cont),
        "c_route": c_route,
        "c_joint": float(c_cont + c_route),
    }


def run_p1_exp1_np_seesaw_and_4sigma_break(seeds: Sequence[int]) -> Dict[str, Any]:
    """Verify Theorem 4.1 & 4.2 across Delta/sigma in [0.0, 6.0]."""
    sigma = 0.06
    alpha0, beta0 = 8.5, 1.8  # H0 (clone): high routing overlap B -> 1
    alpha1, beta1 = 1.4, 9.0  # H1 (dual clause): near-orthogonal routing B -> 0
    tau_prior = 0.24  # Marginalized unknown-Delta prior std
    snr_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
    n_per_hyp = 10000

    db_info = closed_form_chernoff_joint(0.0, sigma, alpha0, beta0, alpha1, beta1, s=0.5)
    db_route = db_info["c_route"]

    # Calibrate 1% Type-I (Clone-FP) thresholds under H0 strictly on calibration draws
    cal_rng = np.random.default_rng(20261228)
    d_cal_h0 = cal_rng.normal(0.0, math.sqrt(2.0) * sigma, size=80000)
    b_cal_h0 = np.clip(cal_rng.beta(alpha0, beta0, size=80000), 1e-7, 1.0 - 1e-7)

    target_fp = 0.01
    rho_out_1pct = float(np.quantile(np.abs(d_cal_h0), 1.0 - target_fp))

    rho_eff = math.sqrt(2.0 * (sigma**2) * (2.0 * (sigma**2) + tau_prior**2) / (tau_prior**2))
    score_marg_h0 = (
        0.5 * (d_cal_h0 / rho_eff) ** 2
        - (alpha0 - alpha1) * np.log(b_cal_h0)
        + (beta1 - beta0) * np.log(1.0 - b_cal_h0)
    )
    eta_np_1pct = float(np.quantile(score_marg_h0, 1.0 - target_fp))

    sweep_rows: List[Dict[str, Any]] = []
    for snr in snr_grid:
        delta = snr * sigma
        db_cont = (delta**2) / (16.0 * (sigma**2))
        kailath_upper = 0.5 * math.exp(-db_route - max(0.0, db_cont - 0.5 * math.log(2.0)))

        out_fp_list, out_recall_list, out_bayes_list = [], [], []
        np_marg_fp_list, np_marg_recall_list, np_marg_bayes_list = [], [], []
        np_exact_bayes_list = []

        log_beta_ratio = special.betaln(alpha0, beta0) - special.betaln(alpha1, beta1)

        for sd in seeds:
            rng = np.random.default_rng(sd * 1009 + int(round(snr * 100)))
            d0 = rng.normal(0.0, math.sqrt(2.0) * sigma, size=n_per_hyp)
            b0 = np.clip(rng.beta(alpha0, beta0, size=n_per_hyp), 1e-7, 1.0 - 1e-7)

            signs = rng.choice([-1.0, 1.0], size=n_per_hyp)
            d1 = signs * delta + rng.normal(0.0, math.sqrt(2.0) * sigma, size=n_per_hyp)
            b1 = np.clip(rng.beta(alpha1, beta1, size=n_per_hyp), 1e-7, 1.0 - 1e-7)

            out_fp = float(np.mean(np.abs(d0) > rho_out_1pct))
            out_rec = float(np.mean(np.abs(d1) > rho_out_1pct))

            llr_out_0 = -(delta**2) / (4.0 * sigma**2) + np.log(
                np.cosh(np.clip(delta * d0 / (2.0 * sigma**2), -50.0, 50.0))
            )
            llr_out_1 = -(delta**2) / (4.0 * sigma**2) + np.log(
                np.cosh(np.clip(delta * d1 / (2.0 * sigma**2), -50.0, 50.0))
            )
            out_bayes = 0.5 * float(np.mean(llr_out_0 > 0.0) + np.mean(llr_out_1 <= 0.0))

            r2_0 = eta_np_1pct + (alpha0 - alpha1) * np.log(b0) - (beta1 - beta0) * np.log(1.0 - b0)
            r2_1 = eta_np_1pct + (alpha0 - alpha1) * np.log(b1) - (beta1 - beta0) * np.log(1.0 - b1)
            np_fp = float(np.mean(0.5 * (d0 / rho_eff) ** 2 > r2_0))
            np_rec = float(np.mean(0.5 * (d1 / rho_eff) ** 2 > r2_1))

            eta_bayes = 0.5 * math.log(1.0 + (tau_prior**2) / (2.0 * sigma**2)) - log_beta_ratio
            rb2_0 = eta_bayes + (alpha0 - alpha1) * np.log(b0) - (beta1 - beta0) * np.log(1.0 - b0)
            rb2_1 = eta_bayes + (alpha0 - alpha1) * np.log(b1) - (beta1 - beta0) * np.log(1.0 - b1)
            np_marg_bayes = 0.5 * float(
                np.mean(0.5 * (d0 / rho_eff) ** 2 > rb2_0) + np.mean(0.5 * (d1 / rho_eff) ** 2 <= rb2_1)
            )

            llr_j0 = (
                llr_out_0
                + log_beta_ratio
                - (alpha0 - alpha1) * np.log(b0)
                + (beta1 - beta0) * np.log(1.0 - b0)
            )
            llr_j1 = (
                llr_out_1
                + log_beta_ratio
                - (alpha0 - alpha1) * np.log(b1)
                + (beta1 - beta0) * np.log(1.0 - b1)
            )
            np_exact_bayes = 0.5 * float(np.mean(llr_j0 > 0.0) + np.mean(llr_j1 <= 0.0))

            out_fp_list.append(out_fp)
            out_recall_list.append(out_rec)
            out_bayes_list.append(out_bayes)
            np_marg_fp_list.append(np_fp)
            np_marg_recall_list.append(np_rec)
            np_marg_bayes_list.append(np_marg_bayes)
            np_exact_bayes_list.append(np_exact_bayes)

        row = {
            "delta_over_sigma": snr,
            "delta_abs": round(delta, 5),
            "output_only_clone_fp_mean": float(np.mean(out_fp_list)),
            "output_only_caseb_recall_mean": float(np.mean(out_recall_list)),
            "output_only_bayes_err_mean": float(np.mean(out_bayes_list)),
            "routing_np_marg_clone_fp_mean": float(np.mean(np_marg_fp_list)),
            "routing_np_marg_caseb_recall_mean": float(np.mean(np_marg_recall_list)),
            "routing_np_marg_bayes_err_mean": float(np.mean(np_marg_bayes_list)),
            "routing_np_oracle_bayes_err_mean": float(np.mean(np_exact_bayes_list)),
            "theoretical_bhattacharyya_upper_bound": float(kailath_upper),
        }
        assert row["routing_np_oracle_bayes_err_mean"] <= row["theoretical_bhattacharyya_upper_bound"] + 1e-3
        sweep_rows.append(row)

    row_zero = sweep_rows[0]
    row_half = sweep_rows[2]
    assert row_zero["output_only_bayes_err_mean"] >= 0.49
    assert row_zero["output_only_caseb_recall_mean"] < 0.02
    assert row_zero["routing_np_marg_caseb_recall_mean"] > 0.94
    assert row_zero["routing_np_marg_clone_fp_mean"] < 0.015
    assert row_half["routing_np_marg_caseb_recall_mean"] > 0.94
    assert row_zero["routing_np_oracle_bayes_err_mean"] < 0.03

    return {
        "config": {
            "sigma": sigma,
            "beta_h0": [alpha0, beta0],
            "beta_h1": [alpha1, beta1],
            "db_route_nats": db_route,
            "target_clone_fp": target_fp,
            "n_trials_per_seed_per_point": 2 * n_per_hyp,
        },
        "sweep_rows": sweep_rows,
    }


# ==============================================================================
# P1_exp2 Helpers: Exact Bitmask-DP on R^1, S^1, R^1 x S^1 & Chordal Frechet
# ==============================================================================


def s1_subset_packable(thetas: np.ndarray, ids: np.ndarray, eps_circ: float) -> bool:
    if len(set(ids.tolist())) != len(ids):
        return False
    if len(thetas) <= 1:
        return True
    ang = np.sort(np.mod(thetas, 2.0 * math.pi))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2.0 * math.pi]]))
    return bool(np.max(gaps) >= 2.0 * math.pi - 2.0 * eps_circ - 1e-11)


def r1_subset_packable(ys: np.ndarray, ids: np.ndarray, eps_lin: float) -> bool:
    if len(set(ids.tolist())) != len(ids):
        return False
    if len(ys) <= 1:
        return True
    return bool(np.max(ys) - np.min(ys) <= 2.0 * eps_lin + 1e-11)


def exact_graph_omega_chi_rmin(
    adj_conflict: np.ndarray,
    valid_pack_mask: np.ndarray,
) -> Tuple[int, int, int]:
    """Exact bitmask solver for clique number omega, chromatic number chi, and true r_min."""
    k = adj_conflict.shape[0]
    n_masks = 1 << k
    indep = np.zeros(n_masks, dtype=bool)
    clique = np.zeros(n_masks, dtype=bool)
    indep[0] = True
    clique[0] = True

    omega = 0
    for mask in range(1, n_masks):
        lsb = mask & -mask
        v = lsb.bit_length() - 1
        prev = mask ^ lsb
        if prev == 0:
            indep[mask] = True
            clique[mask] = True
        else:
            us = [u for u in range(k) if (prev >> u) & 1]
            has_edge = any(bool(adj_conflict[v, u]) for u in us)
            all_edge = all(bool(adj_conflict[v, u]) for u in us)
            indep[mask] = indep[prev] and (not has_edge)
            clique[mask] = clique[prev] and all_edge
        if clique[mask]:
            pop = bin(mask).count("1")
            if pop > omega:
                omega = pop

    def min_cover(valid: np.ndarray) -> int:
        dp = np.full(n_masks, k + 1, dtype=np.int32)
        dp[0] = 0
        for mask in range(1, n_masks):
            lsb = mask & -mask
            rest = mask ^ lsb
            best = k + 1
            sub = rest
            while True:
                cand = sub | lsb
                if valid[cand] and dp[mask ^ cand] + 1 < best:
                    best = int(dp[mask ^ cand] + 1)
                if sub == 0:
                    break
                sub = (sub - 1) & rest
            dp[mask] = best
        return int(dp[n_masks - 1])

    chi = min_cover(indep)
    r_min = min_cover(valid_pack_mask)
    return omega, chi, r_min


def eval_manifold_instance(
    ids: np.ndarray,
    ys: np.ndarray | None,
    thetas: np.ndarray | None,
    eps_lin: float,
    eps_circ: float,
) -> Tuple[int, int, int]:
    k = len(ids)
    adj = np.zeros((k, k), dtype=bool)
    for u in range(k):
        for w in range(u + 1, k):
            conflict = ids[u] == ids[w]
            if ys is not None and abs(float(ys[u] - ys[w])) > 2.0 * eps_lin + 1e-11:
                conflict = True
            if thetas is not None and float(circ_dist(thetas[u], thetas[w])) > 2.0 * eps_circ + 1e-11:
                conflict = True
            adj[u, w] = adj[w, u] = conflict

    n_masks = 1 << k
    valid_pack = np.zeros(n_masks, dtype=bool)
    valid_pack[0] = True
    for mask in range(1, n_masks):
        idx = np.array([u for u in range(k) if (mask >> u) & 1], dtype=np.int32)
        ok = True
        if ys is not None and not r1_subset_packable(ys[idx], ids[idx], eps_lin):
            ok = False
        if ok and thetas is not None and not s1_subset_packable(thetas[idx], ids[idx], eps_circ):
            ok = False
        valid_pack[mask] = ok

    return exact_graph_omega_chi_rmin(adj, valid_pack)


def s1_has_uncovered_gap(thetas: np.ndarray, eps_circ: float) -> bool:
    ang = np.sort(np.mod(thetas, 2.0 * math.pi))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2.0 * math.pi]]))
    return bool(np.max(gaps) > 2.0 * eps_circ + 1e-9)


def run_p1_exp2_circular_helly_and_frechet() -> Dict[str, Any]:
    """Verify Lemma 5.1, Theorem 5.2, Theorem 5.3, CE-6A, CE-6B, and CE-7."""
    thetas_ce6a = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0])
    ids_ce6a = np.array([0, 1, 2])
    om_6a, chi_6a, rmin_6a = eval_manifold_instance(ids_ce6a, None, thetas_ce6a, 1.0, math.pi / 3.0)
    assert (om_6a, chi_6a, rmin_6a) == (1, 1, 2)

    odd_helly_family = []
    for q in (1, 2, 3):
        k_odd = 2 * q + 1
        th_odd = np.array([2.0 * math.pi * u / k_odd for u in range(k_odd)])
        id_odd = np.arange(k_odd)
        eps_odd = q * math.pi / k_odd
        om_o, chi_o, rmin_o = eval_manifold_instance(id_odd, None, th_odd, 1.0, eps_odd)
        assert (om_o, chi_o, rmin_o) == (1, 1, 2)
        odd_helly_family.append({"k": k_odd, "eps_rad": eps_odd, "omega": om_o, "chi": chi_o, "r_min": rmin_o})

    thetas_ce6b = np.array([2.0 * math.pi * u / 5.0 for u in range(5)])
    ids_ce6b = np.arange(5)
    om_6b, chi_6b, rmin_6b = eval_manifold_instance(ids_ce6b, None, thetas_ce6b, 1.0, math.pi / 4.0)
    assert (om_6b, chi_6b, rmin_6b) == (2, 3, 3)

    # 2D Torus T^2 = S^1 x S^1 (C_circ = 2): 9-point Cartesian product of equilateral triangles at eps = (pi/3, pi/3)
    tri_1d = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    torus_pts = np.array([(a, b) for a in tri_1d for b in tri_1d], dtype=np.float64)
    ids_t2 = np.arange(9, dtype=np.int32)
    eps_t2 = math.pi / 3.0
    adj_t2 = np.zeros((9, 9), dtype=bool)
    for u in range(9):
        for w in range(u + 1, 9):
            c_flag = (
                ids_t2[u] == ids_t2[w]
                or float(circ_dist(torus_pts[u, 0], torus_pts[w, 0])) > 2.0 * eps_t2 + 1e-11
                or float(circ_dist(torus_pts[u, 1], torus_pts[w, 1])) > 2.0 * eps_t2 + 1e-11
            )
            adj_t2[u, w] = adj_t2[w, u] = c_flag
    valid_t2 = np.zeros(1 << 9, dtype=bool)
    valid_t2[0] = True
    for mask in range(1, 1 << 9):
        idx_m = np.array([u for u in range(9) if (mask >> u) & 1], dtype=np.int32)
        valid_t2[mask] = s1_subset_packable(torus_pts[idx_m, 0], ids_t2[idx_m], eps_t2) and s1_subset_packable(
            torus_pts[idx_m, 1], ids_t2[idx_m], eps_t2
        )
    om_t2, chi_t2, rmin_t2 = exact_graph_omega_chi_rmin(adj_t2, valid_t2)
    assert (om_t2, chi_t2, rmin_t2) == (1, 1, 3)
    assert rmin_t2 <= (2**2) * chi_t2

    rng = np.random.default_rng(20261229)
    r1_violations = 0
    s1_bound_violations = 0
    s1_helly_sub_pi3_violations = 0
    s1_opengap_violations = 0
    prod_bound_violations = 0
    max_s1_ratio_observed = float(rmin_6a) / float(om_6a)
    s1_gap_instances = 0

    for _ in range(400):
        k = int(rng.integers(4, 9))
        ids = rng.integers(0, 5, size=k)
        ys = rng.uniform(-1.0, 1.0, size=k)
        eps_l = float(rng.uniform(0.12, 0.45))
        om_r, chi_r, rm_r = eval_manifold_instance(ids, ys, None, eps_l, 1.0)
        if not (om_r == chi_r == rm_r):
            r1_violations += 1

    for _ in range(400):
        k = int(rng.integers(4, 9))
        ids = rng.integers(0, 6, size=k)
        thetas = rng.uniform(-math.pi, math.pi, size=k)
        eps_c = float(rng.uniform(0.18 * math.pi, 0.47 * math.pi))
        om_s, chi_s, rm_s = eval_manifold_instance(ids, None, thetas, 1.0, eps_c)
        if not (om_s <= rm_s <= 2 * om_s):
            s1_bound_violations += 1
        if eps_c < (math.pi / 3.0 - 1e-6) and rm_s != chi_s:
            s1_helly_sub_pi3_violations += 1
        if s1_has_uncovered_gap(thetas, eps_c) and not (om_s == chi_s == rm_s):
            s1_opengap_violations += 1
        if rm_s > om_s:
            s1_gap_instances += 1
        max_s1_ratio_observed = max(max_s1_ratio_observed, float(rm_s) / float(om_s))

    for _ in range(250):
        k = int(rng.integers(4, 8))
        ids = rng.integers(0, 6, size=k)
        ys = rng.uniform(-1.0, 1.0, size=k)
        thetas = rng.uniform(-math.pi, math.pi, size=k)
        eps_l = float(rng.uniform(0.15, 0.50))
        eps_c = float(rng.uniform(0.20 * math.pi, 0.47 * math.pi))
        om_p, chi_p, rm_p = eval_manifold_instance(ids, ys, thetas, eps_l, eps_c)
        if not (om_p <= rm_p <= 2 * chi_p):
            prod_bound_violations += 1
        if eps_c < (math.pi / 3.0 - 1e-6) and rm_p != chi_p:
            prod_bound_violations += 1

    assert r1_violations == 0
    assert s1_bound_violations == 0
    assert s1_helly_sub_pi3_violations == 0
    assert s1_opengap_violations == 0
    assert prod_bound_violations == 0

    grid = np.linspace(-math.pi, math.pi, 4096, endpoint=False)
    frechet_uniqueness_violations = 0
    min_resultant_margin = 1e9

    for _ in range(1000):
        m_slots = int(rng.integers(2, 7))
        rho_th = float(rng.uniform(0.05 * math.pi, 0.49 * math.pi))
        th_anc = float(rng.uniform(-math.pi, math.pi))
        deltas = rng.uniform(-rho_th, rho_th, size=m_slots)
        deltas[0] = 0.0
        weights = rng.dirichlet(np.ones(m_slots))
        thetas_m = wrap_angle(th_anc + deltas)

        z_m = np.stack([np.cos(thetas_m), np.sin(thetas_m)], axis=-1)
        r_vec = np.sum(weights[:, None] * z_m, axis=0)
        r_norm = float(np.linalg.norm(r_vec))
        min_resultant_margin = min(min_resultant_margin, r_norm - math.cos(rho_th))
        if r_norm + 1e-12 < math.cos(rho_th):
            frechet_uniqueness_violations += 1

        th_chord = math.atan2(float(r_vec[1]), float(r_vec[0]))
        if float(circ_dist(th_chord, th_anc)) > rho_th + 1e-9:
            frechet_uniqueness_violations += 1

        th_geo_closed = float(wrap_angle(th_anc + float(np.sum(weights * deltas))))
        dists_sq = circ_dist(grid[:, None], thetas_m[None, :]) ** 2
        f_geo_grid = 0.5 * np.sum(dists_sq * weights[None, :], axis=1)
        th_grid_min = float(grid[int(np.argmin(f_geo_grid))])
        if float(circ_dist(th_grid_min, th_geo_closed)) > (2.0 * math.pi / 4096.0) * 1.5:
            frechet_uniqueness_violations += 1

    assert frechet_uniqueness_violations == 0

    cubic_scaling_rows = []
    base_u = np.array([0.0, 0.9, -0.4])
    base_w = np.array([0.35, 0.45, 0.20])
    for rho_test in (0.4, 0.2, 0.1, 0.05):
        d_s = rho_test * base_u
        r_v = np.sum(base_w[:, None] * np.stack([np.cos(d_s), np.sin(d_s)], axis=-1), axis=0)
        th_c = math.atan2(float(r_v[1]), float(r_v[0]))
        th_g = float(np.sum(base_w * d_s))
        diff_cg = abs(th_c - th_g)
        cubic_scaling_rows.append(
            {"rho_rad": rho_test, "abs_chord_minus_geo": diff_cg, "scaled_by_rho3": diff_cg / (rho_test**3)}
        )

    r_half_pi = 0.5 * np.array([0.0, 1.0]) + 0.5 * np.array([0.0, -1.0])
    f_geo_anc_half_pi = 0.5 * (0.5 * (math.pi / 2.0) ** 2 + 0.5 * (math.pi / 2.0) ** 2)
    f_geo_anti_half_pi = 0.5 * (0.5 * (math.pi - math.pi / 2.0) ** 2 + 0.5 * (math.pi - math.pi / 2.0) ** 2)
    assert float(np.linalg.norm(r_half_pi)) < 1e-15
    assert abs(f_geo_anc_half_pi - f_geo_anti_half_pi) < 1e-15

    eps_hours = 0.25
    eps_rad = 2.0 * math.pi * eps_hours / 24.0
    rho_hours = 0.35
    rho_rad = 2.0 * math.pi * rho_hours / 24.0
    n_mc_ce7 = 5000
    euclid_raw_clone_fp = 0
    euclid_forced_merge_antipodal_fail = 0
    chordal_v2_exact_hits = 0

    for _ in range(n_mc_ce7):
        n1_h = -abs(float(rng.normal(0.0, 0.05)))
        n2_h = +abs(float(rng.normal(0.0, 0.05)))
        t1_mod24 = n1_h % 24.0
        t2_mod24 = n2_h % 24.0

        if abs(t1_mod24 - t2_mod24) > rho_hours:
            euclid_raw_clone_fp += 1
        t_euclid_avg = 0.5 * (t1_mod24 + t2_mod24)
        th_euclid_avg = 2.0 * math.pi * t_euclid_avg / 24.0
        if float(circ_dist(th_euclid_avg, 0.0)) > eps_rad:
            euclid_forced_merge_antipodal_fail += 1

        th1 = 2.0 * math.pi * t1_mod24 / 24.0
        th2 = 2.0 * math.pi * t2_mod24 / 24.0
        z1 = np.array([math.cos(th1), math.sin(th1)])
        z2 = np.array([math.cos(th2), math.sin(th2)])
        gamma_th = 1.0 - math.cos(rho_rad)
        merged_v2 = (1.0 - float(np.dot(z1, z2))) <= gamma_th
        r_v2 = 0.5 * (z1 + z2)
        th_v2 = math.atan2(float(r_v2[1]), float(r_v2[0]))
        if merged_v2 and float(circ_dist(th_v2, 0.0)) <= eps_rad:
            chordal_v2_exact_hits += 1

    assert euclid_raw_clone_fp / n_mc_ce7 > 0.99
    assert euclid_forced_merge_antipodal_fail == n_mc_ce7
    assert chordal_v2_exact_hits / n_mc_ce7 > 0.999

    return {
        "ce6a_equilateral_helly_break": {
            "k": 3,
            "eps_rad": math.pi / 3.0,
            "omega_pair": om_6a,
            "chi_pair": chi_6a,
            "r_min_true": rmin_6a,
            "ratio_rmin_over_omega": float(rmin_6a) / float(om_6a),
            "odd_family_verified": odd_helly_family,
        },
        "ce6b_pentagon_odd_cycle_gap": {
            "k": 5,
            "eps_rad": math.pi / 4.0,
            "omega_pair": om_6b,
            "chi_pair": chi_6b,
            "r_min_true": rmin_6b,
            "ratio_rmin_over_omega": float(rmin_6b) / float(om_6b),
        },
        "torus_t2_9pt_equilateral_product": {
            "c_circ": 2,
            "k": 9,
            "eps_rad": eps_t2,
            "omega_pair": om_t2,
            "chi_pair": chi_t2,
            "r_min_true": rmin_t2,
            "theorem52_upper_bound_2_pow_c_chi": (2**2) * chi_t2,
        },
        "random_manifold_audit": {
            "r1_comparability_violations_in_400": r1_violations,
            "s1_factor2_bound_violations_in_400": s1_bound_violations,
            "s1_sub_pi3_helly_violations_in_400": s1_helly_sub_pi3_violations,
            "s1_opengap_collapse_violations_in_400": s1_opengap_violations,
            "r1_x_s1_product_bound_violations_in_250": prod_bound_violations,
            "s1_nontrivial_gap_instances": s1_gap_instances,
            "max_s1_ratio_observed": max_s1_ratio_observed,
        },
        "frechet_uniqueness_and_ce7": {
            "frechet_global_uniqueness_violations_in_1000": frechet_uniqueness_violations,
            "min_resultant_norm_minus_cos_rho": float(min_resultant_margin),
            "cubic_discrepancy_scaling": cubic_scaling_rows,
            "half_pi_sharpness_resultant_norm": float(np.linalg.norm(r_half_pi)),
            "ce7_midnight_euclid_clone_fp_rate": euclid_raw_clone_fp / n_mc_ce7,
            "ce7_midnight_euclid_antipodal_collapse_rate": euclid_forced_merge_antipodal_fail / n_mc_ce7,
            "ce7_midnight_chordal_v2_exact_em_rate": chordal_v2_exact_hits / n_mc_ce7,
        },
    }


# ==============================================================================
# P1_exp3 & P1_exp0: End-to-End Differentiable Router + 4D x (R^1 x S^1) SAHR
# ==============================================================================


class StaticManifoldWorld4D:
    """Uniform Token-Sequence Contextual Self-Attention World (Zero handcrafted cross-clause params)."""

    def __init__(self, seed: int = 1001) -> None:
        rng = np.random.default_rng(seed)
        self.catalog_sizes = (8, 12, 10, 8)  # (skill, device, room[Bernoulli], mode)
        self.bern_axis = 2
        self.d_dim = 44
        self.seq_len = 10
        self.eps_lin = 0.14
        self.eps_circ = 0.18  # rad (~41 min on 24h clock)

        # Orthogonal semantic + positional blocks rotated by a single global orthogonal matrix Q_orth in O(44)
        q_raw = rng.normal(0.0, 1.0, size=(self.d_dim, self.d_dim))
        q_orth, _ = np.linalg.qr(q_raw)
        self.q_orth = q_orth

        # Realistic shared semantic subspace [0:30] for discrete static catalog keys (finite-rank coherence
        # O(1/sqrt(30)), matching real frozen LLM hidden spaces without artificial orthogonal axis carving),
        # while room axis (a=2) uses an orthonormal basis in [0:30] so multi-room broadcast sums cleanly.
        self.static_keys: List[np.ndarray] = []
        for a_idx, n_a in enumerate(self.catalog_sizes):
            if a_idx == 2:
                q_rm, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(30, n_a)))
                block30 = q_rm.T  # [N_2, 30] orthonormal rows inside the shared 30D semantic subspace
            else:
                block30 = rng.normal(0.0, 1.0, size=(n_a, 30))
                block30 -= np.mean(block30, axis=0, keepdims=True)
                block30 /= np.linalg.norm(block30, axis=-1, keepdims=True) + 1e-9
            full = np.zeros((n_a, self.d_dim), dtype=np.float64)
            full[:, :30] = block30
            keys = full @ self.q_orth.T
            keys /= np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-9
            self.static_keys.append(keys)

        # Continuous feature encoders in blocks [30:34] (linear) and [34:38] (circular)
        w_lin_blk = np.zeros((4, self.d_dim), dtype=np.float64)
        w_lin_blk[:, 30:34] = np.eye(4)
        self.w_enc_lin = w_lin_blk @ self.q_orth.T

        w_circ_blk = np.zeros((4, self.d_dim), dtype=np.float64)
        w_circ_blk[:, 34:38] = np.eye(4)
        self.w_enc_circ = w_circ_blk @ self.q_orth.T

        # Standard sinusoidal/Fourier token positional encodings in block [38:44] (rotated into R^44)
        pos_blk = np.zeros((self.seq_len, self.d_dim), dtype=np.float64)
        for ell in range(self.seq_len):
            u_pos = float(ell) / float(self.seq_len)
            pos_blk[ell, 38:44] = [
                math.cos(math.pi * u_pos),
                math.sin(math.pi * u_pos),
                math.cos(2.0 * math.pi * u_pos),
                math.sin(2.0 * math.pi * u_pos),
                2.0 * u_pos - 1.0,
                0.5,
            ]
        self.pos_encodings = 0.90 * (pos_blk @ self.q_orth.T)

        bg_vec = np.zeros(self.d_dim, dtype=np.float64)
        bg_vec[33] = 0.30
        bg_vec[37] = 0.30
        self.e_bg = bg_vec @ self.q_orth.T

        # Two-layer uniform frozen contextual self-attention parameters (Layer 1 local span fusion,
        # Layer 2 natural content-driven cross-clause interference when prefixes match)
        self.alpha_ctx = 0.44
        self.gamma_attn = 2.65
        self.beta_pos_l1 = 1.40
        self.beta_pos_l2 = 0.18
        self.token_noise_std = 0.050

    def encode_clauses_to_hidden(
        self,
        clauses: List[Dict[str, Any]],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Encode 1..3 structured clauses as 2-token spans and pass through uniform self-attention."""
        l_len = self.seq_len
        e_lex = np.tile(self.e_bg[None, :], (l_len, 1))
        n_cl = len(clauses)
        if n_cl == 1:
            starts = [int(rng.integers(2, 6))]
        elif n_cl == 2:
            s1 = int(rng.integers(0, 3))
            s2 = int(rng.integers(6, 9))
            starts = [s1, s2]
        else:
            starts = [0, 4, 8]

        for pos0, cl in zip(starts, clauses):
            d0, d1, d3 = int(cl["d0"]), int(cl["d1"]), int(cl["d3"])
            rooms: List[int] = list(cl["rooms"])
            y_val = float(cl["y"])
            th_val = float(cl["theta"])

            # Additive multi-room mention superposition: each mentioned room retains unit projection!
            room_sum = np.sum(self.static_keys[2][rooms], axis=0)
            tok_target = 1.20 * self.static_keys[0][d0] + 1.20 * self.static_keys[1][d1] + 1.25 * room_sum

            feat_lin = np.array([y_val, 0.5 * (y_val**2), math.sin(0.5 * math.pi * y_val), 0.4])
            feat_circ = np.array([math.cos(th_val), math.sin(th_val), 0.35 * math.cos(2.0 * th_val), 0.35 * math.sin(2.0 * th_val)])
            tok_arg = (
                1.30 * self.static_keys[3][d3]
                + 1.35 * (feat_lin @ self.w_enc_lin)
                + 1.35 * (feat_circ @ self.w_enc_circ)
            )
            e_lex[pos0] = tok_target
            e_lex[pos0 + 1] = tok_arg

        e_raw = e_lex + self.pos_encodings + rng.normal(0.0, self.token_noise_std, size=e_lex.shape)

        # Uniform 2-Layer Frozen Contextual Self-Attention Block (identical across ALL regimes!)
        h_cur = e_raw
        idx = np.arange(l_len, dtype=np.float64)
        pos_dist = np.abs(idx[:, None] - idx[None, :])
        for beta_p in (self.beta_pos_l1, self.beta_pos_l2):
            norms = np.linalg.norm(h_cur, axis=-1, keepdims=True) + 1e-8
            h_hat = h_cur / norms
            attn_logits = self.gamma_attn * (h_hat @ h_hat.T) - beta_p * pos_dist
            attn = softmax(attn_logits, axis=-1)
            h_cur = (1.0 - self.alpha_ctx) * h_cur + self.alpha_ctx * (attn @ h_cur)
        return h_cur

    def sample_episode(self, regime: str, rng: np.random.Generator) -> Dict[str, Any]:
        n0, n1, n2, n3 = self.catalog_sizes
        clauses: List[Dict[str, Any]] = []

        if regime == "single_call":
            clauses.append(
                {
                    "d0": int(rng.integers(0, n0)),
                    "d1": int(rng.integers(0, n1)),
                    "rooms": [int(rng.integers(0, n2))],
                    "d3": int(rng.integers(0, n3)),
                    "y": float(rng.uniform(-0.85, 0.85)),
                    "theta": float(rng.uniform(-math.pi, math.pi)),
                }
            )
        elif regime == "star_broadcast":
            k_rooms = int(rng.integers(2, 4))
            rooms = sorted(rng.choice(n2, size=k_rooms, replace=False).tolist())
            # Midnight 00:00 corresponds to theta = 0.0 (the 0 / 2*pi branch cut of [0, 24) clocks!)
            if rng.random() < 0.55:
                theta = float(wrap_angle(rng.uniform(-0.07, 0.07)))
            else:
                theta = float(rng.uniform(-math.pi, math.pi))
            clauses.append(
                {
                    "d0": int(rng.integers(0, n0)),
                    "d1": int(rng.integers(0, n1)),
                    "rooms": rooms,
                    "d3": int(rng.integers(0, n3)),
                    "y": float(rng.uniform(-0.85, 0.85)),
                    "theta": theta,
                }
            )
        elif regime == "case_a_swapped_twins":
            d0s = rng.choice(n0, size=2, replace=False).tolist()
            d1s = rng.choice(n1, size=2, replace=False).tolist()
            rms = rng.choice(n2, size=2, replace=False).tolist()
            d3s = rng.choice(n3, size=2, replace=False).tolist()
            y1 = float(rng.uniform(-0.85, 0.25))
            y2 = float(np.clip(y1 + rng.uniform(0.45, 0.90), -0.85, 0.85))
            th1 = float(wrap_angle(rng.uniform(-0.07, 0.07))) if rng.random() < 0.50 else float(
                rng.uniform(-math.pi, math.pi)
            )
            th2 = float(wrap_angle(th1 + rng.uniform(0.90, 2.20)))
            for idx_c in range(2):
                clauses.append(
                    {
                        "d0": d0s[idx_c],
                        "d1": d1s[idx_c],
                        "rooms": [rms[idx_c]],
                        "d3": d3s[idx_c],
                        "y": y1 if idx_c == 0 else y2,
                        "theta": th1 if idx_c == 0 else th2,
                    }
                )
        elif regime == "case_a_shared_prefix_4d":
            d0 = int(rng.integers(0, n0))
            d1 = int(rng.integers(0, n1))
            rms = rng.choice(n2, size=2, replace=False).tolist()
            d3s = rng.choice(n3, size=2, replace=False).tolist()
            y1 = float(rng.uniform(-0.80, 0.20))
            y2 = float(np.clip(y1 + rng.uniform(0.45, 0.85), -0.85, 0.85))
            th1 = float(rng.uniform(-math.pi, math.pi))
            th2 = float(wrap_angle(th1 + rng.uniform(0.85, 2.30)))
            for idx_c in range(2):
                clauses.append(
                    {
                        "d0": d0,
                        "d1": d1,
                        "rooms": [rms[idx_c]],
                        "d3": d3s[idx_c],
                        "y": y1 if idx_c == 0 else y2,
                        "theta": th1 if idx_c == 0 else th2,
                    }
                )
        elif regime == "case_b_same_target_multi":
            d0 = int(rng.integers(0, n0))
            d1 = int(rng.integers(0, n1))
            rm = int(rng.integers(0, n2))
            d3 = int(rng.integers(0, n3))
            y1 = float(rng.uniform(-0.80, 0.05))
            y2 = float(np.clip(y1 + rng.uniform(0.60, 0.95), -0.85, 0.85))
            th1 = float(rng.uniform(-math.pi, math.pi))
            th2 = float(wrap_angle(th1 + rng.uniform(1.15, 2.40)))
            for y_v, th_v in ((y1, th1), (y2, th2)):
                clauses.append({"d0": d0, "d1": d1, "rooms": [rm], "d3": d3, "y": y_v, "theta": th_v})
        elif regime == "case_b_micro_and_midnight_wrap":
            d0 = int(rng.integers(0, n0))
            d1 = int(rng.integers(0, n1))
            rm = int(rng.integers(0, n2))
            d3 = int(rng.integers(0, n3))
            y_mid = float(rng.uniform(-0.55, 0.55))
            dy = float(rng.uniform(0.02, 0.08))
            dth = float(rng.uniform(2.08 * self.eps_circ, 2.38 * self.eps_circ))
            # 70% micro-separated calls inside smooth clock interior (tests 4-sigma over-merge wall!),
            # 30% straddling the 00:00 midnight cut (tests circular geodesic boundary!)
            if rng.random() < 0.70:
                th_center = float(rng.uniform(0.9, 5.3) - math.pi)
            else:
                th_center = float(wrap_angle(rng.uniform(-0.05, 0.05)))
            th1 = float(wrap_angle(th_center - 0.5 * dth))
            th2 = float(wrap_angle(th_center + 0.5 * dth))
            clauses.append({"d0": d0, "d1": d1, "rooms": [rm], "d3": d3, "y": y_mid - 0.5 * dy, "theta": th1})
            clauses.append({"d0": d0, "d1": d1, "rooms": [rm], "d3": d3, "y": y_mid + 0.5 * dy, "theta": th2})
        else:
            raise ValueError(f"Unknown regime: {regime}")

        h_suf = self.encode_clauses_to_hidden(clauses, rng)
        calls_gt: List[Tuple[Tuple[int, int, int, int], float, float]] = []
        for cl in clauses:
            for r_id in cl["rooms"]:
                calls_gt.append(
                    ((int(cl["d0"]), int(cl["d1"]), int(r_id), int(cl["d3"])), float(cl["y"]), float(cl["theta"]))
                )
        return {
            "regime": regime,
            "h_suf": h_suf,
            "clauses": clauses,
            "calls_gt": calls_gt,
        }


class EndToEndRouterAndManifoldSAHR:
    """Pure-NumPy Differentiable Two-Stage Sinkhorn Slot Router + 4D x (R^1 x S^1) SAHR Head."""

    def __init__(self, world: StaticManifoldWorld4D, m_slots: int = 5, seed: int = 42) -> None:
        self.world = world
        self.m_slots = m_slots
        self.l_len = world.seq_len
        self.p_dim = world.d_dim
        self.t_sink = 6
        self.kappa_sp = 6.0
        self.tau_g = 8.0
        self.sink_scale = 3.6 / math.sqrt(self.p_dim)
        self.beta_anc = 3.5

        self.taus = [
            9.6,
            9.6,
            9.6,
            5.0,
        ]

        rng = np.random.default_rng(seed)
        s = 1.0 / math.sqrt(self.p_dim)
        # Seed slot queries along evenly spaced positional anchors + small random Gaussian symmetry breaking
        anchor_idx = np.linspace(1, self.l_len - 2, m_slots).astype(int)
        q_init = world.pos_encodings[anchor_idx].copy() + rng.normal(0.0, 0.35, size=(m_slots, self.p_dim))

        self.params: Dict[str, np.ndarray] = {
            "Q_slot": q_init,
            "W_k1": np.eye(self.p_dim) + rng.normal(0.0, 0.12 * s, size=(self.p_dim, self.p_dim)),
            "W_v": np.eye(self.p_dim) + rng.normal(0.0, 0.12 * s, size=(self.p_dim, self.p_dim)),
            "W_q2": np.eye(self.p_dim) + rng.normal(0.0, 0.12 * s, size=(self.p_dim, self.p_dim)),
            "W_k2": np.eye(self.p_dim) + rng.normal(0.0, 0.12 * s, size=(self.p_dim, self.p_dim)),
            "dust_col": np.full(m_slots, -0.15, dtype=np.float64),
            "dust_row": np.full(self.l_len, -0.05, dtype=np.float64),
            "log_alibi": np.array([1.15, 0.95], dtype=np.float64),
            "W_0": np.eye(self.p_dim) + rng.normal(0.0, 0.10 * s, size=(self.p_dim, self.p_dim)),
            "W_1": np.eye(self.p_dim) + rng.normal(0.0, 0.10 * s, size=(self.p_dim, self.p_dim)),
            "W_2": np.eye(self.p_dim) + rng.normal(0.0, 0.10 * s, size=(self.p_dim, self.p_dim)),
            "theta_bern": np.array([1.85], dtype=np.float64),
            "W_3": np.eye(self.p_dim) + rng.normal(0.0, 0.10 * s, size=(self.p_dim, self.p_dim)),
            "w_lin": rng.normal(0.0, s, size=(self.p_dim,)),
            "b_lin": np.zeros(1, dtype=np.float64),
            "w_sig": np.zeros(self.p_dim, dtype=np.float64),
            "b_sig": np.array([-1.8], dtype=np.float64),
            "W_circ": rng.normal(0.0, s, size=(self.p_dim, 2)),
            "b_circ": np.zeros(2, dtype=np.float64),
            "w_kap": np.zeros(self.p_dim, dtype=np.float64),
            "b_kap": np.array([1.6], dtype=np.float64),
            "w_occ": np.array([2.2, 1.4, 1.4, 0.8, 1.4, 1.0], dtype=np.float64),
            "b_occ": np.array([-2.6], dtype=np.float64),
        }
        self.m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.step_count = 0

    def forward(self, h_batch: np.ndarray) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Vectorized forward pass over h_batch of shape [B, L, P]."""
        bsz, l_len, p_dim = h_batch.shape
        m_slots = self.m_slots
        prm = self.params
        inv_sqrt_p = 1.0 / math.sqrt(p_dim)

        # Stage 1: (M+1) x (L+1) Log-Sinkhorn partial optimal transport
        k1 = h_batch @ prm["W_k1"]  # [B, L, P]
        v_tok = h_batch @ prm["W_v"]  # [B, L, P]
        scores1 = np.einsum("mp,blp->bml", prm["Q_slot"], k1) * self.sink_scale

        s_mat = np.zeros((bsz, m_slots + 1, l_len + 1), dtype=np.float64)
        s_mat[:, :m_slots, :l_len] = scores1
        s_mat[:, :m_slots, l_len] = prm["dust_col"][None, :]
        s_mat[:, m_slots, :l_len] = prm["dust_row"][None, :]

        r_vec = np.concatenate([np.full(m_slots, 1.18), [float(l_len)]])
        c_vec = np.concatenate([np.ones(l_len), [1.18 * float(m_slots)]])
        log_r = np.log(r_vec)
        log_c = np.log(c_vec)

        sink_history: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(self.t_sink):
            lse_r = logsumexp(s_mat, axis=2, keepdims=True)
            p_row = np.exp(s_mat - lse_r)
            r_mat = s_mat - lse_r + log_r[None, :, None]
            lse_c = logsumexp(r_mat, axis=1, keepdims=True)
            p_col = np.exp(r_mat - lse_c)
            s_mat = r_mat - lse_c + log_c[None, None, :]
            sink_history.append((p_row, p_col))

        pi_act = np.exp(s_mat[:, :m_slots, :l_len])  # [B, M, L]
        slot_mass = np.sum(pi_act, axis=2)  # [B, M]

        # C^infty sharpened Stage-1 peak-anchor distribution (prevents bimodal clause midpoint averaging!)
        w_anc = softmax(self.beta_anc * np.log(pi_act + 1e-6), axis=2)  # [B, M, L]

        # Stage 2: Smooth Anchor-Centered Asymmetric ALiBi Local Clause Aggregation
        u1 = np.einsum("bml,blp->bmp", w_anc, v_tok)  # [B, M, P]
        pos = np.arange(l_len, dtype=np.float64)
        t_bar = np.einsum("bml,l->bm", w_anc, pos)  # [B, M]
        diff = t_bar[:, :, None] - pos[None, None, :]  # [B, M, L]

        ksp = self.kappa_sp
        dist_left = softplus(ksp * diff) / ksp
        dist_right = softplus(-ksp * diff) / ksp
        s_left = float(softplus(prm["log_alibi"][0]))
        s_right = float(softplus(prm["log_alibi"][1]))

        q2 = u1 @ prm["W_q2"]
        k2 = h_batch @ prm["W_k2"]
        content2 = np.einsum("bmp,blp->bml", q2, k2) * inv_sqrt_p
        z2 = content2 - s_left * dist_left - s_right * dist_right
        w2 = softmax(z2, axis=2)

        w_eff = 0.45 * w_anc + 0.55 * w2  # [B, M, L] in Delta^{L-1}
        u_slots = np.einsum("bml,blp->bmp", w_eff, v_tok) + 0.22 * prm["Q_slot"][None, :, :]  # [B, M, P]

        # Downstream D=4 Discrete Heads:
        #   - Softmax axes a in {0, 1, 3}: L2-normalized cosine similarity against static keys
        #   - Bernoulli broadcast axis a = 2 (room): unconstrained bilinear dot product so a single
        #     broadcast slot can activate k_rooms >= 2 orthogonal rooms simultaneously without 1/sqrt(k) cap!
        cos_list: List[np.ndarray] = []
        q_norm_list: List[np.ndarray | None] = []
        r_norm_list: List[np.ndarray | None] = []
        for a in range(4):
            proj = u_slots @ prm[f"W_{a}"]  # [B, M, P]
            if a == 2:
                score_2 = np.einsum("bmp,np->bmn", proj, self.world.static_keys[2])  # [B, M, N_2]
                cos_list.append(score_2)
                q_norm_list.append(None)
                r_norm_list.append(None)
            else:
                r_n = np.sqrt(np.sum(proj**2, axis=-1, keepdims=True) + 1e-8)
                q_n = proj / r_n
                cos_a = np.einsum("bmp,np->bmn", q_n, self.world.static_keys[a])  # [B, M, N_a]
                cos_list.append(cos_a)
                q_norm_list.append(q_n)
                r_norm_list.append(r_n)

        log_p0 = log_softmax(self.taus[0] * cos_list[0], axis=-1)
        log_p1 = log_softmax(self.taus[1] * cos_list[1], axis=-1)
        bern_scale = 4.5
        bern_logits = bern_scale * cos_list[2] - prm["theta_bern"][0]
        log_b2 = log_sigmoid(bern_logits)
        log1m_b2 = log1m_sigmoid(bern_logits)
        log_p3 = log_softmax(self.taus[3] * cos_list[3], axis=-1)

        # Downstream R^1 x S^1 Manifold Heads
        y_hat = np.einsum("bmp,p->bm", u_slots, prm["w_lin"]) + prm["b_lin"][0]
        raw_sig = np.einsum("bmp,p->bm", u_slots, prm["w_sig"]) + prm["b_sig"][0]
        sigma_hat = 0.035 + softplus(raw_sig)

        z_raw = np.einsum("bmp,pd->bmd", u_slots, prm["W_circ"]) + prm["b_circ"][None, None, :]
        r_z = np.sqrt(np.sum(z_raw**2, axis=-1, keepdims=True) + 1e-8)
        z_hat = z_raw / r_z  # [B, M, 2]
        raw_kap = np.einsum("bmp,p->bm", u_slots, prm["w_kap"]) + prm["b_kap"][0]
        kappa_hat = 0.5 + softplus(raw_kap)

        # ID-Free Smooth Geometric Occupancy Gate
        tg = self.tau_g
        g_smax = [logsumexp(tg * cos_list[a], axis=-1) / tg for a in range(4)]
        p_smax = [softmax(tg * cos_list[a], axis=-1) for a in range(4)]
        route_conc = np.sum(w_eff**2, axis=-1)  # [B, M]
        g_feat = np.stack([slot_mass, g_smax[0], g_smax[1], g_smax[2], g_smax[3], route_conc], axis=-1)
        occ_logits = np.einsum("bmf,f->bm", g_feat, prm["w_occ"]) + prm["b_occ"][0]
        log_alpha = log_sigmoid(occ_logits)
        log1m_alpha = log1m_sigmoid(occ_logits)
        alpha = sigmoid(occ_logits)

        out = {
            "u_slots": u_slots,
            "w_eff": w_eff,
            "slot_mass": slot_mass,
            "log_p0": log_p0,
            "log_p1": log_p1,
            "log_b2": log_b2,
            "log1m_b2": log1m_b2,
            "b2": sigmoid(bern_logits),
            "log_p3": log_p3,
            "y_hat": y_hat,
            "sigma_hat": sigma_hat,
            "z_hat": z_hat,
            "kappa_hat": kappa_hat,
            "log_alpha": log_alpha,
            "log1m_alpha": log1m_alpha,
            "alpha": alpha,
        }
        cache = {
            "h_batch": h_batch,
            "k1": k1,
            "v_tok": v_tok,
            "sink_history": sink_history,
            "pi_act": pi_act,
            "w_anc": w_anc,
            "u1": u1,
            "diff": diff,
            "dist_left": dist_left,
            "dist_right": dist_right,
            "s_left": s_left,
            "s_right": s_right,
            "q2": q2,
            "k2": k2,
            "w2": w2,
            "w_eff": w_eff,
            "u_slots": u_slots,
            "cos_list": cos_list,
            "q_norm_list": q_norm_list,
            "r_norm_list": r_norm_list,
            "bern_scale": bern_scale,
            "raw_sig": raw_sig,
            "z_raw": z_raw,
            "r_z": r_z,
            "raw_kap": raw_kap,
            "p_smax": p_smax,
            "g_feat": g_feat,
        }
        return out, cache

    @staticmethod
    def sinkhorn_peel_estep(
        out: Dict[str, np.ndarray],
        batch_targets: Dict[str, np.ndarray],
        temp_resp: float = 0.45,
    ) -> np.ndarray:
        """Detached double-stochastic partial-OT Sinkhorn-EM E-step (Zero CPU Hungarian!)."""
        bsz, m_slots, _ = out["log_p0"].shape
        f_max = batch_targets["gt_mask"].shape[1]
        gt_mask = batch_targets["gt_mask"]

        b_idx = np.arange(bsz)[:, None, None]
        m_idx = np.arange(m_slots)[None, :, None]

        lp0 = out["log_p0"][b_idx, m_idx, batch_targets["gt_d0"][:, None, :]]
        lp1 = out["log_p1"][b_idx, m_idx, batch_targets["gt_d1"][:, None, :]]
        lp3 = out["log_p3"][b_idx, m_idx, batch_targets["gt_d3"][:, None, :]]

        gt_rm = batch_targets["gt_room"][:, None, :, :]
        lb2 = out["log_b2"][:, :, None, :]
        l1mb2 = out["log1m_b2"][:, :, None, :]
        lp2 = np.sum(2.5 * gt_rm * lb2 + 0.5 * (1.0 - gt_rm) * l1mb2, axis=-1)

        dy_sq = (out["y_hat"][:, :, None] - batch_targets["gt_y"][:, None, :]) ** 2
        l_lin = -dy_sq / (2.0 * (0.14**2))

        chord = 1.0 - np.sum(out["z_hat"][:, :, None, :] * batch_targets["gt_z"][:, None, :, :], axis=-1)
        l_circ = -6.5 * chord

        aff = (lp0 + lp1 + 0.65 * lp2 + lp3 + l_lin + l_circ) / temp_resp

        q_resp = np.zeros((bsz, m_slots, f_max), dtype=np.float64)
        for b in range(bsz):
            f_act = int(np.sum(gt_mask[b] > 0.5))
            if f_act == 0:
                continue
            mat = np.zeros((m_slots, f_act + 1), dtype=np.float64)
            mat[:, :f_act] = aff[b, :, :f_act]
            mat[:, f_act] = 0.0
            log_r = np.zeros(m_slots, dtype=np.float64)
            c_cap = np.concatenate([np.ones(f_act), [max(float(m_slots - f_act), 1e-4)]])
            log_c = np.log(c_cap)
            for _ in range(12):
                mat = mat - logsumexp(mat, axis=1, keepdims=True) + log_r[:, None]
                mat = mat - logsumexp(mat, axis=0, keepdims=True) + log_c[None, :]
            q_resp[b, :, :f_act] = np.exp(mat[:, :f_act])
        return q_resp

    def loss_and_grads(
        self,
        h_batch: np.ndarray,
        batch_targets: Dict[str, np.ndarray],
        q_resp: np.ndarray,
    ) -> Tuple[float, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Exact analytical loss and full end-to-end gradients (given detached E-step q_resp)."""
        out, cache = self.forward(h_batch)
        prm = self.params
        bsz, m_slots, p_dim = out["u_slots"].shape
        l_len = self.l_len
        inv_bsz = 1.0 / float(bsz)
        inv_sqrt_p = 1.0 / math.sqrt(p_dim)

        q_mask = q_resp * batch_targets["gt_mask"][:, None, :]
        q_occ = np.clip(np.sum(q_mask, axis=2), 0.0, 1.0)

        b_idx = np.arange(bsz)[:, None, None]
        m_idx = np.arange(m_slots)[None, :, None]
        d0_t = batch_targets["gt_d0"][:, None, :]
        d1_t = batch_targets["gt_d1"][:, None, :]
        d3_t = batch_targets["gt_d3"][:, None, :]
        rm_t = batch_targets["gt_room"]
        y_t = batch_targets["gt_y"]
        z_t = batch_targets["gt_z"]

        # 1. Discrete losses (with positive class balance pos_w = 2.8 on Bernoulli broadcast rooms)
        loss_d0 = -np.sum(q_mask * out["log_p0"][b_idx, m_idx, d0_t])
        loss_d1 = -np.sum(q_mask * out["log_p1"][b_idx, m_idx, d1_t])
        loss_d3 = -np.sum(q_mask * out["log_p3"][b_idx, m_idx, d3_t])

        pos_w_bern = 2.8
        neg_w_bern = 0.45
        w_rm_pos = np.einsum("bmf,bfn->bmn", q_mask, rm_t)
        w_rm_neg = np.einsum("bmf,bfn->bmn", q_mask, 1.0 - rm_t)
        loss_d2 = -np.sum(pos_w_bern * w_rm_pos * out["log_b2"] + neg_w_bern * w_rm_neg * out["log1m_b2"])

        # 2. Continuous R^1 x S^1 manifold losses
        diff_y = out["y_hat"][:, :, None] - y_t[:, None, :]
        sig = out["sigma_hat"]
        loss_lin = np.sum(q_mask * (0.5 * (diff_y**2) / ((sig[:, :, None]) ** 2) + np.log(sig[:, :, None])))

        chord = 1.0 - np.sum(out["z_hat"][:, :, None, :] * z_t[:, None, :, :], axis=-1)
        kap = out["kappa_hat"]
        r_z_sq = np.squeeze(cache["r_z"], axis=-1)
        loss_circ = np.sum(q_mask * (kap[:, :, None] * chord - 0.5 * np.log(kap[:, :, None]))) + 0.02 * np.sum(
            (r_z_sq - 1.0) ** 2
        )

        # 3. Occupancy gate loss (realistic moderate idle weight allows natural secondary clone wake-ups)
        idle_w = 0.24
        loss_occ = -np.sum(q_occ * out["log_alpha"] + idle_w * (1.0 - q_occ) * out["log1m_alpha"])

        total_loss = float((loss_d0 + loss_d1 + loss_d2 + loss_d3 + loss_lin + loss_circ + loss_occ) * inv_bsz)

        # ==================== Backward Pass ====================
        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in prm.items()}
        du_slots = np.zeros_like(out["u_slots"])
        dw_eff = np.zeros_like(out["w_eff"])
        dslot_mass = np.zeros_like(out["slot_mass"])

        sig_occ = out["alpha"]
        docc_logits = (-q_occ * (1.0 - sig_occ) + idle_w * (1.0 - q_occ) * sig_occ) * inv_bsz
        grads["w_occ"] = np.einsum("bm,bmf->f", docc_logits, cache["g_feat"])
        grads["b_occ"] = np.array([np.sum(docc_logits)])
        dg_feat = np.einsum("bm,f->bmf", docc_logits, prm["w_occ"])

        dslot_mass += dg_feat[:, :, 0]
        dw_eff += 2.0 * dg_feat[:, :, 5][:, :, None] * out["w_eff"]
        dcos_list = [dg_feat[:, :, 1 + a][:, :, None] * cache["p_smax"][a] for a in range(4)]

        for a, gt_da, lp_key in ((0, batch_targets["gt_d0"], "log_p0"), (1, batch_targets["gt_d1"], "log_p1"), (3, batch_targets["gt_d3"], "log_p3")):
            n_a = self.world.catalog_sizes[a]
            target_cnt = np.zeros((bsz, m_slots, n_a), dtype=np.float64)
            for f_i in range(gt_da.shape[1]):
                np.add.at(
                    target_cnt,
                    (np.arange(bsz)[:, None], np.arange(m_slots)[None, :], gt_da[:, f_i][:, None]),
                    q_mask[:, :, f_i],
                )
            p_a = np.exp(out[lp_key])
            q_sum = np.sum(q_mask, axis=2, keepdims=True)
            ds_a = (q_sum * p_a - target_cnt) * inv_bsz
            dcos_list[a] += self.taus[a] * ds_a

        b2 = out["b2"]
        bern_scale = cache["bern_scale"]
        dbern_logits = (-pos_w_bern * w_rm_pos * (1.0 - b2) + neg_w_bern * w_rm_neg * b2) * inv_bsz
        dcos_list[2] += bern_scale * dbern_logits
        grads["theta_bern"] = np.array([-np.sum(dbern_logits)])

        for a in range(4):
            dq = dcos_list[a] @ self.world.static_keys[a]  # [B, M, P]
            if a == 2:
                dproj = dq
            else:
                q_n = cache["q_norm_list"][a]
                r_n = cache["r_norm_list"][a]
                assert q_n is not None and r_n is not None
                dproj = (dq - q_n * np.sum(dq * q_n, axis=-1, keepdims=True)) / r_n
            u_flat = out["u_slots"].reshape(-1, p_dim)
            dp_flat = dproj.reshape(-1, p_dim)
            grads[f"W_{a}"] = u_flat.T @ dp_flat
            du_slots += dproj @ prm[f"W_{a}"].T

        dy_hat = np.sum(q_mask * diff_y / ((sig[:, :, None]) ** 2), axis=2) * inv_bsz
        dsig = np.sum(q_mask * (-(diff_y**2) / ((sig[:, :, None]) ** 3) + 1.0 / sig[:, :, None]), axis=2) * inv_bsz
        draw_sig = dsig * sigmoid(cache["raw_sig"])

        grads["w_lin"] = np.einsum("bm,bmp->p", dy_hat, out["u_slots"])
        grads["b_lin"] = np.array([np.sum(dy_hat)])
        du_slots += np.einsum("bm,p->bmp", dy_hat, prm["w_lin"])

        grads["w_sig"] = np.einsum("bm,bmp->p", draw_sig, out["u_slots"])
        grads["b_sig"] = np.array([np.sum(draw_sig)])
        du_slots += np.einsum("bm,p->bmp", draw_sig, prm["w_sig"])

        dkap = np.sum(q_mask * (chord - 0.5 / kap[:, :, None]), axis=2) * inv_bsz
        draw_kap = dkap * sigmoid(cache["raw_kap"])
        grads["w_kap"] = np.einsum("bm,bmp->p", draw_kap, out["u_slots"])
        grads["b_kap"] = np.array([np.sum(draw_kap)])
        du_slots += np.einsum("bm,p->bmp", draw_kap, prm["w_kap"])

        dz_hat = -np.einsum("bmf,bm,bfd->bmd", q_mask, kap, z_t) * inv_bsz
        z_hat = out["z_hat"]
        r_z = cache["r_z"]
        dz_raw = (dz_hat - z_hat * np.sum(dz_hat * z_hat, axis=-1, keepdims=True)) / r_z
        dz_raw += (0.04 * (r_z - 1.0) * z_hat) * inv_bsz
        grads["W_circ"] = np.einsum("bmp,bmd->pd", out["u_slots"], dz_raw)
        grads["b_circ"] = np.sum(dz_raw, axis=(0, 1))
        du_slots += np.einsum("bmd,pd->bmp", dz_raw, prm["W_circ"])

        # ==================== Upstream Router Backward ====================
        v_tok = cache["v_tok"]
        dw_eff += np.einsum("bmp,blp->bml", du_slots, v_tok)
        dv_tok = np.einsum("bml,bmp->blp", cache["w_eff"], du_slots)

        dw_anc = 0.45 * dw_eff
        dw2 = 0.55 * dw_eff

        w2 = cache["w2"]
        dz2 = w2 * (dw2 - np.sum(dw2 * w2, axis=2, keepdims=True))

        dq2 = np.einsum("bml,blp->bmp", dz2, cache["k2"]) * inv_sqrt_p
        dk2 = np.einsum("bml,bmp->blp", dz2, cache["q2"]) * inv_sqrt_p
        grads["W_q2"] = np.einsum("bmp,bmq->pq", cache["u1"], dq2)
        du1 = dq2 @ prm["W_q2"].T
        grads["W_k2"] = np.einsum("blp,blq->pq", h_batch, dk2)

        ds_left = -np.sum(dz2 * cache["dist_left"])
        ds_right = -np.sum(dz2 * cache["dist_right"])
        grads["log_alibi"] = np.array(
            [
                ds_left * float(sigmoid(prm["log_alibi"][0])),
                ds_right * float(sigmoid(prm["log_alibi"][1])),
            ]
        )

        ksp = self.kappa_sp
        ddiff = dz2 * (
            -cache["s_left"] * sigmoid(ksp * cache["diff"])
            + cache["s_right"] * sigmoid(-ksp * cache["diff"])
        )
        dt_bar = np.sum(ddiff, axis=2)
        pos = np.arange(l_len, dtype=np.float64)
        dw_anc += dt_bar[:, :, None] * pos[None, None, :]

        dw_anc += np.einsum("bmp,blp->bml", du1, v_tok)
        dv_tok += np.einsum("bml,bmp->blp", cache["w_anc"], du1)

        # Backprop through w_anc = softmax(beta_anc * log(pi_act + 1e-6)) and slot_mass
        w_anc = cache["w_anc"]
        dlog_anc = w_anc * (dw_anc - np.sum(dw_anc * w_anc, axis=2, keepdims=True))
        dpi_act = self.beta_anc * dlog_anc / (cache["pi_act"] + 1e-6) + dslot_mass[:, :, None]

        gs = np.zeros((bsz, m_slots + 1, l_len + 1), dtype=np.float64)
        gs[:, :m_slots, :l_len] = dpi_act * cache["pi_act"]

        for p_row, p_col in reversed(cache["sink_history"]):
            gr = gs - p_col * np.sum(gs, axis=1, keepdims=True)
            gs = gr - p_row * np.sum(gr, axis=2, keepdims=True)

        dscores1 = gs[:, :m_slots, :l_len]
        grads["dust_col"] = np.sum(gs[:, :m_slots, l_len], axis=0)
        grads["dust_row"] = np.sum(gs[:, m_slots, :l_len], axis=0)

        grads["Q_slot"] = (
            np.einsum("bml,blp->mp", dscores1, cache["k1"]) * self.sink_scale
            + 0.22 * np.sum(du_slots, axis=0)
        )
        dk1 = np.einsum("bml,mp->blp", dscores1, prm["Q_slot"]) * self.sink_scale
        grads["W_k1"] = np.einsum("blp,blq->pq", h_batch, dk1)
        grads["W_v"] = np.einsum("blp,blq->pq", h_batch, dv_tok)

        return total_loss, grads, out

    def adam_step(self, grads: Dict[str, np.ndarray], lr: float = 3e-3) -> None:
        self.step_count += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1 = 1.0 - (b1**self.step_count)
        c2 = 1.0 - (b2**self.step_count)
        for k, p in self.params.items():
            g = np.clip(grads[k], -5.0, 5.0)
            self.m_adam[k] = b1 * self.m_adam[k] + (1.0 - b1) * g
            self.v_adam[k] = b2 * self.v_adam[k] + (1.0 - b2) * (g * g)
            m_hat = self.m_adam[k] / c1
            v_hat = self.v_adam[k] / c2
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ==============================================================================
# Decoders for P1_exp3: Legacy-2Axis, Full-Discrete-Mutex, Phase-0, Phase-1 v2
# ==============================================================================


def pack_batch(episodes: List[Dict[str, Any]], n2: int = 10, f_max: int = 3) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    bsz = len(episodes)
    h_batch = np.stack([ep["h_suf"] for ep in episodes], axis=0)
    gt_mask = np.zeros((bsz, f_max), dtype=np.float64)
    gt_d0 = np.zeros((bsz, f_max), dtype=np.int64)
    gt_d1 = np.zeros((bsz, f_max), dtype=np.int64)
    gt_d3 = np.zeros((bsz, f_max), dtype=np.int64)
    gt_room = np.zeros((bsz, f_max, n2), dtype=np.float64)
    gt_y = np.zeros((bsz, f_max), dtype=np.float64)
    gt_z = np.zeros((bsz, f_max, 2), dtype=np.float64)

    for b, ep in enumerate(episodes):
        for f, cl in enumerate(ep["clauses"][:f_max]):
            gt_mask[b, f] = 1.0
            gt_d0[b, f] = int(cl["d0"])
            gt_d1[b, f] = int(cl["d1"])
            gt_d3[b, f] = int(cl["d3"])
            for r_i in cl["rooms"]:
                gt_room[b, f, int(r_i)] = 1.0
            gt_y[b, f] = float(cl["y"])
            th = float(cl["theta"])
            gt_z[b, f, 0] = math.cos(th)
            gt_z[b, f, 1] = math.sin(th)

    return h_batch, {
        "gt_mask": gt_mask,
        "gt_d0": gt_d0,
        "gt_d1": gt_d1,
        "gt_d3": gt_d3,
        "gt_room": gt_room,
        "gt_y": gt_y,
        "gt_z": gt_z,
    }


def decode_single_episode(
    out_single: Dict[str, np.ndarray],
    mode: str,
    np_cal: Dict[str, float],
    tau: float = 0.50,
) -> List[Tuple[Tuple[int, int, int, int], float, float]]:
    """Zero-dense-grid decoders operating strictly in O(M*(sum N_a + C) + M^2*(D+C+L))."""
    m_slots = out_single["log_p0"].shape[0]
    n2 = out_single["log_b2"].shape[1]

    d0_star = np.argmax(out_single["log_p0"], axis=-1)
    d1_star = np.argmax(out_single["log_p1"], axis=-1)
    d3_star = np.argmax(out_single["log_p3"], axis=-1)
    lp_soft = (
        out_single["log_p0"][np.arange(m_slots), d0_star]
        + out_single["log_p1"][np.arange(m_slots), d1_star]
        + out_single["log_p3"][np.arange(m_slots), d3_star]
    )
    log_pi_rooms = out_single["log_alpha"][:, None] + lp_soft[:, None] + out_single["log_b2"]
    pi_rooms = np.exp(np.clip(log_pi_rooms, -40.0, 0.0))
    peak_pi = np.max(pi_rooms, axis=-1)

    y_hat = out_single["y_hat"]
    sig_hat = out_single["sigma_hat"]
    z_hat = out_single["z_hat"]
    th_hat = np.arctan2(z_hat[:, 1], z_hat[:, 0])
    th_mod2pi = np.mod(th_hat, 2.0 * math.pi)
    kap_hat = out_single["kappa_hat"]
    w_eff = out_single["w_eff"]

    order = np.argsort(-peak_pi)
    active_slots = [int(m) for m in order if peak_pi[int(m)] >= 0.16 * tau]
    if not active_slots:
        return []

    if mode == "legacy_woguard_2axis":
        locked_vk: Dict[int, Tuple[int, int]] = {}
        for m in active_slots:
            if peak_pi[m] >= 0.35 * tau:
                locked_vk[m] = (int(d0_star[m]), int(d1_star[m]))
        vks = sorted(set((int(d0_star[m]), int(d1_star[m])) for m in active_slots))
        preds: List[Tuple[Tuple[int, int, int, int], float, float]] = []
        for vk in vks:
            compat = [m for m in active_slots if locked_vk.get(m, vk) == vk]
            # 1.0 Write-Once Guard scans all candidate modes & rooms within the unlocked slice of shared (skill, device)
            for d3_c in range(out_single["log_p3"].shape[1]):
                for r_i in range(n2):
                    lps = [
                        float(
                            out_single["log_alpha"][m]
                            + out_single["log_p0"][m, vk[0]]
                            + out_single["log_p1"][m, vk[1]]
                            + out_single["log_b2"][m, r_i]
                            + out_single["log_p3"][m, d3_c]
                        )
                        for m in compat
                    ]
                    log_1mp = float(np.sum(log1mexp_maechler(-np.asarray(lps))))
                    p_nor = 1.0 - math.exp(log_1mp)
                    if p_nor >= tau:
                        ws = np.exp(np.asarray(lps)) + 1e-12
                        ws /= np.sum(ws)
                        y_out = float(np.sum(ws * y_hat[compat]))
                        th_eu = float(np.sum(ws * th_mod2pi[compat]))
                        preds.append(((vk[0], vk[1], r_i, d3_c), y_out, float(wrap_angle(th_eu))))
        return preds

    if mode == "full_discrete_mutex":
        by_soft: Dict[Tuple[int, int, int], List[int]] = {}
        for m in active_slots:
            sk = (int(d0_star[m]), int(d1_star[m]), int(d3_star[m]))
            by_soft.setdefault(sk, []).append(m)
        preds = []
        for sk, ms in by_soft.items():
            for r_i in range(n2):
                lps = np.asarray([log_pi_rooms[m, r_i] for m in ms])
                p_nor = 1.0 - math.exp(float(np.sum(log1mexp_maechler(-lps))))
                if p_nor >= tau:
                    ws = (pi_rooms[ms, r_i] * kap_hat[ms]) + 1e-12
                    ws /= np.sum(ws)
                    y_w = (pi_rooms[ms, r_i] / (sig_hat[ms] ** 2)) + 1e-12
                    y_w /= np.sum(y_w)
                    y_out = float(np.sum(y_w * y_hat[ms]))
                    r_vec = np.sum(ws[:, None] * z_hat[ms], axis=0)
                    th_out = math.atan2(float(r_vec[1]), float(r_vec[0]))
                    preds.append(((sk[0], sk[1], r_i, sk[2]), y_out, th_out))
        return preds

    if mode == "phase0_psguard_tight_euclid":
        rho_y_p0 = 1.05 * np_cal["eps_lin"]
        rho_th_p0 = 1.05 * np_cal["eps_circ"]
    elif mode == "phase0_psguard_wide_euclid":
        rho_y_p0 = 2.60 * np_cal["eps_lin"]
        rho_th_p0 = 2.60 * np_cal["eps_circ"]
    elif mode in ("phase1_psguard_v2_geodesic_np", "phase1_psguard_v2_heuristic_bscale"):
        rho_y_p0 = np_cal["rho_y_p0"]
        rho_th_p0 = np_cal["rho_th_p0"]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    rho_eff_y = np_cal["rho_eff_y"]
    rho_eff_th = np_cal["rho_eff_th"]
    alpha0, beta0 = np_cal["alpha0"], np_cal["beta0"]
    alpha1, beta1 = np_cal["alpha1"], np_cal["beta1"]
    eta_np = np_cal["eta_np"]
    rho_th_v2 = min(np_cal["rho_th_kernel"], 0.45 * math.pi)
    gamma_th_v2 = 1.0 - math.cos(rho_th_v2)

    anchors: List[Dict[str, Any]] = []
    for m in active_slots:
        sk = (int(d0_star[m]), int(d1_star[m]), int(d3_star[m]))
        b_supp = set(int(i) for i in range(n2) if out_single["b2"][m, i] >= 0.30)
        if not b_supp:
            b_supp = {int(np.argmax(out_single["b2"][m]))}

        best_idx = -1
        best_score = 1e18
        for idx_a, anc in enumerate(anchors):
            if anc["sk"] != sk:
                continue
            if not (b_supp & anc["b_supp"]):
                continue
            if mode in ("phase0_psguard_tight_euclid", "phase0_psguard_wide_euclid"):
                dy_n = abs(float(y_hat[m]) - anc["y_anc"]) / rho_y_p0
                dth_n = abs(float(th_mod2pi[m]) - anc["th_eu_anc"]) / rho_th_p0
                dist_n = max(dy_n, dth_n)
                if dist_n <= 1.0 and dist_n < best_score:
                    best_score = dist_n
                    best_idx = idx_a
            elif mode in ("phase1_psguard_v2_geodesic_np", "phase1_psguard_v2_heuristic_bscale"):
                pioneer = anc["pioneer"]
                b_ov = bhattacharyya_simplex(w_eff[m], w_eff[pioneer])
                dy = float(y_hat[m]) - anc["y_anc"]
                dth_geo = float(circ_dist(th_hat[m], anc["th_anc"]))
                quad = 0.5 * ((dy / rho_eff_y) ** 2 + (dth_geo / rho_eff_th) ** 2)
                r2_np = eta_np + (alpha0 - alpha1) * np.log(b_ov) - (beta1 - beta0) * np.log(1.0 - b_ov)
                if quad <= r2_np and dth_geo < 0.48 * math.pi and quad < best_score:
                    best_score = quad
                    best_idx = idx_a
            else:
                raise ValueError(f"Unknown mode: {mode}")

        if best_idx >= 0:
            anchors[best_idx]["slots"].append(m)
            anchors[best_idx]["b_supp"] |= b_supp
        elif peak_pi[m] >= 0.25 * tau:
            anchors.append(
                {
                    "sk": sk,
                    "pioneer": m,
                    "y_anc": float(y_hat[m]),
                    "th_anc": float(th_hat[m]),
                    "th_eu_anc": float(th_mod2pi[m]),
                    "z_anc": z_hat[m].copy(),
                    "slots": [m],
                    "b_supp": set(b_supp),
                }
            )

    preds = []
    for anc in anchors:
        sk = anc["sk"]
        ms = anc["slots"]
        for r_i in range(n2):
            if mode in ("phase0_psguard_tight_euclid", "phase0_psguard_wide_euclid"):
                log_ks = np.asarray(
                    [
                        -0.5
                        * (
                            ((float(y_hat[m]) - anc["y_anc"]) / rho_y_p0) ** 2
                            + ((float(th_mod2pi[m]) - anc["th_eu_anc"]) / rho_th_p0) ** 2
                        )
                        for m in ms
                    ],
                    dtype=np.float64,
                )
            elif mode == "phase1_psguard_v2_geodesic_np":
                # Strict Theorem Eq. (8.4) + Section 4.2 kernel (scale === 1.0, calibrated rho_y_p0 & gamma_th_v2)
                log_ks_list = []
                for m in ms:
                    log_k_lin = -0.5 * ((float(y_hat[m]) - anc["y_anc"]) / rho_y_p0) ** 2
                    chord_m = max(0.0, 1.0 - float(np.dot(z_hat[m], anc["z_anc"])))
                    log_k_vm = -chord_m / gamma_th_v2
                    log_ks_list.append(log_k_lin + log_k_vm)
                log_ks = np.asarray(log_ks_list, dtype=np.float64)
            elif mode == "phase1_psguard_v2_heuristic_bscale":
                # Explicit heuristic ablation arm: widens kernel bandwidth by (1 + 3*B) on high routing overlap
                log_ks_list = []
                for m in ms:
                    b_ov = bhattacharyya_simplex(w_eff[m], w_eff[anc["pioneer"]])
                    h_widen = 1.0 + 3.0 * b_ov
                    log_k_lin = -0.5 * ((float(y_hat[m]) - anc["y_anc"]) / (rho_y_p0 * h_widen)) ** 2
                    chord_m = max(0.0, 1.0 - float(np.dot(z_hat[m], anc["z_anc"])))
                    log_k_vm = -chord_m / (gamma_th_v2 * h_widen)
                    log_ks_list.append(log_k_lin + log_k_vm)
                log_ks = np.asarray(log_ks_list, dtype=np.float64)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            log_eff_pi = np.asarray([float(log_pi_rooms[m, r_i]) for m in ms], dtype=np.float64) + log_ks
            log_1mp = float(np.sum(log1mexp_maechler(-log_eff_pi)))
            p_compat = 1.0 - math.exp(log_1mp)
            eff_pi = np.exp(np.clip(log_eff_pi, -40.0, 0.0))
            if p_compat >= tau:
                w_lin = (eff_pi / (sig_hat[ms] ** 2)) + 1e-12
                w_lin /= np.sum(w_lin)
                y_out = float(np.sum(w_lin * y_hat[ms]))

                if mode in ("phase0_psguard_tight_euclid", "phase0_psguard_wide_euclid"):
                    th_eu = float(np.sum(w_lin * th_mod2pi[ms]))
                    th_out = float(wrap_angle(th_eu))
                else:
                    w_circ = (eff_pi * kap_hat[ms]) + 1e-12
                    w_circ /= np.sum(w_circ)
                    r_bar = np.sum(w_circ[:, None] * z_hat[ms], axis=0)
                    th_out = math.atan2(float(r_bar[1]), float(r_bar[0]))
                preds.append(((sk[0], sk[1], r_i, sk[2]), y_out, th_out))
    return preds


def evaluate_episode_predictions(
    preds: List[Tuple[Tuple[int, int, int, int], float, float]],
    gts: List[Tuple[Tuple[int, int, int, int], float, float]],
    eps_lin: float,
    eps_circ: float,
) -> Tuple[bool, int]:
    """Exact Hybrid-EM on D=4 x (R^1 x S^1) plus clone false-positive count."""
    matched_gt = set()
    clone_fps = 0
    for d_p, y_p, th_p in preds:
        hit_any = False
        hit_unmatched = -1
        for idx_g, (d_g, y_g, th_g) in enumerate(gts):
            if d_p == d_g and abs(y_p - y_g) <= eps_lin and float(circ_dist(th_p, th_g)) <= eps_circ:
                hit_any = True
                if idx_g not in matched_gt:
                    hit_unmatched = idx_g
                    break
        if hit_unmatched >= 0:
            matched_gt.add(hit_unmatched)
        elif hit_any:
            clone_fps += 1

    exact_em = (len(preds) == len(gts)) and (len(matched_gt) == len(gts))
    return exact_em, clone_fps


def calibrate_np_parameters(
    model: EndToEndRouterAndManifoldSAHR,
    world: StaticManifoldWorld4D,
    rng: np.random.Generator,
) -> Dict[str, float]:
    """Fit Beta(alpha0, beta0), Beta(alpha1, beta1), and residual variances strictly on calibration data."""
    regimes_clone = ["single_call", "case_a_swapped_twins", "star_broadcast"]
    regimes_dual = ["case_b_same_target_multi", "case_b_micro_and_midnight_wrap"]

    b_h0, dy_h0, dth_h0 = [], [], []
    for _ in range(180):
        reg = regimes_clone[int(rng.integers(0, len(regimes_clone)))]
        ep = world.sample_episode(reg, rng)
        out, _ = model.forward(ep["h_suf"][None, :, :])
        out_s = {k: v[0] for k, v in out.items()}
        d0_s = np.argmax(out_s["log_p0"], axis=-1)
        d1_s = np.argmax(out_s["log_p1"], axis=-1)
        d3_s = np.argmax(out_s["log_p3"], axis=-1)
        act = [m for m in range(model.m_slots) if float(out_s["alpha"][m]) >= 0.08]
        for i in range(len(act)):
            for j in range(i + 1, len(act)):
                m1, m2 = act[i], act[j]
                if (d0_s[m1], d1_s[m1], d3_s[m1]) == (d0_s[m2], d1_s[m2], d3_s[m2]):
                    b_rm1 = set(np.where(out_s["b2"][m1] >= 0.25)[0].tolist())
                    b_rm2 = set(np.where(out_s["b2"][m2] >= 0.25)[0].tolist())
                    if b_rm1 & b_rm2:
                        b_h0.append(bhattacharyya_simplex(out_s["w_eff"][m1], out_s["w_eff"][m2]))
                        dy_h0.append(float(out_s["y_hat"][m1] - out_s["y_hat"][m2]))
                        th1 = math.atan2(float(out_s["z_hat"][m1, 1]), float(out_s["z_hat"][m1, 0]))
                        th2 = math.atan2(float(out_s["z_hat"][m2, 1]), float(out_s["z_hat"][m2, 0]))
                        dth_h0.append(float(wrap_angle(th1 - th2)))

    b_h1, dy_h1, dth_h1 = [], [], []
    for _ in range(180):
        reg = regimes_dual[int(rng.integers(0, len(regimes_dual)))]
        ep = world.sample_episode(reg, rng)
        out, _ = model.forward(ep["h_suf"][None, :, :])
        out_s = {k: v[0] for k, v in out.items()}
        ths_all = np.arctan2(out_s["z_hat"][:, 1], out_s["z_hat"][:, 0])
        cl0, cl1 = ep["clauses"][0], ep["clauses"][1]
        err0 = (out_s["y_hat"] - float(cl0["y"])) ** 2 + circ_dist(ths_all, float(cl0["theta"])) ** 2 - 0.2 * out_s["alpha"]
        m1 = int(np.argmin(err0))
        err1 = (out_s["y_hat"] - float(cl1["y"])) ** 2 + circ_dist(ths_all, float(cl1["theta"])) ** 2 - 0.2 * out_s["alpha"]
        err1[m1] = 1e9
        m2 = int(np.argmin(err1))
        b_h1.append(bhattacharyya_simplex(out_s["w_eff"][m1], out_s["w_eff"][m2]))
        dy_h1.append(float(out_s["y_hat"][m1] - out_s["y_hat"][m2]))
        dth_h1.append(float(wrap_angle(float(ths_all[m1]) - float(ths_all[m2]))))

    def fit_beta_mom(vals: List[float], default_ab: Tuple[float, float]) -> Tuple[float, float]:
        if len(vals) < 8:
            return default_ab
        arr = np.clip(np.asarray(vals, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        mu = float(np.mean(arr))
        var = max(float(np.var(arr)), 1e-4)
        common = max(mu * (1.0 - mu) / var - 1.0, 2.0)
        a = float(np.clip(mu * common, 0.5, 25.0))
        b = float(np.clip((1.0 - mu) * common, 0.5, 25.0))
        return a, b

    a0, b0 = fit_beta_mom(b_h0, (6.5, 2.0))
    a1, b1 = fit_beta_mom(b_h1, (1.2, 8.5))
    if a0 <= a1 + 0.5:
        a0 = a1 + 2.5
    if b1 <= b0 + 0.5:
        b1 = b0 + 2.5

    var_dy0 = max(float(np.mean(np.square(dy_h0))) if len(dy_h0) >= 5 else 2.0 * (0.055**2), 2.0 * (0.035**2))
    var_dth0 = max(float(np.mean(np.square(dth_h0))) if len(dth_h0) >= 5 else 2.0 * (0.075**2), 2.0 * (0.045**2))
    tau_y_sq = max(float(np.mean(np.square(dy_h1))) - var_dy0, 0.14**2)
    tau_th_sq = max(float(np.mean(np.square(dth_h1))) - var_dth0, 0.30**2)

    rho_eff_y = math.sqrt(var_dy0 * (var_dy0 + tau_y_sq) / tau_y_sq)
    rho_eff_th = math.sqrt(var_dth0 * (var_dth0 + tau_th_sq) / tau_th_sq)

    log_beta_ratio = float(special.betaln(a0, b0) - special.betaln(a1, b1))
    eta_np = 0.5 * (math.log(1.0 + tau_y_sq / var_dy0) + math.log(1.0 + tau_th_sq / var_dth0)) - log_beta_ratio

    # Calibrate kernel bandwidths strictly from held-out H0 clone residual quantiles (98% coverage,
    # capped strictly below pi/2 on S^1 per Theorem 5.3)
    rho_y_cal = (
        float(np.clip(np.quantile(np.abs(dy_h0), 0.98), world.eps_lin, 2.5 * world.eps_lin))
        if len(dy_h0) >= 8
        else 1.5 * world.eps_lin
    )
    rho_th_cal = (
        float(np.clip(np.quantile(np.abs(dth_h0), 0.98), world.eps_circ, 0.45 * math.pi))
        if len(dth_h0) >= 8
        else min(2.0 * world.eps_circ, 0.45 * math.pi)
    )

    return {
        "alpha0": a0,
        "beta0": b0,
        "alpha1": a1,
        "beta1": b1,
        "mean_b_h0": float(np.mean(b_h0)) if b_h0 else 0.72,
        "mean_b_h1": float(np.mean(b_h1)) if b_h1 else 0.12,
        "rho_eff_y": rho_eff_y,
        "rho_eff_th": rho_eff_th,
        "eta_np": eta_np,
        "eps_lin": world.eps_lin,
        "eps_circ": world.eps_circ,
        "rho_y_p0": rho_y_cal,
        "rho_th_p0": rho_th_cal,
        "rho_th_kernel": rho_th_cal,
    }


def run_p1_exp0_symbolic_and_grad_check(world: StaticManifoldWorld4D) -> Dict[str, Any]:
    """Dual SymPy/SciPy proof verification + central finite-difference gradient check."""
    x_sym, d_sym = sp.symbols("x delta", real=True)
    sig_sym = sp.Symbol("sigma", positive=True)

    p0_sym = (1 / sp.sqrt(4 * sp.pi * sig_sym**2)) * sp.exp(-(x_sym**2) / (4 * sig_sym**2))
    p1_sym = (1 / sp.sqrt(4 * sp.pi * sig_sym**2)) * sp.exp(-((x_sym - d_sym) ** 2) / (4 * sig_sym**2))
    bc_gauss_sym = sp.simplify(sp.integrate(sp.sqrt(p0_sym * p1_sym), (x_sym, -sp.oo, sp.oo)))
    db_gauss_sym = sp.simplify(-sp.log(bc_gauss_sym) - (d_sym**2) / (16 * sig_sym**2))
    assert db_gauss_sym == 0, f"SymPy Bhattacharyya mismatch: {db_gauss_sym}"

    s_q = sp.Rational(1, 4)
    ch_q_sym = sp.simplify(
        -sp.log(sp.integrate((p0_sym ** (1 - s_q)) * (p1_sym**s_q), (x_sym, -sp.oo, sp.oo)))
        - s_q * (1 - s_q) * (d_sym**2) / (4 * sig_sym**2)
    )
    assert ch_q_sym == 0, f"SymPy s=1/4 Chernoff mismatch: {ch_q_sym}"

    # SymPy symbolic verification of Theorem 4.1(2) prior-marginalized LLR -> Eq. (7.1)
    tau_sym = sp.Symbol("tau_Delta", positive=True)
    b_sym, a0_s, b0_s, a1_s, b1_s, b0_c, b1_c = sp.symbols("B a0 b0 a1 b1 B0 B1", positive=True)
    gam_sym = sp.Symbol("gamma_NP", real=True)
    prior_d = (1 / sp.sqrt(2 * sp.pi * tau_sym**2)) * sp.exp(-(d_sym**2) / (2 * tau_sym**2))
    p1_pm = sp.Rational(1, 2) * (
        (1 / sp.sqrt(4 * sp.pi * sig_sym**2)) * sp.exp(-((x_sym - d_sym) ** 2) / (4 * sig_sym**2))
        + (1 / sp.sqrt(4 * sp.pi * sig_sym**2)) * sp.exp(-((x_sym + d_sym) ** 2) / (4 * sig_sym**2))
    )
    p1_marg_sym = sp.simplify(sp.integrate(prior_d * p1_pm, (d_sym, -sp.oo, sp.oo)))
    lr_beta_sym = (b0_c / b1_c) * (b_sym ** (a1_s - a0_s)) * ((1 - b_sym) ** (b1_s - b0_s))
    llr_marg_minus_gam = sp.expand_log(sp.log((p1_marg_sym / p0_sym) * lr_beta_sym), force=True) - gam_sym
    rho_eff_sq_sym = 2 * (sig_sym**2) * (2 * (sig_sym**2) + tau_sym**2) / (tau_sym**2)
    eta_np_sym = gam_sym + sp.Rational(1, 2) * sp.log(1 + (tau_sym**2) / (2 * (sig_sym**2))) - sp.log(b0_c / b1_c)
    r2_np_sym = eta_np_sym + (a0_s - a1_s) * sp.log(b_sym) - (b1_s - b0_s) * sp.log(1 - b_sym)
    eq71_res = sp.simplify(llr_marg_minus_gam - ((x_sym**2) / (2 * rho_eff_sq_sym) - r2_np_sym))
    assert eq71_res == 0, f"SymPy Theorem 4.1(2) Eq. (7.1) mismatch: {eq71_res}"

    # SymPy symbolic Taylor series verification of Theorem 5.3(3) O(rho_theta^3) discrepancy coefficient
    eps_s = sp.Symbol("eps_th", real=True)
    w1_s, w2_s, u1_s, u2_s, u3_s = sp.symbols("w1 w2 u1 u2 u3", real=True)
    ws_s = [w1_s, w2_s, 1 - w1_s - w2_s]
    us_s = [u1_s, u2_s, u3_s]
    s_bar_s = sum(w_i * sp.sin(eps_s * u_i) for w_i, u_i in zip(ws_s, us_s))
    c_bar_s = sum(w_i * sp.cos(eps_s * u_i) for w_i, u_i in zip(ws_s, us_s))
    u_bar_s = sum(w_i * u_i for w_i, u_i in zip(ws_s, us_s))
    frechet_series = sp.series(sp.atan(s_bar_s / c_bar_s) - eps_s * u_bar_s, eps_s, 0, 5).removeO()
    frechet_poly = sp.Poly(sp.expand(frechet_series), eps_s)
    assert frechet_poly.nth(0) == 0 and frechet_poly.nth(1) == 0 and frechet_poly.nth(2) == 0 and frechet_poly.nth(4) == 0
    u2_mom_s = sum(w_i * (u_i**2) for w_i, u_i in zip(ws_s, us_s))
    u3_mom_s = sum(w_i * (u_i**3) for w_i, u_i in zip(ws_s, us_s))
    expected_c3_s = sp.Rational(1, 6) * (3 * u_bar_s * u2_mom_s - 2 * (u_bar_s**3) - u3_mom_s)
    c3_res = sp.simplify(frechet_poly.nth(3) - expected_c3_s)
    assert c3_res == 0, f"SymPy Theorem 5.3(3) cubic coefficient mismatch: {c3_res}"

    a0, b0, a1, b1 = 8.5, 1.8, 1.4, 9.0
    max_quad_err = 0.0
    for s_val in (0.25, 0.50, 0.75):
        cf = closed_form_chernoff_joint(0.15, 0.06, a0, b0, a1, b1, s=s_val)
        val_b, _ = integrate.quad(
            lambda u: (stats.beta.pdf(u, a0, b0) ** (1.0 - s_val)) * (stats.beta.pdf(u, a1, b1) ** s_val),
            1e-9,
            1.0 - 1e-9,
            limit=200,
        )
        max_quad_err = max(max_quad_err, abs(-math.log(val_b) - cf["c_route"]))
    assert max_quad_err < 1e-10

    rng = np.random.default_rng(777)
    eps_list = [
        world.sample_episode("single_call", rng),
        world.sample_episode("star_broadcast", rng),
        world.sample_episode("case_a_shared_prefix_4d", rng),
        world.sample_episode("case_b_same_target_multi", rng),
    ]
    h_b, t_b = pack_batch(eps_list)
    model = EndToEndRouterAndManifoldSAHR(world, m_slots=5, seed=777)
    out0, _ = model.forward(h_b)
    q_fixed = model.sinkhorn_peel_estep(out0, t_b)
    _, grads, _ = model.loss_and_grads(h_b, t_b, q_fixed)

    eps_fd = 1e-6
    per_param_rel_err: Dict[str, float] = {}
    max_rel_err = 0.0
    for name, arr in model.params.items():
        g_ana = grads[name]
        flat_p = arr.reshape(-1)
        flat_g = g_ana.reshape(-1)
        idxs = np.linspace(0, len(flat_p) - 1, min(len(flat_p), 10), dtype=int)
        worst = 0.0
        for idx in idxs:
            orig = float(flat_p[idx])
            flat_p[idx] = orig + eps_fd
            lp, _, _ = model.loss_and_grads(h_b, t_b, q_fixed)
            flat_p[idx] = orig - eps_fd
            lm, _, _ = model.loss_and_grads(h_b, t_b, q_fixed)
            flat_p[idx] = orig
            g_num = (lp - lm) / (2.0 * eps_fd)
            rel = abs(float(flat_g[idx]) - g_num) / max(abs(float(flat_g[idx])), abs(g_num), 1e-6)
            worst = max(worst, rel)
        per_param_rel_err[name] = worst
        max_rel_err = max(max_rel_err, worst)

    assert max_rel_err < 1e-5, f"Analytical gradient check failed: max_rel_err={max_rel_err}"
    return {
        "sympy_bhattacharyya_exact_zero_residual": True,
        "sympy_chernoff_s025_exact_zero_residual": True,
        "sympy_thm41_eq71_marginalized_llr_exact_zero_residual": True,
        "sympy_thm53_third_order_frechet_coeff_exact_zero_residual": True,
        "beta_quadrature_max_abs_err": max_quad_err,
        "num_parameter_tensors_checked": len(per_param_rel_err),
        "max_finite_diff_rel_err": max_rel_err,
        "per_tensor_max_rel_err": per_param_rel_err,
    }


def run_p1_exp3_end_to_end_4d_dynamics(
    world: StaticManifoldWorld4D,
    seeds: Sequence[int],
) -> Dict[str, Any]:
    """5-seed zero-handcrafted-interference end-to-end 4D + (R^1 x S^1) training & blind evaluation."""
    regimes = [
        "single_call",
        "case_a_swapped_twins",
        "case_a_shared_prefix_4d",
        "star_broadcast",
        "case_b_same_target_multi",
        "case_b_micro_and_midnight_wrap",
    ]
    decoders = [
        "legacy_woguard_2axis",
        "full_discrete_mutex",
        "phase0_psguard_tight_euclid",
        "phase0_psguard_wide_euclid",
        "phase1_psguard_v2_geodesic_np",
        "phase1_psguard_v2_heuristic_bscale",
    ]
    train_steps = 1100
    batch_size = 48
    n_test_per_regime = 150

    per_seed_summaries: List[Dict[str, Any]] = []
    agg_em: Dict[str, List[float]] = {d: [] for d in decoders}
    agg_clone_fp: Dict[str, List[float]] = {d: [] for d in decoders}
    agg_regime_em: Dict[str, Dict[str, List[float]]] = {d: {r: [] for r in regimes} for d in decoders}
    cal_stats_list: List[Dict[str, float]] = []

    for sd in seeds:
        rng = np.random.default_rng(sd * 2027 + 17)
        model = EndToEndRouterAndManifoldSAHR(world, m_slots=5, seed=sd)

        train_pool = [
            world.sample_episode(regimes[i % len(regimes)], rng)
            for i in range(2400)
        ]
        h_pool, t_pool = pack_batch(train_pool)

        loss_curve: List[float] = []
        for step in range(1, train_steps + 1):
            idx = rng.integers(0, len(train_pool), size=batch_size)
            h_b = h_pool[idx]
            t_b = {k: v[idx] for k, v in t_pool.items()}
            out_b, _ = model.forward(h_b)
            temp_r = max(0.25, 0.65 - 0.38 * (step / train_steps))
            q_b = model.sinkhorn_peel_estep(out_b, t_b, temp_resp=temp_r)
            loss_val, grads, _ = model.loss_and_grads(h_b, t_b, q_b)
            lr = 4.5e-3 if step <= int(0.72 * train_steps) else 1.5e-3
            model.adam_step(grads, lr=lr)
            if step in (1, 300, 700, train_steps):
                loss_curve.append(round(loss_val, 4))

        cal_rng = np.random.default_rng(sd * 4099 + 3)
        np_cal = calibrate_np_parameters(model, world, cal_rng)
        cal_stats_list.append(np_cal)

        test_rng = np.random.default_rng(sd * 8191 + 9)
        seed_counts = {d: {"em": 0, "total": 0, "clone_fp": 0} for d in decoders}
        seed_reg = {d: {r: 0 for r in regimes} for d in decoders}

        for reg in regimes:
            eps_reg = [world.sample_episode(reg, test_rng) for _ in range(n_test_per_regime)]
            h_te, _ = pack_batch(eps_reg)
            out_te, _ = model.forward(h_te)
            for b_i, ep in enumerate(eps_reg):
                out_s = {k: v[b_i] for k, v in out_te.items()}
                for dec in decoders:
                    preds = decode_single_episode(out_s, dec, np_cal, tau=0.50)
                    em_ok, c_fp = evaluate_episode_predictions(
                        preds, ep["calls_gt"], world.eps_lin, world.eps_circ
                    )
                    seed_counts[dec]["total"] += 1
                    seed_counts[dec]["clone_fp"] += c_fp
                    if em_ok:
                        seed_counts[dec]["em"] += 1
                        seed_reg[dec][reg] += 1

        for dec in decoders:
            tot = seed_counts[dec]["total"]
            agg_em[dec].append(seed_counts[dec]["em"] / tot)
            agg_clone_fp[dec].append(seed_counts[dec]["clone_fp"] / tot)
            for reg in regimes:
                agg_regime_em[dec][reg].append(seed_reg[dec][reg] / n_test_per_regime)

        per_seed_summaries.append(
            {
                "seed": sd,
                "loss_checkpoints": loss_curve,
                "cal_mean_b_h0": round(np_cal["mean_b_h0"], 4),
                "cal_mean_b_h1": round(np_cal["mean_b_h1"], 4),
                "overall_hybrid_em": {
                    dec: round(seed_counts[dec]["em"] / seed_counts[dec]["total"], 4) for dec in decoders
                },
            }
        )

    summary_by_decoder: Dict[str, Any] = {}
    for dec in decoders:
        summary_by_decoder[dec] = {
            "overall_hybrid_em_mean": float(np.mean(agg_em[dec])),
            "overall_hybrid_em_std": float(np.std(agg_em[dec], ddof=0)),
            "clone_fp_per_episode_mean": float(np.mean(agg_clone_fp[dec])),
            "by_regime_em_mean": {
                reg: float(np.mean(agg_regime_em[dec][reg])) for reg in regimes
            },
            "by_regime_em_std": {
                reg: float(np.std(agg_regime_em[dec][reg], ddof=0)) for reg in regimes
            },
        }

    v2 = summary_by_decoder["phase1_psguard_v2_geodesic_np"]
    p0_tight = summary_by_decoder["phase0_psguard_tight_euclid"]
    p0_wide = summary_by_decoder["phase0_psguard_wide_euclid"]
    fm = summary_by_decoder["full_discrete_mutex"]
    lg = summary_by_decoder["legacy_woguard_2axis"]

    assert fm["by_regime_em_mean"]["case_b_same_target_multi"] == 0.0
    assert fm["by_regime_em_mean"]["case_b_micro_and_midnight_wrap"] == 0.0
    assert v2["overall_hybrid_em_mean"] > p0_tight["overall_hybrid_em_mean"]
    assert v2["clone_fp_per_episode_mean"] < p0_tight["clone_fp_per_episode_mean"]
    assert v2["by_regime_em_mean"]["case_a_swapped_twins"] >= p0_tight["by_regime_em_mean"]["case_a_swapped_twins"]
    assert v2["overall_hybrid_em_mean"] > p0_wide["overall_hybrid_em_mean"] + 0.06
    assert v2["by_regime_em_mean"]["case_b_micro_and_midnight_wrap"] > p0_wide["by_regime_em_mean"]["case_b_micro_and_midnight_wrap"] + 0.35
    assert v2["overall_hybrid_em_mean"] > fm["overall_hybrid_em_mean"] + 0.25
    assert v2["overall_hybrid_em_mean"] > lg["overall_hybrid_em_mean"] + 0.25

    return {
        "config": {
            "seeds": list(seeds),
            "catalog_sizes_4d": list(world.catalog_sizes),
            "bern_axis": world.bern_axis,
            "virtual_dense_discrete_cells_never_allocated": int(np.prod(world.catalog_sizes)),
            "additive_catalog_sum": int(sum(world.catalog_sizes)),
            "manifold": "R^1 x S^1",
            "m_slots": 5,
            "seq_len": world.seq_len,
            "d_dim": world.d_dim,
            "train_steps": train_steps,
            "batch_size": batch_size,
            "blind_test_episodes_per_seed": len(regimes) * n_test_per_regime,
            "zero_manual_cross_injection": True,
        },
        "calibration_routing_overlap_separation": {
            "mean_b_clone_h0_across_seeds": float(np.mean([c["mean_b_h0"] for c in cal_stats_list])),
            "mean_b_dual_h1_across_seeds": float(np.mean([c["mean_b_h1"] for c in cal_stats_list])),
        },
        "summary_by_decoder": summary_by_decoder,
        "per_seed_summaries": per_seed_summaries,
    }


def main() -> None:
    t0 = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]
    world = StaticManifoldWorld4D(seed=20261228)

    print("[Phase 1] Running P1_exp0: SymPy/SciPy quadrature & central finite-difference gradient check...")
    exp0 = run_p1_exp0_symbolic_and_grad_check(world)
    print(
        f"  -> Grad check passed across {exp0['num_parameter_tensors_checked']} tensors: "
        f"max_rel_err={exp0['max_finite_diff_rel_err']:.3e}"
    )

    print("[Phase 1] Running P1_exp1: Routing-Output NP Likelihood Ratio vs 4-sigma wall (5 seeds)...")
    exp1 = run_p1_exp1_np_seesaw_and_4sigma_break(seeds)
    r0 = exp1["sweep_rows"][0]
    print(
        f"  -> At Delta/sigma=0.0: Output-Only Recall={r0['output_only_caseb_recall_mean']*100:.2f}% | "
        f"Routing-NP Recall={r0['routing_np_marg_caseb_recall_mean']*100:.2f}% "
        f"(Clone-FP={r0['routing_np_marg_clone_fp_mean']*100:.2f}%)"
    )

    print("[Phase 1] Running P1_exp2: Circular S^1 Helly breakdown, chromatic gap & Chordal Frechet...")
    exp2 = run_p1_exp2_circular_helly_and_frechet()
    print(
        f"  -> CE-6A (om={exp2['ce6a_equilateral_helly_break']['omega_pair']}, "
        f"r_min={exp2['ce6a_equilateral_helly_break']['r_min_true']}), "
        f"CE-6B (om={exp2['ce6b_pentagon_odd_cycle_gap']['omega_pair']}, "
        f"r_min={exp2['ce6b_pentagon_odd_cycle_gap']['r_min_true']}), "
        f"CE-7 Chordal EM={exp2['frechet_uniqueness_and_ce7']['ce7_midnight_chordal_v2_exact_em_rate']*100:.2f}%"
    )

    print("[Phase 1] Running P1_exp3: 5-seed zero-handcrafted-interference 4D x (R^1 x S^1) E2E dynamics...")
    exp3 = run_p1_exp3_end_to_end_4d_dynamics(world, seeds)
    for dec, info in exp3["summary_by_decoder"].items():
        print(
            f"  -> {dec:30s}: Overall Hybrid-EM = {info['overall_hybrid_em_mean']*100:6.2f}% "
            f"+/- {info['overall_hybrid_em_std']*100:4.2f}% | "
            f"Clone-FP/ep = {info['clone_fp_per_episode_mean']:.4f}"
        )

    elapsed = time.perf_counter() - t0
    peak_rss = get_peak_rss_mib()
    assert peak_rss < 1024.0, f"Memory budget exceeded: {peak_rss:.2f} MiB >= 1024 MiB"

    payload = {
        "meta": {
            "phase": "Phase 1 Pure-Mathematical Verification & 4D Manifold E2E Dynamics",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mib": round(peak_rss, 2),
            "cpu_threads_cap": 2,
            "gpu_mps_used": False,
            "all_assertions_passed": True,
        },
        "p1_exp0_symbolic_and_grad_check": exp0,
        "p1_exp1_np_seesaw_and_4sigma_break": exp1,
        "p1_exp2_circular_helly_and_frechet": exp2,
        "p1_exp3_end_to_end_4d_manifold_dynamics": exp3,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Phase 1] ALL ASSERTIONS PASSED in {elapsed:.2f}s (Peak RSS: {peak_rss:.1f} MiB) -> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
