#!/usr/bin/env python3
r"""
Phase 0 + Phase 1 Sealed Pure-CPU Verification Suite:
Information-Theoretic 4-Bit PTQ Quantization Phase Transitions for Multi-Slot Binding.

Phase 1 Audit Fixes Included:
1. Zero-padding (0% memory expansion) exact orthogonal Kronecker Hadamard transforms:
   - d = 256:  Walsh-Hadamard H_256
   - d = 896:  Paley Type-I H_28 (GF(3^3)) \otimes Walsh-Hadamard H_32  (28 * 32 = 896)
   - d = 2560: Paley Type-I H_20 (GF(19))  \otimes Walsh-Hadamard H_128 (20 * 128 = 2560)
2. Exact two-sided clean reference in eval_binding_metrics: S_quant - S_clean = Q_q K_q^T - Q K^T.
3. Corrected Theorem 2A group-1 range R_1(alpha) = (max(alpha*sqrt(d), 1) + 1)*sigma (exact 1.000x at alpha=0),
   unified alpha scale across snr_collapse_table and margin_breach_recovery, and union-bounded Hoeffding bound
   over M_vec = 1280 vectors.
4. Corrected Theorem 3.1 C_head / C_bb derivation (removing d/d_h heuristic), finite-rate (2^b-1)^(-2) vs 4^(-b)
   Lagrange comparison, exact IEEE-754 BF16 p <= 2^(-9) (z <= -ln 511) underflow verification, and Lemma 1.3
   beta * gamma > 2 ln M compliance across all experiments.
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np


SEEDS = [42, 43, 44, 45, 46]
BITS_GRID = [2, 3, 4, 6, 8, 16]
DIMS_GRID = [256, 896, 2560]
CATALOG_GRID = [32, 128, 500]
KURTOSIS_GRID = [3, 15, 100]
GROUP_SIZES = [32, 64, 128]


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def empirical_kurtosis(x: np.ndarray) -> np.ndarray:
    d = x.shape[-1]
    n2_sq = np.sum(x * x, axis=-1) ** 2
    n4 = np.sum(x ** 4, axis=-1)
    return d * n4 / np.maximum(n2_sq, 1e-30)


def empirical_cq(q: np.ndarray, group_size: int) -> float:
    """
    Compute mean query group-energy concentration factor:
    C_q(q) = max_{1 <= r <= G} G * ||q_{G_r}||_2^2 / ||q||_2^2.
    """
    d = q.shape[-1]
    rem = d % group_size
    if rem != 0:
        pad = group_size - rem
        qp = np.pad(q, [(0, 0)] * (q.ndim - 1) + [(0, pad)], mode="constant")
    else:
        qp = q
    d_eff = qp.shape[-1]
    n_groups = d_eff // group_size
    qg = qp.reshape(-1, n_groups, group_size)
    g_energy = np.sum(qg * qg, axis=-1)
    tot_energy = np.maximum(np.sum(g_energy, axis=-1, keepdims=True), 1e-30)
    cq_per_vec = np.max(g_energy / tot_energy, axis=-1) * float(n_groups)
    return float(np.mean(cq_per_vec))


def build_paley_hadamard_20() -> np.ndarray:
    """Exact 20x20 normalized Paley Type-I Hadamard matrix via GF(19), 19 = 3 (mod 4)."""
    p = 19
    squares = {(z * z) % p for z in range(1, p)}
    Q = np.zeros((p, p), dtype=np.float64)
    for u in range(p):
        for v in range(p):
            if u != v:
                Q[u, v] = 1.0 if ((u - v) % p) in squares else -1.0
    H = np.ones((p + 1, p + 1), dtype=np.float64)
    H[1:, 0] = -1.0
    H[1:, 1:] = Q + np.eye(p, dtype=np.float64)
    return H / math.sqrt(p + 1)


def build_paley_hadamard_28() -> np.ndarray:
    """
    Exact 28x28 normalized Paley Type-I Hadamard matrix via GF(3^3) = F_3[t]/(t^3 + 2t + 1),
    q = 27 = 3 (mod 4). Zero padding required for d = 896 = 28 * 32.
    """
    elems = [(a0, a1, a2) for a0 in range(3) for a1 in range(3) for a2 in range(3)]

    def gf27_sub(x: Tuple[int, int, int], y: Tuple[int, int, int]) -> Tuple[int, int, int]:
        return ((x[0] - y[0]) % 3, (x[1] - y[1]) % 3, (x[2] - y[2]) % 3)

    def gf27_mul(x: Tuple[int, int, int], y: Tuple[int, int, int]) -> Tuple[int, int, int]:
        c0 = x[0] * y[0]
        c1 = x[0] * y[1] + x[1] * y[0]
        c2 = x[0] * y[2] + x[1] * y[1] + x[2] * y[0]
        c3 = x[1] * y[2] + x[2] * y[1]
        c4 = x[2] * y[2]
        return ((c0 + 2 * c3) % 3, (c1 + c3 + 2 * c4) % 3, (c2 + c4) % 3)

    squares = {gf27_mul(e, e) for e in elems if e != (0, 0, 0)}
    assert len(squares) == 13
    q = 27
    Q = np.zeros((q, q), dtype=np.float64)
    for u_idx, u in enumerate(elems):
        for v_idx, v in enumerate(elems):
            if u_idx != v_idx:
                Q[u_idx, v_idx] = 1.0 if gf27_sub(u, v) in squares else -1.0
    H = np.ones((q + 1, q + 1), dtype=np.float64)
    H[1:, 0] = -1.0
    H[1:, 1:] = Q + np.eye(q, dtype=np.float64)
    return H / math.sqrt(q + 1)


_PALEY_H20 = build_paley_hadamard_20()
_PALEY_H28 = build_paley_hadamard_28()


def _fwht_pow2_last_axis(y: np.ndarray) -> np.ndarray:
    orig_shape = y.shape
    m2 = orig_shape[-1]
    assert m2 > 0 and (m2 & (m2 - 1)) == 0, f"FWHT requires power of 2, got {m2}"
    z = y.reshape(-1, m2).astype(np.float64, copy=True)
    h = 1
    while h < m2:
        z = z.reshape(-1, m2 // (2 * h), 2, h)
        a = z[:, :, 0, :]
        b = z[:, :, 1, :]
        z = np.stack((a + b, a - b), axis=2).reshape(-1, m2)
        h *= 2
    z *= 1.0 / math.sqrt(m2)
    return z.reshape(orig_shape)


def kronecker_hadamard_factorization(d: int) -> Tuple[int, int]:
    if d > 0 and (d & (d - 1)) == 0:
        return 1, d
    for mp in (28, 20):
        if d % mp == 0:
            rem = d // mp
            if rem > 0 and (rem & (rem - 1)) == 0:
                return mp, rem
    raise ValueError(f"Unsupported dimension d={d} for zero-padding Kronecker Hadamard.")


def apply_rht(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    r"""
    Zero-padding (0% memory expansion) exact orthogonal Randomized Kronecker Hadamard Transform:
    Q = (H_{m_paley} \otimes H_{m_pow2}) D_signs, with Q^T Q = I_d and every entry of H in {+-1/sqrt(d)}.
    """
    orig_shape = x.shape
    d = orig_shape[-1]
    assert signs.shape == (d,), f"Zero-padding RHT requires signs of exact length d={d}, got {signs.shape}"
    mp, m2 = kronecker_hadamard_factorization(d)

    xs = (x * signs).reshape(-1, mp, m2)
    y = _fwht_pow2_last_axis(xs)
    if mp == 28:
        y = np.einsum("ij,bjk->bik", _PALEY_H28, y)
    elif mp == 20:
        y = np.einsum("ij,bjk->bik", _PALEY_H20, y)
    return y.reshape(orig_shape)


def group_affine_quantize(x: np.ndarray, bits: int, group_size: int = 64) -> np.ndarray:
    if bits >= 16:
        return x.astype(np.float16).astype(np.float64)

    orig_shape = x.shape
    d = orig_shape[-1]
    rem = d % group_size
    if rem != 0:
        pad = group_size - rem
        pad_width = [(0, 0)] * (x.ndim - 1) + [(0, pad)]
        xp = np.pad(x, pad_width, mode="constant", constant_values=0.0)
    else:
        pad = 0
        xp = x

    d_eff = xp.shape[-1]
    n_groups = d_eff // group_size
    xg = xp.reshape(-1, n_groups, group_size)

    xmin = np.min(xg, axis=-1, keepdims=True)
    xmax = np.max(xg, axis=-1, keepdims=True)
    levels = float((1 << bits) - 1)
    scale = (xmax - xmin) / levels
    safe_scale = np.where(scale > 1e-30, scale, 1.0)
    q = np.round((xg - xmin) / safe_scale)
    q = np.clip(q, 0.0, levels)
    x_hat = xmin + q * scale
    x_hat = x_hat.reshape(orig_shape[:-1] + (d_eff,))
    if pad > 0:
        x_hat = x_hat[..., :d]
    return x_hat


def make_kurtosis_unit_vectors(
    rng: np.random.Generator, n: int, d: int, target_kappa: float
) -> np.ndarray:
    v = rng.standard_normal((n, d))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    if target_kappa <= 3.5:
        return v

    a = float(d + 3)
    b_coef = -6.0
    c_coef = 3.0 - float(target_kappa)
    disc = max(b_coef * b_coef - 4.0 * a * c_coef, 0.0)
    w = (-b_coef + math.sqrt(disc)) / (2.0 * a)
    w = min(max(w, 0.0), 0.98)

    v[:, 0] = 0.0
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n,))
    u = math.sqrt(1.0 - w) * v
    u[:, 0] = math.sqrt(w) * signs
    return u


def build_near_neighbor_catalog(
    rng: np.random.Generator,
    n_catalog: int,
    d: int,
    m_slots: int,
    rho: float,
    target_kappa: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    K = make_kurtosis_unit_vectors(rng, n_catalog, d, target_kappa)
    n_neighbors_per_slot = min(max(4, (n_catalog - m_slots) // (2 * m_slots)), 20)
    idx = m_slots
    for m in range(m_slots):
        base = K[m]
        for _ in range(n_neighbors_per_slot):
            if idx >= n_catalog:
                break
            orth = make_kurtosis_unit_vectors(rng, 1, d, target_kappa)[0]
            orth = orth - np.dot(orth, base) * base
            orth_norm = np.linalg.norm(orth)
            if orth_norm > 1e-12:
                orth /= orth_norm
            K[idx] = rho * base + math.sqrt(max(1.0 - rho * rho, 0.0)) * orth
            K[idx] /= np.linalg.norm(K[idx])
            idx += 1

    Q = K[:m_slots].copy()
    return K, Q, np.arange(m_slots, dtype=np.int64)


def softplus_stable(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def eval_binding_metrics(
    Q_clean: np.ndarray,
    Q_quant: np.ndarray,
    K_clean: np.ndarray,
    K_quant: np.ndarray,
    targets: np.ndarray,
    beta: float = 20.0,
    tau: float = 0.925,
) -> Dict[str, float]:
    """
    Exact perturbation metrics:
    S_clean = Q_clean @ K_clean.T
    S_quant = Q_quant @ K_quant.T
    err = S_quant - S_clean (captures full two-sided perturbation when Q_quant != Q_clean).
    """
    S_clean = Q_clean @ K_clean.T
    S_quant = Q_quant @ K_quant.T
    err = S_quant - S_clean

    m_slots, n_cat = S_quant.shape
    non_target_mask = np.ones(n_cat, dtype=bool)
    non_target_mask[targets] = False

    slot_hits = []
    for m in range(m_slots):
        t_score = S_quant[m, targets[m]]
        max_dist = np.max(S_quant[m, non_target_mask])
        slot_hits.append(bool(t_score > max_dist))
    zero_crosstalk = 1.0 if all(slot_hits) else 0.0

    logits = beta * (S_quant - tau)
    log_surv = np.sum(softplus_stable(logits), axis=0)
    p_or = -np.expm1(-log_surv)
    delta_bnd = float(np.min(p_or[targets]) - np.max(p_or[non_target_mask]))
    woguard_pass = 1.0 if delta_bnd > 0.0 else 0.0

    return {
        "err_var": float(np.var(err)),
        "err_rms": float(math.sqrt(np.mean(err * err))),
        "err_max_abs": float(np.max(np.abs(err))),
        "zero_crosstalk": zero_crosstalk,
        "slot_acc": float(np.mean(slot_hits)),
        "delta_bnd": delta_bnd,
        "woguard_pass": woguard_pass,
    }


def theory_d_star(
    n_cat: int,
    m_slots: int,
    gamma: float,
    bits: int,
    kappa: float,
    g: int = 64,
    c_q: float = 1.0,
    delta_fail: float = 0.01,
) -> float:
    if bits >= 16:
        return 0.0
    xi_wc = c_q * math.sqrt(g * kappa)
    return (8.0 * xi_wc * math.log(2.0 * m_slots * n_cat / delta_fail)) / (
        (gamma ** 2) * ((2 ** bits - 1) ** 2)
    )


def theory_b_star(
    n_cat: int,
    m_slots: int,
    gamma: float,
    d: int,
    kappa: float,
    g: int = 64,
    c_q: float = 1.0,
    delta_fail: float = 0.01,
) -> float:
    xi_wc = c_q * math.sqrt(g * kappa)
    u = (2.0 / gamma) * math.sqrt(2.0 * xi_wc * math.log(2.0 * m_slots * n_cat / delta_fail) / d)
    return math.log2(1.0 + u)


def run_experiment_a() -> Dict:
    m_slots = 4
    rho = 0.85
    gamma = 1.0 - rho
    beta = 20.0  # beta * gamma = 3.00 > 2 * ln(4) = 2.7726 (satisfies Lemma 1.3!)
    tau = 0.925
    g = 64
    n_trials_per_seed = 8

    records = []
    for d in DIMS_GRID:
        mp, m2 = kronecker_hadamard_factorization(d)
        assert mp * m2 == d
        for n_cat in CATALOG_GRID:
            for kappa in KURTOSIS_GRID:
                seed_metrics = {
                    (b, meth): {
                        "zero_crosstalk": [],
                        "woguard_pass": [],
                        "err_var": [],
                        "err_max_abs": [],
                    }
                    for b in BITS_GRID
                    for meth in ("raw", "fwht")
                }
                kurt_pre_list = []
                kurt_post_list = []
                cq_raw_list = []
                cq_fwht_list = []

                for seed in SEEDS:
                    rng = np.random.default_rng(seed * 100003 + d * 97 + n_cat * 13 + int(kappa))
                    signs = rng.choice(np.array([-1.0, 1.0]), size=(d,))

                    acc = {
                        (b, meth): {"zc": [], "dg": [], "ev": [], "em": []}
                        for b in BITS_GRID
                        for meth in ("raw", "fwht")
                    }
                    for _ in range(n_trials_per_seed):
                        K, Q, targets = build_near_neighbor_catalog(rng, n_cat, d, m_slots, rho, kappa)
                        kurt_pre_list.append(float(np.mean(empirical_kurtosis(K))))
                        cq_raw_list.append(empirical_cq(Q, g))

                        K_rot = apply_rht(K, signs)
                        Q_rot = apply_rht(Q, signs)
                        kurt_post_list.append(float(np.mean(empirical_kurtosis(K_rot))))
                        cq_fwht_list.append(empirical_cq(Q_rot, g))

                        for b in BITS_GRID:
                            K_q = group_affine_quantize(K, bits=b, group_size=g)
                            m_raw = eval_binding_metrics(Q, Q, K, K_q, targets, beta=beta, tau=tau)
                            acc[(b, "raw")]["zc"].append(m_raw["zero_crosstalk"])
                            acc[(b, "raw")]["dg"].append(m_raw["woguard_pass"])
                            acc[(b, "raw")]["ev"].append(m_raw["err_var"])
                            acc[(b, "raw")]["em"].append(m_raw["err_max_abs"])

                            K_rot_q = group_affine_quantize(K_rot, bits=b, group_size=g)
                            m_fwht = eval_binding_metrics(Q_rot, Q_rot, K_rot, K_rot_q, targets, beta=beta, tau=tau)
                            acc[(b, "fwht")]["zc"].append(m_fwht["zero_crosstalk"])
                            acc[(b, "fwht")]["dg"].append(m_fwht["woguard_pass"])
                            acc[(b, "fwht")]["ev"].append(m_fwht["err_var"])
                            acc[(b, "fwht")]["em"].append(m_fwht["err_max_abs"])

                    for key, vals in acc.items():
                        seed_metrics[key]["zero_crosstalk"].append(float(np.mean(vals["zc"])))
                        seed_metrics[key]["woguard_pass"].append(float(np.mean(vals["dg"])))
                        seed_metrics[key]["err_var"].append(float(np.mean(vals["ev"])))
                        seed_metrics[key]["err_max_abs"].append(float(np.mean(vals["em"])))

                cq_raw_mean = float(np.mean(cq_raw_list))
                cq_fwht_mean = float(np.mean(cq_fwht_list))

                for b in BITS_GRID:
                    raw_ev_mean = float(np.mean(seed_metrics[(b, "raw")]["err_var"]))
                    fwht_ev_mean = float(np.mean(seed_metrics[(b, "fwht")]["err_var"]))
                    var_ratio = raw_ev_mean / max(fwht_ev_mean, 1e-30)

                    for meth in ("raw", "fwht"):
                        sm = seed_metrics[(b, meth)]
                        cq_used = cq_raw_mean if meth == "raw" else cq_fwht_mean
                        records.append(
                            {
                                "d": d,
                                "hadamard_factors": f"H_{mp}xH_{m2}" if mp > 1 else f"H_{m2}",
                                "padding_overhead_pct": 0.0,
                                "N": n_cat,
                                "kappa_target": kappa,
                                "kappa_emp_pre": round(float(np.mean(kurt_pre_list)), 3),
                                "kappa_emp_post": round(float(np.mean(kurt_post_list)), 3),
                                "cq_emp": round(cq_used, 3),
                                "b": b,
                                "g": g,
                                "method": meth,
                                "zero_crosstalk_mean": round(float(np.mean(sm["zero_crosstalk"])), 4),
                                "zero_crosstalk_std": round(float(np.std(sm["zero_crosstalk"])), 4),
                                "woguard_pass_mean": round(float(np.mean(sm["woguard_pass"])), 4),
                                "err_var_mean": float(f"{np.mean(sm['err_var']):.4e}"),
                                "raw_over_fwht_var_ratio": round(var_ratio, 4),
                                "err_max_abs_mean": round(float(np.mean(sm["err_max_abs"])), 5),
                                "theory_d_star_cq1": round(theory_d_star(n_cat, m_slots, gamma, b, kappa, g, 1.0), 2),
                                "theory_d_star_cq_emp": round(theory_d_star(n_cat, m_slots, gamma, b, kappa, g, cq_used), 2),
                                "theory_b_star_cq1": round(theory_b_star(n_cat, m_slots, gamma, d, kappa, g, 1.0), 3),
                            }
                        )

    rho_hard = 0.98
    tau_hard = 0.99
    beta_hard = 160.0  # beta * gamma = 3.20 > 2 * ln(4) = 2.7726
    phase_cliff_slice = []
    for d in DIMS_GRID:
        for b in [2, 3, 4, 6, 8, 16]:
            raw_zc, fwht_zc, raw_dg, fwht_dg, raw_em, fwht_em = [], [], [], [], [], []
            for seed in SEEDS:
                rng = np.random.default_rng(seed * 20261 + d * 17 + b * 5)
                signs = rng.choice(np.array([-1.0, 1.0]), size=(d,))
                rz, fz, rd, fd, re, fe = [], [], [], [], [], []
                for _ in range(10):
                    K, Q, targets = build_near_neighbor_catalog(rng, 500, d, m_slots, rho_hard, 100)
                    K_q = group_affine_quantize(K, bits=b, group_size=g)
                    Q_q = group_affine_quantize(Q, bits=b, group_size=g)
                    mr = eval_binding_metrics(Q, Q_q, K, K_q, targets, beta=beta_hard, tau=tau_hard)
                    rz.append(mr["zero_crosstalk"])
                    rd.append(mr["woguard_pass"])
                    re.append(mr["err_max_abs"])

                    K_rot = apply_rht(K, signs)
                    Q_rot = apply_rht(Q, signs)
                    K_rot_q = group_affine_quantize(K_rot, bits=b, group_size=g)
                    Q_rot_q = group_affine_quantize(Q_rot, bits=b, group_size=g)
                    mf = eval_binding_metrics(Q_rot, Q_rot_q, K_rot, K_rot_q, targets, beta=beta_hard, tau=tau_hard)
                    fz.append(mf["zero_crosstalk"])
                    fd.append(mf["woguard_pass"])
                    fe.append(mf["err_max_abs"])
                raw_zc.append(float(np.mean(rz)))
                fwht_zc.append(float(np.mean(fz)))
                raw_dg.append(float(np.mean(rd)))
                fwht_dg.append(float(np.mean(fd)))
                raw_em.append(float(np.mean(re)))
                fwht_em.append(float(np.mean(fe)))
            phase_cliff_slice.append(
                {
                    "d": d,
                    "N": 500,
                    "kappa": 100,
                    "rho": rho_hard,
                    "beta": beta_hard,
                    "beta_gamma": round(beta_hard * (1.0 - rho_hard), 3),
                    "two_ln_M": round(2.0 * math.log(m_slots), 4),
                    "b": b,
                    "g": g,
                    "raw_zero_crosstalk_mean": round(float(np.mean(raw_zc)), 4),
                    "raw_zero_crosstalk_std": round(float(np.std(raw_zc)), 4),
                    "fwht_zero_crosstalk_mean": round(float(np.mean(fwht_zc)), 4),
                    "fwht_zero_crosstalk_std": round(float(np.std(fwht_zc)), 4),
                    "raw_woguard_pass": round(float(np.mean(raw_dg)), 4),
                    "fwht_woguard_pass": round(float(np.mean(fwht_dg)), 4),
                    "raw_twosided_err_max_abs": round(float(np.mean(raw_em)), 5),
                    "fwht_twosided_err_max_abs": round(float(np.mean(fwht_em)), 5),
                }
            )

    group_ablation = []
    d_ab, n_ab, kappa_ab, b_ab = 896, 500, 100, 4
    for g_val in GROUP_SIZES:
        raw_zc, fwht_zc, raw_ev, fwht_ev = [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed * 777 + g_val)
            signs = rng.choice(np.array([-1.0, 1.0]), size=(d_ab,))
            rz, fz, re, fe = [], [], [], []
            for _ in range(10):
                K, Q, targets = build_near_neighbor_catalog(rng, n_ab, d_ab, m_slots, rho, kappa_ab)
                K_q = group_affine_quantize(K, bits=b_ab, group_size=g_val)
                mr = eval_binding_metrics(Q, Q, K, K_q, targets, beta=beta, tau=tau)
                rz.append(mr["zero_crosstalk"])
                re.append(mr["err_var"])

                K_rot = apply_rht(K, signs)
                Q_rot = apply_rht(Q, signs)
                K_rot_q = group_affine_quantize(K_rot, bits=b_ab, group_size=g_val)
                mf = eval_binding_metrics(Q_rot, Q_rot, K_rot, K_rot_q, targets, beta=beta, tau=tau)
                fz.append(mf["zero_crosstalk"])
                fe.append(mf["err_var"])
            raw_zc.append(float(np.mean(rz)))
            fwht_zc.append(float(np.mean(fz)))
            raw_ev.append(float(np.mean(re)))
            fwht_ev.append(float(np.mean(fe)))
        group_ablation.append(
            {
                "d": d_ab,
                "hadamard_factors": "H_28xH_32",
                "padding_overhead_pct": 0.0,
                "N": n_ab,
                "kappa": kappa_ab,
                "b": b_ab,
                "g": g_val,
                "raw_zero_crosstalk": round(float(np.mean(raw_zc)), 4),
                "fwht_zero_crosstalk": round(float(np.mean(fwht_zc)), 4),
                "raw_err_var": float(f"{np.mean(raw_ev):.4e}"),
                "fwht_err_var": float(f"{np.mean(fwht_ev):.4e}"),
                "var_reduction_x": round(float(np.mean(raw_ev) / max(np.mean(fwht_ev), 1e-30)), 3),
            }
        )

    return {
        "config": {
            "m_slots": m_slots,
            "rho": rho,
            "gamma": round(gamma, 4),
            "beta": beta,
            "beta_gamma": round(beta * gamma, 4),
            "two_ln_M": round(2.0 * math.log(m_slots), 4),
            "g": g,
            "seeds": SEEDS,
            "zero_padding_kronecker_hadamard": True,
        },
        "grid_records": records,
        "phase_cliff_slice_rho098_twosided": phase_cliff_slice,
        "group_size_ablation": group_ablation,
    }


def run_experiment_b() -> Dict:
    d = 896
    b = 4
    alphas = [0.0, 0.25, 0.5, 1.0, 2.0]
    n_vecs = 256
    m_vec_total = len(SEEDS) * n_vecs  # 1280 vectors per row

    hoeffding_single_linf = math.sqrt(2.0 * math.log(2.0 * d / 0.01) / d)
    hoeffding_union_linf = math.sqrt(2.0 * math.log(2.0 * m_vec_total * d / 0.01) / d)

    snr_rows = []
    for g in GROUP_SIZES:
        for alpha in alphas:
            emp_ip_var_ratios = []
            emp_vec_snr_ratios = []
            fwht_ip_var_ratios = []
            fwht_linf_max = []
            fwht_single_exceed_rates = []
            inner_prod_invariance_err = []
            group1_unique_levels = []

            for seed in SEEDS:
                rng = np.random.default_rng(seed * 9973 + g * 31 + int(alpha * 100))
                signs = rng.choice(np.array([-1.0, 1.0]), size=(d,))

                X0 = rng.uniform(-1.0, 1.0, size=(n_vecs, d))
                X = X0.copy()
                if alpha > 0.0:
                    X[:, 0] = alpha * math.sqrt(d)

                q = rng.choice(np.array([-1.0, 1.0]), size=(d,))
                q[0] = 0.0
                q /= np.linalg.norm(q)

                X0_q = group_affine_quantize(X0, bits=b, group_size=g)
                X_q = group_affine_quantize(X, bits=b, group_size=g)

                uniq_counts = [len(np.unique(np.round(X_q[i, 1:g], 6))) for i in range(min(32, n_vecs))]
                group1_unique_levels.append(float(np.mean(uniq_counts)))

                snr0 = float(np.sum(X0 * X0) / max(np.sum((X0_q - X0) ** 2), 1e-30))
                snra = float(np.sum(X * X) / max(np.sum((X_q - X) ** 2), 1e-30))
                emp_vec_snr_ratios.append(snr0 / max(snra, 1e-30))

                var0 = float(np.var((X0_q - X0) @ q))
                vara = float(np.var((X_q - X) @ q))
                emp_ip_var_ratios.append(vara / max(var0, 1e-30))

                X_rot = apply_rht(X, signs)
                q_rot = apply_rht(q, signs)
                inner_prod_invariance_err.append(float(np.max(np.abs((X_rot @ q_rot) - (X @ q)))))
                X_rot_q = group_affine_quantize(X_rot, bits=b, group_size=g)
                var_fwht = float(np.var((X_rot_q - X_rot) @ q_rot))
                fwht_ip_var_ratios.append(var_fwht / max(var0, 1e-30))

                X_unit_rot = X_rot / np.linalg.norm(X_rot, axis=-1, keepdims=True)
                per_vec_linf = np.max(np.abs(X_unit_rot), axis=-1)
                fwht_linf_max.append(float(np.max(per_vec_linf)))
                fwht_single_exceed_rates.append(float(np.mean(per_vec_linf > hoeffding_single_linf)))

            r1_over_sigma = max(alpha * math.sqrt(d), 1.0) + 1.0
            theory_ip_inf = ((g - 1) * (r1_over_sigma ** 2) + 4.0 * (d - g)) / (4.0 * (d - 1))

            e_sig_0 = d / 3.0
            e_sig_a = (d - 1) / 3.0 + (alpha ** 2) * d if alpha > 0.0 else d / 3.0
            e_noise_ratio = (g * (r1_over_sigma ** 2) + 4.0 * (d - g)) / (4.0 * d)
            theory_vec_snr_unif = e_noise_ratio * (e_sig_0 / e_sig_a)

            snr_rows.append(
                {
                    "d": d,
                    "hadamard_factors": "H_28xH_32",
                    "padding_overhead_pct": 0.0,
                    "g": g,
                    "b": b,
                    "alpha": alpha,
                    "outlier_over_bulk_half_range": round(alpha * math.sqrt(d), 3),
                    "outlier_over_bulk_rms": round(math.sqrt(3.0) * alpha * math.sqrt(d), 3),
                    "theory_ip_var_inflation": round(theory_ip_inf, 3),
                    "emp_ip_var_inflation_mean": round(float(np.mean(emp_ip_var_ratios)), 3),
                    "emp_ip_var_inflation_std": round(float(np.std(emp_ip_var_ratios)), 3),
                    "theory_vec_snr_collapse_unif": round(theory_vec_snr_unif, 3),
                    "emp_vec_snr_collapse_mean": round(float(np.mean(emp_vec_snr_ratios)), 3),
                    "group1_bulk_distinct_levels": round(float(np.mean(group1_unique_levels)), 2),
                    "fwht_ip_var_ratio_mean": round(float(np.mean(fwht_ip_var_ratios)), 3),
                    "fwht_delta_b_saved": round(
                        0.5
                        * math.log2(
                            max(float(np.mean(emp_ip_var_ratios)), 1e-12)
                            / max(float(np.mean(fwht_ip_var_ratios)), 1e-12)
                        ),
                        3,
                    ),
                    "fwht_max_linf_1280vecs": round(float(np.max(fwht_linf_max)), 5),
                    "hoeffding_union_linf_bound_1280vecs": round(hoeffding_union_linf, 5),
                    "hoeffding_single_vec_bound": round(hoeffding_single_linf, 5),
                    "fwht_single_vec_exceed_rate": round(float(np.mean(fwht_single_exceed_rates)), 5),
                    "max_ip_invariance_err": float(f"{np.max(inner_prod_invariance_err):.3e}"),
                }
            )

    breach_rows = []
    n_cat_b, m_b, rho_b, g_b = 128, 2, 0.96, 64
    n_groups_b = d // g_b  # 14 attention-head groups of size 64
    head_outlier_cols = np.arange(0, d, g_b)
    bulk_target_l2 = math.sqrt((d - 1) / 3.0)
    bulk_multi_l2 = math.sqrt((d - n_groups_b) / 3.0)
    for alpha in alphas:
        raw_acc, fwht_acc, per_head_raw_acc, per_head_fwht_acc = [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed * 54321 + int(alpha * 100))
            signs = rng.choice(np.array([-1.0, 1.0]), size=(d,))
            ra, fa, pra, pfa = [], [], [], []
            for _ in range(15):
                # (i) Single-channel outlier x_1 = alpha * sqrt(d) * sigma (exact same alpha grid & scale as snr_collapse_table)
                K_unit = rng.uniform(-1.0, 1.0, size=(n_cat_b, d))
                K_unit[:, 0] = 0.0
                K_unit /= np.linalg.norm(K_unit, axis=-1, keepdims=True)
                idx = m_b
                for m in range(m_b):
                    base = K_unit[m]
                    for _ in range(16):
                        orth = rng.uniform(-1.0, 1.0, size=(d,))
                        orth[0] = 0.0
                        orth -= np.dot(orth, base) * base
                        orth /= np.linalg.norm(orth)
                        K_unit[idx] = rho_b * base + math.sqrt(1.0 - rho_b * rho_b) * orth
                        idx += 1
                K_bulk = K_unit * bulk_target_l2
                Q = K_unit[:m_b] / bulk_target_l2
                K = K_bulk.copy()
                if alpha > 0.0:
                    K[:, 0] = alpha * math.sqrt(d)

                K_q = group_affine_quantize(K, bits=b, group_size=g_b)
                mr = eval_binding_metrics(Q, Q, K, K_q, np.arange(m_b), beta=80.0, tau=0.98)
                ra.append(mr["zero_crosstalk"])

                K_rot = apply_rht(K, signs)
                Q_rot = apply_rht(Q, signs)
                K_rot_q = group_affine_quantize(K_rot, bits=b, group_size=g_b)
                mf = eval_binding_metrics(Q_rot, Q_rot, K_rot, K_rot_q, np.arange(m_b), beta=80.0, tau=0.98)
                fa.append(mf["zero_crosstalk"])

                # (ii) Equal total outlier L2 energy (||x_out||_2 = alpha * sqrt(d)) split 1-per-head (alpha * sqrt(g) per group)
                Km_unit = rng.uniform(-1.0, 1.0, size=(n_cat_b, d))
                Km_unit[:, head_outlier_cols] = 0.0
                Km_unit /= np.linalg.norm(Km_unit, axis=-1, keepdims=True)
                idx = m_b
                for m in range(m_b):
                    base = Km_unit[m]
                    for _ in range(16):
                        orth = rng.uniform(-1.0, 1.0, size=(d,))
                        orth[head_outlier_cols] = 0.0
                        orth -= np.dot(orth, base) * base
                        orth /= np.linalg.norm(orth)
                        Km_unit[idx] = rho_b * base + math.sqrt(1.0 - rho_b * rho_b) * orth
                        idx += 1
                Km = Km_unit * bulk_multi_l2
                Qm = Km_unit[:m_b] / bulk_multi_l2
                if alpha > 0.0:
                    Km[:, head_outlier_cols] = alpha * math.sqrt(g_b)
                Km_q = group_affine_quantize(Km, bits=b, group_size=g_b)
                pra.append(eval_binding_metrics(Qm, Qm, Km, Km_q, np.arange(m_b), beta=80.0, tau=0.98)["zero_crosstalk"])
                Km_rot = apply_rht(Km, signs)
                Qm_rot = apply_rht(Qm, signs)
                Km_rot_q = group_affine_quantize(Km_rot, bits=b, group_size=g_b)
                pfa.append(eval_binding_metrics(Qm_rot, Qm_rot, Km_rot, Km_rot_q, np.arange(m_b), beta=80.0, tau=0.98)["zero_crosstalk"])

            raw_acc.append(float(np.mean(ra)))
            fwht_acc.append(float(np.mean(fa)))
            per_head_raw_acc.append(float(np.mean(pra)))
            per_head_fwht_acc.append(float(np.mean(pfa)))
        breach_rows.append(
            {
                "alpha": alpha,
                "outlier_over_bulk_half_range": round(alpha * math.sqrt(d), 3),
                "outlier_over_bulk_rms": round(math.sqrt(3.0) * alpha * math.sqrt(d), 3),
                "rho": rho_b,
                "raw_4bit_binding_acc": round(float(np.mean(raw_acc)), 4),
                "raw_4bit_binding_std": round(float(np.std(raw_acc)), 4),
                "fwht_4bit_binding_acc": round(float(np.mean(fwht_acc)), 4),
                "fwht_4bit_binding_std": round(float(np.std(fwht_acc)), 4),
                "per_head_raw_4bit_binding_acc": round(float(np.mean(per_head_raw_acc)), 4),
                "per_head_raw_4bit_binding_std": round(float(np.std(per_head_raw_acc)), 4),
                "per_head_fwht_4bit_binding_acc": round(float(np.mean(per_head_fwht_acc)), 4),
                "per_head_fwht_4bit_binding_std": round(float(np.std(per_head_fwht_acc)), 4),
            }
        )

    global_max_ip_inv_err = max(r["max_ip_invariance_err"] for r in snr_rows)
    return {
        "global_max_ip_invariance_err": global_max_ip_inv_err,
        "snr_collapse_table": snr_rows,
        "margin_breach_recovery": breach_rows,
    }


def to_bf16_sim(x: np.ndarray) -> np.ndarray:
    f32 = np.asarray(x, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    bf16_u32 = (u32 + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_u32.view(np.float32).astype(np.float64)


def solve_exact_finite_rate_bit_gap(b_bb: float, ratio_c_over_eta: float) -> float:
    target = ratio_c_over_eta * ((2.0 ** b_bb - 1.0) ** 3) / (2.0 ** b_bb)
    lo, hi = 0.5, 32.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = ((2.0 ** mid - 1.0) ** 3) / (2.0 ** mid)
        if val < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) - b_bb


def run_experiment_c() -> Dict:
    d = 896
    n_cat = 128
    m_slots = 4
    rho = 0.96
    gamma = 1.0 - rho
    kappa = 15
    g = 64
    beta = 80.0  # beta * gamma = 3.20 > 2 * ln(4) = 2.7726
    tau = 0.98

    bf16_at_2m9 = float(to_bf16_sim(np.array([1.0 - 2.0 ** (-9)]))[0])
    bf16_at_2m8 = float(to_bf16_sim(np.array([1.0 - 2.0 ** (-8)]))[0])
    assert bf16_at_2m9 == 1.0 and bf16_at_2m8 == 0.99609375

    rows = []
    for d_head in [128, 256]:
        p_head = 2 * d_head * d
        p_bb = 300_000_000
        eta_param = p_head / p_bb
        mem_overhead_pct = eta_param * (32 - 4) / 4.0 * 100.0

        acc = {
            name: {"logit_var": [], "zc": [], "dg": [], "flip": [], "underflow_rate": []}
            for name in ("asym_fp32_head", "sym_4bit_head", "sym_4bit_head_bf16_prob")
        }

        for seed in SEEDS:
            rng = np.random.default_rng(seed * 31337 + d_head)
            seed_acc = {name: {"lv": [], "zc": [], "dg": [], "fl": [], "uf": []} for name in acc}
            for _ in range(15):
                sv = np.linspace(math.sqrt(3.0), 1.0 / math.sqrt(3.0), d_head)

                Aq = rng.standard_normal((d_head, d))
                Uq, _, Vtq = np.linalg.svd(Aq, full_matrices=False)
                W_q = (Uq * sv[None, :]) @ Vtq
                W_q_pinv = Vtq.T @ ((1.0 / sv)[:, None] * Uq.T)
                W_q_q4 = group_affine_quantize(W_q, bits=4, group_size=g)

                Ak = rng.standard_normal((d_head, d))
                Uk, _, Vtk = np.linalg.svd(Ak, full_matrices=False)
                W_k = (Uk * sv[None, :]) @ Vtk
                W_k_pinv = Vtk.T @ ((1.0 / sv)[:, None] * Uk.T)
                W_k_q4 = group_affine_quantize(W_k, bits=4, group_size=g)

                K_h, Q_h, targets = build_near_neighbor_catalog(rng, n_cat, d_head, m_slots, rho, kappa)
                K_d = K_h @ W_k_pinv.T
                Q_d = Q_h @ W_q_pinv.T

                K_d_q4 = group_affine_quantize(K_d, bits=4, group_size=g)
                Q_d_q4 = group_affine_quantize(Q_d, bits=4, group_size=g)

                Z_clean = beta * (Q_h @ K_h.T - tau)
                non_t = np.ones(n_cat, dtype=bool)
                non_t[targets] = False

                Qh_A = Q_d_q4 @ W_q.T
                Kh_A = K_d_q4 @ W_k.T
                Qh_A /= np.linalg.norm(Qh_A, axis=-1, keepdims=True)
                Kh_A /= np.linalg.norm(Kh_A, axis=-1, keepdims=True)
                Z_A = beta * (Qh_A @ Kh_A.T - tau)
                L_A = np.sum(softplus_stable(Z_A), axis=0)
                P_A = -np.expm1(-L_A)
                dg_A = 1.0 if float(np.min(P_A[targets]) - np.max(P_A[non_t])) > 0.0 else 0.0
                zc_A = 1.0 if all(Z_A[m, targets[m]] > np.max(Z_A[m, non_t]) for m in range(m_slots)) else 0.0
                seed_acc["asym_fp32_head"]["lv"].append(float(np.var(Z_A - Z_clean)))
                seed_acc["asym_fp32_head"]["zc"].append(zc_A)
                seed_acc["asym_fp32_head"]["dg"].append(dg_A)
                seed_acc["asym_fp32_head"]["fl"].append(1.0 - dg_A)
                seed_acc["asym_fp32_head"]["uf"].append(0.0)

                Qh_B = Q_d_q4 @ W_q_q4.T
                Kh_B = K_d_q4 @ W_k_q4.T
                Qh_B /= np.linalg.norm(Qh_B, axis=-1, keepdims=True)
                Kh_B /= np.linalg.norm(Kh_B, axis=-1, keepdims=True)
                Z_B = beta * (Qh_B @ Kh_B.T - tau)
                L_B = np.sum(softplus_stable(Z_B), axis=0)
                P_B = -np.expm1(-L_B)
                dg_B = 1.0 if float(np.min(P_B[targets]) - np.max(P_B[non_t])) > 0.0 else 0.0
                zc_B = 1.0 if all(Z_B[m, targets[m]] > np.max(Z_B[m, non_t]) for m in range(m_slots)) else 0.0
                seed_acc["sym_4bit_head"]["lv"].append(float(np.var(Z_B - Z_clean)))
                seed_acc["sym_4bit_head"]["zc"].append(zc_B)
                seed_acc["sym_4bit_head"]["dg"].append(dg_B)
                seed_acc["sym_4bit_head"]["fl"].append(1.0 - dg_B)
                seed_acc["sym_4bit_head"]["uf"].append(0.0)

                Z_B_bf16 = to_bf16_sim(Z_B)
                p_bf16 = to_bf16_sim(1.0 / (1.0 + np.exp(-np.clip(Z_B_bf16, -40.0, 40.0))))
                one_minus_p = to_bf16_sim(1.0 - p_bf16)
                prod_surv = np.ones(n_cat, dtype=np.float64)
                for m in range(m_slots):
                    prod_surv = to_bf16_sim(prod_surv * one_minus_p[m])
                P_B2 = to_bf16_sim(1.0 - prod_surv)
                uf_rate = float(np.mean((P_B2[non_t] == 0.0) & (P_B[non_t] > 0.0)))
                dg_B2 = 1.0 if float(np.min(P_B2[targets]) - np.max(P_B2[non_t])) > 0.0 else 0.0
                seed_acc["sym_4bit_head_bf16_prob"]["lv"].append(float(np.var(Z_B_bf16 - Z_clean)))
                seed_acc["sym_4bit_head_bf16_prob"]["zc"].append(zc_B)
                seed_acc["sym_4bit_head_bf16_prob"]["dg"].append(dg_B2)
                seed_acc["sym_4bit_head_bf16_prob"]["fl"].append(1.0 - dg_B2)
                seed_acc["sym_4bit_head_bf16_prob"]["uf"].append(uf_rate)

            for name in acc:
                acc[name]["logit_var"].append(float(np.mean(seed_acc[name]["lv"])))
                acc[name]["zc"].append(float(np.mean(seed_acc[name]["zc"])))
                acc[name]["dg"].append(float(np.mean(seed_acc[name]["dg"])))
                acc[name]["flip"].append(float(np.mean(seed_acc[name]["fl"])))
                acc[name]["underflow_rate"].append(float(np.mean(seed_acc[name]["uf"])))

        var_a = float(np.mean(acc["asym_fp32_head"]["logit_var"]))
        var_b = float(np.mean(acc["sym_4bit_head"]["logit_var"]))
        snr_gain_ratio = var_b / max(var_a, 1e-30)
        c_head_over_c_bb_emp = max(snr_gain_ratio - 1.0, 1e-12)
        snr_gain_db = 10.0 * math.log10(max(snr_gain_ratio, 1e-12))

        bit_gap_hr_analytical_c1 = 0.5 * math.log2(1.0 / eta_param)
        bit_gap_hr_emp = 0.5 * math.log2(c_head_over_c_bb_emp / eta_param)
        bit_gap_exact_finite_rate = solve_exact_finite_rate_bit_gap(4.0, c_head_over_c_bb_emp / eta_param)

        rows.append(
            {
                "d_backbone": d,
                "d_head": d_head,
                "rho": rho,
                "beta": beta,
                "beta_gamma": round(beta * gamma, 3),
                "two_ln_M": round(2.0 * math.log(m_slots), 4),
                "p_head": p_head,
                "eta_param_pct": round(eta_param * 100.0, 4),
                "fp32_head_mem_overhead_pct": round(mem_overhead_pct, 4),
                "asym_logit_var": round(var_a, 5),
                "sym_logit_var": round(var_b, 5),
                "c_head_over_c_bb_theory": 1.0,
                "c_head_over_c_bb_emp": round(c_head_over_c_bb_emp, 4),
                "snr_gain_ratio": round(snr_gain_ratio, 3),
                "snr_gain_db": round(snr_gain_db, 2),
                "asym_woguard_pass": round(float(np.mean(acc["asym_fp32_head"]["dg"])), 4),
                "sym_woguard_pass": round(float(np.mean(acc["sym_4bit_head"]["dg"])), 4),
                "sym_bf16_woguard_pass": round(float(np.mean(acc["sym_4bit_head_bf16_prob"]["dg"])), 4),
                "asym_threshold_flip_rate": round(float(np.mean(acc["asym_fp32_head"]["flip"])), 4),
                "sym_threshold_flip_rate": round(float(np.mean(acc["sym_4bit_head"]["flip"])), 4),
                "bf16_prob_underflow_rate": round(float(np.mean(acc["sym_4bit_head_bf16_prob"]["underflow_rate"])), 4),
                "theory_optimal_bit_gap_hr_c1": round(bit_gap_hr_analytical_c1, 2),
                "theory_optimal_bit_gap_hr_emp": round(bit_gap_hr_emp, 2),
                "theory_optimal_bit_gap_exact_finite_rate": round(bit_gap_exact_finite_rate, 2),
                "finite_rate_vs_hr_deviation_bits": round(bit_gap_exact_finite_rate - bit_gap_hr_emp, 3),
            }
        )

    return {
        "bf16_exact_threshold_check": {
            "p_threshold": 2.0 ** (-9),
            "logit_threshold": round(-math.log(511.0), 6),
            "bf16_1_minus_2m9": bf16_at_2m9,
            "bf16_1_minus_2m8": bf16_at_2m8,
        },
        "asymmetric_precision_table": rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    exp_a = run_experiment_a()
    t1 = time.perf_counter()
    exp_b = run_experiment_b()
    t2 = time.perf_counter()
    exp_c = run_experiment_c()
    t3 = time.perf_counter()

    rss = peak_rss_mib()
    results = {
        "meta": {
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "seeds": SEEDS,
            "pure_cpu_verified": ("torch" not in sys.modules and "mlx" not in sys.modules),
            "zero_padding_kronecker_hadamard": True,
            "peak_rss_mib": round(rss, 2),
            "runtime_sec": {
                "exp_a_phase_transition": round(t1 - t0, 2),
                "exp_b_outlier_fwht": round(t2 - t1, 2),
                "exp_c_asymmetric_head": round(t3 - t2, 2),
                "total": round(t3 - t0, 2),
            },
        },
        "experiment_a_phase_transition": exp_a,
        "experiment_b_outlier_and_fwht": exp_b,
        "experiment_c_asymmetric_precision": exp_c,
    }

    out_path = Path(__file__).resolve().parent / "results_quantized_capacity.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path} | total={t3 - t0:.2f}s | peak_rss={rss:.2f} MiB")


if __name__ == "__main__":
    main()
