#!/usr/bin/env python3
"""
Phase 1 Pure-CPU Numerical Verification Suite (Audit-Remediated):
Multi-Slot Selective Conformal Calibration & Zero-Miss Adaptive MCP Tool Pruning

Key Scientific & Audit Discipline:
  - 100% pure CPU (OMP/VECLIB/OPENBLAS/MKL=2, CUDA_VISIBLE_DEVICES=""), zero GPU/MPS/MLX/regex.
  - 5 independent seeds (42..46).
  - Strict 3-way stream separation:
      * `train` (n=1500): fit logistic probability estimators ONLY (separate features for Multi-Slot vs RAG).
      * `cal`   (n=2000): fit conformal pruning quantiles (on ID cal) & Lagrangian safety multiplier lambda_FE ONLY.
      * `test`  (n=2000): held-out final evaluation ONLY (zero parameter fitting, zero oracle leakage).
  - Exact extended-real conformal set fallback: K_hat(X; +inf) := [N] (full catalog fallback), closing empty-slot edge case.
  - Realistic near-neighbor cousin tools + noisy continuous free-form generation cue z_gen (zero boolean oracle leak).
  - Controlled slot-drop ablation testing k_hat < k_true across p_drop in {0.00, 0.01, 0.03, 0.06}.
"""

import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import beta as beta_dist
from scipy.stats import norm

for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SEEDS = [42, 43, 44, 45, 46]
N_TOOLS = 500
N_DOMAINS = 25
TOOLS_PER_DOMAIN = N_TOOLS // N_DOMAINS  # 20 near-neighbor tools per MCP server
N_OOV_TOOLS = 50
EMBED_DIM = 128
M_SLOTS = 8
K_VALUES = [1, 2, 3, 4, 5, 6]
MONDRIAN_CAP = 6  # Observable Mondrian taxonomy G(x) = min(max(k_hat(x), 1), 6) in {1..6}
ALPHAS = [0.01, 0.02, 0.05, 0.10]

N_TRAIN = 1500
N_CAL = 3000
N_TEST = 2000
P_OOV = 0.20
P_SLOT_DROP_MAIN = 0.0  # Full-recall Dual-State Gate baseline; k_hat < k_true tested in slot_drop_ablation
RAW_CONF_TEMP = 0.22    # Uncalibrated neural confidence temperature (<1, Guo et al. 2017) before `cal` risk control

# Asymmetric Operational Cost Matrix (Problem 3: C_FE = 6.0 >> C_cloud(|K|) ~ 0.31 >> C_loc = 0.01)
COSTS = {
    "C_loc": 0.01,
    "c0_cloud": 0.22,
    "c1_per_tool": 0.02,
    "C_ask_oov": 0.05,
    "C_FA": 1.50,
    "C_miss": 10.00,
    "C_FE": 6.00,
    "gamma_hall": 0.25,
}


def peak_rss_mib() -> float:
    """Return process peak RSS in MiB (macOS ru_maxrss is in bytes, Linux in KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile: ceil((1-alpha)*(n+1))-th order stat, or +inf."""
    n = len(scores)
    if n == 0:
        return float("inf")
    k_idx = int(math.ceil((1.0 - alpha) * (n + 1)))
    if k_idx > n:
        return float("inf")
    k_idx = max(1, k_idx)
    sorted_s = np.sort(scores)
    return float(sorted_s[k_idx - 1])


def pruned_mask_from_slot_nonconformity(r_slots: np.ndarray, q: float) -> np.ndarray:
    """
    Exact implementation of K_hat(X; q) under Lemma 1.2 repaired boundary convention:
      - If q == +inf: K_hat(X; +inf) := [N] (full-catalog fallback, even if active slots A(X) == empty).
      - Else if A(X) == empty (r_slots.shape[0] == 0): K_hat(X; q) := empty set.
      - Else: union_{m in A(X)} {y in [N] : r_m(X, y) <= q}.
    """
    if math.isinf(q) and q > 0:
        return np.ones(N_TOOLS, dtype=np.bool_)
    if r_slots.shape[0] == 0:
        return np.zeros(N_TOOLS, dtype=np.bool_)
    return np.min(r_slots, axis=0) <= q


def pruned_mask_from_rag_nonconformity(r_rag: np.ndarray, q: float) -> np.ndarray:
    if math.isinf(q) and q > 0:
        return np.ones(N_TOOLS, dtype=np.bool_)
    return r_rag <= q


def beta_lower_bound(n_cal: int, alpha: float, delta: float = 0.05) -> float:
    """Vovk (2012) exact training-conditional Beta lower bound at confidence 1 - delta."""
    ell = int(math.floor(alpha * (n_cal + 1)))
    if ell <= 0:
        return 1.0
    if ell >= n_cal + 1:
        return 0.0
    return float(beta_dist.ppf(delta, n_cal + 1 - ell, ell))


def run_counterexample_fwer(seeds: list[int]) -> dict:
    """
    Problem 1A: Active Counterexamples for Naive Per-Slot Marginal Conformal Calibration.
    Includes exact analytical population root q* for Theorem 1.1(3).
    """
    alpha = 0.05
    n_cal_ce = 4000
    n_test_ce = 4000
    disjoint_results = {str(k): [] for k in [1, 2, 4, 6, 8]}
    indep_results = {str(k): [] for k in [1, 2, 4, 6, 8]}
    interference_k8 = []

    # Exact analytical root for Theorem 1.1(3): (1/3)*Phi(q*) + (2/3)*Phi(q* - 0.65) = 0.95
    q_star_exact = float(brentq(lambda q: (1.0 / 3.0) * norm.cdf(q) + (2.0 / 3.0) * norm.cdf(q - 0.65) - 0.95, 0.0, 5.0))
    cov_k8_exact = float(norm.cdf(q_star_exact - 0.65) ** 8)

    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)

        for k in [1, 2, 4, 6, 8]:
            u_cal = rng.uniform(0.0, 1.0, size=n_cal_ce)
            u_test = rng.uniform(0.0, 1.0, size=n_test_ce)
            eps_cal = rng.uniform(0.0, 1e-4, size=(n_cal_ce, k))
            eps_test = rng.uniform(0.0, 1e-4, size=(n_test_ce, k))

            s_cal_disj = np.zeros((n_cal_ce, k))
            s_test_disj = np.zeros((n_test_ce, k))
            for m in range(k):
                lo, hi = m * alpha, (m + 1) * alpha
                s_cal_disj[:, m] = ((u_cal >= lo) & (u_cal < hi)).astype(float) + eps_cal[:, m]
                s_test_disj[:, m] = ((u_test >= lo) & (u_test < hi)).astype(float) + eps_test[:, m]

            q_disj = np.array([conformal_quantile(s_cal_disj[:, m], alpha) for m in range(k)])
            cov_disj = float(np.mean(np.all(s_test_disj <= q_disj[None, :], axis=1)))
            disjoint_results[str(k)].append(cov_disj)

            s_cal_ind = rng.uniform(0.0, 1.0, size=(n_cal_ce, k))
            s_test_ind = rng.uniform(0.0, 1.0, size=(n_test_ce, k))
            q_ind = np.array([conformal_quantile(s_cal_ind[:, m], alpha) for m in range(k)])
            cov_ind = float(np.mean(np.all(s_test_ind <= q_ind[None, :], axis=1)))
            indep_results[str(k)].append(cov_ind)

        is_hard_cal = rng.uniform(0.0, 1.0, size=n_cal_ce) < 0.20
        slot_scores_pooled = []
        for i in range(n_cal_ce):
            if not is_hard_cal[i]:
                slot_scores_pooled.append(rng.normal(0.0, 1.0))
            else:
                slot_scores_pooled.extend(rng.normal(0.65, 1.0, size=8).tolist())
        q_pooled = conformal_quantile(np.array(slot_scores_pooled), alpha)
        test_k8_scores = rng.normal(0.65, 1.0, size=(n_test_ce, 8))
        cov_k8_interf = float(np.mean(np.all(test_k8_scores <= q_pooled, axis=1)))
        interference_k8.append(cov_k8_interf)

    return {
        "alpha": alpha,
        "disjoint_coupling": {
            k: {
                "mean_cov": float(np.mean(v)),
                "std_cov": float(np.std(v, ddof=1)),
                "theory_exact": max(0.0, 1.0 - int(k) * alpha),
            }
            for k, v in disjoint_results.items()
        },
        "independent_slots": {
            k: {
                "mean_cov": float(np.mean(v)),
                "std_cov": float(np.std(v, ddof=1)),
                "theory_exact": (1.0 - alpha) ** int(k),
            }
            for k, v in indep_results.items()
        },
        "cross_slot_interference_k8": {
            "q_star_analytical": q_star_exact,
            "theory_exact_asymptotic": cov_k8_exact,
            "mean_cov": float(np.mean(interference_k8)),
            "std_cov": float(np.std(interference_k8, ddof=1)),
            "fwer_bound_1_minus_k_alpha": 1.0 - 8 * alpha,
            "strictly_worse_than_1_minus_k_alpha": bool(
                cov_k8_exact < 1.0 - 8 * alpha and np.mean(interference_k8) < 1.0 - 8 * alpha
            ),
        },
    }


def build_catalog(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build N = 500 unit-norm MCP tool embeddings in R^128 across 25 server domains:
      - Orthonormal domain centroids c_1..c_25, residual subspace C^perp (dim 103) matching Theorem 2.2.
      - Standard intra-domain tools have eta = 0.65; plus 3 pairs per domain of ultra-close cousin tools
        (cosine ~ 0.94, e.g. get_issue vs list_issue_comments) creating genuine local top-1 confusion.
      - 50 OOV tools (25 near-domain cousins with eta=0.52, 25 genuinely novel tools).
    """
    raw_centroids = rng.normal(0.0, 1.0, size=(N_DOMAINS, EMBED_DIM))
    q_mat, _ = np.linalg.qr(raw_centroids.T)
    centroids = q_mat[:, :N_DOMAINS].T  # (25, 128) exact orthonormal

    def sample_c_perp() -> np.ndarray:
        u = rng.normal(0.0, 1.0, size=EMBED_DIM)
        u -= centroids.T @ (centroids @ u)
        return u / np.linalg.norm(u)

    eta_dom = 0.65
    alpha_c = math.sqrt(eta_dom)
    beta_c = math.sqrt(1.0 - eta_dom)

    tools = np.zeros((N_TOOLS, EMBED_DIM), dtype=np.float64)
    tool_domains = np.zeros(N_TOOLS, dtype=np.int32)
    for g in range(N_DOMAINS):
        for j in range(TOOLS_PER_DOMAIN):
            idx = g * TOOLS_PER_DOMAIN + j
            if j in (1, 3, 5, 7):
                # Ultra-close cousin of tool (j-1) in the same MCP server (cosine ~ 0.955)
                prev_u = (tools[idx - 1] - alpha_c * centroids[g]) / beta_c
                perturb = sample_c_perp()
                perturb -= np.dot(perturb, prev_u) * prev_u
                perturb /= np.linalg.norm(perturb)
                u = math.sqrt(0.88) * prev_u + math.sqrt(0.12) * perturb
                u /= np.linalg.norm(u)
            else:
                u = sample_c_perp()
            v = alpha_c * centroids[g] + beta_c * u
            tools[idx] = v / np.linalg.norm(v)
            tool_domains[idx] = g

    oov_tools = np.zeros((N_OOV_TOOLS, EMBED_DIM), dtype=np.float64)
    for j in range(N_OOV_TOOLS):
        if j < N_OOV_TOOLS // 2:
            g = j % N_DOMAINS
            u = sample_c_perp()
            v = math.sqrt(0.52) * centroids[g] + math.sqrt(0.48) * u
            oov_tools[j] = v / np.linalg.norm(v)
        else:
            u = sample_c_perp()
            oov_tools[j] = u

    return tools, tool_domains, oov_tools


def generate_stream(
    rng: np.random.Generator,
    n_samples: int,
    tools: np.ndarray,
    oov_tools: np.ndarray,
    p_slot_drop: float = P_SLOT_DROP_MAIN,
) -> dict:
    """
    Generate an exchangeable query stream (80% ID, 20% OOV, k in {1..6}, 25% latent needs_cloud_gen).
    Test-time observable quantities contain ZERO ground-truth labels:
      - Noisy continuous syntactic complexity score `z_gen_score` (overlap ~6% between structured & free-form);
      - Single-Vector RAG cosine vector (500,);
      - Multi-Slot cosine matrix (k_hat, 500) with realistic spurious-slot (2%) and slot-drop (p_slot_drop) rates.
    """
    is_oov = rng.uniform(0.0, 1.0, size=n_samples) < P_OOV
    k_true = rng.integers(1, 7, size=n_samples)
    needs_cloud_gen = rng.uniform(0.0, 1.0, size=n_samples) < 0.25

    # Observable noisy syntactic complexity cue (NO boolean oracle leak; continuous overlap noise!)
    z_gen_score = np.where(
        needs_cloud_gen,
        rng.normal(+1.42, 0.80, size=n_samples),
        rng.normal(-1.42, 0.80, size=n_samples),
    )

    rag_scores = np.zeros((n_samples, N_TOOLS), dtype=np.float32)
    slot_scores = np.full((n_samples, M_SLOTS, N_TOOLS), -2.0, dtype=np.float32)
    k_hat = np.zeros(n_samples, dtype=np.int32)
    y_true_list = []
    matched_target_per_slot = []  # For active slots on ID queries: which target y was bound (or -1 if spurious)

    min_top1_cos = np.zeros(n_samples, dtype=np.float64)
    mean_top1_cos = np.zeros(n_samples, dtype=np.float64)
    min_top12_gap = np.zeros(n_samples, dtype=np.float64)
    min_gcat = np.zeros(n_samples, dtype=np.float64)
    ms_pred_sets = []
    ms_local_exact_id = np.zeros(n_samples, dtype=np.bool_)

    tau_dst_ref = 0.72
    delta_gap_ref = 0.06

    for i in range(n_samples):
        k = int(k_true[i])
        oov_flag = bool(is_oov[i])
        doms = rng.choice(N_DOMAINS, size=k, replace=False)
        target_vecs = []
        y_ids = []

        if oov_flag:
            n_oov_slots = 1 if (k == 1 or rng.uniform() < 0.75) else 2
            n_id_slots = k - n_oov_slots
            for a in range(n_id_slots):
                tid = int(doms[a] * TOOLS_PER_DOMAIN + rng.integers(0, TOOLS_PER_DOMAIN))
                y_ids.append(tid)
                target_vecs.append(tools[tid])
            oov_idx = rng.choice(N_OOV_TOOLS, size=n_oov_slots, replace=False)
            for oid in oov_idx:
                y_ids.append(-1 - int(oid))
                target_vecs.append(oov_tools[int(oid)])
        else:
            for a in range(k):
                tid = int(doms[a] * TOOLS_PER_DOMAIN + rng.integers(0, TOOLS_PER_DOMAIN))
                y_ids.append(tid)
                target_vecs.append(tools[tid])

        y_true_list.append(y_ids)
        target_mat = np.stack(target_vecs, axis=0)

        if rng.uniform() < 0.70:
            sigma_ang = rng.uniform(0.20, 0.36)
        else:
            sigma_ang = rng.uniform(0.42, 0.74)
        per_coord_std = sigma_ang / math.sqrt(EMBED_DIM)

        # 1. Single-Vector Dense RAG
        q_rag = np.sum(target_mat, axis=0)
        q_rag /= np.linalg.norm(q_rag)
        q_rag = q_rag + rng.normal(0.0, per_coord_std, size=EMBED_DIM)
        q_rag /= np.linalg.norm(q_rag)
        rag_scores[i] = (tools @ q_rag).astype(np.float32)

        # 2. Multi-Slot Router (M = 8) with controlled slot-drop & spurious-slot events
        kept_indices = list(range(k))
        if k >= 2 and p_slot_drop > 0.0 and rng.uniform() < p_slot_drop:
            drop_pos = int(rng.integers(0, k))
            kept_indices.pop(drop_pos)

        mean_all = np.mean(target_mat, axis=0)
        active_vecs = []
        slot_targets = []
        for a in kept_indices:
            eps = rng.normal(0.0, per_coord_std, size=EMBED_DIM)
            # Mild cross-clause residual bleed (0.06)
            v = 0.94 * target_mat[a] + 0.06 * mean_all + eps
            v /= np.linalg.norm(v)
            active_vecs.append(v)
            slot_targets.append(y_ids[a])

        # Small 2% chance of an extra noisy slot opening
        if rng.uniform() < 0.02 and len(active_vecs) < M_SLOTS:
            v = rng.normal(0.0, 1.0, size=EMBED_DIM)
            v /= np.linalg.norm(v)
            active_vecs.append(v)
            slot_targets.append(-999)

        n_active = len(active_vecs)
        k_hat[i] = n_active
        matched_target_per_slot.append(slot_targets)

        if n_active > 0:
            slot_mat = np.stack(active_vecs, axis=0)
            sim = slot_mat @ tools.T
            slot_scores[i, :n_active, :] = sim.astype(np.float32)

            part = np.partition(sim, -2, axis=1)
            top1 = part[:, -1]
            top2 = part[:, -2]
            gaps = top1 - top2
            gcat_slots = np.minimum(top1 - tau_dst_ref, gaps - delta_gap_ref)

            min_top1_cos[i] = float(np.min(top1))
            mean_top1_cos[i] = float(np.mean(top1))
            min_top12_gap[i] = float(np.min(gaps))
            min_gcat[i] = float(np.min(gcat_slots))
            pred_set = set(int(x) for x in np.argmax(sim, axis=1))
        else:
            min_top1_cos[i] = -1.0
            mean_top1_cos[i] = -1.0
            min_top12_gap[i] = 0.0
            min_gcat[i] = -2.0
            pred_set = set()

        ms_pred_sets.append(pred_set)
        if (not oov_flag) and (not needs_cloud_gen[i]) and (pred_set == set(y_ids)):
            ms_local_exact_id[i] = True

    # Build RAG-only observable features (zero Multi-Slot information!)
    part_rag = np.partition(rag_scores, -6, axis=1)
    rag_top6_sorted = np.sort(part_rag[:, -6:], axis=1)  # ascending: [:, -1] is top1, [:, -2] is top2, [:, 0] is top6
    rag_top1 = rag_top6_sorted[:, -1].astype(np.float64)
    rag_gap12 = (rag_top6_sorted[:, -1] - rag_top6_sorted[:, -2]).astype(np.float64)
    rag_gap16 = (rag_top6_sorted[:, -1] - rag_top6_sorted[:, 0]).astype(np.float64)
    rag_cnt_035 = np.sum(rag_scores > 0.35, axis=1).astype(np.float64)
    rag_cnt_055 = np.sum(rag_scores > 0.55, axis=1).astype(np.float64)

    feat_ms = np.column_stack([
        min_top1_cos,
        mean_top1_cos,
        min_top12_gap,
        min_gcat,
        k_hat.astype(np.float64),
        z_gen_score,
    ])
    feat_rag = np.column_stack([
        rag_top1,
        rag_gap12,
        rag_gap16,
        rag_cnt_035,
        rag_cnt_055,
        z_gen_score,
    ])

    return {
        "is_oov": is_oov,
        "k_true": k_true,
        "y_true": y_true_list,
        "matched_target_per_slot": matched_target_per_slot,
        "needs_cloud_gen": needs_cloud_gen,
        "z_gen_score": z_gen_score,
        "rag_scores": rag_scores,
        "slot_scores": slot_scores,
        "k_hat": k_hat,
        "feat_ms": feat_ms,
        "feat_rag": feat_rag,
        "ms_local_exact_id": ms_local_exact_id,
    }


def evaluate_rag_local_exact(stream: dict, tau_rag_loc: float) -> np.ndarray:
    """Evaluate Single-Vector RAG's own local deterministic execution accuracy using ONLY rag_scores."""
    n = len(stream["is_oov"])
    exact = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if stream["is_oov"][i] or stream["needs_cloud_gen"][i]:
            continue
        scores_i = stream["rag_scores"][i]
        above = np.where(scores_i >= tau_rag_loc)[0]
        if len(above) == 0:
            pred_set = {int(np.argmax(scores_i))}
        elif len(above) > M_SLOTS:
            top_m = np.argpartition(scores_i, -M_SLOTS)[-M_SLOTS:]
            pred_set = set(int(x) for x in top_m)
        else:
            pred_set = set(int(x) for x in above)
        if pred_set == set(stream["y_true"][i]):
            exact[i] = True
    return exact


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit standardized L2-regularized logistic regression strictly on `train` split."""
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0) + 1e-8
    Xs = (X - mu) / sd
    n, p = Xs.shape
    Xb = np.column_stack([np.ones(n), Xs])

    def loss_and_grad(w):
        z = np.clip(Xb @ w, -35.0, 35.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        loss = -np.mean(y * np.log(prob + 1e-12) + (1.0 - y) * np.log(1.0 - prob + 1e-12))
        reg = 0.5 * l2 * np.sum(w[1:] ** 2)
        grad = (Xb.T @ (prob - y)) / n
        grad[1:] += l2 * w[1:]
        return loss + reg, grad

    res = minimize(loss_and_grad, np.zeros(p + 1), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


def predict_logistic(
    model: tuple[np.ndarray, np.ndarray, np.ndarray], X: np.ndarray, temp: float = 1.0
) -> np.ndarray:
    w, mu, sd = model
    Xs = (X - mu) / sd
    Xb = np.column_stack([np.ones(len(Xs)), Xs])
    # Use float64 up to +-500 without artificial 35.0 tie-clipping so top-end ranking is preserved
    z = np.clip((Xb @ w) / temp, -500.0, 500.0)
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def mondrian_stratum(kh: int) -> int:
    """Observable capped Mondrian stratum G(x) = min(max(k_hat(x), 1), MONDRIAN_CAP) in {1..6}."""
    return min(max(int(kh), 1), MONDRIAN_CAP)


def calibrate_lambda_fe_on_cal(
    p_loc_cal: np.ndarray,
    p_oov_cal: np.ndarray,
    ksize_cal: np.ndarray,
    local_exact_cal: np.ndarray,
    alpha_fe: float,
    alpha_miss: float,
    two_state_only: bool = False,
) -> float:
    """
    Calibrate Lagrangian multiplier lambda_FE >= 0 strictly on `cal` (using actual ksize_cal!)
    to control expected selective false-execution risk P(FE | action == LOCAL_EXEC) <= alpha_fe
    via finite-sample Conformal Risk Control estimator (n_err + 1) / (n_loc + 1) <= alpha_fe.
    """
    c = COSTS
    c_cloud_cal = c["c0_cloud"] + c["c1_per_tool"] * ksize_cal.astype(np.float64)
    r_ask = c["C_ask_oov"] * p_oov_cal + c["C_FA"] * (1.0 - p_oov_cal)
    r_esc = (
        c_cloud_cal
        + (1.0 - p_oov_cal) * alpha_miss * c["C_miss"]
        + p_oov_cal * (c["C_ask_oov"] + c["gamma_hall"] * (c["C_FE"] - c["C_ask_oov"]))
    )

    grid = np.concatenate([[0.0], np.geomspace(0.2, 500000.0, 240)])
    best_lam = float(grid[-1])
    for lam in grid:
        c_fe_tilde = c["C_FE"] + float(lam)
        r_loc = c["C_loc"] * p_loc_cal + c_fe_tilde * (1.0 - p_loc_cal)
        if two_state_only:
            loc_mask = r_loc <= r_esc
        else:
            loc_mask = (r_loc <= r_ask) & (r_loc <= r_esc)
        n_loc = int(np.sum(loc_mask))
        if n_loc == 0:
            best_lam = float(lam)
            break
        n_err = int(np.sum(loc_mask & (~local_exact_cal)))
        crc_sel = (n_err + 1.0) / (n_loc + 1.0)
        if crc_sel <= alpha_fe:
            best_lam = float(lam)
            break
    return best_lam


def evaluate_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    tools, _, oov_tools = build_catalog(rng)

    # Strict 3-way split: train -> classifiers; cal -> conformal quantiles & lambda_FE; test -> final metrics
    train = generate_stream(rng, N_TRAIN, tools, oov_tools, p_slot_drop=P_SLOT_DROP_MAIN)
    cal = generate_stream(rng, N_CAL, tools, oov_tools, p_slot_drop=P_SLOT_DROP_MAIN)
    test = generate_stream(rng, N_TEST, tools, oov_tools, p_slot_drop=P_SLOT_DROP_MAIN)

    id_cal_idx = np.where(~cal["is_oov"])[0]
    id_test_idx = np.where(~test["is_oov"])[0]

    # Verify OOV-contaminated calibration collapse (Remark in Thm 1.3):
    # If OOV queries (20%) were included in D_cal with S_max = +inf, q_{0.99} becomes +inf!
    s_contaminated_all_cal = np.array([
        float("inf") if cal["is_oov"][i] else (
            float("inf") if cal["k_hat"][i] == 0 else max(
                float(np.min(1.0 - cal["slot_scores"][i, : cal["k_hat"][i], y]))
                for y in cal["y_true"][i]
            )
        )
        for i in range(N_CAL)
    ])
    q_contaminated_01 = conformal_quantile(s_contaminated_all_cal, 0.01)
    oov_cal_collapse_to_inf = bool(math.isinf(q_contaminated_01))

    # --- Compute ID calibration nonconformity scores ---
    s_rag_cal = np.array([
        max(1.0 - float(cal["rag_scores"][i, y]) for y in cal["y_true"][i])
        for i in id_cal_idx
    ])

    s_max_cal = np.array([
        float("inf") if cal["k_hat"][i] == 0 else max(
            float(np.min(1.0 - cal["slot_scores"][i, : cal["k_hat"][i], y]))
            for y in cal["y_true"][i]
        )
        for i in id_cal_idx
    ])

    # Pooled per-slot scores on ID cal (active matched slots)
    per_slot_cal = []
    for i in id_cal_idx:
        kh = int(cal["k_hat"][i])
        for m_idx, y_t in enumerate(cal["matched_target_per_slot"][i]):
            if y_t >= 0 and m_idx < kh:
                per_slot_cal.append(float(1.0 - cal["slot_scores"][i, m_idx, y_t]))
    per_slot_cal = np.array(per_slot_cal)

    k_true_test_id = test["k_true"][id_test_idx]
    g_cal_id = np.array([mondrian_stratum(cal["k_hat"][i]) for i in id_cal_idx], dtype=np.int32)

    # --- Problem 1 & 2: Evaluate Pruning Methods across ALPHAS ---
    pruning_results = {}
    for alpha in ALPHAS:
        a_key = f"{alpha:.2f}"
        q_rag = conformal_quantile(s_rag_cal, alpha)
        q_naive_slot = conformal_quantile(per_slot_cal, alpha)
        q_max_slot = conformal_quantile(s_max_cal, alpha)

        q_bonf_by_k = {
            g: conformal_quantile(per_slot_cal, alpha / max(g, 1))
            for g in range(0, M_SLOTS + 1)
        }

        # Strict distribution-free Mondrian-k CP on observable G(x) = min(max(k_hat(x), 1), 6)
        # Zero heuristic fallback: conformal_quantile returns +inf automatically if k_idx > n_g!
        q_mondrian_by_g = {}
        n_cal_by_g = {}
        stratum_beta_lbs = []
        for g in range(1, MONDRIAN_CAP + 1):
            mask_g = g_cal_id == g
            n_g = int(np.sum(mask_g))
            n_cal_by_g[str(g)] = n_g
            q_mondrian_by_g[g] = conformal_quantile(s_max_cal[mask_g], alpha)
            stratum_beta_lbs.append(beta_lower_bound(n_g, alpha, delta=0.05))

        methods = ["rag_cp", "naive_per_slot_cp", "max_slot_cp", "bonferroni_slot_cp", "mondrian_k_cp"]
        cov_arr = {m: np.zeros(len(id_test_idx), dtype=np.bool_) for m in methods}
        size_arr = {m: np.zeros(len(id_test_idx), dtype=np.int32) for m in methods}

        for idx_pos, i in enumerate(id_test_idx):
            y_ids = test["y_true"][i]
            kh = int(test["k_hat"][i])
            g_obs = mondrian_stratum(kh)
            r_rag = 1.0 - test["rag_scores"][i]
            r_slots = 1.0 - test["slot_scores"][i, :kh, :]

            mask_rag = pruned_mask_from_rag_nonconformity(r_rag, q_rag)
            size_arr["rag_cp"][idx_pos] = int(np.sum(mask_rag))
            cov_arr["rag_cp"][idx_pos] = all(bool(mask_rag[y]) for y in y_ids)

            mask_naive = pruned_mask_from_slot_nonconformity(r_slots, q_naive_slot)
            size_arr["naive_per_slot_cp"][idx_pos] = int(np.sum(mask_naive))
            cov_arr["naive_per_slot_cp"][idx_pos] = all(bool(mask_naive[y]) for y in y_ids)

            mask_max = pruned_mask_from_slot_nonconformity(r_slots, q_max_slot)
            size_arr["max_slot_cp"][idx_pos] = int(np.sum(mask_max))
            cov_arr["max_slot_cp"][idx_pos] = all(bool(mask_max[y]) for y in y_ids)

            mask_bonf = pruned_mask_from_slot_nonconformity(r_slots, q_bonf_by_k[kh])
            size_arr["bonferroni_slot_cp"][idx_pos] = int(np.sum(mask_bonf))
            cov_arr["bonferroni_slot_cp"][idx_pos] = all(bool(mask_bonf[y]) for y in y_ids)

            mask_mond = pruned_mask_from_slot_nonconformity(r_slots, q_mondrian_by_g[g_obs])
            size_arr["mondrian_k_cp"][idx_pos] = int(np.sum(mask_mond))
            cov_arr["mondrian_k_cp"][idx_pos] = all(bool(mask_mond[y]) for y in y_ids)

        entry = {
            "n_cal_id": int(len(id_cal_idx)),
            "n_cal_by_stratum": n_cal_by_g,
            "beta_lb_95_global": beta_lower_bound(len(id_cal_idx), alpha, delta=0.05),
            "beta_lb_95_mondrian_min_stratum": float(min(stratum_beta_lbs)),
            "beta_lb_95_mondrian_mean_stratum": float(np.mean(stratum_beta_lbs)),
            "methods": {},
        }
        for m in methods:
            per_k_cov = {}
            per_k_size = {}
            for k_val in K_VALUES:
                mk = k_true_test_id == k_val
                per_k_cov[str(k_val)] = float(np.mean(cov_arr[m][mk]))
                per_k_size[str(k_val)] = float(np.mean(size_arr[m][mk]))
            mean_sz = float(np.mean(size_arr[m]))
            entry["methods"][m] = {
                "marginal_cov": float(np.mean(cov_arr[m])),
                "mean_size": mean_sz,
                "p95_size": float(np.percentile(size_arr[m], 95)),
                "compression_pct": float(100.0 * (1.0 - mean_sz / N_TOOLS)),
                "per_k_cov": per_k_cov,
                "per_k_size": per_k_size,
            }
        pruning_results[a_key] = entry

    # --- Problem 3: Strict 3-Split (`train` -> `cal` -> `test`) 3-State Joint Pareto Evaluation ---
    # 1. Tune RAG's own local cosine threshold tau_rag_loc strictly on `train` structured ID samples
    train_struct_id = (~train["is_oov"]) & (~train["needs_cloud_gen"])
    best_tau_rag = 0.65
    best_rag_acc = -1.0
    for tau_cand in np.linspace(0.35, 0.85, 26):
        ex_tr = evaluate_rag_local_exact(train, float(tau_cand))
        acc_tr = float(np.mean(ex_tr[train_struct_id]))
        if acc_tr > best_rag_acc:
            best_rag_acc = acc_tr
            best_tau_rag = float(tau_cand)

    rag_exact_train = evaluate_rag_local_exact(train, best_tau_rag)
    rag_exact_cal = evaluate_rag_local_exact(cal, best_tau_rag)
    rag_exact_test = evaluate_rag_local_exact(test, best_tau_rag)

    # 2. Fit noisy free-form generation probability p_hat_need_gen(x) ONLY on `train` from z_gen_score
    model_gen = fit_logistic(train["z_gen_score"][:, None], train["needs_cloud_gen"].astype(np.float64))

    # Fit Multi-Slot routing & OOV posteriors ONLY on `train` (using routing features feat_ms[:, :5])
    tr_id_struct = (~train["is_oov"]) & (~train["needs_cloud_gen"])
    model_oov_ms = fit_logistic(train["feat_ms"][:, :5], train["is_oov"].astype(np.float64))
    model_bind_ms = fit_logistic(
        train["feat_ms"][tr_id_struct, :5], train["ms_local_exact_id"][tr_id_struct].astype(np.float64)
    )

    def get_factorized_simplex_probs(model_oov, model_bind, feat_all):
        feat_rout = feat_all[:, :5]
        z_col = feat_all[:, 5:6]
        po = predict_logistic(model_oov, feat_rout, temp=1.0)
        p_need_gen = predict_logistic(model_gen, z_col, temp=RAW_CONF_TEMP)
        p_bind = predict_logistic(model_bind, feat_rout, temp=RAW_CONF_TEMP)
        # Exact law of total probability on simplex: p_loc = (1 - p_oov) * (1 - p_need_gen) * p_bind <= 1 - p_oov
        pl = (1.0 - po) * (1.0 - p_need_gen) * p_bind
        return po, pl

    p_oov_ms_cal, p_loc_ms_cal = get_factorized_simplex_probs(model_oov_ms, model_bind_ms, cal["feat_ms"])
    p_oov_ms_test, p_loc_ms_test = get_factorized_simplex_probs(model_oov_ms, model_bind_ms, test["feat_ms"])

    # 3. Fit Single-Vector RAG routing & OOV posteriors ONLY on `train` (using RAG-only features feat_rag[:, :5]!)
    model_oov_rag = fit_logistic(train["feat_rag"][:, :5], train["is_oov"].astype(np.float64))
    model_bind_rag = fit_logistic(
        train["feat_rag"][tr_id_struct, :5], rag_exact_train[tr_id_struct].astype(np.float64)
    )

    p_oov_rag_cal, p_loc_rag_cal = get_factorized_simplex_probs(model_oov_rag, model_bind_rag, cal["feat_rag"])
    p_oov_rag_test, p_loc_rag_test = get_factorized_simplex_probs(model_oov_rag, model_bind_rag, test["feat_rag"])

    # 4. Compute actual conformal pruned set sizes on BOTH `cal` and `test` at alpha_miss = 0.01
    alpha_miss = 0.01
    q_rag_01 = conformal_quantile(s_rag_cal, alpha_miss)
    q_mond_01 = {
        g: conformal_quantile(s_max_cal[g_cal_id == g], alpha_miss)
        for g in range(1, MONDRIAN_CAP + 1)
    }

    ksize_ms_cal = np.zeros(N_CAL, dtype=np.int32)
    ksize_rag_cal = np.zeros(N_CAL, dtype=np.int32)
    for i in range(N_CAL):
        kh = int(cal["k_hat"][i])
        mask_ms = pruned_mask_from_slot_nonconformity(
            1.0 - cal["slot_scores"][i, :kh, :], q_mond_01[mondrian_stratum(kh)]
        )
        ksize_ms_cal[i] = int(np.sum(mask_ms))
        mask_rag = pruned_mask_from_rag_nonconformity(1.0 - cal["rag_scores"][i], q_rag_01)
        ksize_rag_cal[i] = int(np.sum(mask_rag))

    ksize_ms_test = np.zeros(N_TEST, dtype=np.int32)
    miss_ms_test = np.zeros(N_TEST, dtype=np.bool_)
    ksize_rag_test = np.zeros(N_TEST, dtype=np.int32)
    miss_rag_test = np.zeros(N_TEST, dtype=np.bool_)
    for i in range(N_TEST):
        kh = int(test["k_hat"][i])
        mask_ms = pruned_mask_from_slot_nonconformity(
            1.0 - test["slot_scores"][i, :kh, :], q_mond_01[mondrian_stratum(kh)]
        )
        ksize_ms_test[i] = int(np.sum(mask_ms))
        mask_rag = pruned_mask_from_rag_nonconformity(1.0 - test["rag_scores"][i], q_rag_01)
        ksize_rag_test[i] = int(np.sum(mask_rag))

        if test["is_oov"][i]:
            miss_ms_test[i] = True
            miss_rag_test[i] = True
        else:
            miss_ms_test[i] = not all(bool(mask_ms[y]) for y in test["y_true"][i])
            miss_rag_test[i] = not all(bool(mask_rag[y]) for y in test["y_true"][i])

    def eval_policy(
        actions: np.ndarray,
        ksizes: np.ndarray,
        misses: np.ndarray,
        local_exact_vec: np.ndarray,
        lam_fe: float = 0.0,
    ) -> dict:
        c = COSTS
        realized_cost = np.zeros(N_TEST, dtype=np.float64)
        fe_flags = np.zeros(N_TEST, dtype=np.bool_)
        for i in range(N_TEST):
            act = int(actions[i])
            oov = bool(test["is_oov"][i])
            if act == 0:  # LOCAL_EXEC
                if local_exact_vec[i]:
                    realized_cost[i] = c["C_loc"]
                else:
                    realized_cost[i] = c["C_FE"]
                    fe_flags[i] = True
            elif act == 1:  # LOCAL_ASK
                realized_cost[i] = c["C_ask_oov"] if oov else c["C_FA"]
            else:  # CLOUD_PRUNED_ESC
                c_cloud = c["c0_cloud"] + c["c1_per_tool"] * float(ksizes[i])
                if oov:
                    realized_cost[i] = c_cloud + c["C_ask_oov"] + c["gamma_hall"] * (c["C_FE"] - c["C_ask_oov"])
                else:
                    realized_cost[i] = c_cloud + (c["C_miss"] if misses[i] else 0.0)

        oov_mask = test["is_oov"]
        ask_mask = actions == 1
        tp_oov = int(np.sum(ask_mask & oov_mask))
        fp_oov = int(np.sum(ask_mask & (~oov_mask)))
        fn_oov = int(np.sum((~ask_mask) & oov_mask))
        prec = tp_oov / max(1, tp_oov + fp_oov)
        rec = tp_oov / max(1, tp_oov + fn_oov)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)

        esc_mask = actions == 2
        n_loc_exec = int(np.sum(actions == 0))
        return {
            "lambda_fe": float(lam_fe),
            "expected_cost": float(np.mean(realized_cost)),
            "rate_loc": float(np.mean(actions == 0)),
            "rate_ask": float(np.mean(ask_mask)),
            "rate_esc": float(np.mean(esc_mask)),
            "risk_fe_marginal": float(np.mean(fe_flags)),
            "risk_fe_selective": float(np.sum(fe_flags) / n_loc_exec) if n_loc_exec > 0 else 0.0,
            "oov_ask_f1": float(f1),
            "oov_to_cloud_leak_rate": float(np.sum(esc_mask & oov_mask) / max(1, int(np.sum(oov_mask)))),
            "cloud_mean_tools": float(np.mean(ksizes[esc_mask])) if np.any(esc_mask) else 0.0,
        }

    # Record unpenalized (lambda_FE = 0) baseline to confirm genuine Risk_FE > alpha_FE before calibration
    c = COSTS
    c_cloud_ms_t = c["c0_cloud"] + c["c1_per_tool"] * ksize_ms_test.astype(np.float64)
    r_loc_unpen = c["C_loc"] * p_loc_ms_test + c["C_FE"] * (1.0 - p_loc_ms_test)
    r_ask_ms_t = c["C_ask_oov"] * p_oov_ms_test + c["C_FA"] * (1.0 - p_oov_ms_test)
    r_esc_ms_t = (
        c_cloud_ms_t
        + (1.0 - p_oov_ms_test) * alpha_miss * c["C_miss"]
        + p_oov_ms_test * (c["C_ask_oov"] + c["gamma_hall"] * (c["C_FE"] - c["C_ask_oov"]))
    )
    act_unpen = np.argmin(np.vstack([r_loc_unpen, r_ask_ms_t, r_esc_ms_t]), axis=0)
    unpenalized_ms = eval_policy(act_unpen, ksize_ms_test, miss_ms_test, test["ms_local_exact_id"], lam_fe=0.0)

    pareto_by_alpha_fe = {}
    for alpha_fe in [0.005, 0.010, 0.020, 0.050]:
        # Policy 1: Multi-Slot 3-State Pareto (independent lambda_FE calibrated on `cal` w/ actual ksize_ms_cal)
        lam_ms_3s = calibrate_lambda_fe_on_cal(
            p_loc_ms_cal, p_oov_ms_cal, ksize_ms_cal, cal["ms_local_exact_id"], alpha_fe, alpha_miss, False
        )
        r_loc_ms = c["C_loc"] * p_loc_ms_test + (c["C_FE"] + lam_ms_3s) * (1.0 - p_loc_ms_test)
        act_ms_3state = np.argmin(np.vstack([r_loc_ms, r_ask_ms_t, r_esc_ms_t]), axis=0)

        # Policy 2: Multi-Slot 2-State (LOC + CLOUD_PRUNED_ESC, NO LOCAL_ASK)
        lam_ms_2s = calibrate_lambda_fe_on_cal(
            p_loc_ms_cal, p_oov_ms_cal, ksize_ms_cal, cal["ms_local_exact_id"], alpha_fe, alpha_miss, True
        )
        r_loc_ms_2s = c["C_loc"] * p_loc_ms_test + (c["C_FE"] + lam_ms_2s) * (1.0 - p_loc_ms_test)
        act_ms_2state = np.where(r_loc_ms_2s <= r_esc_ms_t, 0, 2)

        # Policy 3: Single-Vector RAG 3-State (100% RAG-only features, RAG local exactness, RAG lambda_FE)
        lam_rag_3s = calibrate_lambda_fe_on_cal(
            p_loc_rag_cal, p_oov_rag_cal, ksize_rag_cal, rag_exact_cal, alpha_fe, alpha_miss, False
        )
        c_cloud_rag_t = c["c0_cloud"] + c["c1_per_tool"] * ksize_rag_test.astype(np.float64)
        r_loc_rag = c["C_loc"] * p_loc_rag_test + (c["C_FE"] + lam_rag_3s) * (1.0 - p_loc_rag_test)
        r_ask_rag_t = c["C_ask_oov"] * p_oov_rag_test + c["C_FA"] * (1.0 - p_oov_rag_test)
        r_esc_rag_t = (
            c_cloud_rag_t
            + (1.0 - p_oov_rag_test) * alpha_miss * c["C_miss"]
            + p_oov_rag_test * (c["C_ask_oov"] + c["gamma_hall"] * (c["C_FE"] - c["C_ask_oov"]))
        )
        act_rag_3state = np.argmin(np.vstack([r_loc_rag, r_ask_rag_t, r_esc_rag_t]), axis=0)

        # Policy 4: Full-500-Tool Cloud Always
        act_full_cloud = np.full(N_TEST, 2, dtype=np.int32)
        ksizes_full = np.full(N_TEST, N_TOOLS, dtype=np.int32)
        misses_full = test["is_oov"].copy()

        pareto_by_alpha_fe[f"{alpha_fe:.3f}"] = {
            "multi_slot_3state": eval_policy(
                act_ms_3state, ksize_ms_test, miss_ms_test, test["ms_local_exact_id"], lam_ms_3s
            ),
            "multi_slot_2state_no_ask": eval_policy(
                act_ms_2state, ksize_ms_test, miss_ms_test, test["ms_local_exact_id"], lam_ms_2s
            ),
            "rag_3state": eval_policy(
                act_rag_3state, ksize_rag_test, miss_rag_test, rag_exact_test, lam_rag_3s
            ),
            "full_500_cloud_always": eval_policy(
                act_full_cloud, ksizes_full, misses_full, test["ms_local_exact_id"], 0.0
            ),
        }

    cov_risk_curve = []
    for tau_exec in [0.50, 0.70, 0.85, 0.90, 0.95, 0.98, 0.99]:
        act_sw = np.full(N_TEST, 2, dtype=np.int32)
        act_sw[p_oov_ms_test >= 0.45] = 1
        act_sw[(p_oov_ms_test < 0.45) & (p_loc_ms_test >= tau_exec)] = 0
        m = eval_policy(act_sw, ksize_ms_test, miss_ms_test, test["ms_local_exact_id"], 0.0)
        m["tau_exec"] = tau_exec
        cov_risk_curve.append(m)

    return {
        "seed": seed,
        "oov_cal_collapse_to_inf": oov_cal_collapse_to_inf,
        "best_tau_rag_loc": best_tau_rag,
        "unpenalized_lambda0_ms": unpenalized_ms,
        "pruning": pruning_results,
        "three_state_pareto": pareto_by_alpha_fe,
        "coverage_risk_curve": cov_risk_curve,
    }


def run_slot_drop_ablation(seeds: list[int]) -> dict:
    """
    Controlled Slot-Drop Ablation (k_hat < k_true) across p_drop in {0.00, 0.01, 0.03, 0.06} at alpha = 0.05.
    Tests how query-level set-inclusion scores (Max-Slot CP & Mondrian-k CP) preserve exact >= 1 - alpha
    coverage even when slots drop, whereas matched-slot per-slot / Bonferroni CP break down.
    """
    alpha = 0.05
    drop_rates = [0.00, 0.01, 0.03, 0.06]
    ablation = {}

    for p_drop in drop_rates:
        d_key = f"{p_drop:.2f}"
        methods = ["naive_per_slot_cp", "bonferroni_slot_cp", "max_slot_cp", "mondrian_k_cp"]
        cov_by_m = {m: [] for m in methods}
        sz_by_m = {m: [] for m in methods}
        drop_frac_list = []

        for seed in seeds:
            rng = np.random.default_rng(seed + 5000)
            tools, _, oov_tools = build_catalog(rng)
            cal = generate_stream(rng, 1500, tools, oov_tools, p_slot_drop=p_drop)
            test = generate_stream(rng, 1500, tools, oov_tools, p_slot_drop=p_drop)

            id_cal = np.where(~cal["is_oov"])[0]
            id_test = np.where(~test["is_oov"])[0]
            drop_frac_list.append(float(np.mean(test["k_hat"][id_test] < test["k_true"][id_test])))

            s_max_cal = np.array([
                float("inf") if cal["k_hat"][i] == 0 else max(
                    float(np.min(1.0 - cal["slot_scores"][i, : cal["k_hat"][i], y]))
                    for y in cal["y_true"][i]
                )
                for i in id_cal
            ])
            per_slot_cal = []
            for i in id_cal:
                kh = int(cal["k_hat"][i])
                for m_idx, y_t in enumerate(cal["matched_target_per_slot"][i]):
                    if y_t >= 0 and m_idx < kh:
                        per_slot_cal.append(float(1.0 - cal["slot_scores"][i, m_idx, y_t]))
            per_slot_cal = np.array(per_slot_cal)
            g_cal = np.array([mondrian_stratum(cal["k_hat"][i]) for i in id_cal], dtype=np.int32)

            q_naive = conformal_quantile(per_slot_cal, alpha)
            q_max = conformal_quantile(s_max_cal, alpha)
            q_bonf = {g: conformal_quantile(per_slot_cal, alpha / max(g, 1)) for g in range(0, M_SLOTS + 1)}
            q_mond = {g: conformal_quantile(s_max_cal[g_cal == g], alpha) for g in range(1, MONDRIAN_CAP + 1)}

            c_tmp = {m: [] for m in methods}
            s_tmp = {m: [] for m in methods}
            for i in id_test:
                y_ids = test["y_true"][i]
                kh = int(test["k_hat"][i])
                r_slots = 1.0 - test["slot_scores"][i, :kh, :]
                for m_name, q_val in [
                    ("naive_per_slot_cp", q_naive),
                    ("bonferroni_slot_cp", q_bonf[kh]),
                    ("max_slot_cp", q_max),
                    ("mondrian_k_cp", q_mond[mondrian_stratum(kh)]),
                ]:
                    msk = pruned_mask_from_slot_nonconformity(r_slots, q_val)
                    c_tmp[m_name].append(all(bool(msk[y]) for y in y_ids))
                    s_tmp[m_name].append(int(np.sum(msk)))

            for m in methods:
                cov_by_m[m].append(float(np.mean(c_tmp[m])))
                sz_by_m[m].append(float(np.mean(s_tmp[m])))

        ablation[d_key] = {
            "alpha": alpha,
            "observed_k_lt_ktrue_frac": float(np.mean(drop_frac_list)),
            "methods": {
                m: {
                    "cov_mean": float(np.mean(cov_by_m[m])),
                    "cov_std": float(np.std(cov_by_m[m], ddof=1)),
                    "size_mean": float(np.mean(sz_by_m[m])),
                    "size_std": float(np.std(sz_by_m[m], ddof=1)),
                }
                for m in methods
            },
        }
    return ablation


def aggregate_seeds(seed_runs: list[dict]) -> dict:
    agg_pruning = {}
    for alpha in ALPHAS:
        a_key = f"{alpha:.2f}"
        methods = list(seed_runs[0]["pruning"][a_key]["methods"].keys())
        agg_pruning[a_key] = {
            "n_cal_id_mean": float(np.mean([r["pruning"][a_key]["n_cal_id"] for r in seed_runs])),
            "beta_lb_95_global_mean": float(
                np.mean([r["pruning"][a_key]["beta_lb_95_global"] for r in seed_runs])
            ),
            "beta_lb_95_mondrian_min_stratum_mean": float(
                np.mean([r["pruning"][a_key]["beta_lb_95_mondrian_min_stratum"] for r in seed_runs])
            ),
            "beta_lb_95_mondrian_mean_stratum_mean": float(
                np.mean([r["pruning"][a_key]["beta_lb_95_mondrian_mean_stratum"] for r in seed_runs])
            ),
            "methods": {},
        }
        for m in methods:
            mcov = [r["pruning"][a_key]["methods"][m]["marginal_cov"] for r in seed_runs]
            msz = [r["pruning"][a_key]["methods"][m]["mean_size"] for r in seed_runs]
            p95 = [r["pruning"][a_key]["methods"][m]["p95_size"] for r in seed_runs]
            cmp = [r["pruning"][a_key]["methods"][m]["compression_pct"] for r in seed_runs]
            per_k_cov = {}
            per_k_size = {}
            for k_val in K_VALUES:
                ks = str(k_val)
                kc = [r["pruning"][a_key]["methods"][m]["per_k_cov"][ks] for r in seed_runs]
                kz = [r["pruning"][a_key]["methods"][m]["per_k_size"][ks] for r in seed_runs]
                per_k_cov[ks] = {"mean": float(np.mean(kc)), "std": float(np.std(kc, ddof=1))}
                per_k_size[ks] = {"mean": float(np.mean(kz)), "std": float(np.std(kz, ddof=1))}
            agg_pruning[a_key]["methods"][m] = {
                "marginal_cov_mean": float(np.mean(mcov)),
                "marginal_cov_std": float(np.std(mcov, ddof=1)),
                "mean_size_mean": float(np.mean(msz)),
                "mean_size_std": float(np.std(msz, ddof=1)),
                "p95_size_mean": float(np.mean(p95)),
                "compression_pct_mean": float(np.mean(cmp)),
                "per_k_cov": per_k_cov,
                "per_k_size": per_k_size,
            }

    unpen_keys = list(seed_runs[0]["unpenalized_lambda0_ms"].keys())
    agg_unpen = {
        k: {
            "mean": float(np.mean([r["unpenalized_lambda0_ms"][k] for r in seed_runs])),
            "std": float(np.std([r["unpenalized_lambda0_ms"][k] for r in seed_runs], ddof=1)),
        }
        for k in unpen_keys
    }

    agg_pareto = {}
    for alpha_fe in ["0.005", "0.010", "0.020", "0.050"]:
        agg_pareto[alpha_fe] = {}
        for pol in ["multi_slot_3state", "multi_slot_2state_no_ask", "rag_3state", "full_500_cloud_always"]:
            keys = list(seed_runs[0]["three_state_pareto"][alpha_fe][pol].keys())
            agg_pareto[alpha_fe][pol] = {}
            for k in keys:
                vals = [r["three_state_pareto"][alpha_fe][pol][k] for r in seed_runs]
                agg_pareto[alpha_fe][pol][k] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                }

    agg_curve = []
    n_pts = len(seed_runs[0]["coverage_risk_curve"])
    for idx in range(n_pts):
        tau = seed_runs[0]["coverage_risk_curve"][idx]["tau_exec"]
        pt = {"tau_exec": tau}
        for k in ["rate_loc", "rate_ask", "rate_esc", "risk_fe_marginal", "risk_fe_selective", "expected_cost"]:
            vals = [r["coverage_risk_curve"][idx][k] for r in seed_runs]
            pt[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
        agg_curve.append(pt)

    return {
        "oov_cal_collapse_all_seeds": all(r["oov_cal_collapse_to_inf"] for r in seed_runs),
        "unpenalized_lambda0_ms": agg_unpen,
        "pruning": agg_pruning,
        "three_state_pareto": agg_pareto,
        "coverage_risk_curve": agg_curve,
    }


def main():
    t0 = time.perf_counter()
    print("=== Phase 1 (Audit-Remediated) Pure-CPU Conformal MCP Pruning Benchmark ===")
    print(
        f"Seeds: {SEEDS}, N_tools={N_TOOLS}, 3-Split=(train={N_TRAIN}, cal={N_CAL}, test={N_TEST}), "
        f"p_OOV={P_OOV}, p_slot_drop={P_SLOT_DROP_MAIN}"
    )

    ce_summary = run_counterexample_fwer(SEEDS)
    seed_runs = [evaluate_seed(s) for s in SEEDS]
    agg = aggregate_seeds(seed_runs)
    slot_drop_abl = run_slot_drop_ablation(SEEDS)

    elapsed = time.perf_counter() - t0
    rss_mib = peak_rss_mib()

    payload = {
        "meta": {
            "seeds": SEEDS,
            "n_tools": N_TOOLS,
            "n_domains": N_DOMAINS,
            "n_oov_tools": N_OOV_TOOLS,
            "embed_dim": EMBED_DIM,
            "m_slots": M_SLOTS,
            "mondrian_cap": MONDRIAN_CAP,
            "n_train": N_TRAIN,
            "n_cal": N_CAL,
            "n_test": N_TEST,
            "p_oov": P_OOV,
            "p_slot_drop_main": P_SLOT_DROP_MAIN,
            "costs": COSTS,
            "runtime_sec": round(elapsed, 3),
            "peak_rss_mib": round(rss_mib, 2),
        },
        "counterexample_fwer": ce_summary,
        "slot_drop_ablation": slot_drop_abl,
        "aggregate_5seed": agg,
        "per_seed": seed_runs,
    }

    out_path = Path(__file__).resolve().parent / "results_conformal_pruning.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Completed in {elapsed:.2f}s | Peak RSS: {rss_mib:.1f} MiB | Saved: {out_path}")
    p01_meta = agg["pruning"]["0.01"]
    print(
        f"\n--- Pruning @ alpha=0.01 (Global Beta LB={p01_meta['beta_lb_95_global_mean']*100:.2f}%, "
        f"Mondrian Stratum Min Beta LB={p01_meta['beta_lb_95_mondrian_min_stratum_mean']*100:.2f}%) ---"
    )
    for name, st in p01_meta["methods"].items():
        print(
            f"  {name:20s}: cov={st['marginal_cov_mean']*100:5.2f}%±{st['marginal_cov_std']*100:4.2f}% "
            f"| k=1:{st['per_k_cov']['1']['mean']*100:5.2f}% k=6:{st['per_k_cov']['6']['mean']*100:5.2f}% "
            f"| E[|K|]={st['mean_size_mean']:6.2f}±{st['mean_size_std']:4.2f} "
            f"(k6={st['per_k_size']['6']['mean']:5.2f}, p95={st['p95_size_mean']:5.1f}) "
            f"| comp={st['compression_pct_mean']:5.2f}%"
        )

    unp = agg["unpenalized_lambda0_ms"]
    print(
        f"\n--- Unpenalized (lambda_FE=0) Baseline: "
        f"Sel_FE={unp['risk_fe_selective']['mean']*100:.2f}%, "
        f"Marg_FE={unp['risk_fe_marginal']['mean']*100:.2f}%, "
        f"LOC={unp['rate_loc']['mean']*100:.2f}% ---"
    )
    for af in ["0.050", "0.020", "0.010", "0.005"]:
        ms3 = agg["three_state_pareto"][af]["multi_slot_3state"]
        print(
            f"  alpha_FE={af} | lam={ms3['lambda_fe']['mean']:6.2f} "
            f"| Sel_FE={ms3['risk_fe_selective']['mean']*100:4.2f}% "
            f"| Marg_FE={ms3['risk_fe_marginal']['mean']*100:4.2f}% "
            f"| LOC={ms3['rate_loc']['mean']*100:5.2f}% ASK={ms3['rate_ask']['mean']*100:5.2f}% ESC={ms3['rate_esc']['mean']*100:5.2f}% "
            f"| Cost={ms3['expected_cost']['mean']:5.3f}"
        )


if __name__ == "__main__":
    main()
