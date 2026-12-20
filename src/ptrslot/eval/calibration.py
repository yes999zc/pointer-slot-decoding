"""Out-of-fold temperature scaling and selective-prediction calibration metrics for PSD.

Implements:
  - Out-of-fold temperature scaling for multi-label binary pointer logits and categorical
    route/action logits (strictly fitted on a disjoint validation split).
  - 10-bin Expected Calibration Error (ECE), Brier score, and Negative Log-Likelihood (NLL).
  - Selective prediction coverage at error budget ``<=5%`` and ``<=3%`` (``coverage_at_error``).
  - High-confidence error rate at ``p >= 0.9`` (``confident_error_rate``).
"""

from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))


def softmax_np(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    t = max(float(temperature), 1e-6)
    z = (arr - np.max(arr, axis=-1, keepdims=True)) / t
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def binary_nll(logits: np.ndarray, targets: np.ndarray, temperature: float = 1.0) -> float:
    """Mean numerically-stable binary cross-entropy at scalar temperature ``temperature``."""
    z = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    y = np.asarray(targets, dtype=np.float64)
    return float(np.mean(np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))))


def categorical_nll(logits: np.ndarray, labels: Sequence[int], temperature: float = 1.0) -> float:
    """Mean multi-class negative log-likelihood at scalar temperature ``temperature``."""
    arr = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    y = np.asarray(labels, dtype=np.int64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return float(-np.mean(log_probs[np.arange(len(y)), y]))


def fit_binary_temperature(
    logit_list: Sequence[np.ndarray],
    target_list: Sequence[np.ndarray],
    *,
    t_min: float = 0.5,
    t_max: float = 10.0,
    points: int = 241,
) -> float:
    """Fit scalar temperature T minimizing mean binary NLL on a disjoint validation split.

    Enforces ``t_min >= 0.5`` and disables sharpening (``T >= 1.0``) when validation accuracy is 100%
    so finite-sample temperature scaling cannot collapse to overconfident ``mean_conf == 1.0``.
    """
    z_all = np.concatenate([np.asarray(z, dtype=np.float64).reshape(-1) for z in logit_list])
    y_all = np.concatenate([np.asarray(y, dtype=np.float64).reshape(-1) for y in target_list])
    eff_t_min = max(float(t_min), 0.5)
    if len(y_all) > 0 and bool(np.all((z_all >= 0.0) == (y_all >= 0.5))):
        eff_t_min = max(eff_t_min, 1.0)
    eff_t_max = max(float(t_max), eff_t_min)
    cands = np.exp(np.linspace(np.log(eff_t_min), np.log(eff_t_max), int(points)))
    best_t = max(1.0, eff_t_min)
    best_nll = float("inf")
    for t in cands:
        nll = binary_nll(z_all, y_all, temperature=float(t))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def fit_categorical_temperature(
    logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    t_min: float = 0.5,
    t_max: float = 10.0,
    points: int = 241,
) -> float:
    """Fit scalar temperature T minimizing mean categorical NLL on a disjoint validation split.

    Enforces ``t_min >= 0.5`` and disables sharpening (``T >= 1.0``) when validation accuracy is 100%
    so finite-sample temperature scaling cannot degrade ECE on separable validation splits.
    """
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    eff_t_min = max(float(t_min), 0.5)
    if len(y) > 0 and bool(np.all(np.argmax(arr, axis=-1) == y)):
        eff_t_min = max(eff_t_min, 1.0)
    eff_t_max = max(float(t_max), eff_t_min)
    cands = np.exp(np.linspace(np.log(eff_t_min), np.log(eff_t_max), int(points)))
    best_t = max(1.0, eff_t_min)
    best_nll = float("inf")
    for t in cands:
        nll = categorical_nll(arr, y, temperature=float(t))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return best_t


def expected_calibration_error(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[bool | int | float] | np.ndarray,
    *,
    num_bins: int = 10,
) -> float:
    """Compute equal-width ``num_bins``-bin Expected Calibration Error (ECE)."""
    confs = np.clip(np.asarray(confidences, dtype=np.float64).reshape(-1), 0.0, 1.0)
    corrs = np.asarray(corrects, dtype=np.float64).reshape(-1)
    n = len(confs)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, int(num_bins) + 1)
    ece = 0.0
    for b in range(int(num_bins)):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(corrs[mask].mean()) - float(confs[mask].mean()))
    return float(ece)


def brier_score_binary(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[bool | int | float] | np.ndarray,
) -> float:
    confs = np.clip(np.asarray(confidences, dtype=np.float64).reshape(-1), 0.0, 1.0)
    corrs = np.asarray(corrects, dtype=np.float64).reshape(-1)
    return float(np.mean((confs - corrs) ** 2)) if len(confs) > 0 else 0.0


def brier_score_multiclass(probs: np.ndarray, labels: Sequence[int]) -> float:
    """Multi-class Brier score ``mean(sum_c (p_c - 1[y=c])^2)``."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if len(y) == 0:
        return 0.0
    one_hot = np.zeros_like(p)
    one_hot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=-1)))


def coverage_at_error(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[bool | int] | np.ndarray,
    max_error: float = 0.05,
) -> float:
    """Maximum selective-prediction coverage fraction with cumulative error rate ``<= max_error``."""
    confs = np.asarray(confidences, dtype=np.float64).reshape(-1)
    corrs = np.asarray(corrects, dtype=bool).reshape(-1)
    n = len(confs)
    if n == 0:
        return 0.0

    # Sort descending by confidence; evaluate at distinct confidence thresholds
    order = np.argsort(-confs, kind="mergesort")
    s_confs = confs[order]
    s_err = (~corrs[order]).astype(np.int64)
    cum_err = np.cumsum(s_err)

    best_k = 0
    for k in range(1, n + 1):
        # Only split at threshold boundaries where confidence drops
        if k < n and s_confs[k] == s_confs[k - 1]:
            continue
        if (cum_err[k - 1] / k) <= float(max_error) + 1e-12:
            best_k = k
    return float(best_k / n)


def confident_error_rate(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[bool | int] | np.ndarray,
    *,
    threshold: float = 0.9,
) -> Dict[str, Any]:
    """Compute high-confidence error metrics at ``conf >= threshold`` (default ``0.9``)."""
    confs = np.asarray(confidences, dtype=np.float64).reshape(-1)
    corrs = np.asarray(corrects, dtype=bool).reshape(-1)
    n = len(confs)
    if n == 0:
        return {
            "threshold": float(threshold),
            "confident_error_rate_all": 0.0,
            "coverage_at_threshold": 0.0,
            "error_rate_within_threshold": None,
            "n_high_conf": 0,
            "n_high_conf_errors": 0,
        }
    high = confs >= float(threshold)
    n_high = int(high.sum())
    n_err = int((high & ~corrs).sum())
    return {
        "threshold": float(threshold),
        "confident_error_rate_all": float(n_err / n),
        "coverage_at_threshold": float(n_high / n),
        "error_rate_within_threshold": float(n_err / n_high) if n_high > 0 else None,
        "n_high_conf": n_high,
        "n_high_conf_errors": n_err,
    }


def evaluate_binary_calibration(
    confidences: Sequence[float] | np.ndarray,
    corrects: Sequence[bool | int] | np.ndarray,
    *,
    num_bins: int = 10,
) -> Dict[str, Any]:
    """Full calibration report for binary/E2E confidence scores."""
    confs = np.clip(np.asarray(confidences, dtype=np.float64).reshape(-1), 0.0, 1.0)
    corrs = np.asarray(corrects, dtype=bool).reshape(-1)
    eps = 1e-7
    p_clip = np.clip(confs, eps, 1.0 - eps)
    y_f = corrs.astype(np.float64)
    nll = float(-np.mean(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip))) if len(confs) else 0.0
    cer = confident_error_rate(confs, corrs, threshold=0.9)
    return {
        "n": int(len(confs)),
        "acc_pct": round(100.0 * float(corrs.mean()), 2) if len(confs) else 0.0,
        "brier": round(brier_score_binary(confs, corrs), 4),
        "ece": round(expected_calibration_error(confs, corrs, num_bins=num_bins), 4),
        "nll": round(nll, 4),
        "mean_conf": round(float(confs.mean()), 4) if len(confs) else 0.0,
        "coverage_at_5pct_error_pct": round(100.0 * coverage_at_error(confs, corrs, 0.05), 2),
        "coverage_at_3pct_error_pct": round(100.0 * coverage_at_error(confs, corrs, 0.03), 2),
        "coverage_at_1pct_error_pct": round(100.0 * coverage_at_error(confs, corrs, 0.01), 2),
        "confident_error_rate_09_all_pct": round(100.0 * cer["confident_error_rate_all"], 2),
        "coverage_at_09_pct": round(100.0 * cer["coverage_at_threshold"], 2),
        "error_rate_within_09_pct": (
            round(100.0 * cer["error_rate_within_threshold"], 2)
            if cer["error_rate_within_threshold"] is not None
            else None
        ),
        "n_high_conf_09": cer["n_high_conf"],
        "n_high_conf_09_errors": cer["n_high_conf_errors"],
    }


def evaluate_categorical_calibration(
    logits: np.ndarray | Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    temperature: float = 1.0,
    num_bins: int = 10,
) -> Dict[str, Any]:
    """Full calibration report for categorical route/action logits at ``temperature``."""
    arr = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    probs = softmax_np(arr, temperature=temperature)
    preds = np.argmax(probs, axis=-1)
    confs = np.max(probs, axis=-1)
    corrs = preds == y
    cer = confident_error_rate(confs, corrs, threshold=0.9)
    return {
        "n": int(len(y)),
        "temperature": round(float(temperature), 4),
        "acc_pct": round(100.0 * float(corrs.mean()), 2) if len(y) else 0.0,
        "brier": round(brier_score_multiclass(probs, y), 4),
        "ece": round(expected_calibration_error(confs, corrs, num_bins=num_bins), 4),
        "nll": round(categorical_nll(arr, y, temperature=temperature), 4),
        "mean_conf": round(float(confs.mean()), 4) if len(y) else 0.0,
        "coverage_at_5pct_error_pct": round(100.0 * coverage_at_error(confs, corrs, 0.05), 2),
        "coverage_at_3pct_error_pct": round(100.0 * coverage_at_error(confs, corrs, 0.03), 2),
        "confident_error_rate_09_all_pct": round(100.0 * cer["confident_error_rate_all"], 2),
        "coverage_at_09_pct": round(100.0 * cer["coverage_at_threshold"], 2),
        "error_rate_within_09_pct": (
            round(100.0 * cer["error_rate_within_threshold"], 2)
            if cer["error_rate_within_threshold"] is not None
            else None
        ),
    }
