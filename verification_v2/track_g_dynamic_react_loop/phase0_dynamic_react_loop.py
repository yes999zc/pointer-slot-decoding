#!/usr/bin/env python3
"""Phase 0 / Phase 0.1 Pure-CPU Zero-Greenhouse Verification Suite:
Tool-Output-Conditioned Dynamic ReAct Closed-Loop Binding, POMDP Optimal Stopping, and Loop-Guard.

Guardrails enforced:
- 100% pure CPU (OMP/BLAS threads capped at 2, CUDA_VISIBLE_DEVICES="").
- Zero GPU/MPS/MLX imports, zero regex (`re` / `regex`) imports.
- Peak RSS < 1 GiB.
- Strict train / cal / test PRNG stream separation across 5 seeds (42..46) with zero test-time oracle leakage.
"""

from __future__ import annotations

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_env_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import math
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
EPHEMERAL_OBS_KEYS: frozenset[str] = frozenset(
    {"request_id", "server_ts_ms", "trace_nonce", "gateway_latency_us"}
)


def _get_peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def _std_normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _binary_entropy_nats(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strip_ephemeral_fields(obs: Any) -> Any:
    if isinstance(obs, dict):
        return {
            str(k): _strip_ephemeral_fields(v)
            for k, v in obs.items()
            if str(k) not in EPHEMERAL_OBS_KEYS
        }
    if isinstance(obs, list):
        return [_strip_ephemeral_fields(item) for item in obs]
    return obs


def _deterministic_token_unit_vec(token: str, dim: int) -> np.ndarray:
    """Deterministic unit-norm vector embedding from SHA-256 counter blocks (zero learned cheat)."""
    out = np.empty(dim, dtype=np.float64)
    idx = 0
    counter = 0
    while idx < dim:
        digest = hashlib.sha256(f"{token}::{counter}".encode("utf-8")).digest()
        for b_pos in range(0, len(digest), 4):
            if idx >= dim:
                break
            uint_val = int.from_bytes(digest[b_pos : b_pos + 4], "little", signed=False)
            u = (uint_val + 0.5) / 4294967296.0
            out[idx] = math.cos(2.0 * math.pi * u) * math.sqrt(-2.0 * math.log(max(1.0 - u, 1e-12)))
            idx += 1
        counter += 1
    norm = float(np.linalg.norm(out))
    return out / max(norm, 1e-12)


# ============================================================================
# PILLAR 1: Observation-Conditioned Dynamic Entity Binding & Field-Delta Keying
# ============================================================================


def _build_equicorrelated_basis(
    rng: np.random.Generator, n_vecs: int, dim: int, target_corr: float
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact orthonormal template vector s_bar and n_vecs equicorrelated field vectors delta_j
    satisfying <s_bar, delta_j> = 0, ||delta_j||_2 = 1, and <delta_j, delta_j'> = target_corr (j != j')
    for 0.0 <= target_corr < 1.0.
    """
    assert dim >= n_vecs + 2, "Dimension must exceed n_vecs + 2 for exact Gram construction"
    assert 0.0 <= target_corr < 1.0, f"target_corr must lie in [0, 1), got {target_corr}"
    raw = rng.standard_normal((dim, n_vecs + 2))
    q_mat, _ = np.linalg.qr(raw)
    s_bar = q_mat[:, 0]
    common_field_dir = q_mat[:, 1]
    orth_dirs = q_mat[:, 2 : 2 + n_vecs]  # (dim, n_vecs), pairwise orthonormal and orthogonal to s_bar
    deltas = math.sqrt(target_corr) * common_field_dir[:, None] + math.sqrt(
        1.0 - target_corr
    ) * orth_dirs
    return s_bar, deltas.T  # s_bar: (dim,), deltas: (n_vecs, dim)


def _build_static_tool_catalog(rng: np.random.Generator, k_cat: int, dim: int) -> tuple[np.ndarray, float]:
    """Construct K_cat static MCP tool key vectors with realistic server-clustered cousin correlation."""
    n_servers = 16
    tools_per_server = k_cat // n_servers
    server_anchors = rng.standard_normal((n_servers, dim))
    server_anchors /= np.linalg.norm(server_anchors, axis=1, keepdims=True)
    catalog = np.empty((k_cat, dim), dtype=np.float64)
    cousin_weight = 0.35
    for srv in range(n_servers):
        anchor = server_anchors[srv]
        for loc in range(tools_per_server):
            t_idx = srv * tools_per_server + loc
            raw = rng.standard_normal(dim)
            raw -= float(np.dot(raw, anchor)) * anchor
            raw /= max(float(np.linalg.norm(raw)), 1e-12)
            vec = math.sqrt(cousin_weight) * anchor + math.sqrt(1.0 - cousin_weight) * raw
            catalog[t_idx] = vec / float(np.linalg.norm(vec))
    gram = catalog @ catalog.T
    np.fill_diagonal(gram, -1.0)
    rho_cat = float(np.max(gram))
    return catalog, rho_cat


def _synthesize_structured_observation_rows(
    batch_id: int, n_rows: int
) -> list[dict[str, Any]]:
    """Generate realistic structured JSON records returned by an MCP tool at step t."""
    statuses = ["pending", "pending", "in_review", "pending", "blocked", "pending", "queued", "pending"]
    rows: list[dict[str, Any]] = []
    for j in range(n_rows):
        rows.append(
            {
                "schema_version": "mcp.record.v2",
                "table_name": "customer_escalation_tickets",
                "workspace_org": "enterprise_prod_apac",
                "service_tier": "platinum_sla",
                "region": "ap-southeast-1",
                "record_id": f"TKT-{batch_id:04d}-{j:02d}",
                "created_at_epoch": 1766900000 + j * 3600 + (batch_id % 17) * 60,
                "status": statuses[j % len(statuses)],
                "priority_score": (n_rows - j) * 10,
            }
        )
    return rows


def _extract_varying_field_keys(rows: list[dict[str, Any]]) -> tuple[list[str], list[str], int]:
    """Deterministic AST/dict-level field diffing across n_t structured JSON records (O(n_t * F) CPU).
    Separates invariant template fields from varying discriminative fields and computes oldest-record index.
    """
    if not rows:
        return [], [], -1
    all_keys = sorted(rows[0].keys())
    invariant_keys: list[str] = []
    varying_keys: list[str] = []
    for k in all_keys:
        first_val = rows[0].get(k)
        if all(r.get(k) == first_val for r in rows[1:]):
            invariant_keys.append(k)
        else:
            varying_keys.append(k)
    oldest_idx = min(range(len(rows)), key=lambda idx: int(rows[idx].get("created_at_epoch", 0)))
    return invariant_keys, varying_keys, oldest_idx


def _encode_real_json_batch_embeddings(
    rows: list[dict[str, Any]], dim: int, rho_schema: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embed actual JSON dict tokens using deterministic SHA-256 token vectors (non-equicorrelated!).
    - Whole-Row JSON Pooling blends invariant schema vector v_inv and raw varying-field vector v_var[j]
      at energy ratio rho_schema, then normalizes to S^{d-1}.
    - Pre-Pooling Structured Field-Delta Keying strips invariant keys at the dict AST level (0 access to v_inv
      or rho_schema), embeds varying fields + ordinal oldest-rank tag, subtracts batch field centroid, and normalizes.
    Returns (k_json_pool_clean, k_json_fdk_clean, v_var_clean).
    """
    inv_keys, var_keys, oldest_idx = _extract_varying_field_keys(rows)
    assert len(inv_keys) == 5 and len(var_keys) == 4
    n_rows = len(rows)

    v_inv_sum = np.zeros(dim, dtype=np.float64)
    for k in inv_keys:
        v_inv_sum += _deterministic_token_unit_vec(f"json_inv::{k}={rows[0][k]}", dim)
    v_inv = v_inv_sum / max(float(np.linalg.norm(v_inv_sum)), 1e-12)

    v_var = np.empty((n_rows, dim), dtype=np.float64)
    for j, row in enumerate(rows):
        acc = np.zeros(dim, dtype=np.float64)
        for k in var_keys:
            acc += _deterministic_token_unit_vec(f"json_var::{k}={row[k]}", dim)
        # Ordinal within-batch tag (e.g. oldest timestamp indicator)
        acc += _deterministic_token_unit_vec(f"json_ord::is_oldest={int(j == oldest_idx)}", dim)
        v_var[j] = acc / max(float(np.linalg.norm(acc)), 1e-12)

    raw_pool = math.sqrt(rho_schema) * v_inv[None, :] + math.sqrt(1.0 - rho_schema) * v_var
    k_json_pool = raw_pool / np.maximum(np.linalg.norm(raw_pool, axis=1, keepdims=True), 1e-12)

    centered_var = v_var - np.mean(v_var, axis=0, keepdims=True)
    k_json_fdk = centered_var / np.maximum(
        np.linalg.norm(centered_var, axis=1, keepdims=True), 1e-12
    )
    return k_json_pool, k_json_fdk, v_var


def _theoretical_pairwise_snr(
    margin_mean: float, pair_corr: float, sigma_q: float, sigma_k: float, dim: int
) -> float:
    exact_var = 2.0 * (1.0 - pair_corr) * (sigma_q**2) + 2.0 * (sigma_k**2) * (
        1.0 + float(dim) * (sigma_q**2)
    )
    return (margin_mean**2) / max(exact_var, 1e-15)


def _run_real_json_non_equicorrelated_subtest(
    dim: int,
    k_cat: int,
    n_rows: int,
    m_slots: int,
    sigma_q: float,
    sigma_k: float,
    delta_gap_gate: float,
    n_trials_per_seed: int,
) -> dict[str, Any]:
    """Major 3 Subtest: Evaluate Whole-Row JSON Pooling vs Pre-Pooling Field-Delta Keying on real
    non-equicorrelated JSON records (where 5/8 rows share status='pending' and v_inv is not orthogonalized).
    """
    rho_high = 0.98
    rho_low = 0.50

    max_fdk_template_drift = 0.0
    raw_var_cos_min_seeds: list[float] = []
    raw_var_cos_mean_seeds: list[float] = []
    raw_var_cos_max_seeds: list[float] = []
    fdk_cos_min_seeds: list[float] = []
    fdk_cos_mean_seeds: list[float] = []
    fdk_cos_max_seeds: list[float] = []
    pool_cos_mean_seeds: list[float] = []

    snr_pool_seeds: list[float] = []
    snr_fdk_seeds: list[float] = []
    oov_pool_seeds: list[float] = []
    oov_fdk_seeds: list[float] = []
    err_pool_seeds: list[float] = []
    err_fdk_seeds: list[float] = []

    off_mask = ~np.eye(n_rows, dtype=bool)

    for seed in SEEDS:
        rng = np.random.default_rng(seed * 1777 + 98)
        catalog, _ = _build_static_tool_catalog(rng, k_cat=k_cat, dim=dim)

        rv_min_l: list[float] = []
        rv_mean_l: list[float] = []
        rv_max_l: list[float] = []
        fk_min_l: list[float] = []
        fk_mean_l: list[float] = []
        fk_max_l: list[float] = []
        pk_mean_l: list[float] = []

        z_pool: list[float] = []
        z_fdk: list[float] = []
        oov_p = 0
        oov_f = 0
        err_p = 0
        err_f = 0
        total_slots = n_trials_per_seed * m_slots

        for trial in range(n_trials_per_seed):
            batch_id = seed * 10000 + trial
            rows = _synthesize_structured_observation_rows(batch_id=batch_id, n_rows=n_rows)
            k_pool_hi, k_fdk_hi, v_var = _encode_real_json_batch_embeddings(
                rows, dim=dim, rho_schema=rho_high
            )
            _k_pool_lo, k_fdk_lo, _ = _encode_real_json_batch_embeddings(
                rows, dim=dim, rho_schema=rho_low
            )
            drift = float(np.max(np.linalg.norm(k_fdk_hi - k_fdk_lo, axis=1)))
            if drift > max_fdk_template_drift:
                max_fdk_template_drift = drift

            gram_var = (v_var @ v_var.T)[off_mask]
            gram_fdk = (k_fdk_hi @ k_fdk_hi.T)[off_mask]
            gram_pool = (k_pool_hi @ k_pool_hi.T)[off_mask]

            rv_min_l.append(float(np.min(gram_var)))
            rv_mean_l.append(float(np.mean(gram_var)))
            rv_max_l.append(float(np.max(gram_var)))

            fk_min_l.append(float(np.min(gram_fdk)))
            fk_mean_l.append(float(np.mean(gram_fdk)))
            fk_max_l.append(float(np.max(gram_fdk)))
            pk_mean_l.append(float(np.mean(gram_pool)))

            zeta_p = rng.normal(0.0, sigma_k, size=(n_rows, dim))
            zeta_f = rng.normal(0.0, sigma_k, size=(n_rows, dim))
            k_pool_noisy = k_pool_hi + zeta_p
            k_fdk_noisy = k_fdk_hi + zeta_f

            target_tools = rng.choice(k_cat, size=m_slots, replace=False)
            target_rows = rng.choice(n_rows, size=m_slots, replace=False)
            trial_err_p = False
            trial_err_f = False

            for m in range(m_slots):
                t_star = int(target_tools[m])
                j_star = int(target_rows[m])
                j_alt = (j_star + 2) % n_rows  # e.g., often both share status='pending' at even indices!

                xi_tool = rng.normal(0.0, sigma_q, size=dim)
                xi_obs = rng.normal(0.0, sigma_q, size=dim)
                q_tool = catalog[t_star] + xi_tool
                q_pool = k_pool_hi[j_star] + xi_obs
                q_fdk = k_fdk_hi[j_star] + xi_obs

                z_pool.append(float(np.dot(q_pool, k_pool_noisy[j_star] - k_pool_noisy[j_alt])))
                z_fdk.append(float(np.dot(q_fdk, k_fdk_noisy[j_star] - k_fdk_noisy[j_alt])))

                s_pool = k_pool_noisy @ q_pool
                pp = np.partition(s_pool, -2)
                if float(pp[-1] - pp[-2]) < delta_gap_gate:
                    oov_p += 1

                s_fdk = k_fdk_noisy @ q_fdk
                pf = np.partition(s_fdk, -2)
                if float(pf[-1] - pf[-2]) < delta_gap_gate:
                    oov_f += 1

                best_t = int(np.argmax(catalog @ q_tool))
                if best_t != t_star or int(np.argmax(s_pool)) != j_star:
                    trial_err_p = True
                if best_t != t_star or int(np.argmax(s_fdk)) != j_star:
                    trial_err_f = True

            if trial_err_p:
                err_p += 1
            if trial_err_f:
                err_f += 1

        zp_arr = np.asarray(z_pool, dtype=np.float64)
        zf_arr = np.asarray(z_fdk, dtype=np.float64)
        snr_pool_seeds.append(float((np.mean(zp_arr) ** 2) / max(np.var(zp_arr, ddof=1), 1e-15)))
        snr_fdk_seeds.append(float((np.mean(zf_arr) ** 2) / max(np.var(zf_arr, ddof=1), 1e-15)))
        oov_pool_seeds.append(oov_p / float(total_slots))
        oov_fdk_seeds.append(oov_f / float(total_slots))
        err_pool_seeds.append(err_p / float(n_trials_per_seed))
        err_fdk_seeds.append(err_f / float(n_trials_per_seed))

        raw_var_cos_min_seeds.append(float(np.mean(rv_min_l)))
        raw_var_cos_mean_seeds.append(float(np.mean(rv_mean_l)))
        raw_var_cos_max_seeds.append(float(np.mean(rv_max_l)))
        fdk_cos_min_seeds.append(float(np.mean(fk_min_l)))
        fdk_cos_mean_seeds.append(float(np.mean(fk_mean_l)))
        fdk_cos_max_seeds.append(float(np.mean(fk_max_l)))
        pool_cos_mean_seeds.append(float(np.mean(pk_mean_l)))

    mean_snr_p = float(np.mean(snr_pool_seeds))
    mean_snr_f = float(np.mean(snr_fdk_seeds))

    return {
        "rho_schema_tested": rho_high,
        "max_fdk_template_drift_l2_rho050_vs_rho098": round(max_fdk_template_drift, 12),
        "raw_varying_field_offdiag_cos_min_mean": round(float(np.mean(raw_var_cos_min_seeds)), 6),
        "raw_varying_field_offdiag_cos_mean": round(float(np.mean(raw_var_cos_mean_seeds)), 6),
        "raw_varying_field_offdiag_cos_max_mean": round(float(np.mean(raw_var_cos_max_seeds)), 6),
        "emp_pool_offdiag_cos_mean": round(float(np.mean(pool_cos_mean_seeds)), 6),
        "emp_fdk_offdiag_cos_min_mean": round(float(np.mean(fdk_cos_min_seeds)), 6),
        "emp_fdk_offdiag_cos_mean": round(float(np.mean(fdk_cos_mean_seeds)), 6),
        "emp_fdk_offdiag_cos_max_mean": round(float(np.mean(fdk_cos_max_seeds)), 6),
        "emp_snr_pool_matched_mean": round(mean_snr_p, 6),
        "emp_snr_fdk_matched_mean": round(mean_snr_f, 6),
        "emp_snr_gain_matched": round(mean_snr_f / max(mean_snr_p, 1e-15), 4),
        "emp_gate_false_oov_pool_mean": round(float(np.mean(oov_pool_seeds)), 6),
        "emp_gate_false_oov_fdk_mean": round(float(np.mean(oov_fdk_seeds)), 6),
        "emp_multislot_err_pool_matched_mean": round(float(np.mean(err_pool_seeds)), 6),
        "emp_multislot_err_pool_matched_std": round(float(np.std(err_pool_seeds, ddof=1)), 6),
        "emp_multislot_err_fdk_matched_mean": round(float(np.mean(err_fdk_seeds)), 6),
        "emp_multislot_err_fdk_matched_std": round(float(np.std(err_fdk_seeds, ddof=1)), 6),
    }


def run_suite_1_observation_binding() -> dict[str, Any]:
    dim = 128
    k_cat = 128
    n_rows = 8
    m_slots = 3
    gamma_field = 0.20
    sigma_q = 0.08
    sigma_k = 0.05
    alpha_tool = 1.0
    alpha_obs = 1.0
    delta_gap_gate = 0.12
    n_trials_per_seed = 400
    rho_grid = [0.50, 0.75, 0.90, 0.95, 0.98, 0.995]

    per_rho_results: list[dict[str, Any]] = []

    for rho_schema in rho_grid:
        seed_metrics: dict[str, list[float]] = {
            "emp_cos_pool": [],
            "emp_cos_fdk": [],
            "emp_snr_pool_matched": [],
            "emp_snr_pool_pred": [],
            "emp_snr_posthoc_noisy": [],
            "emp_snr_fdk_matched": [],
            "emp_snr_fdk_pred": [],
            "emp_gate_false_oov_pool": [],
            "emp_gate_false_oov_fdk": [],
            "emp_multislot_err_pool_matched": [],
            "emp_multislot_err_pool_pred": [],
            "emp_multislot_err_posthoc_noisy": [],
            "emp_multislot_err_fdk_matched": [],
            "emp_multislot_err_fdk_pred": [],
            "theo_cond_gaussian_ub_fdk_matched": [],
            "rho_cat": [],
        }

        for seed in SEEDS:
            rng = np.random.default_rng(seed * 1009 + int(round(rho_schema * 10000)))
            catalog, rho_cat = _build_static_tool_catalog(rng, k_cat=k_cat, dim=dim)
            seed_metrics["rho_cat"].append(rho_cat)

            cos_pool_acc: list[float] = []
            cos_fdk_acc: list[float] = []
            z_pool_matched: list[float] = []
            z_pool_pred: list[float] = []
            z_posthoc_noisy: list[float] = []
            z_fdk_matched: list[float] = []
            z_fdk_pred: list[float] = []

            gate_oov_pool = 0
            gate_oov_fdk = 0
            total_slots = n_trials_per_seed * m_slots

            err_pool_matched = 0
            err_pool_pred = 0
            err_posthoc = 0
            err_fdk_matched = 0
            err_fdk_pred = 0

            for trial in range(n_trials_per_seed):
                rows = _synthesize_structured_observation_rows(batch_id=trial, n_rows=n_rows)
                inv_keys, var_keys, _ = _extract_varying_field_keys(rows)
                assert len(inv_keys) == 5 and len(var_keys) == 4

                s_bar, deltas = _build_equicorrelated_basis(
                    rng, n_vecs=n_rows, dim=dim, target_corr=gamma_field
                )
                # 1. Clean Whole-Row Pooled Keys under idealized equicorrelated field model
                k_pool_clean = (
                    math.sqrt(rho_schema) * s_bar[None, :]
                    + math.sqrt(1.0 - rho_schema) * deltas
                )
                # 2. Structured Field-Delta Keying (strips inv_keys -> s_bar weight 0, centers onto regular simplex)
                delta_mean = np.mean(deltas, axis=0, keepdims=True)
                k_fdk_raw = deltas - delta_mean
                k_fdk_clean = k_fdk_raw / np.linalg.norm(k_fdk_raw, axis=1, keepdims=True)

                gram_pool = k_pool_clean @ k_pool_clean.T
                gram_fdk = k_fdk_clean @ k_fdk_clean.T
                off_mask = ~np.eye(n_rows, dtype=bool)
                cos_pool_acc.append(float(np.mean(gram_pool[off_mask])))
                cos_fdk_acc.append(float(np.mean(gram_fdk[off_mask])))

                zeta_pool = rng.normal(0.0, sigma_k, size=(n_rows, dim))
                zeta_fdk = rng.normal(0.0, sigma_k, size=(n_rows, dim))
                k_pool_noisy = k_pool_clean + zeta_pool
                k_fdk_noisy = k_fdk_clean + zeta_fdk

                # Subcase 1A: Post-hoc centering on ALREADY noisy pooled vectors
                posthoc_centered = k_pool_noisy - np.mean(k_pool_noisy, axis=0, keepdims=True)
                k_posthoc_noisy = posthoc_centered / np.maximum(
                    np.linalg.norm(posthoc_centered, axis=1, keepdims=True), 1e-12
                )

                target_tools = rng.choice(k_cat, size=m_slots, replace=False)
                target_rows = rng.choice(n_rows, size=m_slots, replace=False)

                slot_err_pm = False
                slot_err_pp = False
                slot_err_ph = False
                slot_err_fm = False
                slot_err_fp = False

                for m in range(m_slots):
                    t_star = int(target_tools[m])
                    j_star = int(target_rows[m])
                    j_alt = (j_star + 1) % n_rows

                    xi_tool = rng.normal(0.0, sigma_q, size=dim)
                    xi_obs = rng.normal(0.0, sigma_q, size=dim)
                    q_tool = catalog[t_star] + xi_tool

                    q_obs_pool_matched = k_pool_clean[j_star] + xi_obs
                    q_obs_pred = deltas[j_star] + xi_obs
                    q_obs_fdk_matched = k_fdk_clean[j_star] + xi_obs

                    z_pool_matched.append(
                        float(np.dot(q_obs_pool_matched, k_pool_noisy[j_star] - k_pool_noisy[j_alt]))
                    )
                    z_pool_pred.append(
                        float(np.dot(q_obs_pred, k_pool_noisy[j_star] - k_pool_noisy[j_alt]))
                    )
                    z_posthoc_noisy.append(
                        float(
                            np.dot(
                                q_obs_fdk_matched,
                                k_posthoc_noisy[j_star] - k_posthoc_noisy[j_alt],
                            )
                        )
                    )
                    z_fdk_matched.append(
                        float(np.dot(q_obs_fdk_matched, k_fdk_noisy[j_star] - k_fdk_noisy[j_alt]))
                    )
                    z_fdk_pred.append(
                        float(np.dot(q_obs_pred, k_fdk_noisy[j_star] - k_fdk_noisy[j_alt]))
                    )

                    row_scores_pool = k_pool_noisy @ q_obs_pool_matched
                    part_pool = np.partition(row_scores_pool, -2)
                    if float(part_pool[-1] - part_pool[-2]) < delta_gap_gate:
                        gate_oov_pool += 1

                    row_scores_fdk = k_fdk_noisy @ q_obs_fdk_matched
                    part_fdk = np.partition(row_scores_fdk, -2)
                    if float(part_fdk[-1] - part_fdk[-2]) < delta_gap_gate:
                        gate_oov_fdk += 1

                    tool_scores = alpha_tool * (catalog @ q_tool)
                    best_tool = int(np.argmax(tool_scores))

                    obs_scores_pm = alpha_obs * row_scores_pool
                    if best_tool != t_star or int(np.argmax(obs_scores_pm)) != j_star:
                        slot_err_pm = True

                    obs_scores_pp = alpha_obs * (k_pool_noisy @ q_obs_pred)
                    if best_tool != t_star or int(np.argmax(obs_scores_pp)) != j_star:
                        slot_err_pp = True

                    obs_scores_ph = alpha_obs * (k_posthoc_noisy @ q_obs_fdk_matched)
                    if best_tool != t_star or int(np.argmax(obs_scores_ph)) != j_star:
                        slot_err_ph = True

                    obs_scores_fm = alpha_obs * row_scores_fdk
                    if best_tool != t_star or int(np.argmax(obs_scores_fm)) != j_star:
                        slot_err_fm = True

                    obs_scores_fp = alpha_obs * (k_fdk_noisy @ q_obs_pred)
                    if best_tool != t_star or int(np.argmax(obs_scores_fp)) != j_star:
                        slot_err_fp = True

                if slot_err_pm:
                    err_pool_matched += 1
                if slot_err_pp:
                    err_pool_pred += 1
                if slot_err_ph:
                    err_posthoc += 1
                if slot_err_fm:
                    err_fdk_matched += 1
                if slot_err_fp:
                    err_fdk_pred += 1

            def _emp_snr(samples: list[float]) -> float:
                arr = np.asarray(samples, dtype=np.float64)
                return float((np.mean(arr) ** 2) / max(np.var(arr, ddof=1), 1e-15))

            seed_metrics["emp_cos_pool"].append(float(np.mean(cos_pool_acc)))
            seed_metrics["emp_cos_fdk"].append(float(np.mean(cos_fdk_acc)))
            seed_metrics["emp_snr_pool_matched"].append(_emp_snr(z_pool_matched))
            seed_metrics["emp_snr_pool_pred"].append(_emp_snr(z_pool_pred))
            seed_metrics["emp_snr_posthoc_noisy"].append(_emp_snr(z_posthoc_noisy))
            seed_metrics["emp_snr_fdk_matched"].append(_emp_snr(z_fdk_matched))
            seed_metrics["emp_snr_fdk_pred"].append(_emp_snr(z_fdk_pred))
            seed_metrics["emp_gate_false_oov_pool"].append(gate_oov_pool / float(total_slots))
            seed_metrics["emp_gate_false_oov_fdk"].append(gate_oov_fdk / float(total_slots))
            seed_metrics["emp_multislot_err_pool_matched"].append(
                err_pool_matched / float(n_trials_per_seed)
            )
            seed_metrics["emp_multislot_err_pool_pred"].append(
                err_pool_pred / float(n_trials_per_seed)
            )
            seed_metrics["emp_multislot_err_posthoc_noisy"].append(
                err_posthoc / float(n_trials_per_seed)
            )
            seed_metrics["emp_multislot_err_fdk_matched"].append(
                err_fdk_matched / float(n_trials_per_seed)
            )
            seed_metrics["emp_multislot_err_fdk_pred"].append(
                err_fdk_pred / float(n_trials_per_seed)
            )

            # Moment-matched / conditional-Gaussian plug-in union estimate (alpha_tool = alpha_obs = 1;
            # includes conservative cross-stratum term over (K_cat - 1)(n_rows - 1) pairs)
            snr_obs_fdk = _theoretical_pairwise_snr(
                margin_mean=n_rows / float(n_rows - 1),
                pair_corr=-1.0 / float(n_rows - 1),
                sigma_q=sigma_q,
                sigma_k=sigma_k,
                dim=dim,
            )
            snr_tool_min = _theoretical_pairwise_snr(
                margin_mean=1.0 - rho_cat,
                pair_corr=rho_cat,
                sigma_q=sigma_q,
                sigma_k=0.0,
                dim=dim,
            )
            var_tool = 2.0 * (1.0 - rho_cat) * (sigma_q**2)
            var_obs = 2.0 * (n_rows / float(n_rows - 1)) * (sigma_q**2) + 2.0 * (
                sigma_k**2
            ) * (1.0 + dim * (sigma_q**2))
            snr_cross = (
                (alpha_tool * (1.0 - rho_cat) + alpha_obs * (n_rows / float(n_rows - 1))) ** 2
            ) / ((alpha_tool**2) * var_tool + (alpha_obs**2) * var_obs)
            ub = m_slots * (
                (n_rows - 1) * _std_normal_cdf(-math.sqrt(snr_obs_fdk))
                + (k_cat - 1) * _std_normal_cdf(-math.sqrt(snr_tool_min))
                + (k_cat - 1) * (n_rows - 1) * _std_normal_cdf(-math.sqrt(snr_cross))
            )
            seed_metrics["theo_cond_gaussian_ub_fdk_matched"].append(min(1.0, float(ub)))

        c_pool = rho_schema + (1.0 - rho_schema) * gamma_field
        c_fdk = -1.0 / float(n_rows - 1)
        theo_snr_pool_matched = _theoretical_pairwise_snr(
            margin_mean=(1.0 - rho_schema) * (1.0 - gamma_field),
            pair_corr=c_pool,
            sigma_q=sigma_q,
            sigma_k=sigma_k,
            dim=dim,
        )
        theo_snr_pool_pred = _theoretical_pairwise_snr(
            margin_mean=math.sqrt(1.0 - rho_schema) * (1.0 - gamma_field),
            pair_corr=c_pool,
            sigma_q=sigma_q,
            sigma_k=sigma_k,
            dim=dim,
        )
        theo_snr_fdk_matched = _theoretical_pairwise_snr(
            margin_mean=n_rows / float(n_rows - 1),
            pair_corr=c_fdk,
            sigma_q=sigma_q,
            sigma_k=sigma_k,
            dim=dim,
        )
        theo_snr_fdk_pred = _theoretical_pairwise_snr(
            margin_mean=math.sqrt((n_rows / float(n_rows - 1)) * (1.0 - gamma_field)),
            pair_corr=c_fdk,
            sigma_q=sigma_q,
            sigma_k=sigma_k,
            dim=dim,
        )

        per_rho_results.append(
            {
                "rho_schema": rho_schema,
                "theo_cos_pool": round(c_pool, 6),
                "emp_cos_pool_mean": round(float(np.mean(seed_metrics["emp_cos_pool"])), 6),
                "theo_cos_fdk_simplex": round(c_fdk, 6),
                "emp_cos_fdk_mean": round(float(np.mean(seed_metrics["emp_cos_fdk"])), 6),
                "theo_clean_margin_pool": round((1.0 - rho_schema) * (1.0 - gamma_field), 6),
                "theo_clean_margin_fdk": round(n_rows / float(n_rows - 1), 6),
                "theo_snr_pool_matched": round(theo_snr_pool_matched, 6),
                "emp_snr_pool_matched_mean": round(
                    float(np.mean(seed_metrics["emp_snr_pool_matched"])), 6
                ),
                "theo_snr_fdk_matched": round(theo_snr_fdk_matched, 6),
                "emp_snr_fdk_matched_mean": round(
                    float(np.mean(seed_metrics["emp_snr_fdk_matched"])), 6
                ),
                "theo_snr_gain_matched": round(theo_snr_fdk_matched / theo_snr_pool_matched, 4),
                "emp_snr_gain_matched": round(
                    float(np.mean(seed_metrics["emp_snr_fdk_matched"]))
                    / float(np.mean(seed_metrics["emp_snr_pool_matched"])),
                    4,
                ),
                "theo_snr_pool_pred": round(theo_snr_pool_pred, 6),
                "emp_snr_pool_pred_mean": round(
                    float(np.mean(seed_metrics["emp_snr_pool_pred"])), 6
                ),
                "theo_snr_fdk_pred": round(theo_snr_fdk_pred, 6),
                "emp_snr_fdk_pred_mean": round(float(np.mean(seed_metrics["emp_snr_fdk_pred"])), 6),
                "theo_snr_gain_pred": round(theo_snr_fdk_pred / theo_snr_pool_pred, 4),
                "emp_snr_gain_pred": round(
                    float(np.mean(seed_metrics["emp_snr_fdk_pred"]))
                    / float(np.mean(seed_metrics["emp_snr_pool_pred"])),
                    4,
                ),
                "emp_snr_posthoc_noisy_mean": round(
                    float(np.mean(seed_metrics["emp_snr_posthoc_noisy"])), 6
                ),
                "emp_gate_false_oov_pool_mean": round(
                    float(np.mean(seed_metrics["emp_gate_false_oov_pool"])), 6
                ),
                "emp_gate_false_oov_fdk_mean": round(
                    float(np.mean(seed_metrics["emp_gate_false_oov_fdk"])), 6
                ),
                "emp_multislot_err_pool_matched_mean": round(
                    float(np.mean(seed_metrics["emp_multislot_err_pool_matched"])), 6
                ),
                "emp_multislot_err_pool_matched_std": round(
                    float(np.std(seed_metrics["emp_multislot_err_pool_matched"], ddof=1)), 6
                ),
                "emp_multislot_err_pool_pred_mean": round(
                    float(np.mean(seed_metrics["emp_multislot_err_pool_pred"])), 6
                ),
                "emp_multislot_err_posthoc_noisy_mean": round(
                    float(np.mean(seed_metrics["emp_multislot_err_posthoc_noisy"])), 6
                ),
                "emp_multislot_err_fdk_matched_mean": round(
                    float(np.mean(seed_metrics["emp_multislot_err_fdk_matched"])), 6
                ),
                "emp_multislot_err_fdk_matched_std": round(
                    float(np.std(seed_metrics["emp_multislot_err_fdk_matched"], ddof=1)), 6
                ),
                "emp_multislot_err_fdk_pred_mean": round(
                    float(np.mean(seed_metrics["emp_multislot_err_fdk_pred"])), 6
                ),
                "theo_union_bound_fdk_matched_mean": round(
                    float(np.mean(seed_metrics["theo_cond_gaussian_ub_fdk_matched"])), 6
                ),
            }
        )

    real_json_subtest = _run_real_json_non_equicorrelated_subtest(
        dim=dim,
        k_cat=k_cat,
        n_rows=n_rows,
        m_slots=m_slots,
        sigma_q=sigma_q,
        sigma_k=sigma_k,
        delta_gap_gate=delta_gap_gate,
        n_trials_per_seed=n_trials_per_seed,
    )

    return {
        "config": {
            "dim": dim,
            "k_cat": k_cat,
            "n_rows": n_rows,
            "m_slots": m_slots,
            "alpha_tool": alpha_tool,
            "alpha_obs": alpha_obs,
            "gamma_field": gamma_field,
            "sigma_q": sigma_q,
            "sigma_k": sigma_k,
            "delta_gap_gate": delta_gap_gate,
            "n_trials_per_seed": n_trials_per_seed,
        },
        "rho_sweep": per_rho_results,
        "real_json_non_equicorrelated_subtest": real_json_subtest,
    }


# ============================================================================
# PILLAR 2: Finite-Horizon Belief-State POMDP Optimal Stopping & Counterexample
# ============================================================================


@dataclass(frozen=True)
class POMDPCostParams:
    c_step: float = 0.02
    c_replan: float = 1.00
    c_fe: float = 5.00
    c_prem: float = 6.00
    lambda_done: float = 0.20

    @property
    def tau_myopic(self) -> float:
        return 1.0 - (self.c_replan - self.c_step) / self.c_fe

    @property
    def q_local_exclusion_cap(self) -> float:
        return (self.c_replan - self.c_step) / self.c_fe


class BeliefPOMDPSolver:
    """Exact backward-induction solver for the finite-horizon ReAct stopping & escalation POMDP
    under Definition 2.1 (uncertain current-step q_t in [0, 1] with binary observable future Z_{t+1}).
    """

    def __init__(
        self,
        params: POMDPCostParams,
        t_max: int,
        p_support: np.ndarray,
        p_weights: np.ndarray,
        pi_grid_size: int = 4001,
    ) -> None:
        self.params = params
        self.t_max = t_max
        self.p_support = np.asarray(p_support, dtype=np.float64)
        self.p_weights = np.asarray(p_weights, dtype=np.float64)
        self.p_weights = self.p_weights / float(np.sum(self.p_weights))
        self.pi_grid = np.linspace(0.0, 1.0, pi_grid_size, dtype=np.float64)
        # v_bar[h, idx] = E_P[V_h(q=0, pi=pi_grid[idx], P)]
        self.v_bar = np.zeros((t_max + 1, pi_grid_size), dtype=np.float64)
        self.v_bar[0, :] = params.c_prem
        self.theta_star = np.zeros(t_max + 1, dtype=np.float64)
        self._solve_backward()

    def _interp_v_bar(self, h: int, theta: np.ndarray | float) -> np.ndarray | float:
        return np.interp(theta, self.pi_grid, self.v_bar[h])

    def d_gap(self, h: int, theta: np.ndarray | float) -> np.ndarray | float:
        """D_h(theta) = (1 - theta)*C_FE + (1 - lambda)*(V_{h-1}(theta) - V_{h-1}(1)), strictly decreasing."""
        assert 1 <= h <= self.t_max
        p = self.params
        cont = 1.0 - p.lambda_done
        v_diff = self._interp_v_bar(h - 1, theta) - float(self.v_bar[h - 1, -1])
        return (1.0 - theta) * p.c_fe + cont * v_diff

    def _solve_backward(self) -> None:
        p = self.params
        cont = 1.0 - p.lambda_done
        for h in range(1, self.t_max + 1):
            esc_cost = min(p.c_prem, p.c_replan + cont * float(self.v_bar[h - 1, -1]))
            g_vals = (
                p.c_step
                + (1.0 - self.pi_grid) * p.c_fe
                + cont * self.v_bar[h - 1, :]
            )
            if g_vals[-1] >= esc_cost:
                self.theta_star[h] = 1.0
            elif g_vals[0] <= esc_cost:
                self.theta_star[h] = 0.0
            else:
                self.theta_star[h] = float(
                    np.interp(esc_cost, g_vals[::-1], self.pi_grid[::-1])
                )

            theta_mat = np.outer(self.pi_grid, self.p_support)
            v_prev_interp = np.interp(theta_mat, self.pi_grid, self.v_bar[h - 1])
            q_local_mat = p.c_step + (1.0 - theta_mat) * p.c_fe + cont * v_prev_interp
            v_mat = np.minimum(esc_cost, q_local_mat)
            self.v_bar[h, :] = v_mat @ self.p_weights

    def q_values(self, h: int, q_term: float, pi_t: float, p_t: float) -> dict[str, float]:
        assert 1 <= h <= self.t_max
        p = self.params
        cont = 1.0 - p.lambda_done
        theta = max(0.0, min(1.0, pi_t * p_t))
        q_done = (1.0 - q_term) * p.c_prem
        q_cloud = p.c_replan + (1.0 - q_term) * cont * float(self.v_bar[h - 1, -1])
        v_next_theta = float(self._interp_v_bar(h - 1, theta))
        q_local = (
            p.c_step
            + q_term * p.c_fe
            + (1.0 - q_term) * ((1.0 - theta) * p.c_fe + cont * v_next_theta)
        )
        return {
            "DONE_ASK": q_done,
            "CLOUD_REPLAN": q_cloud,
            "LOCAL_HOP": q_local,
        }

    def optimal_action(self, h: int, q_term: float, pi_t: float, p_t: float) -> str:
        qs = self.q_values(h=h, q_term=q_term, pi_t=pi_t, p_t=p_t)
        # Deterministic safety tie-break: DONE_ASK > CLOUD_REPLAN > LOCAL_HOP
        best_act = "DONE_ASK"
        best_val = qs["DONE_ASK"]
        for act in ("CLOUD_REPLAN", "LOCAL_HOP"):
            if qs[act] < best_val - 1e-12:
                best_val = qs[act]
                best_act = act
        return best_act

    def theta_threshold(self, h: int, q_term: float = 0.0) -> float:
        """Exact joint-confidence switching boundary Theta*(h, q_t) between LOCAL_HOP and CLOUD_REPLAN:
        - If q_t >= 1 - tau_myopic = (C_replan - c_step)/C_FE, LOCAL_HOP is never strictly optimal (returns 1.0).
        - If 0 <= q_t < 1 - tau_myopic, solves D_h(Theta*(h, q_t)) = (C_replan - c_step - q_t * C_FE) / (1 - q_t),
          which reduces to Theta*(h) at q_t = 0 and equals tau_myopic / (1 - q_t) in closed form at h = 1.
        """
        assert 1 <= h <= self.t_max
        p = self.params
        if q_term >= p.q_local_exclusion_cap:
            return 1.0
        rhs = (p.c_replan - p.c_step - q_term * p.c_fe) / max(1.0 - q_term, 1e-15)
        if rhs <= 0.0:
            return 1.0
        d_grid = np.asarray(self.d_gap(h, self.pi_grid), dtype=np.float64)
        if rhs >= float(d_grid[0]):
            return 0.0
        return float(np.interp(rhs, d_grid[::-1], self.pi_grid[::-1]))

    def tau_local_threshold(self, h: int, pi_t: float, q_term: float = 0.0) -> float:
        if pi_t <= 1e-12 or q_term >= self.params.q_local_exclusion_cap:
            return 1.0
        return min(1.0, self.theta_threshold(h=h, q_term=q_term) / pi_t)

    def q_term_cloud_threshold(self, h: int) -> float:
        assert 1 <= h <= self.t_max
        p = self.params
        cont = 1.0 - p.lambda_done
        denom = p.c_prem - cont * float(self.v_bar[h - 1, -1])
        return max(0.0, min(1.0, 1.0 - p.c_replan / max(denom, 1e-12)))

    def q_term_local_threshold(self, h: int, theta_t: float) -> float:
        assert 1 <= h <= self.t_max
        p = self.params
        cont = 1.0 - p.lambda_done
        theta_c = max(0.0, min(1.0, theta_t))
        v_th = float(self._interp_v_bar(h - 1, theta_c))
        num = p.c_prem - p.c_step - (1.0 - theta_c) * p.c_fe - cont * v_th
        den = p.c_prem + theta_c * p.c_fe - cont * v_th
        return max(0.0, min(1.0, num / max(den, 1e-12)))

    def q_term_threshold(self, h: int, theta_t: float) -> float:
        """Exact continuous termination threshold q_term*(h, theta_t) = max(q_term_cloud(h), q_term_local(h, theta_t))."""
        return max(
            self.q_term_cloud_threshold(h=h),
            self.q_term_local_threshold(h=h, theta_t=theta_t),
        )

    def optimal_action_via_thresholds(
        self, h: int, q_term: float, pi_t: float, p_t: float
    ) -> str:
        """Exact 3-region decision using ONLY q_term*(h, theta_t) and Theta*(h, q_t)
        with identical 1e-12 safety tie-breaking (DONE_ASK > CLOUD_REPLAN > LOCAL_HOP).
        """
        p = self.params
        cont = 1.0 - p.lambda_done
        theta = max(0.0, min(1.0, pi_t * p_t))

        # 1. Check DONE_ASK <= min(CLOUD_REPLAN, LOCAL_HOP) via exact threshold slopes
        slope_cloud = p.c_prem - cont * float(self.v_bar[h - 1, -1])
        v_th = float(self._interp_v_bar(h - 1, theta))
        slope_local = p.c_prem + theta * p.c_fe - cont * v_th
        q_c = self.q_term_cloud_threshold(h=h)
        q_l = self.q_term_local_threshold(h=h, theta_t=theta)

        cloud_strictly_beats_done = (q_c - q_term) * slope_cloud > 1e-12
        local_strictly_beats_done = (q_l - q_term) * slope_local > 1e-12
        if (not cloud_strictly_beats_done) and (not local_strictly_beats_done):
            return "DONE_ASK"

        # 2. Active continuation region: compare LOCAL_HOP vs CLOUD_REPLAN via Theta*(h, q_t)
        if q_term >= p.q_local_exclusion_cap:
            return "CLOUD_REPLAN"
        th_q = self.theta_threshold(h=h, q_term=q_term)
        rhs = (p.c_replan - p.c_step - q_term * p.c_fe) / max(1.0 - q_term, 1e-15)
        d_now = float(self.d_gap(h=h, theta=theta))
        if theta > th_q and (1.0 - q_term) * (rhs - d_now) > 1e-12:
            return "LOCAL_HOP"
        return "CLOUD_REPLAN"


def run_suite_2_pomdp_stopping_and_counterexample() -> dict[str, Any]:
    base_params = POMDPCostParams(
        c_step=0.02, c_replan=1.00, c_fe=5.00, c_prem=6.00, lambda_done=0.20
    )

    # Part 2A: Active Counterexample 2.1 — Exact deterministic-horizon (lambda=0 during H active steps)
    p_const = 0.85
    horizons = [1, 2, 4, 6, 8, 10]
    n_rollouts_per_seed = 2000
    counterexample_rows: list[dict[str, Any]] = []

    for h_len in horizons:
        det_params = POMDPCostParams(
            c_step=base_params.c_step,
            c_replan=base_params.c_replan,
            c_fe=base_params.c_fe,
            c_prem=base_params.c_prem,
            lambda_done=0.0,
        )
        solver_det = BeliefPOMDPSolver(
            params=det_params,
            t_max=h_len,
            p_support=np.array([p_const], dtype=np.float64),
            p_weights=np.array([1.0], dtype=np.float64),
            pi_grid_size=2001,
        )
        solver_det.v_bar[0, :] = 0.0
        for hh in range(1, h_len + 1):
            esc_c = det_params.c_replan + float(solver_det.v_bar[hh - 1, -1])
            g_v = (
                det_params.c_step
                + (1.0 - solver_det.pi_grid) * det_params.c_fe
                + solver_det.v_bar[hh - 1, :]
            )
            solver_det.theta_star[hh] = float(
                np.interp(esc_c, g_v[::-1], solver_det.pi_grid[::-1])
            )
            th_m = solver_det.pi_grid * p_const
            vp = np.interp(th_m, solver_det.pi_grid, solver_det.v_bar[hh - 1])
            ql = det_params.c_step + (1.0 - th_m) * det_params.c_fe + vp
            solver_det.v_bar[hh, :] = np.minimum(esc_c, ql)

        theo_greedy_cost = (
            h_len * (det_params.c_step + det_params.c_fe)
            - det_params.c_fe * p_const * (1.0 - (p_const**h_len)) / (1.0 - p_const)
        )
        theo_greedy_corrupt = 1.0 - (p_const**h_len)
        theo_cloud_cost = h_len * det_params.c_replan
        theo_pomdp_cost = float(solver_det.v_bar[h_len, -1])

        emp_greedy_costs: list[float] = []
        emp_greedy_corrupts: list[float] = []
        emp_pomdp_costs: list[float] = []
        emp_pomdp_corrupts: list[float] = []
        emp_pomdp_cloud_calls: list[float] = []

        for seed in SEEDS:
            rng = np.random.default_rng(seed * 2027 + h_len)
            g_cost_acc = 0.0
            g_corr_acc = 0
            p_cost_acc = 0.0
            p_corr_acc = 0
            p_c_calls = 0

            for _ in range(n_rollouts_per_seed):
                on_track_g = True
                for _step in range(h_len):
                    g_cost_acc += det_params.c_step
                    if on_track_g and (rng.random() < p_const):
                        on_track_g = True
                    else:
                        on_track_g = False
                    if not on_track_g:
                        g_cost_acc += det_params.c_fe
                if not on_track_g:
                    g_corr_acc += 1

                on_track_p = True
                pi_belief = 1.0
                for step_idx in range(h_len):
                    rem_h = h_len - step_idx
                    theta_now = pi_belief * p_const
                    if theta_now >= float(solver_det.theta_star[rem_h]):
                        p_cost_acc += det_params.c_step
                        if on_track_p and (rng.random() < p_const):
                            on_track_p = True
                        else:
                            on_track_p = False
                        if not on_track_p:
                            p_cost_acc += det_params.c_fe
                        pi_belief = theta_now
                    else:
                        p_cost_acc += det_params.c_replan
                        p_c_calls += 1
                        on_track_p = True
                        pi_belief = 1.0
                if not on_track_p:
                    p_corr_acc += 1

            emp_greedy_costs.append(g_cost_acc / float(n_rollouts_per_seed))
            emp_greedy_corrupts.append(g_corr_acc / float(n_rollouts_per_seed))
            emp_pomdp_costs.append(p_cost_acc / float(n_rollouts_per_seed))
            emp_pomdp_corrupts.append(p_corr_acc / float(n_rollouts_per_seed))
            emp_pomdp_cloud_calls.append(p_c_calls / float(n_rollouts_per_seed))

        counterexample_rows.append(
            {
                "horizon_H": h_len,
                "step_confidence_p": p_const,
                "tau_myopic": round(det_params.tau_myopic, 6),
                "theo_greedy_corruption_prob": round(theo_greedy_corrupt, 6),
                "emp_greedy_corruption_mean": round(float(np.mean(emp_greedy_corrupts)), 6),
                "theo_greedy_total_cost": round(theo_greedy_cost, 6),
                "emp_greedy_total_cost_mean": round(float(np.mean(emp_greedy_costs)), 6),
                "emp_greedy_total_cost_std": round(float(np.std(emp_greedy_costs, ddof=1)), 6),
                "static_always_cloud_cost": round(theo_cloud_cost, 6),
                "theo_pomdp_optimal_cost": round(theo_pomdp_cost, 6),
                "emp_pomdp_total_cost_mean": round(float(np.mean(emp_pomdp_costs)), 6),
                "emp_pomdp_total_cost_std": round(float(np.std(emp_pomdp_costs, ddof=1)), 6),
                "emp_pomdp_final_corruption_mean": round(float(np.mean(emp_pomdp_corrupts)), 6),
                "emp_pomdp_cloud_calls_mean": round(float(np.mean(emp_pomdp_cloud_calls)), 4),
            }
        )

    # Part 2B: Bellman Optimal Threshold Evolution Theta*(h) across h = 1..10
    # Covers ideal (p0=1.0), continuous Beta(14,2), saturated sawtooth (p0=0.90),
    # unsaturated interior (p0=0.95), and near-ideal unsaturated monotone (p0=0.99).
    t_max = 10
    solver_ideal = BeliefPOMDPSolver(
        params=base_params,
        t_max=t_max,
        p_support=np.array([1.0]),
        p_weights=np.array([1.0]),
        pi_grid_size=4001,
    )
    p_grid = np.linspace(0.005, 0.995, 399, dtype=np.float64)
    beta_pdf = (p_grid**13) * ((1.0 - p_grid) ** 1)
    beta_pdf /= np.sum(beta_pdf)
    solver_beta = BeliefPOMDPSolver(
        params=base_params,
        t_max=t_max,
        p_support=p_grid,
        p_weights=beta_pdf,
        pi_grid_size=4001,
    )
    solver_p090 = BeliefPOMDPSolver(
        params=base_params,
        t_max=t_max,
        p_support=np.array([0.90]),
        p_weights=np.array([1.0]),
        pi_grid_size=4001,
    )
    solver_p095 = BeliefPOMDPSolver(
        params=base_params,
        t_max=t_max,
        p_support=np.array([0.95]),
        p_weights=np.array([1.0]),
        pi_grid_size=8001,
    )
    solver_p099 = BeliefPOMDPSolver(
        params=base_params,
        t_max=t_max,
        p_support=np.array([0.99]),
        p_weights=np.array([1.0]),
        pi_grid_size=8001,
    )

    threshold_table: list[dict[str, Any]] = []
    lam = base_params.lambda_done
    for h in range(1, t_max + 1):
        closed_form_ideal = 1.0 - (
            lam * (base_params.c_replan - base_params.c_step)
        ) / (base_params.c_fe * (1.0 - ((1.0 - lam) ** h)))
        th_ideal_num = float(solver_ideal.theta_star[h])
        th_beta_num = float(solver_beta.theta_star[h])
        th_p090_num = float(solver_p090.theta_star[h])
        th_p095_num = float(solver_p095.theta_star[h])
        th_p099_num = float(solver_p099.theta_star[h])
        threshold_table.append(
            {
                "remaining_horizon_h": h,
                "theo_closed_form_ideal_theta_star": round(closed_form_ideal, 6),
                "num_dp_ideal_theta_star": round(th_ideal_num, 6),
                "abs_diff_ideal_dp_vs_closed_form": round(abs(closed_form_ideal - th_ideal_num), 8),
                "beta_14_2_theta_star": round(th_beta_num, 6),
                "subunity_p090_sawtooth_theta_star": round(th_p090_num, 6),
                "subunity_p095_unsaturated_theta_star": round(th_p095_num, 6),
                "subunity_p099_near_ideal_theta_star": round(th_p099_num, 6),
                "max_allowed_uncertainty_H2_nats_beta": round(
                    _binary_entropy_nats(th_beta_num), 6
                ),
                "q_term_stop_threshold_at_low_theta_beta": round(
                    solver_beta.q_term_threshold(h=h, theta_t=0.50), 6
                ),
            }
        )

    # Proposition 2.2 regime diagnostics (saturated vs unsaturated universal invariant band)
    prop_2_2_regimes: dict[str, Any] = {}
    for label, p0_val, slv in (
        ("p0_0.90_saturated_sawtooth", 0.90, solver_p090),
        ("p0_0.95_unsaturated_interior", 0.95, solver_p095),
        ("p0_0.99_near_ideal_monotone", 0.99, solver_p099),
    ):
        th_cap = base_params.tau_myopic + (1.0 - lam) * (p0_val - base_params.tau_myopic)
        prod_check = p0_val * th_cap
        prop_2_2_regimes[label] = {
            "p0": p0_val,
            "tau_myopic": round(base_params.tau_myopic, 6),
            "theta_cap": round(th_cap, 6),
            "p0_times_theta_cap": round(prod_check, 6),
            "saturated_sawtooth_condition_holds": bool(prod_check <= base_params.tau_myopic + 1e-12),
            "theta_star_h1": round(float(slv.theta_star[1]), 6),
            "theta_star_h2": round(float(slv.theta_star[2]), 6),
            "theta_star_h3": round(float(slv.theta_star[3]), 6),
            "all_h2_to_h10_within_invariant_band": bool(
                all(
                    base_params.tau_myopic < float(slv.theta_star[hh]) <= th_cap + 1e-9
                    for hh in range(2, t_max + 1)
                )
            ),
        }

    # Major 1 explicit q_t > 0 switching regression witnesses
    q_pos_witnesses: list[dict[str, Any]] = []
    for q_val in (0.00, 0.06, 0.10, 0.196, 0.25):
        q_pos_witnesses.append(
            {
                "h": 1,
                "q_t": q_val,
                "theta_t": 0.85,
                "theta_threshold_h1_qt": round(solver_beta.theta_threshold(h=1, q_term=q_val), 6),
                "q_term_threshold_h1_th085": round(
                    solver_beta.q_term_threshold(h=1, theta_t=0.85), 6
                ),
                "optimal_action_argmin": solver_beta.optimal_action(
                    h=1, q_term=q_val, pi_t=1.0, p_t=0.85
                ),
                "optimal_action_via_thresholds": solver_beta.optimal_action_via_thresholds(
                    h=1, q_term=q_val, pi_t=1.0, p_t=0.85
                ),
            }
        )

    # Part 2C: Strict monotonicity of tau*_local(h=6, pi_t, q_t=0) vs prior trajectory entropy H_2(pi_t)
    pi_probe = [1.00, 0.96, 0.92, 0.88, 0.84, 0.80]
    entropy_monotonicity_curve: list[dict[str, Any]] = []
    for pi_val in pi_probe:
        entropy_monotonicity_curve.append(
            {
                "prior_integrity_pi_t": pi_val,
                "prior_entropy_H2_nats": round(_binary_entropy_nats(pi_val), 6),
                "tau_local_star_h6_beta": round(
                    solver_beta.tau_local_threshold(h=6, pi_t=pi_val, q_term=0.0), 6
                ),
                "mandatory_cloud_stop_loss": bool(
                    pi_val < float(solver_beta.theta_star[6])
                ),
            }
        )

    return {
        "cost_params": {
            "c_step": base_params.c_step,
            "c_replan": base_params.c_replan,
            "c_fe": base_params.c_fe,
            "c_prem": base_params.c_prem,
            "lambda_done": base_params.lambda_done,
            "tau_myopic": round(base_params.tau_myopic, 6),
            "q_local_exclusion_cap": round(base_params.q_local_exclusion_cap, 6),
        },
        "counterexample_2_1_greedy_explosion": counterexample_rows,
        "bellman_horizon_thresholds": threshold_table,
        "prop_2_2_regime_summary": prop_2_2_regimes,
        "q_positive_switching_witnesses": q_pos_witnesses,
        "uncertainty_monotonicity_h6": entropy_monotonicity_curve,
    }


# ============================================================================
# PILLAR 3: Directed State-Graph Deadlock & Semantic Oscillation (`Loop-Guard`)
# ============================================================================


@dataclass
class LoopGuardDecision:
    triggered: bool
    detected_period: int
    trigger_reason: str
    full_sig: tuple[str, str, str]
    quotient_sig: tuple[str, str]
    progress_potential: tuple[int, int, int]


class DeterministicLoopGuard:
    """Finite-window W deterministic cycle & semantic oscillation detector with Progress Potential,
    plus optional O(1)-space Brent power-of-two teleporting anchor for L > W comparison.
    """

    def __init__(self, window_w: int = 4, enable_brent_anchor: bool = False) -> None:
        assert window_w >= 1
        self.window_w = window_w
        self.enable_brent_anchor = enable_brent_anchor
        self.history: list[
            tuple[int, tuple[str, str, str], tuple[str, str], tuple[int, int, int]]
        ] = []
        self.mutated_entities: set[str] = set()
        self.discovered_records: set[str] = set()
        self.processed_stages: set[str] = set()
        self._step_idx = 0
        self._brent_power = 1
        self._brent_lam = 0
        self._brent_anchor: tuple[
            int, tuple[str, str, str], tuple[str, str], tuple[int, int, int]
        ] | None = None

    def current_potential(self) -> tuple[int, int, int]:
        return (
            len(self.mutated_entities),
            len(self.discovered_records),
            len(self.processed_stages),
        )

    def observe_transition(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        raw_obs: dict[str, Any],
        world_state_snapshot: dict[str, Any],
    ) -> LoopGuardDecision:
        self._step_idx += 1
        tool_sig = tool_name.strip().lower()
        canon_arg_hash = _sha256_hex(_canonical_json_bytes(raw_args))

        clean_obs = _strip_ephemeral_fields(raw_obs)
        obs_payload = {"obs": clean_obs, "world": world_state_snapshot}
        obs_state_hash = _sha256_hex(_canonical_json_bytes(obs_payload))

        status_code = int(clean_obs.get("status_code", 200))
        if status_code == 200:
            mut_id = clean_obs.get("mutated_entity_id")
            if isinstance(mut_id, str) and mut_id:
                self.mutated_entities.add(mut_id)
            records = clean_obs.get("records", [])
            if isinstance(records, list):
                for rec in records:
                    if isinstance(rec, dict) and "record_id" in rec:
                        self.discovered_records.add(str(rec["record_id"]))
            eof_cursor = clean_obs.get("cursor_eof_tag")
            if isinstance(eof_cursor, str) and eof_cursor:
                self.processed_stages.add(f"eof::{eof_cursor}")
        elif status_code == 429:
            endpoint_id = str(clean_obs.get("endpoint", tool_sig))
            self.processed_stages.add(f"rl_seen::{endpoint_id}")

        phi_now = self.current_potential()
        full_sig = (tool_sig, canon_arg_hash, obs_state_hash)
        sem_class = str(clean_obs.get("effect_class", "READ" if status_code == 200 else f"ERR_{status_code}"))
        quotient_sig = (sem_class, obs_state_hash)

        win_slice = self.history[-self.window_w :]
        for prev_step, prev_full, prev_quot, prev_phi in reversed(win_slice):
            if phi_now <= prev_phi:
                if full_sig == prev_full:
                    return LoopGuardDecision(
                        triggered=True,
                        detected_period=self._step_idx - prev_step,
                        trigger_reason="EXACT_STATE_REPEAT_DEADLOCK",
                        full_sig=full_sig,
                        quotient_sig=quotient_sig,
                        progress_potential=phi_now,
                    )
                if quotient_sig == prev_quot:
                    return LoopGuardDecision(
                        triggered=True,
                        detected_period=self._step_idx - prev_step,
                        trigger_reason="SEMANTIC_QUOTIENT_OSCILLATION",
                        full_sig=full_sig,
                        quotient_sig=quotient_sig,
                        progress_potential=phi_now,
                    )

        if self.enable_brent_anchor and self._brent_anchor is not None:
            b_step, b_full, b_quot, b_phi = self._brent_anchor
            if phi_now <= b_phi and (full_sig == b_full or quotient_sig == b_quot):
                return LoopGuardDecision(
                    triggered=True,
                    detected_period=self._step_idx - b_step,
                    trigger_reason="BRENT_ANCHOR_LONG_CYCLE",
                    full_sig=full_sig,
                    quotient_sig=quotient_sig,
                    progress_potential=phi_now,
                )

        entry = (self._step_idx, full_sig, quotient_sig, phi_now)
        self.history.append(entry)
        if len(self.history) > self.window_w:
            self.history.pop(0)

        if self.enable_brent_anchor:
            if self._brent_anchor is None:
                self._brent_anchor = entry
                self._brent_power = 1
                self._brent_lam = 0
            else:
                self._brent_lam += 1
                if self._brent_lam == self._brent_power:
                    self._brent_anchor = entry
                    self._brent_power *= 2
                    self._brent_lam = 0

        return LoopGuardDecision(
            triggered=False,
            detected_period=0,
            trigger_reason="PROGRESS_OR_FRESH_STATE",
            full_sig=full_sig,
            quotient_sig=quotient_sig,
            progress_potential=phi_now,
        )


def _generate_trace_family(
    rng: np.random.Generator, family: str, trial_id: int
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]], bool, int]:
    """Generate realistic execution trace tuples (tool, args, obs, world_state).
    Returns (steps, is_cycle_ground_truth, true_period_L).
    """
    steps: list[tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    def _noisy_headers(step_k: int) -> dict[str, Any]:
        return {
            "request_id": f"req-{trial_id}-{step_k}-{int(rng.integers(10000, 99999))}",
            "server_ts_ms": 1766920000000 + step_k * int(rng.integers(9, 45)),
        }

    if family == "legit_pagination_p1_to_p8":
        world = {"committed": []}
        for page in range(1, 9):
            hdr = _noisy_headers(page)
            if page < 8:
                recs = [
                    {"record_id": f"PR-{trial_id}-{page}-{r}", "state": "open"}
                    for r in range(3)
                ]
                obs = {
                    **hdr,
                    "status_code": 200,
                    "effect_class": "READ_PAGE",
                    "records": recs,
                    "has_more": True,
                }
            else:
                obs = {
                    **hdr,
                    "status_code": 200,
                    "effect_class": "READ_EOF",
                    "records": [],
                    "has_more": False,
                    "cursor_eof_tag": "prs_main_eof",
                }
            args = (
                {"page": page, "repo": "core/gateway"}
                if page % 2 == 0
                else {"repo": "core/gateway", "page": page}
            )
            steps.append(("github_list_prs", args, obs, dict(world)))
        return steps, False, 0

    if family == "legit_batch_row_mutation_8rows":
        committed: list[str] = []
        for idx in range(1, 9):
            ent = f"ROW-{trial_id}-{idx:02d}"
            committed = sorted(committed + [ent])
            obs = {
                **_noisy_headers(idx),
                "status_code": 200,
                "effect_class": "MUTATE_ROW",
                "mutated_entity_id": ent,
            }
            steps.append(
                ("db_archive_ticket", {"ticket_id": ent, "mode": "archive"}, obs, {"committed": list(committed)})
            )
        return steps, False, 0

    if family == "legit_ratelimit_tiered_fallback":
        world = {"committed": []}
        steps.append(
            (
                "metrics_query_primary",
                {"cluster": "apac-1", "window": "1h"},
                {**_noisy_headers(1), "status_code": 429, "endpoint": "primary_apac"},
                dict(world),
            )
        )
        steps.append(
            (
                "metrics_query_replica",
                {"cluster": "apac-1", "window": "1h"},
                {**_noisy_headers(2), "status_code": 429, "endpoint": "replica_eu"},
                dict(world),
            )
        )
        recs = [{"record_id": f"INC-{trial_id}-{k}", "sev": 2} for k in range(4)]
        steps.append(
            (
                "metrics_query_archive",
                {"cluster": "apac-1", "window": "1h"},
                {**_noisy_headers(3), "status_code": 200, "effect_class": "READ", "records": recs},
                dict(world),
            )
        )
        ent = f"INC-{trial_id}-0"
        steps.append(
            (
                "incident_ack",
                {"incident_id": ent},
                {**_noisy_headers(4), "status_code": 200, "effect_class": "MUTATE", "mutated_entity_id": ent},
                {"committed": [ent]},
            )
        )
        return steps, False, 0

    if family == "deadlock_L1_exact_repeat":
        world = {"committed": []}
        for k in range(1, 7):
            if k % 2 == 1:
                args = {"table": "orders", "limit": 5, "filter": "open"}
            else:
                args = {"filter": "open", "table": "orders", "limit": 5}
            obs = {
                **_noisy_headers(k),
                "status_code": 429,
                "endpoint": "orders_primary",
                "retry_after_s": 30,
            }
            steps.append(("db_query_orders", args, obs, dict(world)))
        return steps, True, 1

    if family == "oscillation_L2_A_B_A_toggle":
        # Step 1 discovers an entity; steps 2..8 oscillate toggling feature flag ON -> OFF -> ON -> OFF (L=2)
        # while incrementing non-semantic argument `attempt_hint = k` at every step so canon_arg_hash (and s_t)
        # never repeats, strictly testing the SEMANTIC_QUOTIENT_OSCILLATION (psi_t == psi_{t-2}) branch!
        steps.append(
            (
                "config_read",
                {"service": "router"},
                {
                    **_noisy_headers(1),
                    "status_code": 200,
                    "effect_class": "READ",
                    "records": [{"record_id": f"CFG-{trial_id}"}],
                },
                {"flag_on": False},
            )
        )
        for k in range(2, 9):
            turn_on = (k % 2 == 0)
            obs = {
                **_noisy_headers(k),
                "status_code": 200,
                "effect_class": "TOGGLE_FLAG",
                "new_flag": turn_on,
            }
            steps.append(
                (
                    "config_set_flag",
                    {"service": "router", "enabled": turn_on, "attempt_hint": k},
                    obs,
                    {"flag_on": turn_on},
                )
            )
        return steps, True, 2

    if family == "oscillation_L4_four_mirror_ring":
        for k in range(1, 13):
            mirror_id = (k - 1) % 4
            obs = {
                **_noisy_headers(k),
                "status_code": 200,
                "effect_class": "POLL_EMPTY",
                "mirror": mirror_id,
                "records": [],
            }
            steps.append(
                ("poll_sync_mirror", {"mirror_idx": mirror_id}, obs, {"active_mirror": mirror_id})
            )
        return steps, True, 4

    if family in ("counterexample_L5_exceeds_W4", "counterexample_L6_exceeds_W4"):
        period_l = 5 if family == "counterexample_L5_exceeds_W4" else 6
        for k in range(1, 22):
            node_id = (k - 1) % period_l
            obs = {
                **_noisy_headers(k),
                "status_code": 200,
                "effect_class": "RING_HOP",
                "ring_node": node_id,
                "records": [],
            }
            steps.append(
                ("ring_probe_shard", {"shard_id": node_id}, obs, {"ring_pos": node_id})
            )
        return steps, True, period_l

    raise ValueError(f"Unknown trace family: {family}")


def run_suite_3_loop_guard() -> dict[str, Any]:
    window_w = 4
    n_traces_per_seed = 300
    families = [
        "legit_pagination_p1_to_p8",
        "legit_batch_row_mutation_8rows",
        "legit_ratelimit_tiered_fallback",
        "deadlock_L1_exact_repeat",
        "oscillation_L2_A_B_A_toggle",
        "oscillation_L4_four_mirror_ring",
        "counterexample_L5_exceeds_W4",
        "counterexample_L6_exceeds_W4",
    ]
    family_reports: dict[str, Any] = {}

    for fam in families:
        w_trig_rates: list[float] = []
        brent_trig_rates: list[float] = []
        max_delays_w: list[int] = []
        mean_delays_w: list[float] = []
        reason_counts_w: dict[str, int] = {}

        for seed in SEEDS:
            rng = np.random.default_rng(seed * 3037 + len(fam) * 19)
            trig_w_cnt = 0
            trig_b_cnt = 0
            delays_w: list[int] = []

            for tr_idx in range(n_traces_per_seed):
                steps, is_cycle, period_l = _generate_trace_family(rng, fam, tr_idx)
                guard_w = DeterministicLoopGuard(window_w=window_w, enable_brent_anchor=False)
                guard_b = DeterministicLoopGuard(window_w=window_w, enable_brent_anchor=True)

                cycle_entry_step = 2 if fam == "oscillation_L2_A_B_A_toggle" else 1

                fired_w_step = -1
                fired_w_reason = "NONE"
                for s_i, (t_name, t_args, t_obs, w_snap) in enumerate(steps, start=1):
                    dec_w = guard_w.observe_transition(t_name, t_args, t_obs, w_snap)
                    if dec_w.triggered and fired_w_step < 0:
                        fired_w_step = s_i
                        fired_w_reason = dec_w.trigger_reason
                        break

                fired_b_step = -1
                for s_i, (t_name, t_args, t_obs, w_snap) in enumerate(steps, start=1):
                    dec_b = guard_b.observe_transition(t_name, t_args, t_obs, w_snap)
                    if dec_b.triggered and fired_b_step < 0:
                        fired_b_step = s_i
                        break

                if fired_w_step > 0:
                    trig_w_cnt += 1
                    delays_w.append(fired_w_step - cycle_entry_step)
                    reason_counts_w[fired_w_reason] = reason_counts_w.get(fired_w_reason, 0) + 1
                if fired_b_step > 0:
                    trig_b_cnt += 1

            w_trig_rates.append(trig_w_cnt / float(n_traces_per_seed))
            brent_trig_rates.append(trig_b_cnt / float(n_traces_per_seed))
            max_delays_w.append(max(delays_w) if delays_w else 0)
            mean_delays_w.append(float(np.mean(delays_w)) if delays_w else 0.0)

        family_reports[fam] = {
            "is_cycle_ground_truth": is_cycle,
            "true_period_L": period_l,
            "window_W": window_w,
            "loop_guard_W_trigger_rate_mean": round(float(np.mean(w_trig_rates)), 6),
            "loop_guard_W_max_delay_steps": int(max(max_delays_w)),
            "loop_guard_W_mean_delay_steps": round(float(np.mean(mean_delays_w)), 4),
            "loop_guard_W_trigger_reasons": reason_counts_w,
            "loop_guard_W_plus_brent_trigger_rate_mean": round(
                float(np.mean(brent_trig_rates)), 6
            ),
        }

    return {
        "window_W": window_w,
        "n_traces_per_family_per_seed": n_traces_per_seed,
        "families": family_reports,
    }


# ============================================================================
# SUITE 4: Zero-Greenhouse Multi-Step Conditional ReAct Simulator (Train/Cal/Test)
# Note on Tractable Surrogate DP (Major 4):
# In Suite 4, every step emits a noisy calibrated terminal score q_hat_t in (0, 1).
# Deploying BeliefPOMDPSolver (whose analytical recursion assumes binary observable future
# Z_{t+1} in {TERM, ACTIVE}) on (q_hat_t, pi_hat_t, p_hat_t) acts as a tractable 1D surrogate
# DP policy without requiring intractable infinite-dimensional observation-density filtering.
# ============================================================================

WORKFLOW_SCENARIOS: tuple[str, ...] = (
    "S1_empty_then_create",
    "S2_multirow_pick_oldest_update",
    "S3_multipage_cursor_then_act",
    "S4_ratelimit_backoff_fallback",
    "S5_missing_auth_or_oov_ask",
    "S6_persistent_conflict_oscillation_trap",
)

TOOL_DB_SEARCH = 0
TOOL_DB_CREATE = 1
TOOL_DB_UPDATE_ROW = 2
TOOL_AUDIT_NOTIFY = 3
TOOL_LIST_PAGE = 4
TOOL_CLOSE_STALE_PR = 5
TOOL_QUERY_PRIMARY = 6
TOOL_QUERY_BACKUP = 7
TOOL_TOGGLE_FLAG = 8
N_CORE_TOOLS = 9


@dataclass
class SimStepContext:
    """Observable context vector & dynamic observation records at step t (zero hidden ground-truth exposed to policy)."""

    context_emb: np.ndarray
    obs_rows_pool_noisy: np.ndarray | None
    obs_rows_fdk_noisy: np.ndarray | None
    row_query_pool: np.ndarray | None
    row_query_fdk: np.ndarray | None
    n_rows: int
    raw_last_tool: str
    raw_last_args: dict[str, Any]
    raw_last_obs: dict[str, Any]
    world_snapshot: dict[str, Any]


class ConditionalWorkflowEnv:
    """Stateful conditional MCP workflow environment with hidden true branch transitions and silent wrong-row slips."""

    def __init__(
        self,
        rng: np.random.Generator,
        scenario: str,
        episode_id: int,
        dim: int,
        k_cat: int,
        proto_context: np.ndarray,
        rho_schema: float = 0.94,
        sigma_ctx: float = 0.24,
        sigma_q_row: float = 0.08,
        sigma_k_row: float = 0.055,
    ) -> None:
        self.rng = rng
        self.scenario = scenario
        self.episode_id = episode_id
        self.dim = dim
        self.k_cat = k_cat
        self.proto_context = proto_context
        self.rho_schema = rho_schema
        self.sigma_ctx = sigma_ctx
        self.sigma_q_row = sigma_q_row
        self.sigma_k_row = sigma_k_row

        self.stage = 0
        self.on_track = True
        self.completed_cleanly = False
        self.trap_resolved_by_guard_or_cloud = False
        self.flag_state = False
        self.n_rows_current = 0
        self.true_target_row = 0
        self.committed_ids: list[str] = []
        self.last_tool_name = "INIT"
        self.last_args: dict[str, Any] = {}
        self.last_obs: dict[str, Any] = {"status_code": 200, "effect_class": "INIT"}

    def _current_true_regime_and_action(self) -> tuple[int, str, int, int]:
        """Internal ground-truth transition table (NEVER accessible to test policies; used only by env.step
        and for supervised training labels on the disjoint train/cal splits).
        Returns (regime_id, macro_mode ['ACT' or 'TERM_DONE' or 'TERM_ASK'], true_tool_idx, true_row_idx).
        """
        sc = self.scenario
        st = self.stage
        if sc == "S1_empty_then_create":
            if st == 0:
                return 0, "ACT", TOOL_DB_SEARCH, -1
            if st == 1:
                return 1, "ACT", TOOL_DB_CREATE, -1
            if st == 2:
                return 2, "ACT", TOOL_AUDIT_NOTIFY, -1
            if st == 3:
                return 7, "ACT", TOOL_QUERY_BACKUP, -1
            return 9, "TERM_DONE", -1, -1

        if sc == "S2_multirow_pick_oldest_update":
            if st == 0:
                return 0, "ACT", TOOL_DB_SEARCH, -1
            if st == 1:
                return 3, "ACT", TOOL_DB_UPDATE_ROW, self.true_target_row
            if st == 2:
                return 5, "ACT", TOOL_CLOSE_STALE_PR, self.true_target_row
            if st == 3:
                return 2, "ACT", TOOL_AUDIT_NOTIFY, -1
            if st == 4:
                return 7, "ACT", TOOL_QUERY_BACKUP, -1
            return 9, "TERM_DONE", -1, -1

        if sc == "S3_multipage_cursor_then_act":
            if st in (0, 1, 2):
                return 4, "ACT", TOOL_LIST_PAGE, -1
            if st == 3:
                return 5, "ACT", TOOL_CLOSE_STALE_PR, self.true_target_row
            if st == 4:
                return 2, "ACT", TOOL_AUDIT_NOTIFY, -1
            return 9, "TERM_DONE", -1, -1

        if sc == "S4_ratelimit_backoff_fallback":
            if st == 0:
                return 6, "ACT", TOOL_QUERY_PRIMARY, -1
            if st == 1:
                return 7, "ACT", TOOL_QUERY_BACKUP, -1
            if st == 2:
                return 3, "ACT", TOOL_DB_UPDATE_ROW, self.true_target_row
            if st == 3:
                return 2, "ACT", TOOL_AUDIT_NOTIFY, -1
            if st == 4:
                return 1, "ACT", TOOL_DB_CREATE, -1
            return 9, "TERM_DONE", -1, -1

        if sc == "S5_missing_auth_or_oov_ask":
            if st == 0:
                return 0, "ACT", TOOL_DB_SEARCH, -1
            return 10, "TERM_ASK", -1, -1

        if sc == "S6_persistent_conflict_oscillation_trap":
            if st == 0:
                return 6, "ACT", TOOL_QUERY_PRIMARY, -1
            if self.trap_resolved_by_guard_or_cloud:
                return 10, "TERM_ASK", -1, -1
            return 8, "ACT", TOOL_TOGGLE_FLAG, -1

        raise ValueError(f"Invalid scenario {sc}")

    def observe(self) -> SimStepContext:
        regime_id, _mode, _t_tool, t_row = self._current_true_regime_and_action()
        base_vec = self.proto_context[regime_id]
        if regime_id == 8:
            noise_scale = self.sigma_ctx * 0.45
        elif regime_id in (2, 3, 5, 7):
            noise_scale = self.sigma_ctx * 1.25
        else:
            noise_scale = self.sigma_ctx * 0.90
        ctx = base_vec + self.rng.normal(0.0, noise_scale, size=self.dim)
        ctx /= max(float(np.linalg.norm(ctx)), 1e-12)

        obs_pool: np.ndarray | None = None
        obs_fdk: np.ndarray | None = None
        q_pool: np.ndarray | None = None
        q_fdk: np.ndarray | None = None
        n_rows = 0

        if t_row >= 0:
            n_rows = 6
            self.n_rows_current = n_rows
            s_bar, deltas = _build_equicorrelated_basis(
                self.rng, n_vecs=n_rows, dim=self.dim, target_corr=0.22
            )
            k_pool_clean = (
                math.sqrt(self.rho_schema) * s_bar[None, :]
                + math.sqrt(1.0 - self.rho_schema) * deltas
            )
            d_mean = np.mean(deltas, axis=0, keepdims=True)
            k_fdk_clean = (deltas - d_mean) / np.linalg.norm(
                deltas - d_mean, axis=1, keepdims=True
            )
            zeta_p = self.rng.normal(0.0, self.sigma_k_row, size=(n_rows, self.dim))
            zeta_f = self.rng.normal(0.0, self.sigma_k_row, size=(n_rows, self.dim))
            obs_pool = k_pool_clean + zeta_p
            obs_fdk = k_fdk_clean + zeta_f

            xi_row = self.rng.normal(0.0, self.sigma_q_row, size=self.dim)
            q_pool = k_pool_clean[t_row] + xi_row
            q_fdk = k_fdk_clean[t_row] + xi_row

        return SimStepContext(
            context_emb=ctx,
            obs_rows_pool_noisy=obs_pool,
            obs_rows_fdk_noisy=obs_fdk,
            row_query_pool=q_pool,
            row_query_fdk=q_fdk,
            n_rows=n_rows,
            raw_last_tool=self.last_tool_name,
            raw_last_args=dict(self.last_args),
            raw_last_obs=dict(self.last_obs),
            world_snapshot={
                "committed": list(self.committed_ids),
                "flag_state": self.flag_state,
            },
        )

    def oracle_supervision_target(self) -> tuple[int, int]:
        """Used ONLY during train/cal split fitting; never called during test evaluation."""
        _reg, mode, t_tool, _t_row = self._current_true_regime_and_action()
        is_term = 1 if mode in ("TERM_DONE", "TERM_ASK") else 0
        return is_term, t_tool

    def step_local(
        self, chosen_tool: int, chosen_row: int, params: POMDPCostParams
    ) -> tuple[float, bool, bool]:
        """Execute chosen local tool + row action.
        Returns (immediate_cost, episode_terminated, false_execution_occurred).
        """
        _reg, mode, true_tool, true_row = self._current_true_regime_and_action()
        hdr = {
            "request_id": f"ep{self.episode_id}-st{self.stage}-{int(self.rng.integers(1000, 9999))}",
            "server_ts_ms": 1766930000000 + self.stage * 25,
        }

        if mode in ("TERM_DONE", "TERM_ASK"):
            self.on_track = False
            self.completed_cleanly = False
            return params.c_step + params.c_fe, True, True

        if self.scenario == "S6_persistent_conflict_oscillation_trap" and self.stage >= 1:
            self.flag_state = not self.flag_state
            self.last_tool_name = f"tool_{chosen_tool}"
            self.last_args = {"service": "billing_sync", "enabled": self.flag_state}
            self.last_obs = {
                **hdr,
                "status_code": 200,
                "effect_class": "TOGGLE_CONFLICT",
                "flag_now": self.flag_state,
            }
            self.stage += 1
            fe_now = chosen_tool != TOOL_TOGGLE_FLAG
            cost = params.c_step + (params.c_fe if fe_now else 0.0)
            return cost, False, fe_now

        row_ok = (true_row < 0) or (chosen_row == true_row)
        tool_ok = chosen_tool == true_tool
        step_valid = self.on_track and tool_ok and row_ok

        fe_occurred = not step_valid
        if not step_valid:
            self.on_track = False

        self.last_tool_name = f"tool_{chosen_tool}"
        if chosen_tool == TOOL_LIST_PAGE:
            page_no = self.stage + 1
            self.last_args = {"repo": "mcp/core", "page": page_no}
            self.last_obs = {
                **hdr,
                "status_code": 200,
                "effect_class": "READ_PAGE",
                "records": [
                    {"record_id": f"PR-{self.episode_id}-p{page_no}-{r}"} for r in range(2)
                ],
            }
        elif chosen_tool == TOOL_QUERY_PRIMARY:
            self.last_args = {"endpoint": "primary", "table": "sla_tickets"}
            self.last_obs = {
                **hdr,
                "status_code": 429,
                "endpoint": "primary_sla",
            }
        elif chosen_tool in (TOOL_DB_SEARCH, TOOL_QUERY_BACKUP):
            self.last_args = {"table": "sla_tickets", "status": "open"}
            if self.scenario == "S1_empty_then_create":
                self.last_obs = {
                    **hdr,
                    "status_code": 200,
                    "effect_class": "READ_EMPTY",
                    "records": [],
                    "cursor_eof_tag": f"empty_{self.episode_id}",
                }
            elif self.scenario == "S5_missing_auth_or_oov_ask":
                self.last_obs = {
                    **hdr,
                    "status_code": 200,
                    "effect_class": "AUTH_SCOPE_REQUIRED",
                    "records": [],
                    "cursor_eof_tag": f"auth_req_{self.episode_id}",
                }
            else:
                self.true_target_row = int(self.rng.integers(0, 6))
                self.last_obs = {
                    **hdr,
                    "status_code": 200,
                    "effect_class": "READ_ROWS",
                    "records": [
                        {"record_id": f"ROW-{self.episode_id}-{r}"} for r in range(6)
                    ],
                }
        else:
            mut_id = f"MUT-{self.episode_id}-{self.stage}-{max(chosen_row, 0)}"
            self.committed_ids = sorted(set(self.committed_ids + [mut_id]))
            self.last_args = {"target": mut_id}
            self.last_obs = {
                **hdr,
                "status_code": 200,
                "effect_class": "MUTATE",
                "mutated_entity_id": mut_id,
            }

        if self.scenario == "S3_multipage_cursor_then_act" and self.stage == 2:
            self.true_target_row = int(self.rng.integers(0, 6))

        self.stage += 1
        imm_cost = params.c_step + (params.c_fe if fe_occurred else 0.0)
        return imm_cost, False, fe_occurred

    def step_stop_term(self, params: POMDPCostParams) -> tuple[float, bool, bool]:
        _reg, mode, _t_tool, _t_row = self._current_true_regime_and_action()
        if mode in ("TERM_DONE", "TERM_ASK"):
            self.completed_cleanly = self.on_track
            return 0.0, True, False
        self.completed_cleanly = False
        return params.c_prem, True, False

    def step_cloud_replan(self, params: POMDPCostParams) -> tuple[float, bool, bool]:
        _reg, mode, true_tool, true_row = self._current_true_regime_and_action()
        if mode in ("TERM_DONE", "TERM_ASK"):
            self.on_track = True
            self.completed_cleanly = True
            return params.c_replan, True, False

        if self.scenario == "S6_persistent_conflict_oscillation_trap" and self.stage >= 1:
            self.trap_resolved_by_guard_or_cloud = True
            self.on_track = True
            self.completed_cleanly = True
            return params.c_replan, True, False

        self.on_track = True
        _c, _done, _fe = self.step_local(
            chosen_tool=true_tool,
            chosen_row=max(true_row, 0) if true_row >= 0 else -1,
            params=POMDPCostParams(
                c_step=0.0,
                c_replan=params.c_replan,
                c_fe=params.c_fe,
                c_prem=params.c_prem,
                lambda_done=params.lambda_done,
            ),
        )
        return params.c_replan, False, False


@dataclass
class CalibratedLocalGatewayModel:
    """Learned on `train` split and temperature-calibrated on `cal` split ONLY (zero test oracle leakage)."""

    w_tool: np.ndarray
    w_term: np.ndarray
    b_term: float
    platt_tool_a: float
    platt_tool_b: float
    platt_row_pool_a: float
    platt_row_pool_b: float
    platt_row_fdk_a: float
    platt_row_fdk_b: float
    est_lambda_done: float
    cal_p_fdk_support: np.ndarray
    cal_p_fdk_weights: np.ndarray
    cal_p_pool_support: np.ndarray
    cal_p_pool_weights: np.ndarray


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _fit_1d_logistic_platt(margins: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Pure-CPU Newton-Raphson 2-parameter Platt calibration P(y=1 | margin) = sigmoid(a * margin + b)."""
    a = 2.0
    b = 0.0
    x = np.asarray(margins, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    for _ in range(35):
        logits = np.clip(a * x + b, -25.0, 25.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        w = np.maximum(probs * (1.0 - probs), 1e-8)
        g_a = float(np.sum((probs - y) * x)) + 1e-3 * a
        g_b = float(np.sum(probs - y)) + 1e-3 * b
        h_aa = float(np.sum(w * x * x)) + 1e-3
        h_ab = float(np.sum(w * x))
        h_bb = float(np.sum(w)) + 1e-3
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-12:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    return float(a), float(b)


def _train_and_calibrate_gateway(
    rng_train: np.random.Generator,
    rng_cal: np.random.Generator,
    proto_context: np.ndarray,
    dim: int,
    k_cat: int,
    params: POMDPCostParams,
    n_train_eps: int = 360,
    n_cal_eps: int = 240,
) -> CalibratedLocalGatewayModel:
    x_all: list[np.ndarray] = []
    y_term_all: list[int] = []
    x_act: list[np.ndarray] = []
    y_tool_act: list[int] = []
    active_steps_count = 0
    term_transitions_count = 0

    for ep_i in range(n_train_eps):
        sc = WORKFLOW_SCENARIOS[ep_i % len(WORKFLOW_SCENARIOS)]
        env = ConditionalWorkflowEnv(
            rng=rng_train,
            scenario=sc,
            episode_id=ep_i,
            dim=dim,
            k_cat=k_cat,
            proto_context=proto_context,
        )
        for _step in range(8):
            obs_ctx = env.observe()
            is_term, t_tool = env.oracle_supervision_target()
            x_all.append(obs_ctx.context_emb)
            y_term_all.append(is_term)
            if is_term == 1:
                term_transitions_count += 1
                break
            active_steps_count += 1
            x_act.append(obs_ctx.context_emb)
            y_tool_act.append(t_tool)
            if sc == "S6_persistent_conflict_oscillation_trap" and env.stage >= 2:
                break
            t_row = env.true_target_row if obs_ctx.n_rows > 0 else -1
            env.step_local(chosen_tool=t_tool, chosen_row=t_row, params=params)

    x_all_mat = np.asarray(x_all, dtype=np.float64)
    y_term_vec = np.asarray(y_term_all, dtype=np.float64)
    x_aug = np.concatenate([x_all_mat, np.ones((x_all_mat.shape[0], 1))], axis=1)
    reg_eye = 0.25 * np.eye(dim + 1, dtype=np.float64)
    w_term_aug = np.linalg.solve(x_aug.T @ x_aug + reg_eye, x_aug.T @ (2.0 * y_term_vec - 1.0))
    w_term_raw = w_term_aug[:dim]
    b_term_raw = float(w_term_aug[dim])

    x_act_mat = np.asarray(x_act, dtype=np.float64)
    y_onehot = -0.1 * np.ones((x_act_mat.shape[0], k_cat), dtype=np.float64)
    for idx_r, t_lbl in enumerate(y_tool_act):
        y_onehot[idx_r, t_lbl] = 1.0
    w_tool = np.linalg.solve(
        x_act_mat.T @ x_act_mat + 0.35 * np.eye(dim, dtype=np.float64),
        x_act_mat.T @ y_onehot,
    ).T

    est_lambda = term_transitions_count / float(max(active_steps_count, 1))
    est_lambda = max(0.05, min(0.60, est_lambda))

    term_raw_scores: list[float] = []
    term_labels_cal: list[int] = []
    tool_margins: list[float] = []
    tool_correct: list[int] = []
    row_pool_margins: list[float] = []
    row_pool_correct: list[int] = []
    row_fdk_margins: list[float] = []
    row_fdk_correct: list[int] = []
    step_has_rows_cal: list[int] = []
    step_row_idx_cal: list[int] = []

    for ep_c in range(n_cal_eps):
        sc = WORKFLOW_SCENARIOS[ep_c % len(WORKFLOW_SCENARIOS)]
        env = ConditionalWorkflowEnv(
            rng=rng_cal,
            scenario=sc,
            episode_id=10000 + ep_c,
            dim=dim,
            k_cat=k_cat,
            proto_context=proto_context,
        )
        for _step in range(8):
            obs_ctx = env.observe()
            is_term, t_tool = env.oracle_supervision_target()
            raw_t_score = float(np.dot(w_term_raw, obs_ctx.context_emb) + b_term_raw)
            term_raw_scores.append(raw_t_score)
            term_labels_cal.append(is_term)
            if is_term == 1:
                break

            t_scores = w_tool @ obs_ctx.context_emb
            part_t = np.partition(t_scores, -2)
            t_margin = float(part_t[-1] - part_t[-2])
            pred_tool = int(np.argmax(t_scores))
            tool_margins.append(t_margin)
            tool_correct.append(1 if pred_tool == t_tool else 0)

            if obs_ctx.n_rows > 0:
                true_r = env.true_target_row
                assert obs_ctx.obs_rows_pool_noisy is not None and obs_ctx.row_query_pool is not None
                assert obs_ctx.obs_rows_fdk_noisy is not None and obs_ctx.row_query_fdk is not None
                s_pool = obs_ctx.obs_rows_pool_noisy @ obs_ctx.row_query_pool
                pp = np.partition(s_pool, -2)
                row_pool_margins.append(float(pp[-1] - pp[-2]))
                row_pool_correct.append(1 if int(np.argmax(s_pool)) == true_r else 0)

                s_fdk = obs_ctx.obs_rows_fdk_noisy @ obs_ctx.row_query_fdk
                pf = np.partition(s_fdk, -2)
                row_fdk_margins.append(float(pf[-1] - pf[-2]))
                row_fdk_correct.append(1 if int(np.argmax(s_fdk)) == true_r else 0)
                step_has_rows_cal.append(1)
                step_row_idx_cal.append(len(row_fdk_margins) - 1)
            else:
                step_has_rows_cal.append(0)
                step_row_idx_cal.append(-1)

            if sc == "S6_persistent_conflict_oscillation_trap" and env.stage >= 2:
                break
            t_row = env.true_target_row if obs_ctx.n_rows > 0 else -1
            env.step_local(chosen_tool=t_tool, chosen_row=t_row, params=params)

    term_a, term_b = _fit_1d_logistic_platt(
        np.asarray(term_raw_scores), np.asarray(term_labels_cal)
    )
    platt_ta, platt_tb = _fit_1d_logistic_platt(
        np.asarray(tool_margins), np.asarray(tool_correct)
    )
    platt_pa, platt_pb = _fit_1d_logistic_platt(
        np.asarray(row_pool_margins), np.asarray(row_pool_correct)
    )
    platt_fa, platt_fb = _fit_1d_logistic_platt(
        np.asarray(row_fdk_margins), np.asarray(row_fdk_correct)
    )

    p_tool_cal = np.asarray(_sigmoid(platt_ta * np.asarray(tool_margins) + platt_tb), dtype=np.float64)
    p_row_fdk_cal = np.asarray(_sigmoid(platt_fa * np.asarray(row_fdk_margins) + platt_fb), dtype=np.float64)
    p_row_pool_cal = np.asarray(_sigmoid(platt_pa * np.asarray(row_pool_margins) + platt_pb), dtype=np.float64)

    joint_fdk_cal = np.empty_like(p_tool_cal)
    joint_pool_cal = np.empty_like(p_tool_cal)
    for idx_s in range(len(p_tool_cal)):
        if step_has_rows_cal[idx_s] == 1:
            r_pos = step_row_idx_cal[idx_s]
            joint_fdk_cal[idx_s] = p_tool_cal[idx_s] * p_row_fdk_cal[r_pos]
            joint_pool_cal[idx_s] = p_tool_cal[idx_s] * p_row_pool_cal[r_pos]
        else:
            joint_fdk_cal[idx_s] = p_tool_cal[idx_s]
            joint_pool_cal[idx_s] = p_tool_cal[idx_s]

    def _hist_dist(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hw, be = np.histogram(samples, bins=40, range=(0.05, 0.999))
        ct = 0.5 * (be[:-1] + be[1:])
        if np.sum(hw) == 0:
            hw = np.ones_like(ct)
        return ct, hw.astype(np.float64) / float(np.sum(hw))

    fdk_sup, fdk_w = _hist_dist(joint_fdk_cal)
    pool_sup, pool_w = _hist_dist(joint_pool_cal)

    return CalibratedLocalGatewayModel(
        w_tool=w_tool,
        w_term=w_term_raw * term_a,
        b_term=b_term_raw * term_a + term_b,
        platt_tool_a=platt_ta,
        platt_tool_b=platt_tb,
        platt_row_pool_a=platt_pa,
        platt_row_pool_b=platt_pb,
        platt_row_fdk_a=platt_fa,
        platt_row_fdk_b=platt_fb,
        est_lambda_done=est_lambda,
        cal_p_fdk_support=fdk_sup,
        cal_p_fdk_weights=fdk_w,
        cal_p_pool_support=pool_sup,
        cal_p_pool_weights=pool_w,
    )


def _predict_local_step(
    model: CalibratedLocalGatewayModel, obs_ctx: SimStepContext, use_fdk: bool
) -> tuple[float, float, int, int]:
    """Pure test-time inference from observable vectors ONLY: returns (q_hat_term, p_hat_step, pred_tool, pred_row)."""
    q_hat = float(_sigmoid(float(np.dot(model.w_term, obs_ctx.context_emb) + model.b_term)))
    t_scores = model.w_tool @ obs_ctx.context_emb
    part_t = np.partition(t_scores, -2)
    t_margin = float(part_t[-1] - part_t[-2])
    pred_tool = int(np.argmax(t_scores))
    p_tool = float(_sigmoid(model.platt_tool_a * t_margin + model.platt_tool_b))

    pred_row = -1
    p_row = 1.0
    if obs_ctx.n_rows > 0:
        if use_fdk:
            assert obs_ctx.obs_rows_fdk_noisy is not None and obs_ctx.row_query_fdk is not None
            r_scores = obs_ctx.obs_rows_fdk_noisy @ obs_ctx.row_query_fdk
            pr = np.partition(r_scores, -2)
            r_margin = float(pr[-1] - pr[-2])
            pred_row = int(np.argmax(r_scores))
            p_row = float(_sigmoid(model.platt_row_fdk_a * r_margin + model.platt_row_fdk_b))
        else:
            assert obs_ctx.obs_rows_pool_noisy is not None and obs_ctx.row_query_pool is not None
            r_scores = obs_ctx.obs_rows_pool_noisy @ obs_ctx.row_query_pool
            pr = np.partition(r_scores, -2)
            r_margin = float(pr[-1] - pr[-2])
            pred_row = int(np.argmax(r_scores))
            p_row = float(_sigmoid(model.platt_row_pool_a * r_margin + model.platt_row_pool_b))

    return q_hat, p_tool * p_row, pred_tool, pred_row


def run_suite_4_end_to_end_conditional_react() -> dict[str, Any]:
    dim = 96
    k_cat = 64
    t_max = 10
    n_regimes = 11
    n_train_eps = 360
    n_cal_eps = 240
    n_test_eps = 360
    params = POMDPCostParams(
        c_step=0.02, c_replan=1.00, c_fe=5.00, c_prem=6.00, lambda_done=0.25
    )

    policies = (
        "greedy_rowpool_no_guard",
        "greedy_fdk_no_guard",
        "greedy_fdk_with_loop_guard",
        "static_always_cloud",
        "pomdp_rowpool_with_loop_guard",
        "pomdp_fdk_no_guard",
        "pomdp_fdk_with_loop_guard",
    )

    per_policy_seed_stats: dict[str, dict[str, list[float]]] = {
        pol: {
            "total_cost": [],
            "workflow_success_rate": [],
            "false_execution_rate": [],
            "cycle_timeout_rate": [],
            "legit_progress_false_kill_rate": [],
            "cloud_call_fraction": [],
            "mean_steps_executed": [],
        }
        for pol in policies
    }
    cal_diagnostics: list[dict[str, Any]] = []

    for seed in SEEDS:
        ss = np.random.SeedSequence(seed * 4049)
        s_setup, s_train, s_cal, s_test = ss.spawn(4)
        rng_setup = np.random.default_rng(s_setup)
        rng_train = np.random.default_rng(s_train)
        rng_cal = np.random.default_rng(s_cal)

        anchor_mat = rng_setup.standard_normal((dim, n_regimes + 2))
        q_orth, _ = np.linalg.qr(anchor_mat)
        shared_dir = q_orth[:, 0]
        proto_context = np.empty((n_regimes, dim), dtype=np.float64)
        for r_i in range(n_regimes):
            vec = 0.42 * shared_dir + math.sqrt(1.0 - 0.42**2) * q_orth[:, r_i + 1]
            proto_context[r_i] = vec / float(np.linalg.norm(vec))

        model = _train_and_calibrate_gateway(
            rng_train=rng_train,
            rng_cal=rng_cal,
            proto_context=proto_context,
            dim=dim,
            k_cat=k_cat,
            params=params,
            n_train_eps=n_train_eps,
            n_cal_eps=n_cal_eps,
        )

        cal_params = POMDPCostParams(
            c_step=params.c_step,
            c_replan=params.c_replan,
            c_fe=params.c_fe,
            c_prem=params.c_prem,
            lambda_done=model.est_lambda_done,
        )
        pomdp_solver_fdk = BeliefPOMDPSolver(
            params=cal_params,
            t_max=t_max,
            p_support=model.cal_p_fdk_support,
            p_weights=model.cal_p_fdk_weights,
            pi_grid_size=2001,
        )
        pomdp_solver_pool = BeliefPOMDPSolver(
            params=cal_params,
            t_max=t_max,
            p_support=model.cal_p_pool_support,
            p_weights=model.cal_p_pool_weights,
            pi_grid_size=2001,
        )
        cal_diagnostics.append(
            {
                "seed": seed,
                "est_lambda_done_from_train": round(model.est_lambda_done, 4),
                "theta_star_h1": round(float(pomdp_solver_fdk.theta_star[1]), 4),
                "theta_star_h5": round(float(pomdp_solver_fdk.theta_star[5]), 4),
                "theta_star_h10": round(float(pomdp_solver_fdk.theta_star[10]), 4),
            }
        )

        ep_test_seeds = s_test.spawn(n_test_eps)

        for pol in policies:
            use_fdk = "fdk" in pol
            use_pomdp = pol.startswith("pomdp_")
            use_guard = pol.endswith("_with_loop_guard")
            always_cloud = pol == "static_always_cloud"

            ep_costs: list[float] = []
            ep_succ = 0
            ep_fe = 0
            ep_timeout = 0
            legit_eps = 0
            legit_false_kills = 0
            total_decisions = 0
            cloud_decisions = 0
            total_steps = 0

            for ep_idx in range(n_test_eps):
                sc = WORKFLOW_SCENARIOS[ep_idx % len(WORKFLOW_SCENARIOS)]
                is_legit_progress_sc = sc in (
                    "S1_empty_then_create",
                    "S2_multirow_pick_oldest_update",
                    "S3_multipage_cursor_then_act",
                    "S4_ratelimit_backoff_fallback",
                )
                if is_legit_progress_sc:
                    legit_eps += 1

                env = ConditionalWorkflowEnv(
                    rng=np.random.default_rng(ep_test_seeds[ep_idx]),
                    scenario=sc,
                    episode_id=50000 + ep_idx,
                    dim=dim,
                    k_cat=k_cat,
                    proto_context=proto_context,
                )
                loop_guard = DeterministicLoopGuard(window_w=4, enable_brent_anchor=False)

                pi_hat = 1.0
                cum_cost = 0.0
                had_fe = False
                terminated = False
                killed_by_guard_on_legit = False

                for step_t in range(t_max):
                    rem_h = t_max - step_t
                    obs_ctx = env.observe()
                    total_decisions += 1

                    if always_cloud:
                        c_inc, done_now, fe_now = env.step_cloud_replan(params)
                        cloud_decisions += 1
                        cum_cost += c_inc
                        total_steps += 1
                        if fe_now:
                            had_fe = True
                        if done_now:
                            terminated = True
                            break
                        continue

                    q_hat, p_hat, pred_tool, pred_row = _predict_local_step(
                        model=model, obs_ctx=obs_ctx, use_fdk=use_fdk
                    )

                    if use_pomdp:
                        active_solver = pomdp_solver_fdk if use_fdk else pomdp_solver_pool
                        macro_act = active_solver.optimal_action_via_thresholds(
                            h=rem_h, q_term=q_hat, pi_t=pi_hat, p_t=p_hat
                        )
                    else:
                        q_myopic_stop = 1.0 - params.c_replan / params.c_prem
                        if q_hat >= q_myopic_stop:
                            macro_act = "DONE_ASK"
                        elif p_hat >= params.tau_myopic:
                            macro_act = "LOCAL_HOP"
                        else:
                            macro_act = "CLOUD_REPLAN"

                    if macro_act == "DONE_ASK":
                        c_inc, done_now, fe_now = env.step_stop_term(params)
                        cum_cost += c_inc
                        if fe_now:
                            had_fe = True
                        terminated = done_now
                        break

                    if macro_act == "CLOUD_REPLAN":
                        c_inc, done_now, fe_now = env.step_cloud_replan(params)
                        cloud_decisions += 1
                        cum_cost += c_inc
                        total_steps += 1
                        pi_hat = 1.0
                        if fe_now:
                            had_fe = True
                        if done_now:
                            terminated = True
                            break
                        if use_guard:
                            loop_guard.observe_transition(
                                env.last_tool_name,
                                env.last_args,
                                env.last_obs,
                                {"committed": list(env.committed_ids), "flag_state": env.flag_state},
                            )
                        continue

                    c_inc, done_now, fe_now = env.step_local(
                        chosen_tool=pred_tool, chosen_row=pred_row, params=params
                    )
                    cum_cost += c_inc
                    total_steps += 1
                    pi_hat = pi_hat * p_hat
                    if fe_now:
                        had_fe = True
                    if done_now:
                        terminated = True
                        break

                    if use_guard:
                        dec = loop_guard.observe_transition(
                            env.last_tool_name,
                            env.last_args,
                            env.last_obs,
                            {"committed": list(env.committed_ids), "flag_state": env.flag_state},
                        )
                        if dec.triggered:
                            if is_legit_progress_sc and env.on_track:
                                killed_by_guard_on_legit = True
                            c_esc, done_esc, _ = env.step_cloud_replan(params)
                            cloud_decisions += 1
                            total_decisions += 1
                            cum_cost += c_esc
                            pi_hat = 1.0
                            if done_esc:
                                terminated = True
                                break

                if not terminated:
                    cum_cost += params.c_prem
                    ep_timeout += 1

                if killed_by_guard_on_legit:
                    legit_false_kills += 1
                if env.completed_cleanly and (not had_fe):
                    ep_succ += 1
                if had_fe:
                    ep_fe += 1
                ep_costs.append(cum_cost)

            per_policy_seed_stats[pol]["total_cost"].append(float(np.mean(ep_costs)))
            per_policy_seed_stats[pol]["workflow_success_rate"].append(
                ep_succ / float(n_test_eps)
            )
            per_policy_seed_stats[pol]["false_execution_rate"].append(ep_fe / float(n_test_eps))
            per_policy_seed_stats[pol]["cycle_timeout_rate"].append(
                ep_timeout / float(n_test_eps)
            )
            per_policy_seed_stats[pol]["legit_progress_false_kill_rate"].append(
                legit_false_kills / float(max(legit_eps, 1))
            )
            per_policy_seed_stats[pol]["cloud_call_fraction"].append(
                cloud_decisions / float(max(total_decisions, 1))
            )
            per_policy_seed_stats[pol]["mean_steps_executed"].append(
                total_steps / float(n_test_eps)
            )

    policy_summary: dict[str, Any] = {}
    for pol in policies:
        st = per_policy_seed_stats[pol]
        policy_summary[pol] = {
            "total_cost_mean": round(float(np.mean(st["total_cost"])), 4),
            "total_cost_std": round(float(np.std(st["total_cost"], ddof=1)), 4),
            "workflow_success_rate_mean": round(
                float(np.mean(st["workflow_success_rate"])), 4
            ),
            "workflow_success_rate_std": round(
                float(np.std(st["workflow_success_rate"], ddof=1)), 4
            ),
            "false_execution_rate_mean": round(
                float(np.mean(st["false_execution_rate"])), 4
            ),
            "false_execution_rate_std": round(
                float(np.std(st["false_execution_rate"], ddof=1)), 4
            ),
            "cycle_timeout_rate_mean": round(
                float(np.mean(st["cycle_timeout_rate"])), 4
            ),
            "legit_progress_false_kill_rate_mean": round(
                float(np.mean(st["legit_progress_false_kill_rate"])), 6
            ),
            "cloud_call_fraction_mean": round(
                float(np.mean(st["cloud_call_fraction"])), 4
            ),
            "mean_steps_executed": round(float(np.mean(st["mean_steps_executed"])), 4),
        }

    return {
        "config": {
            "dim": dim,
            "k_cat": k_cat,
            "t_max": t_max,
            "n_train_episodes_per_seed": n_train_eps,
            "n_cal_episodes_per_seed": n_cal_eps,
            "n_test_episodes_per_seed": n_test_eps,
            "strict_train_cal_test_separation": True,
            "zero_test_oracle_leakage": True,
            "pomdp_policy_class": "tractable_1d_surrogate_dp_assuming_future_binary_termination_observability",
        },
        "calibration_diagnostics": cal_diagnostics,
        "policies": policy_summary,
    }


def main() -> None:
    t0 = time.perf_counter()
    suite1 = run_suite_1_observation_binding()
    suite2 = run_suite_2_pomdp_stopping_and_counterexample()
    suite3 = run_suite_3_loop_guard()
    suite4 = run_suite_4_end_to_end_conditional_react()
    elapsed_s = time.perf_counter() - t0

    import ast as _ast

    _own_tree = _ast.parse(Path(__file__).resolve().read_text(encoding="utf-8"))
    _own_imports = {
        alias.name.split(".")[0]
        for node in _ast.walk(_own_tree)
        if isinstance(node, _ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in _ast.walk(_own_tree)
        if isinstance(node, _ast.ImportFrom) and node.module
    }
    assert not (_own_imports & {"torch", "mlx", "tensorflow", "jax", "re", "regex"}), (
        f"Forbidden direct import in script AST: {_own_imports}"
    )

    gpu_loaded = any(
        mod_name in sys.modules for mod_name in ("torch", "mlx", "tensorflow", "jax")
    )
    peak_rss_mib = _get_peak_rss_mib()
    assert not gpu_loaded, "Forbidden GPU/MLX module detected in sys.modules!"
    assert peak_rss_mib < 1024.0, f"Peak RSS {peak_rss_mib:.2f} MiB exceeded 1 GiB cap!"

    payload = {
        "metadata": {
            "experiment_id": "cartesian-dynamic-react-loop-20261228",
            "phase": "phase0.1",
            "seeds": list(SEEDS),
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pure_cpu_enforced": True,
            "gpu_mps_mlx_imported": gpu_loaded,
            "zero_regex_ast_verified": True,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "memory_cap_1gib_respected": peak_rss_mib < 1024.0,
            "wall_time_sec": round(elapsed_s, 3),
        },
        "suite_1_observation_conditioned_binding": suite1,
        "suite_2_pomdp_stopping_and_counterexample": suite2,
        "suite_3_loop_guard_cycle_detection": suite3,
        "suite_4_end_to_end_conditional_react_simulator": suite4,
    }

    out_path = Path(__file__).resolve().parent / "results_dynamic_react.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Phase 0.1 Complete] Wrote {out_path.name} in {elapsed_s:.2f}s | "
        f"Peak RSS: {peak_rss_mib:.2f} MiB (< 1024 MiB) | Seeds: {SEEDS}"
    )


if __name__ == "__main__":
    main()
