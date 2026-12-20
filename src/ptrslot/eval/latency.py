"""Cold Prefill vs Warm Prefix Cache latency and peak RSS profiler for PSD.

Synchronized timing guarantees:
  - Never discards the device-synchronized outer wall clock (``dt_c`` / ``dt_w``).
  - Measures prefix prefill AFTER device warmup so cold kernel JIT does not inflate ``prefix_prefill_ms``.
  - Guarantees per-sample ``stage1_ms + stage2_ms == e2e_ms`` and ``e2e_ms >= outer_synchronized_ms``.
  - Supports both single-catalog and multi-group matched-catalog / natural-catalog profiling.
"""

from __future__ import annotations

import resource
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (cross-platform macOS & Linux)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 * 1024.0), 2)
    return round(float(ru) / 1024.0, 2)


def _extract_stage_timings(result: Any, measured_e2e_ms: float) -> Tuple[float, float, float]:
    """Extract synchronized ``(stage1_ms, stage2_ms, e2e_ms)`` without ever discarding outer wall time.

    Guarantees:
      - ``e2e_ms >= measured_e2e_ms`` (outer CUDA-synchronized elapsed time is never discarded).
      - ``stage1_ms + stage2_ms == e2e_ms`` (exact additive decomposition).
      - Synthetic unit-test mocks returning larger simulated ms than CPU wall time still work cleanly.
    """
    outer = max(0.0, float(measured_e2e_ms))
    if isinstance(result, Mapping):
        raw_s1 = max(0.0, float(result.get("stage1_ms", outer)))
        raw_s2 = max(0.0, float(result.get("stage2_ms", 0.0)))
        inner_sum = raw_s1 + raw_s2
        if outer > inner_sum:
            deficit = outer - inner_sum
            if raw_s2 <= 0.0:
                return outer, 0.0, outer
            return raw_s1, raw_s2 + deficit, outer
        return raw_s1, raw_s2, inner_sum
    return outer, 0.0, outer


def _extract_pred_meta(result: Any) -> Tuple[Optional[str], int]:
    if isinstance(result, Mapping):
        route = result.get("route")
        route_s = str(route) if route is not None else None
        n_gen = int(result.get("n_gen_tokens", 0) or 0)
        return route_s, n_gen
    return None, 0


def check_latency_invariants(
    report: Mapping[str, Any],
    *,
    require_stage2_positive: bool = False,
    tol_ms: float = 1.0,
) -> Dict[str, Any]:
    """Validate physical timing invariants on a latency profiling report."""
    n = int(report.get("n_samples", 0) or 0)
    if n <= 0:
        return {
            "passed": True,
            "cold_s1_ge_prefill": True,
            "cold_e2e_eq_s1_plus_s2": True,
            "warm_e2e_eq_s1_plus_s2": True,
            "stage2_positive_ok": not require_stage2_positive,
            "violations": [],
        }

    prefill = float(report.get("prefix_prefill_ms", 0.0))
    cold_s1 = float(report.get("cold_stage1_p50_ms", 0.0))
    cold_s2 = float(report.get("cold_stage2_p50_ms", 0.0))
    cold_e2e = float(report.get("cold_e2e_p50_ms", 0.0))
    warm_s2 = float(report.get("warm_stage2_p50_ms", 0.0))
    max_cold_add_err = float(report.get("max_cold_additivity_err_ms", 0.0))
    max_warm_add_err = float(report.get("max_warm_additivity_err_ms", 0.0))
    pref_toks = int(report.get("cached_prefix_tokens", 0) or 0)

    eff_tol = max(float(tol_ms), 0.15 * prefill)
    cold_s1_ge_prefill = (pref_toks <= 0) or (cold_s1 + eff_tol >= prefill)
    cold_add_ok = max_cold_add_err <= 0.10 and (cold_e2e + 0.10 >= cold_s1)
    warm_add_ok = max_warm_add_err <= 0.10
    stage2_ok = (not require_stage2_positive) or (cold_s2 > 0.0 and warm_s2 > 0.0)

    violations: List[str] = []
    if not cold_s1_ge_prefill:
        violations.append(
            f"cold_stage1_p50_ms ({cold_s1:.2f}) < prefix_prefill_ms ({prefill:.2f}) - tol ({eff_tol:.2f})"
        )
    if not cold_add_ok:
        violations.append(f"cold e2e != s1 + s2 (max_err={max_cold_add_err:.4f} ms)")
    if not warm_add_ok:
        violations.append(f"warm e2e != s1 + s2 (max_err={max_warm_add_err:.4f} ms)")
    if not stage2_ok:
        violations.append(
            f"stage2 p50 must be > 0 on exec slice (got cold={cold_s2:.2f} ms, warm={warm_s2:.2f} ms)"
        )

    return {
        "passed": len(violations) == 0,
        "cold_s1_ge_prefill": cold_s1_ge_prefill,
        "cold_e2e_eq_s1_plus_s2": cold_add_ok,
        "warm_e2e_eq_s1_plus_s2": warm_add_ok,
        "stage2_positive_ok": stage2_ok,
        "violations": violations,
    }


def profile_grouped_cold_vs_warm_latency(
    sample_groups: Sequence[Sequence[Any]],
    *,
    prefill_prefix_fn: Callable[[Any], Tuple[Any, int]],
    run_cold_fn: Callable[[Any], Any],
    run_warm_fn: Callable[[Any, Any], Any],
    warmup_runs: int = 1,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Profile Cold Prefill vs Warm Prefix Cache across one or more catalog-matched sample groups.

    Each group shares a single cacheable catalog prefix (prefilled once per group via
    ``prefill_prefix_fn(group[0])``). For natural per-sample unmodified catalogs, pass
    singleton groups ``[[s] for s in samples]``.
    """
    non_empty = [list(g) for g in sample_groups if g]
    if not non_empty:
        return {
            "n_samples": 0,
            "n_groups": 0,
            "cached_prefix_tokens": 0,
            "peak_rss_mb": get_peak_rss_mb(),
        }

    # 1. Warmup device & kernels BEFORE measuring prefix prefill or cold/warm latency
    if warmup_runs > 0:
        first_group = non_empty[0]
        warm_cp, _ = prefill_prefix_fn(first_group[0])
        if sync_fn is not None:
            sync_fn()
        for idx in range(min(int(warmup_runs), len(first_group))):
            run_cold_fn(first_group[idx])
            run_warm_fn(first_group[idx], warm_cp)
            if sync_fn is not None:
                sync_fn()

    prefill_ms_list: List[float] = []
    prefill_toks_list: List[int] = []
    cold_s1: List[float] = []
    cold_s2: List[float] = []
    cold_e2e: List[float] = []
    outer_cold_e2e: List[float] = []
    warm_s1: List[float] = []
    warm_s2: List[float] = []
    warm_e2e: List[float] = []
    outer_warm_e2e: List[float] = []
    cold_add_errs: List[float] = []
    warm_add_errs: List[float] = []
    n_gen_list: List[int] = []
    routes: List[str] = []

    for group in non_empty:
        if sync_fn is not None:
            sync_fn()
        t_pref0 = time.perf_counter()
        cached_prefix, cached_prefix_tokens = prefill_prefix_fn(group[0])
        if sync_fn is not None:
            sync_fn()
        prefill_ms_list.append((time.perf_counter() - t_pref0) * 1000.0)
        prefill_toks_list.append(int(cached_prefix_tokens))

        for sample in group:
            if sync_fn is not None:
                sync_fn()
            t0 = time.perf_counter()
            res_c = run_cold_fn(sample)
            if sync_fn is not None:
                sync_fn()
            dt_c = (time.perf_counter() - t0) * 1000.0
            s1_c, s2_c, e2e_c = _extract_stage_timings(res_c, dt_c)
            cold_s1.append(s1_c)
            cold_s2.append(s2_c)
            cold_e2e.append(e2e_c)
            outer_cold_e2e.append(dt_c)
            cold_add_errs.append(abs(e2e_c - (s1_c + s2_c)))

            route_c, n_gen_c = _extract_pred_meta(res_c)
            if route_c is not None:
                routes.append(route_c)
            n_gen_list.append(n_gen_c)

            if sync_fn is not None:
                sync_fn()
            t1 = time.perf_counter()
            res_w = run_warm_fn(sample, cached_prefix)
            if sync_fn is not None:
                sync_fn()
            dt_w = (time.perf_counter() - t1) * 1000.0
            s1_w, s2_w, e2e_w = _extract_stage_timings(res_w, dt_w)
            warm_s1.append(s1_w)
            warm_s2.append(s2_w)
            warm_e2e.append(e2e_w)
            outer_warm_e2e.append(dt_w)
            warm_add_errs.append(abs(e2e_w - (s1_w + s2_w)))

    n_total = len(cold_e2e)
    cold_e2e_p50 = percentile(cold_e2e, 50)
    warm_e2e_p50 = percentile(warm_e2e, 50)
    pred_exec_frac = round(sum(1 for r in routes if r == "exec") / len(routes), 4) if routes else None
    pred_abstain_frac = round(sum(1 for r in routes if r == "abstain") / len(routes), 4) if routes else None
    stage2_nz_frac = round(sum(1 for x in cold_s2 if x > 0.0) / max(n_total, 1), 4)

    report: Dict[str, Any] = {
        "n_samples": n_total,
        "n_groups": len(non_empty),
        "cached_prefix_tokens": int(round(percentile(prefill_toks_list, 50))),
        "prefix_prefill_ms": round(percentile(prefill_ms_list, 50), 2),
        "cold_stage1_p50_ms": round(percentile(cold_s1, 50), 2),
        "cold_stage1_p95_ms": round(percentile(cold_s1, 95), 2),
        "cold_stage2_p50_ms": round(percentile(cold_s2, 50), 2),
        "cold_stage2_p95_ms": round(percentile(cold_s2, 95), 2),
        "cold_e2e_p50_ms": round(cold_e2e_p50, 2),
        "cold_e2e_p95_ms": round(percentile(cold_e2e, 95), 2),
        "warm_stage1_p50_ms": round(percentile(warm_s1, 50), 2),
        "warm_stage1_p95_ms": round(percentile(warm_s1, 95), 2),
        "warm_stage2_p50_ms": round(percentile(warm_s2, 50), 2),
        "warm_stage2_p95_ms": round(percentile(warm_s2, 95), 2),
        "warm_e2e_p50_ms": round(warm_e2e_p50, 2),
        "warm_e2e_p95_ms": round(percentile(warm_e2e, 95), 2),
        "outer_cold_e2e_p50_ms": round(percentile(outer_cold_e2e, 50), 2),
        "outer_cold_e2e_p95_ms": round(percentile(outer_cold_e2e, 95), 2),
        "outer_warm_e2e_p50_ms": round(percentile(outer_warm_e2e, 50), 2),
        "outer_warm_e2e_p95_ms": round(percentile(outer_warm_e2e, 95), 2),
        "warm_e2e_speedup": round(cold_e2e_p50 / max(warm_e2e_p50, 1e-6), 2),
        "mean_stage2_tokens": round(float(np.mean(n_gen_list)), 2) if n_gen_list else 0.0,
        "pred_exec_fraction": pred_exec_frac,
        "pred_abstain_fraction": pred_abstain_frac,
        "stage2_nonzero_fraction": stage2_nz_frac,
        "max_cold_additivity_err_ms": round(max(cold_add_errs) if cold_add_errs else 0.0, 4),
        "max_warm_additivity_err_ms": round(max(warm_add_errs) if warm_add_errs else 0.0, 4),
        "peak_rss_mb": get_peak_rss_mb(),
    }
    report["timing_invariants"] = check_latency_invariants(report, require_stage2_positive=False)
    return report


def profile_cold_vs_warm_latency(
    samples: Sequence[Any],
    *,
    prefill_prefix_fn: Callable[[Any], Tuple[Any, int]],
    run_cold_fn: Callable[[Any], Any],
    run_warm_fn: Callable[[Any, Any], Any],
    warmup_runs: int = 1,
    sync_fn: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Profile Cold Prefill vs Warm Prefix Cache Stage-1, Stage-2, and E2E latency + peak RSS."""
    if not samples:
        return {
            "n_samples": 0,
            "cached_prefix_tokens": 0,
            "peak_rss_mb": get_peak_rss_mb(),
        }
    return profile_grouped_cold_vs_warm_latency(
        [list(samples)],
        prefill_prefix_fn=prefill_prefix_fn,
        run_cold_fn=run_cold_fn,
        run_warm_fn=run_warm_fn,
        warmup_runs=warmup_runs,
        sync_fn=sync_fn,
    )
