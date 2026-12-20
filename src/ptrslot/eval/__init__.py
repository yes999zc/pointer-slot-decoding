"""Evaluation primitives for calibration, permutation invariance, leakage auditing, and latency."""

from ptrslot.eval.calibration import (
    binary_nll,
    brier_score_binary,
    brier_score_multiclass,
    categorical_nll,
    confident_error_rate,
    coverage_at_error,
    evaluate_binary_calibration,
    evaluate_categorical_calibration,
    expected_calibration_error,
    fit_binary_temperature,
    fit_categorical_temperature,
    sigmoid_np,
    softmax_np,
)
from ptrslot.eval.latency import (
    check_latency_invariants,
    get_peak_rss_mb,
    percentile,
    profile_cold_vs_warm_latency,
    profile_grouped_cold_vs_warm_latency,
)
from ptrslot.eval.leakage_audit import audit_split_leakage, char_ngrams, normalize_query_text
from ptrslot.eval.permutation import (
    DEFAULT_PERMUTATION_SEEDS,
    canonical_prediction_signature,
    evaluate_catalog_permutation,
    permute_sample_candidates,
)

__all__ = [
    "sigmoid_np",
    "softmax_np",
    "binary_nll",
    "categorical_nll",
    "fit_binary_temperature",
    "fit_categorical_temperature",
    "expected_calibration_error",
    "brier_score_binary",
    "brier_score_multiclass",
    "coverage_at_error",
    "confident_error_rate",
    "evaluate_binary_calibration",
    "evaluate_categorical_calibration",
    "DEFAULT_PERMUTATION_SEEDS",
    "canonical_prediction_signature",
    "permute_sample_candidates",
    "evaluate_catalog_permutation",
    "normalize_query_text",
    "char_ngrams",
    "audit_split_leakage",
    "percentile",
    "get_peak_rss_mb",
    "profile_cold_vs_warm_latency",
    "profile_grouped_cold_vs_warm_latency",
    "check_latency_invariants",
]
