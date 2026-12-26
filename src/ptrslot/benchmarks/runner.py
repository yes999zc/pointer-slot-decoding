"""Unified 3-paradigm benchmark runner and validated experiment config loader for PSD.

Evaluates ``ar_gbnf``, ``pointer_only``, and ``psd`` (BF16 / W4A16 PTQ / W4A16 Self-OPD QAT)
under identical splits, metrics, calibration, 3-seed permutation invariance, split-leakage
audit, and cold-vs-warm latency profiling on both ``bfcl_mcp`` and ``gui_control``.

CLI examples:
    # Validate an experiment or ablation YAML strictly against PSDTrainConfig + runner schema
    python -m ptrslot.benchmarks.runner --config configs/scales/mnn_pocket_03b_mcp.yaml --validate-only

    # Run evaluation on a config and emit results_summary.json
    python -m ptrslot.benchmarks.runner --config configs/scales/mnn_pocket_03b_mcp.yaml \\
        --device cuda --out /tmp/results_summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import yaml

from ptrslot.benchmarks.baselines import (
    ARConstrainedBaseline,
    BenchmarkName,
    PointerOnlyBaseline,
    PrecisionVariant,
    PSDPredictor,
    prepare_w4a16_eval_model,
    quantization_provenance_metadata,
)
from ptrslot.benchmarks.bfcl_ast_eval import (
    bfcl_ast_check_sample,
    compute_bfcl_quantization_drop,
    has_official_bfcl_eval,
    score_bfcl_official_predictions,
    verify_official_vs_builtin_parity,
)
from ptrslot.benchmarks.bfcl_mcp import (
    MCP_ACTION_LABELS,
    MCP_ROUTE_LABELS,
    build_near_neighbor_mcp_dataset,
    load_bfcl_jsonl,
    score_mcp_predictions,
)
from ptrslot.benchmarks.bfcl_official import (
    BFCL_ACTION_LABELS,
    BFCL_IRRELEVANCE_CATEGORIES,
    BFCL_OFFICIAL_DEFAULT_CATEGORIES,
    BFCL_ROUTE_LABELS,
    BFCLSyntaxMode,
    audit_bfcl_schema_leakage,
    build_official_bfcl_splits,
    load_bfcl_official_subsets,
)
from ptrslot.benchmarks.gui_control import (
    GUI_ACTION_LABELS,
    GUI_ROUTE_LABELS,
    build_gui_control_dataset,
    load_gui_tree_jsonl,
    score_gui_predictions,
)
from ptrslot.core.ar_qat import train_ar_gbnf_lora, train_ar_gbnf_qat_w4a16
from ptrslot.core.heads import DualExternalHeads
from ptrslot.core.schema import Candidate, CatalogSample
from ptrslot.core.trainer import PSDTrainConfig, PSDTrainer
from ptrslot.eval.calibration import (
    evaluate_binary_calibration,
    evaluate_categorical_calibration,
)
from ptrslot.eval.latency import (
    check_latency_invariants,
    profile_grouped_cold_vs_warm_latency,
)
from ptrslot.eval.leakage_audit import audit_split_leakage
from ptrslot.eval.permutation import (
    DEFAULT_PERMUTATION_SEEDS,
    canonical_prediction_signature,
    evaluate_catalog_permutation,
)

ParadigmName = Literal["ar_gbnf", "pointer_only", "psd"]
RESULTS_SCHEMA_VERSION = "psd.benchmark_results.v1"

_VALID_BENCHMARKS = ("bfcl_mcp", "gui_control", "bfcl_official")
_VALID_PARADIGMS = ("ar_gbnf", "pointer_only", "psd")
_VALID_PRECISIONS = ("bf16", "ptq_w4a16", "qat_w4a16")


def _deep_merge_dict(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(merged.get(k), Mapping):
            merged[k] = _deep_merge_dict(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


@dataclass
class DatasetConfig:
    """Dataset source and generation settings for Benchmark #2 / #3 / Official BFCL."""

    source: Literal["synthetic_stress", "jsonl", "bfcl_official"] = "synthetic_stress"
    jsonl_path: Optional[str] = None
    ground_truth_path: Optional[str] = None
    n_train: int = 240
    n_valid: int = 80
    n_test: int = 120
    catalog_size: int = 32
    counterfactual_ratio: float = 0.25
    train_counterfactual_ratio: Optional[float] = 0.0
    seed: int = 42
    # Official BFCL settings (used when source == "bfcl_official")
    bfcl_data_dir: str = "data/bfcl_official"
    bfcl_version: Literal["auto", "v4", "v3"] = "v4"
    bfcl_categories: Tuple[str, ...] = BFCL_OFFICIAL_DEFAULT_CATEGORIES
    bfcl_split_mode: Literal["schema_disjoint", "held_out_official_test"] = "schema_disjoint"
    bfcl_syntax_mode: BFCLSyntaxMode = "compact_slot"
    bfcl_train_ratio: float = 0.60
    bfcl_valid_ratio: float = 0.15
    bfcl_test_ratio: float = 0.25
    pad_distractors: bool = False
    auto_download: bool = False
    max_per_category: Optional[int] = None

    def __post_init__(self) -> None:
        if self.source not in ("synthetic_stress", "jsonl", "bfcl_official"):
            raise ValueError(f"Invalid dataset.source={self.source!r}")
        if self.source != "bfcl_official" and (self.catalog_size < 4 or self.catalog_size > 64):
            raise ValueError(f"dataset.catalog_size={self.catalog_size} must be in [4, 64]")
        if not (0.0 <= float(self.counterfactual_ratio) <= 0.5):
            raise ValueError(f"dataset.counterfactual_ratio={self.counterfactual_ratio} must be in [0.0, 0.5]")
        if self.train_counterfactual_ratio is not None and not (0.0 <= float(self.train_counterfactual_ratio) <= 0.5):
            raise ValueError(
                f"dataset.train_counterfactual_ratio={self.train_counterfactual_ratio} must be in [0.0, 0.5]"
            )
        if self.bfcl_split_mode not in ("schema_disjoint", "held_out_official_test"):
            raise ValueError(f"Invalid dataset.bfcl_split_mode={self.bfcl_split_mode!r}")
        if self.bfcl_syntax_mode not in ("compact_slot", "standard_json"):
            raise ValueError(f"Invalid dataset.bfcl_syntax_mode={self.bfcl_syntax_mode!r}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["bfcl_categories"] = list(self.bfcl_categories)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DatasetConfig":
        payload = dict(d)
        if "bfcl_categories" in payload and isinstance(payload["bfcl_categories"], list):
            payload["bfcl_categories"] = tuple(str(x) for x in payload["bfcl_categories"])
        return cls(**payload)


@dataclass
class EvalConfig:
    """Evaluation protocol toggles (calibration, 3-seed permutation, latency)."""

    permutation_seeds: Tuple[int, ...] = DEFAULT_PERMUTATION_SEEDS
    run_permutation: bool = True
    permutation_max_samples: Optional[int] = None
    run_latency: bool = True
    latency_samples: int = 16
    fit_calibration: bool = True
    fit_policy: bool = True
    tau: float = 0.5
    max_stage2_steps: int = 48
    max_ar_id_steps: int = 32
    max_ar_calls: Optional[int] = None
    zero_shot_ar: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["permutation_seeds"] = list(self.permutation_seeds)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "EvalConfig":
        payload = dict(d)
        if "permutation_seeds" in payload and isinstance(payload["permutation_seeds"], list):
            payload["permutation_seeds"] = tuple(int(x) for x in payload["permutation_seeds"])
        return cls(**payload)


@dataclass
class ExperimentConfig:
    """Validated top-level configuration for a single multi-paradigm benchmark experiment."""

    experiment_name: str
    benchmark: BenchmarkName
    model_name_or_path: str
    scale_tag: str = "0.3B"
    paradigms: Tuple[ParadigmName, ...] = ("ar_gbnf", "pointer_only", "psd")
    precision_variants: Tuple[PrecisionVariant, ...] = ("bf16", "ptq_w4a16", "qat_w4a16")
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    train: PSDTrainConfig = field(default_factory=PSDTrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    description: str = ""
    ablation_axis: Optional[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.benchmark not in _VALID_BENCHMARKS:
            raise ValueError(f"Unsupported benchmark={self.benchmark!r}; expected one of {_VALID_BENCHMARKS}")
        for p in self.paradigms:
            if p not in _VALID_PARADIGMS:
                raise ValueError(f"Unsupported paradigm={p!r}; expected one of {_VALID_PARADIGMS}")
        for pr in self.precision_variants:
            if pr not in _VALID_PRECISIONS:
                raise ValueError(f"Unsupported precision_variant={pr!r}; expected one of {_VALID_PRECISIONS}")
        if not self.paradigms:
            raise ValueError("ExperimentConfig.paradigms must be non-empty")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "benchmark": self.benchmark,
            "model_name_or_path": self.model_name_or_path,
            "scale_tag": self.scale_tag,
            "paradigms": list(self.paradigms),
            "precision_variants": list(self.precision_variants),
            "dataset": self.dataset.to_dict(),
            "train": self.train.to_dict(),
            "eval": self.eval.to_dict(),
            "description": self.description,
            "ablation_axis": self.ablation_axis,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ExperimentConfig":
        payload = dict(d)
        if "paradigms" in payload and isinstance(payload["paradigms"], list):
            payload["paradigms"] = tuple(payload["paradigms"])
        if "precision_variants" in payload and isinstance(payload["precision_variants"], list):
            payload["precision_variants"] = tuple(payload["precision_variants"])
        if "dataset" in payload and isinstance(payload["dataset"], Mapping):
            payload["dataset"] = DatasetConfig.from_dict(payload["dataset"])
        if "train" in payload and isinstance(payload["train"], Mapping):
            payload["train"] = PSDTrainConfig.from_dict(payload["train"])
        if "eval" in payload and isinstance(payload["eval"], Mapping):
            payload["eval"] = EvalConfig.from_dict(payload["eval"])
        return cls(**payload)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping in {path}")
        return cls.from_dict(raw)


@dataclass
class AblationVariantSpec:
    """One named override entry inside a paper ablation suite YAML."""

    name: str
    description: str = ""
    overrides: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AblationVariantSpec":
        payload = dict(d)
        name = str(payload.pop("name"))
        description = str(payload.pop("description", ""))
        overrides = dict(payload.pop("overrides", {}))
        # Allow direct top-level override keys (train, dataset, paradigms, precision_variants, eval, etc.)
        for k, v in payload.items():
            overrides[k] = v
        return cls(name=name, description=description, overrides=overrides)


@dataclass
class AblationSuiteConfig:
    """Validated multi-variant ablation YAML (Axes A1-A4)."""

    suite_name: str
    ablation_axis: str
    description: str
    base: ExperimentConfig
    variants: List[AblationVariantSpec]

    def __post_init__(self) -> None:
        if not self.variants:
            raise ValueError(f"AblationSuiteConfig {self.suite_name!r} must define >=1 variant")
        # Eagerly validate every resolved variant against ExperimentConfig + PSDTrainConfig
        self.resolve_variants()

    def resolve_variants(self) -> List[ExperimentConfig]:
        """Materialize and strictly validate every ablation variant into an ``ExperimentConfig``."""
        base_dict = self.base.to_dict()
        resolved: List[ExperimentConfig] = []
        for var in self.variants:
            merged = _deep_merge_dict(base_dict, var.overrides)
            merged["experiment_name"] = f"{self.suite_name}__{var.name}"
            merged["ablation_axis"] = self.ablation_axis
            if var.description:
                merged["description"] = var.description
            resolved.append(ExperimentConfig.from_dict(merged))
        return resolved

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AblationSuiteConfig":
        payload = dict(d)
        base_cfg = ExperimentConfig.from_dict(payload["base"])
        vars_raw = list(payload.get("variants") or [])
        variants = [AblationVariantSpec.from_dict(v) for v in vars_raw]
        return cls(
            suite_name=str(payload["suite_name"]),
            ablation_axis=str(payload["ablation_axis"]),
            description=str(payload.get("description", "")),
            base=base_cfg,
            variants=variants,
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> "AblationSuiteConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected YAML mapping in {path}")
        return cls.from_dict(raw)


def load_config_yaml(path: Path | str) -> Union[ExperimentConfig, AblationSuiteConfig]:
    """Load and strictly validate either a single ``ExperimentConfig`` or an ``AblationSuiteConfig``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    if "suite_name" in raw and "variants" in raw:
        return AblationSuiteConfig.from_dict(raw)
    return ExperimentConfig.from_dict(raw)


def load_benchmark_splits(
    benchmark: BenchmarkName,
    dataset_cfg: DatasetConfig,
) -> Dict[str, List[CatalogSample]]:
    """Load or build train/valid/test splits for ``bfcl_mcp``, ``gui_control``, or ``bfcl_official``."""
    if benchmark == "bfcl_official" or dataset_cfg.source == "bfcl_official":
        subsets = load_bfcl_official_subsets(
            dataset_cfg.bfcl_data_dir,
            categories=dataset_cfg.bfcl_categories,
            version=dataset_cfg.bfcl_version,
            pad_distractors=dataset_cfg.pad_distractors,
            pad_catalog_size=dataset_cfg.catalog_size,
            seed=dataset_cfg.seed,
            max_per_category=dataset_cfg.max_per_category,
            auto_download=dataset_cfg.auto_download,
            syntax_mode=dataset_cfg.bfcl_syntax_mode,
        )
        return build_official_bfcl_splits(
            subsets,
            train_ratio=dataset_cfg.bfcl_train_ratio,
            valid_ratio=dataset_cfg.bfcl_valid_ratio,
            test_ratio=dataset_cfg.bfcl_test_ratio,
            seed=dataset_cfg.seed,
            mode=dataset_cfg.bfcl_split_mode,
            verify_zero_leakage=True,
        )

    if dataset_cfg.source == "synthetic_stress":
        if benchmark == "bfcl_mcp":
            return build_near_neighbor_mcp_dataset(
                n_train=dataset_cfg.n_train,
                n_valid=dataset_cfg.n_valid,
                n_test=dataset_cfg.n_test,
                catalog_size=dataset_cfg.catalog_size,
                counterfactual_ratio=dataset_cfg.counterfactual_ratio,
                train_counterfactual_ratio=dataset_cfg.train_counterfactual_ratio,
                seed=dataset_cfg.seed,
            )
        return build_gui_control_dataset(
            n_train=dataset_cfg.n_train,
            n_valid=dataset_cfg.n_valid,
            n_test=dataset_cfg.n_test,
            catalog_size=dataset_cfg.catalog_size,
            counterfactual_ratio=dataset_cfg.counterfactual_ratio,
            train_counterfactual_ratio=dataset_cfg.train_counterfactual_ratio,
            seed=dataset_cfg.seed,
        )

    if not dataset_cfg.jsonl_path:
        raise ValueError("dataset.jsonl_path is required when dataset.source == 'jsonl'")
    if benchmark == "bfcl_mcp":
        loaded = load_bfcl_jsonl(
            dataset_cfg.jsonl_path,
            ground_truth_path=dataset_cfg.ground_truth_path,
            catalog_size=dataset_cfg.catalog_size,
            counterfactual_ratio=dataset_cfg.counterfactual_ratio,
            seed=dataset_cfg.seed,
        )
    else:
        loaded = load_gui_tree_jsonl(
            dataset_cfg.jsonl_path,
            catalog_size=dataset_cfg.catalog_size,
            counterfactual_ratio=dataset_cfg.counterfactual_ratio,
            seed=dataset_cfg.seed,
        )
    return {"train": [], "valid": [], "test": loaded}


def _score_single_e2e_ok(benchmark: BenchmarkName, sample: CatalogSample, pred: Mapping[str, Any]) -> bool:
    if benchmark == "bfcl_official":
        return bool(bfcl_ast_check_sample(sample, pred)["valid"])
    if benchmark == "bfcl_mcp":
        res = score_mcp_predictions([sample], [pred])
    else:
        res = score_gui_predictions([sample], [pred])
    return float(res["e2e_exact_pct"]) >= 99.99


def _score_single_sample_flags(
    benchmark: BenchmarkName,
    sample: CatalogSample,
    pred: Mapping[str, Any],
) -> Dict[str, Optional[int]]:
    """Compute per-sample binary outcomes (``e2e_ok``, ``non_esc_ok``, ``id_ok``, ``arg_ok``).

    ``non_esc_ok`` is ``None`` on gold ``escalate`` samples (and equals ``e2e_ok`` otherwise).
    ``arg_ok`` is ``None`` when arguments are unsupported (``pointer_only``), on non-exec
    samples (``abstain`` / ``escalate``), or on GUI click-only samples where free-argument
    exact match does not apply.
    """
    args_supported = bool(pred.get("args_supported", True))
    if benchmark == "bfcl_official":
        res = score_bfcl_official_predictions([sample], [pred])
        e2e_ok = 1 if float(res["ast_acc_pct"]) >= 99.99 else 0
        id_ok = 1 if float(res["tool_id_exact_pct"]) >= 99.99 else 0
        cat = str(sample.metadata.get("bfcl_category", "multiple")).lower()
        gold_route = (
            BFCL_ROUTE_LABELS[int(sample.route_idx)]
            if 0 <= int(sample.route_idx) < len(BFCL_ROUTE_LABELS)
            else "abstain"
        )
        is_exec = (cat not in BFCL_IRRELEVANCE_CATEGORIES) and (gold_route == "exec")
        arg_ok: Optional[int] = (e2e_ok if (args_supported and is_exec) else None)
        return {"e2e_ok": e2e_ok, "non_esc_ok": e2e_ok, "id_ok": id_ok, "arg_ok": arg_ok}

    if benchmark == "bfcl_mcp":
        res = score_mcp_predictions([sample], [pred])
        e2e_ok = 1 if float(res["e2e_exact_pct"]) >= 99.99 else 0
        id_ok = 1 if float(res["tool_id_exact_pct"]) >= 99.99 else 0
        gold_route = MCP_ROUTE_LABELS[int(sample.route_idx)]
        non_esc_ok: Optional[int] = None if gold_route == "escalate" else e2e_ok
        arg_ok = (
            (1 if float(res["arg_exact_pct"]) >= 99.99 else 0)
            if (args_supported and gold_route == "exec" and res.get("arg_exact_pct") is not None)
            else None
        )
        return {"e2e_ok": e2e_ok, "non_esc_ok": non_esc_ok, "id_ok": id_ok, "arg_ok": arg_ok}

    res = score_gui_predictions([sample], [pred])
    e2e_ok = 1 if float(res["e2e_exact_pct"]) >= 99.99 else 0
    id_ok = 1 if float(res["element_id_exact_pct"]) >= 99.99 else 0
    gold_route = GUI_ROUTE_LABELS[int(sample.route_idx)]
    non_esc_ok = None if gold_route == "escalate" else e2e_ok
    sample_slice = str(sample.metadata.get("slice", "pointer_only_compatible"))
    is_free_arg = gold_route == "exec" and sample_slice != "pointer_only_compatible"
    arg_ok = (
        (1 if float(res["free_arg_em_pct"]) >= 99.99 else 0)
        if (args_supported and is_free_arg and res.get("free_arg_em_pct") is not None)
        else None
    )
    return {"e2e_ok": e2e_ok, "non_esc_ok": non_esc_ok, "id_ok": id_ok, "arg_ok": arg_ok}


def attach_qat_selection_provenance(
    entry: Dict[str, Any],
    qat_stats: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Attach explicit Stage-3C QAT checkpoint-selection & PTQ-floor provenance to a paradigm entry."""
    if not isinstance(qat_stats, Mapping):
        entry.setdefault("selected_checkpoint", None)
        entry.setdefault("fell_back_to_ptq_valid", False)
        return entry
    entry["selected_checkpoint"] = qat_stats.get("selected_checkpoint")
    entry["fell_back_to_ptq_valid"] = bool(qat_stats.get("fell_back_to_ptq_valid", False))
    if "qat_mode" in qat_stats:
        entry["qat_mode"] = qat_stats.get("qat_mode")
    if "ptq_valid_score" in qat_stats:
        entry["ptq_valid_score"] = qat_stats.get("ptq_valid_score")
    if "qat_valid_score" in qat_stats:
        entry["qat_valid_score"] = qat_stats.get("qat_valid_score")
    return entry


def _semantic_prediction_signature(benchmark: BenchmarkName, pred: Mapping[str, Any]) -> str:
    """Order- and slot-ID-invariant canonical signature for 3-seed permutation flip checks."""
    route = str(pred.get("route", "exec"))
    item_ids = sorted(str(x) for x in (pred.get("selected_item_ids") or []))
    if not pred.get("args_supported", True):
        sig_obj: Dict[str, Any] = {
            "route": route,
            "action": str(pred.get("action", "")),
            "item_ids": item_ids,
        }
        return canonical_prediction_signature(sig_obj)

    if benchmark in ("bfcl_mcp", "bfcl_official"):
        calls = sorted(
            (
                str(c.get("item_id", "")),
                json.dumps(c.get("arguments") or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            )
            for c in (pred.get("calls") or [])
        )
        return canonical_prediction_signature({"route": route, "item_ids": item_ids, "calls": calls})

    # Preserve exact action execution order for GUI chained 2-step actions (never sort away order flips)
    actions = [
        (str(a.get("item_id", "")), str(a.get("op", "")), None if a.get("arg") is None else str(a.get("arg")))
        for a in (pred.get("actions") or [])
    ]
    return canonical_prediction_signature({"route": route, "item_ids": item_ids, "actions": actions})


def _remap_sample_to_shared_catalog(
    sample: CatalogSample,
    shared_candidates: Sequence[Candidate],
    system_header: str,
) -> CatalogSample:
    """Place ``sample`` onto ``shared_candidates`` while remapping its gold ``target_slots``."""
    id_to_slot = {c.item_id: idx for idx, c in enumerate(shared_candidates)}
    gold_ids = [
        sample.candidates[sl].item_id
        for sl in sample.target_slots
        if 0 <= int(sl) < len(sample.candidates)
    ]
    remapped_slots = sorted({id_to_slot[gid] for gid in gold_ids if gid in id_to_slot})
    if len(gold_ids) > 0 and len(remapped_slots) != len(set(gold_ids)):
        missing = sorted(set(gold_ids) - set(id_to_slot.keys()))
        raise AssertionError(
            f"Shared catalog dropped gold target(s) {missing} for sample {sample.sample_id!r}"
        )
    reindexed_cands = [
        Candidate(
            slot_id=idx,
            item_id=c.item_id,
            text=c.text,
            group_id=c.group_id,
            metadata=dict(c.metadata),
        )
        for idx, c in enumerate(shared_candidates)
    ]
    return CatalogSample(
        sample_id=sample.sample_id,
        candidates=reindexed_cands,
        query=sample.query,
        context=sample.context,
        target_slots=remapped_slots,
        route_idx=sample.route_idx,
        action_idx=sample.action_idx,
        stage2_segments=list(sample.stage2_segments),
        system_header=system_header,
        is_counterfactual=sample.is_counterfactual,
        metadata=dict(sample.metadata),
    )


def build_exec_matched_catalog_groups(
    samples: Sequence[CatalogSample],
    max_n: int,
    *,
    max_shared_k: int = 36,
) -> Tuple[List[List[CatalogSample]], Dict[str, Any]]:
    """Build 100% genuine exec latency slice where EVERY sample's gold target tools are in its catalog.

    Never overwrites unrelated queries with an incompatible anchor catalog (which previously forced
    exec samples into fake Stage-1 abstains). Instead:
      1. Prefers natural identical-catalog groups when available (e.g. GUI apps sharing all 36 controls).
      2. Otherwise greedily packs genuine exec samples into matched-catalog group(s) whose union catalog
         contains 100% of every member's gold target tools plus real distractors from those samples.
    """
    if not samples or max_n <= 0:
        return [], {
            "slice_name": "exec_matched_catalog",
            "n_samples": 0,
            "gold_exec_fraction": 0.0,
            "target_in_catalog_fraction": 0.0,
        }

    exec_samples = [
        s
        for s in samples
        if int(s.route_idx) == 0
        and len(s.target_slots) > 0
        and len(s.candidates) > 0
        and all(0 <= int(sl) < len(s.candidates) for sl in s.target_slots)
    ]
    if not exec_samples:
        return [], {
            "slice_name": "exec_matched_catalog",
            "n_samples": 0,
            "gold_exec_fraction": 0.0,
            "target_in_catalog_fraction": 0.0,
        }

    # 1. Check for natural identical-catalog groups (ignoring candidate order)
    by_cat: Dict[Tuple[str, frozenset[str]], List[CatalogSample]] = {}
    for s in exec_samples:
        key = (s.system_header, frozenset(c.item_id for c in s.candidates))
        by_cat.setdefault(key, []).append(s)
    natural_groups = sorted(by_cat.values(), key=len, reverse=True)
    largest_nat = natural_groups[0] if natural_groups else []

    groups_out: List[List[CatalogSample]] = []
    strategy = "matched_union_catalog"

    if len(largest_nat) >= min(int(max_n), max(4, len(exec_samples))):
        strategy = "natural_shared_catalog"
        remaining = int(max_n)
        for nat_grp in natural_groups:
            if remaining <= 0:
                break
            take = nat_grp[:remaining]
            anchor = take[0]
            remapped = [_remap_sample_to_shared_catalog(s, anchor.candidates, anchor.system_header) for s in take]
            groups_out.append(remapped)
            remaining -= len(remapped)
    else:
        # 2. Greedily pack exec samples into matched-catalog groups with 100% target coverage
        native_ks = sorted(len(s.candidates) for s in exec_samples)
        median_k = native_ks[len(native_ks) // 2]
        cap_k = max(int(max_shared_k), max(len(s.candidates) for s in exec_samples[: int(max_n)]))
        target_k = min(cap_k, max(median_k, 1))

        # Order candidates greedily to maximize target overlap within each group
        pool = list(exec_samples)
        picked = 0
        while pool and picked < int(max_n):
            seed_s = pool.pop(0)
            grp_raw: List[CatalogSample] = [seed_s]
            header = seed_s.system_header
            gold_by_id: Dict[str, Candidate] = {
                seed_s.candidates[sl].item_id: seed_s.candidates[sl] for sl in seed_s.target_slots
            }
            distractor_by_id: Dict[str, Candidate] = {
                c.item_id: c for c in seed_s.candidates if c.item_id not in gold_by_id
            }
            picked += 1

            # Pull compatible exec samples whose gold targets fit within cap_k
            while pool and picked < int(max_n):
                best_idx: Optional[int] = None
                best_added = 10**9
                for idx, cand_s in enumerate(pool):
                    if cand_s.system_header != header:
                        continue
                    c_golds = {cand_s.candidates[sl].item_id for sl in cand_s.target_slots}
                    added = len(c_golds - set(gold_by_id.keys()))
                    if len(gold_by_id) + added <= cap_k and added < best_added:
                        best_added = added
                        best_idx = idx
                        if added == 0:
                            break
                if best_idx is None:
                    break
                chosen = pool.pop(best_idx)
                grp_raw.append(chosen)
                picked += 1
                for sl in chosen.target_slots:
                    gc = chosen.candidates[sl]
                    gold_by_id[gc.item_id] = gc
                    distractor_by_id.pop(gc.item_id, None)
                for c in chosen.candidates:
                    if c.item_id not in gold_by_id and c.item_id not in distractor_by_id:
                        distractor_by_id[c.item_id] = c

            # Assemble deterministic matched catalog: all group gold targets + real distractors up to target_k
            shared_list = list(gold_by_id.values())
            need_dist = max(0, max(target_k, len(shared_list)) - len(shared_list))
            if need_dist > 0:
                shared_list.extend(list(distractor_by_id.values())[:need_dist])
            shared_list.sort(key=lambda c: c.item_id)
            remapped = [_remap_sample_to_shared_catalog(s, shared_list, header) for s in grp_raw]
            groups_out.append(remapped)

    # Hard structural verification: 100% genuine exec & 100% gold target present in catalog
    flat = [s for g in groups_out for s in g]
    in_cat_ok = 0
    for s in flat:
        assert int(s.route_idx) == 0, f"Non-exec sample leaked into exec_matched_catalog: {s.sample_id}"
        assert len(s.target_slots) > 0, f"Empty target_slots in exec_matched_catalog: {s.sample_id}"
        if all(0 <= int(sl) < len(s.candidates) for sl in s.target_slots):
            in_cat_ok += 1
    target_in_cat_frac = float(in_cat_ok / len(flat)) if flat else 0.0
    assert target_in_cat_frac == 1.0, f"exec_matched_catalog target_in_catalog_fraction={target_in_cat_frac} < 1.0"

    meta = {
        "slice_name": "exec_matched_catalog",
        "strategy": strategy,
        "n_samples": len(flat),
        "n_groups": len(groups_out),
        "gold_exec_fraction": 1.0 if flat else 0.0,
        "target_in_catalog_fraction": target_in_cat_frac,
        "catalog_k_min": min((len(g[0].candidates) for g in groups_out), default=0),
        "catalog_k_max": max((len(g[0].candidates) for g in groups_out), default=0),
    }
    return groups_out, meta


def build_abstain_early_exit_groups(
    samples: Sequence[CatalogSample],
    max_n: int,
    *,
    abstain_route_idx: int = 1,
) -> Tuple[List[List[CatalogSample]], Dict[str, Any]]:
    """Build 100% genuine abstain/irrelevance latency slice (never manufactures fake abstains from exec)."""
    if not samples or max_n <= 0:
        return [], {
            "slice_name": "abstain_early_exit",
            "n_samples": 0,
            "gold_abstain_fraction": 0.0,
        }

    abstain_samples = [
        s
        for s in samples
        if int(s.route_idx) == int(abstain_route_idx)
        and len(s.target_slots) == 0
        and len(s.candidates) > 0
    ][: int(max_n)]
    if not abstain_samples:
        return [], {
            "slice_name": "abstain_early_exit",
            "n_samples": 0,
            "gold_abstain_fraction": 0.0,
        }

    # Group by identical natural catalog set when possible; otherwise keep each sample's real catalog intact
    by_cat: Dict[Tuple[str, frozenset[str]], List[CatalogSample]] = {}
    for s in abstain_samples:
        key = (s.system_header, frozenset(c.item_id for c in s.candidates))
        by_cat.setdefault(key, []).append(s)

    groups_out: List[List[CatalogSample]] = []
    for grp in sorted(by_cat.values(), key=len, reverse=True):
        anchor = grp[0]
        if len(grp) > 1:
            groups_out.append([_remap_sample_to_shared_catalog(s, anchor.candidates, anchor.system_header) for s in grp])
        else:
            groups_out.append([anchor])

    flat = [s for g in groups_out for s in g]
    assert all(int(s.route_idx) == int(abstain_route_idx) and len(s.target_slots) == 0 for s in flat)
    return groups_out, {
        "slice_name": "abstain_early_exit",
        "n_samples": len(flat),
        "n_groups": len(groups_out),
        "gold_abstain_fraction": 1.0,
        "catalog_overwritten": False,
    }


def build_overall_natural_samples(
    samples: Sequence[CatalogSample],
    max_n: int,
) -> Tuple[List[CatalogSample], Dict[str, Any]]:
    """Select an unmodified natural-distribution slice preserving original per-sample catalogs (ZERO overwrite)."""
    if not samples or max_n <= 0:
        return [], {
            "slice_name": "overall_natural",
            "n_samples": 0,
            "catalog_overwritten": False,
        }
    non_empty = [s for s in samples if len(s.candidates) > 0]
    if not non_empty:
        return [], {
            "slice_name": "overall_natural",
            "n_samples": 0,
            "catalog_overwritten": False,
        }
    n = min(int(max_n), len(non_empty))
    if n == len(non_empty):
        chosen = list(non_empty)
    else:
        # Deterministic evenly spaced sampling preserves natural route/category mix without catalog mutation
        idxs = [int(round(i * (len(non_empty) - 1) / max(n - 1, 1))) for i in range(n)]
        seen: set[int] = set()
        chosen = []
        for idx in idxs:
            if idx not in seen:
                seen.add(idx)
                chosen.append(non_empty[idx])
        for idx, s in enumerate(non_empty):
            if len(chosen) >= n:
                break
            if idx not in seen:
                seen.add(idx)
                chosen.append(s)

    n_exec = sum(1 for s in chosen if int(s.route_idx) == 0 and len(s.target_slots) > 0)
    n_abs = sum(1 for s in chosen if int(s.route_idx) == 1 and len(s.target_slots) == 0)
    return chosen, {
        "slice_name": "overall_natural",
        "n_samples": len(chosen),
        "catalog_overwritten": False,
        "gold_exec_fraction": round(n_exec / max(len(chosen), 1), 4),
        "gold_abstain_fraction": round(n_abs / max(len(chosen), 1), 4),
    }


def profile_three_slice_latency(
    predictor: Any,
    test_samples: Sequence[CatalogSample],
    *,
    max_samples: int = 32,
    benchmark: BenchmarkName = "bfcl_mcp",
    warmup_runs: int = 1,
    sync_fn: Optional[Any] = None,
    enforce_exec_stage2_invariant: bool = False,
) -> Dict[str, Any]:
    """Run synchronized 3-slice latency profiling: exec_matched_catalog, abstain_early_exit, overall_natural."""
    del benchmark
    eff_sync = sync_fn if sync_fn is not None else (torch.cuda.synchronize if torch.cuda.is_available() else None)
    paradigm_name = str(getattr(predictor, "paradigm", "unknown"))
    has_stage2 = paradigm_name != "pointer_only"

    exec_groups, exec_meta = build_exec_matched_catalog_groups(test_samples, max_n=int(max_samples))
    abstain_groups, abstain_meta = build_abstain_early_exit_groups(test_samples, max_n=int(max_samples))
    natural_samples, natural_meta = build_overall_natural_samples(test_samples, max_n=int(max_samples))

    exec_prof = profile_grouped_cold_vs_warm_latency(
        exec_groups,
        prefill_prefix_fn=lambda s: predictor.prefill_prefix(s),
        run_cold_fn=lambda s: predictor.predict(s, cached_prefix=None),
        run_warm_fn=lambda s, cp: predictor.predict(s, cached_prefix=cp),
        warmup_runs=warmup_runs,
        sync_fn=eff_sync,
    )
    exec_prof.update(exec_meta)
    exec_prof["exec_fraction"] = (
        exec_prof.get("pred_exec_fraction")
        if exec_prof.get("pred_exec_fraction") is not None
        else exec_meta.get("gold_exec_fraction", 0.0)
    )
    exec_prof["timing_invariants"] = check_latency_invariants(
        exec_prof,
        require_stage2_positive=bool(has_stage2 and exec_prof.get("n_samples", 0) > 0),
    )

    if enforce_exec_stage2_invariant and has_stage2 and exec_prof.get("n_samples", 0) > 0:
        assert exec_prof["target_in_catalog_fraction"] == 1.0, (
            f"exec_matched_catalog target_in_catalog_fraction={exec_prof['target_in_catalog_fraction']} != 1.0"
        )
        assert exec_prof["exec_fraction"] == 1.0, (
            f"exec_matched_catalog exec_fraction={exec_prof['exec_fraction']} != 1.0"
        )
        assert float(exec_prof.get("cold_stage2_p50_ms", 0.0)) > 0.0, (
            f"exec_matched_catalog cold_stage2_p50_ms must be > 0, got {exec_prof.get('cold_stage2_p50_ms')}"
        )
        assert float(exec_prof.get("warm_stage2_p50_ms", 0.0)) > 0.0, (
            f"exec_matched_catalog warm_stage2_p50_ms must be > 0, got {exec_prof.get('warm_stage2_p50_ms')}"
        )
        assert exec_prof["timing_invariants"]["passed"], (
            f"exec_matched_catalog timing invariants failed: {exec_prof['timing_invariants']}"
        )

    abstain_prof = profile_grouped_cold_vs_warm_latency(
        abstain_groups,
        prefill_prefix_fn=lambda s: predictor.prefill_prefix(s),
        run_cold_fn=lambda s: predictor.predict(s, cached_prefix=None),
        run_warm_fn=lambda s, cp: predictor.predict(s, cached_prefix=cp),
        warmup_runs=warmup_runs,
        sync_fn=eff_sync,
    )
    abstain_prof.update(abstain_meta)

    natural_prof = profile_grouped_cold_vs_warm_latency(
        [[s] for s in natural_samples],
        prefill_prefix_fn=lambda s: predictor.prefill_prefix(s),
        run_cold_fn=lambda s: predictor.predict(s, cached_prefix=None),
        run_warm_fn=lambda s, cp: predictor.predict(s, cached_prefix=cp),
        warmup_runs=warmup_runs,
        sync_fn=eff_sync,
    )
    natural_prof.update(natural_meta)

    primary = exec_prof if exec_prof.get("n_samples", 0) > 0 else natural_prof
    primary_name = "exec_matched_catalog" if exec_prof.get("n_samples", 0) > 0 else "overall_natural"

    # Backward-compatible top-level summary populated from primary genuine-exec slice (NEVER fake abstain)
    report: Dict[str, Any] = {
        "latency_protocol": "three_slice_synchronized_v2",
        "primary_slice": primary_name,
        "n_samples": int(primary.get("n_samples", 0)),
        "cached_prefix_tokens": int(primary.get("cached_prefix_tokens", 0)),
        "prefix_prefill_ms": float(primary.get("prefix_prefill_ms", 0.0)),
        "cold_stage1_p50_ms": float(primary.get("cold_stage1_p50_ms", 0.0)),
        "cold_stage1_p95_ms": float(primary.get("cold_stage1_p95_ms", 0.0)),
        "cold_stage2_p50_ms": float(primary.get("cold_stage2_p50_ms", 0.0)),
        "cold_stage2_p95_ms": float(primary.get("cold_stage2_p95_ms", 0.0)),
        "cold_e2e_p50_ms": float(primary.get("cold_e2e_p50_ms", 0.0)),
        "cold_e2e_p95_ms": float(primary.get("cold_e2e_p95_ms", 0.0)),
        "warm_stage1_p50_ms": float(primary.get("warm_stage1_p50_ms", 0.0)),
        "warm_stage1_p95_ms": float(primary.get("warm_stage1_p95_ms", 0.0)),
        "warm_stage2_p50_ms": float(primary.get("warm_stage2_p50_ms", 0.0)),
        "warm_stage2_p95_ms": float(primary.get("warm_stage2_p95_ms", 0.0)),
        "warm_e2e_p50_ms": float(primary.get("warm_e2e_p50_ms", 0.0)),
        "warm_e2e_p95_ms": float(primary.get("warm_e2e_p95_ms", 0.0)),
        "warm_e2e_speedup": float(primary.get("warm_e2e_speedup", 0.0)),
        "mean_stage2_tokens": float(primary.get("mean_stage2_tokens", 0.0)),
        "peak_rss_mb": float(primary.get("peak_rss_mb", 0.0)),
        "timing_invariants": primary.get("timing_invariants", {}),
        "slices": {
            "exec_matched_catalog": exec_prof,
            "abstain_early_exit": abstain_prof,
            "overall_natural": natural_prof,
        },
    }
    return report


def evaluate_predictor_suite(
    benchmark: BenchmarkName,
    predictor: Any,
    test_samples: Sequence[CatalogSample],
    eval_cfg: EvalConfig,
    *,
    precision: PrecisionVariant = "bf16",
) -> Dict[str, Any]:
    """Run metrics, calibration, 3-seed permutation invariance, and latency profiling for one predictor."""
    batch_fn = getattr(predictor, "predict_batch", None)
    if callable(batch_fn):
        preds: List[Dict[str, Any]] = list(batch_fn(test_samples))
    else:
        preds = [predictor.predict(s) for s in test_samples]

    official_bfcl_parity: Optional[Dict[str, Any]] = None
    if benchmark == "bfcl_official":
        metrics = score_bfcl_official_predictions(test_samples, preds)
        arg_em: Optional[float] = metrics.get("arg_exact_pct")
        if has_official_bfcl_eval():
            try:
                official_bfcl_parity = verify_official_vs_builtin_parity(test_samples, preds)
            except Exception as exc:
                official_bfcl_parity = {
                    "official_bfcl_eval_available": True,
                    "parity_checked": False,
                    "n_samples": len(test_samples),
                    "error": f"{type(exc).__name__}: {exc}",
                    "checker_backend_active": str(metrics.get("checker_backend", "builtin_ast_checker")),
                }
        else:
            official_bfcl_parity = {
                "official_bfcl_eval_available": False,
                "parity_checked": False,
                "n_samples": len(test_samples),
                "checker_backend_active": str(metrics.get("checker_backend", "builtin_ast_checker")),
            }
    elif benchmark == "bfcl_mcp":
        metrics = score_mcp_predictions(test_samples, preds)
        arg_em = metrics.get("arg_exact_pct")
    else:
        metrics = score_gui_predictions(test_samples, preds)
        arg_em = metrics.get("free_arg_em_pct")

    # Calibration metrics (E2E binary + Stage-1 categorical route/action when available)
    sample_flags = [_score_single_sample_flags(benchmark, s, p) for s, p in zip(test_samples, preds)]
    e2e_corrs = [bool(f["e2e_ok"]) for f in sample_flags]
    confs_raw = [float(p.get("conf_raw", p.get("confidence", 0.5))) for p in preds]
    confs_cal = [float(p.get("confidence", 0.5)) for p in preds]
    cal_report: Dict[str, Any] = {
        "e2e_before_T1": evaluate_binary_calibration(confs_raw, e2e_corrs),
        "e2e_after_valid_T": evaluate_binary_calibration(confs_cal, e2e_corrs),
    }
    if preds and "conf_s2_geom_mean" in preds[0]:
        confs_s2_gm = [float(p.get("conf_s2_geom_mean", p.get("confidence", 0.5))) for p in preds]
        cal_report["e2e_after_valid_T_s2_geom_mean"] = evaluate_binary_calibration(confs_s2_gm, e2e_corrs)
    if preds and "conf_s2_seq_prod" in preds[0]:
        confs_s2_sp = [float(p.get("conf_s2_seq_prod", p.get("confidence", 0.5))) for p in preds]
        cal_report["e2e_after_valid_T_s2_seq_prod"] = evaluate_binary_calibration(confs_s2_sp, e2e_corrs)

    if preds and "route_logits" in preds[0]:
        rt_logits = np.asarray([p["route_logits"] for p in preds], dtype=np.float64)
        rt_labels = [int(s.route_idx) for s in test_samples]
        act_logits = np.asarray([p["action_logits"] for p in preds], dtype=np.float64)
        act_labels = [int(s.action_idx) for s in test_samples]
        cal_bundle = getattr(predictor, "calibration", None)
        t_rt = float(cal_bundle.t_route) if cal_bundle is not None else 1.0
        t_act = float(cal_bundle.t_action) if cal_bundle is not None else 1.0
        cal_report["fitted_params"] = cal_bundle.to_dict() if cal_bundle is not None else None
        cal_report["route_after_valid_T"] = evaluate_categorical_calibration(
            rt_logits, rt_labels, temperature=t_rt
        )
        cal_report["action_after_valid_T"] = evaluate_categorical_calibration(
            act_logits, act_labels, temperature=t_act
        )

    # 3-seed catalog permutation flip rate
    perm_report: Optional[Dict[str, Any]] = None
    if eval_cfg.run_permutation and test_samples:
        perm_subset = (
            test_samples[: int(eval_cfg.permutation_max_samples)]
            if eval_cfg.permutation_max_samples is not None
            else test_samples
        )
        perm_report = evaluate_catalog_permutation(
            perm_subset,
            predict_fn=lambda s: predictor.predict(s),
            seeds=eval_cfg.permutation_seeds,
            score_fn=lambda s, p: _score_single_e2e_ok(benchmark, s, p),
            signature_fn=lambda p: _semantic_prediction_signature(benchmark, p),
            base_preds=preds[: len(perm_subset)],
            predict_batch_fn=(batch_fn if callable(batch_fn) else None),
        )

    # Synchronized 3-slice Cold Prefill vs Warm Prefix Cache latency + Peak RSS
    latency_report: Optional[Dict[str, Any]] = None
    if eval_cfg.run_latency and test_samples:
        latency_report = profile_three_slice_latency(
            predictor,
            test_samples,
            max_samples=int(eval_cfg.latency_samples),
            benchmark=benchmark,
            warmup_runs=1,
            sync_fn=(torch.cuda.synchronize if torch.cuda.is_available() else None),
            enforce_exec_stage2_invariant=False,
        )

    n_gen_mean = round(float(np.mean([int(p.get("n_gen_tokens", 0)) for p in preds])), 2) if preds else 0.0
    paradigm_name = str(getattr(predictor, "paradigm", "unknown"))
    quant_prov = quantization_provenance_metadata(
        precision,
        model=getattr(predictor, "model", None),
    )
    entry: Dict[str, Any] = {
        "paradigm": paradigm_name,
        "precision": precision,
        "quantization_backend": quant_prov["quantization_backend"],
        "is_real_int4_kernel": quant_prov["is_real_int4_kernel"],
        "quantization_provenance": quant_prov,
        "metrics": metrics,
        "arg_em": arg_em,
        "arg_em_display": "N/A" if arg_em is None else f"{arg_em:.2f}%",
        "mean_stage2_tokens": n_gen_mean,
        "calibration": cal_report,
        "permutation": perm_report,
        "latency": latency_report,
        "per_sample_e2e_ok": [int(f["e2e_ok"]) for f in sample_flags],
        "per_sample_non_esc_ok": [f["non_esc_ok"] for f in sample_flags],
        "per_sample_id_ok": [int(f["id_ok"]) for f in sample_flags],
        "per_sample_arg_ok": [f["arg_ok"] for f in sample_flags],
    }
    if official_bfcl_parity is not None:
        entry["official_bfcl_eval_parity"] = official_bfcl_parity
    return entry


def run_experiment(
    config: ExperimentConfig,
    *,
    model: Optional[nn.Module] = None,
    tokenizer: Optional[Any] = None,
    out_path: Optional[Path | str] = None,
    device: Optional[torch.device | str] = None,
    run_training: bool = True,
) -> Dict[str, Any]:
    """Execute training (Stage 3A->3B->3C) and unified 3-paradigm evaluation, returning canonical JSON dict."""
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(config.model_name_or_path)

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_benchmark_splits(config.benchmark, config.dataset)
    train_samples = splits["train"]
    valid_samples = splits["valid"]
    test_samples = splits["test"]

    # Mandatory split-leakage audit across train/valid vs test (and train vs valid)
    if config.benchmark == "bfcl_official":
        leakage_report = audit_bfcl_schema_leakage(train_samples, valid_samples, test_samples)
    else:
        leak_tv_test = (
            audit_split_leakage(train_samples, test_samples, valid_samples=valid_samples)
            if (train_samples or valid_samples) and test_samples
            else {"passed": True, "counts": {"eval_samples": len(test_samples)}, "checks": {}}
        )
        leak_tr_val = (
            audit_split_leakage(train_samples, valid_samples)
            if train_samples and valid_samples
            else {"passed": True, "counts": {}, "checks": {}}
        )
        leakage_report = {
            "passed": bool(leak_tv_test.get("passed", False) and leak_tr_val.get("passed", False)),
            "train_valid_vs_test": leak_tv_test,
            "train_vs_valid": leak_tr_val,
        }

    if config.benchmark == "bfcl_official":
        num_routes = len(BFCL_ROUTE_LABELS)
        num_actions = len(BFCL_ACTION_LABELS)
    elif config.benchmark == "bfcl_mcp":
        num_routes = len(MCP_ROUTE_LABELS)
        num_actions = len(MCP_ACTION_LABELS)
    else:
        num_routes = len(GUI_ROUTE_LABELS)
        num_actions = len(GUI_ACTION_LABELS)

    encoder = PSDTrainer.build_encoder(config.train, tokenizer)
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    trainer = PSDTrainer(config.train, encoder, pad_id=pad_id, device=dev)

    need_stage1 = any(p in ("pointer_only", "psd") for p in config.paradigms)
    need_qat = ("psd" in config.paradigms) and ("qat_w4a16" in config.precision_variants)

    training_summary: Dict[str, Any] = {}
    fused_model: nn.Module = copy.deepcopy(model).to(dev)
    fused_model.eval()
    fused_heads: Optional[DualExternalHeads] = None
    qat_model: Optional[nn.Module] = None
    qat_heads: Optional[DualExternalHeads] = None

    if need_stage1:
        hidden_size = int(getattr(getattr(model, "config", None), "hidden_size"))
        if run_training and train_samples and valid_samples:
            if need_qat:
                pipe_res = trainer.fit_full_pipeline(
                    copy.deepcopy(model),
                    heads=None,
                    train_samples=train_samples,
                    valid_samples=valid_samples,
                    num_routes=num_routes,
                    num_actions=num_actions,
                )
                fused_model = pipe_res.fused_model
                fused_heads = pipe_res.fused_heads
                qat_model = pipe_res.qat_model
                qat_heads = pipe_res.qat_heads
                training_summary = pipe_res.metrics
            else:
                heads = trainer.build_heads(hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions)
                peft_model = trainer.attach_single_lora(copy.deepcopy(model)).to(dev)
                heads = heads.to(dev)
                s3a = trainer.run_stage_3a(peft_model, heads, train_samples, valid_samples)
                t3a_m, t3a_h = trainer._clone_frozen_teacher(peft_model, heads)
                s3b = trainer.run_stage_3b(peft_model, heads, t3a_m, t3a_h, train_samples, valid_samples)
                del t3a_m, t3a_h
                fused_model = peft_model.merge_and_unload()
                fused_heads = heads
                training_summary = {"stage_3a": s3a, "stage_3b": s3b}
        else:
            fused_heads = trainer.build_heads(
                hidden_size=hidden_size, num_routes=num_routes, num_actions=num_actions
            ).to(dev)
            qat_model = fused_model
            qat_heads = fused_heads

    paradigm_results: Dict[str, Any] = {}

    # 1. Autoregressive + GBNF/Trie baseline (compute-matched LoRA + PTQ + fair full-param QAT by default)
    if "ar_gbnf" in config.paradigms:
        if run_training and (not config.eval.zero_shot_ar) and train_samples and valid_samples:
            ar_model, ar_lora_stats = train_ar_gbnf_lora(
                model,
                tokenizer,
                train_samples,
                valid_samples,
                benchmark=config.benchmark,
                train_cfg=config.train,
                device=dev,
            )
            training_summary["ar_lora"] = ar_lora_stats
            ar_eval_mode = "lora_finetuned_constrained"
        else:
            ar_model = copy.deepcopy(model).to(dev)
            ar_model.eval()
            ar_eval_mode = "zero_shot_constrained"

        ar_pred = ARConstrainedBaseline(
            ar_model,
            tokenizer,
            benchmark=config.benchmark,
            constrain_mode="gbnf_trie",
            max_id_steps=config.eval.max_ar_id_steps,
            max_arg_steps=config.eval.max_stage2_steps,
            max_calls=config.eval.max_ar_calls,
            device=dev,
        )
        ar_entry = evaluate_predictor_suite(
            config.benchmark,
            ar_pred,
            test_samples,
            config.eval,
            precision="bf16",
        )
        ar_entry["eval_mode"] = ar_eval_mode
        paradigm_results["ar_gbnf"] = ar_entry

        ar_model_cpu = copy.deepcopy(ar_model).to("cpu")
        if "ptq_w4a16" in config.precision_variants:
            ar_ptq_model = prepare_w4a16_eval_model(
                ar_model_cpu,
                bits=config.train.quant_bits,
                group_size=config.train.quant_group_size,
                quantize_embed=config.train.quantize_embed,
                device=dev,
            )
            ar_ptq_pred = ARConstrainedBaseline(
                ar_ptq_model,
                tokenizer,
                benchmark=config.benchmark,
                constrain_mode="gbnf_trie",
                max_id_steps=config.eval.max_ar_id_steps,
                max_arg_steps=config.eval.max_stage2_steps,
                max_calls=config.eval.max_ar_calls,
                device=dev,
            )
            ar_ptq_entry = evaluate_predictor_suite(
                config.benchmark,
                ar_ptq_pred,
                test_samples,
                config.eval,
                precision="ptq_w4a16",
            )
            ar_ptq_entry["eval_mode"] = ar_eval_mode
            paradigm_results["ar_gbnf_ptq_w4a16"] = ar_ptq_entry

        if "qat_w4a16" in config.precision_variants:
            if run_training and (not config.eval.zero_shot_ar) and train_samples and valid_samples:
                ar_qat_trained, ar_qat_stats = train_ar_gbnf_qat_w4a16(
                    ar_model_cpu,
                    tokenizer,
                    train_samples,
                    valid_samples,
                    benchmark=config.benchmark,
                    train_cfg=config.train,
                    device=dev,
                    qat_mode="auto",
                )
                training_summary["ar_qat"] = ar_qat_stats
                ar_qat_base = ar_qat_trained.to("cpu")
                ar_qat_eval_mode = "full_param_self_opd_qat_constrained"
            else:
                ar_qat_base = ar_model_cpu
                ar_qat_eval_mode = ar_eval_mode
            ar_qat_model = prepare_w4a16_eval_model(
                ar_qat_base,
                bits=config.train.quant_bits,
                group_size=config.train.quant_group_size,
                quantize_embed=config.train.quantize_embed,
                device=dev,
            )
            ar_qat_pred = ARConstrainedBaseline(
                ar_qat_model,
                tokenizer,
                benchmark=config.benchmark,
                constrain_mode="gbnf_trie",
                max_id_steps=config.eval.max_ar_id_steps,
                max_arg_steps=config.eval.max_stage2_steps,
                max_calls=config.eval.max_ar_calls,
                device=dev,
            )
            ar_qat_entry = evaluate_predictor_suite(
                config.benchmark,
                ar_qat_pred,
                test_samples,
                config.eval,
                precision="qat_w4a16",
            )
            ar_qat_entry["eval_mode"] = ar_qat_eval_mode
            attach_qat_selection_provenance(ar_qat_entry, training_summary.get("ar_qat"))
            paradigm_results["ar_gbnf_qat_w4a16"] = ar_qat_entry

    # 2. Pure Stage-1 Pointer/Decision baseline (Kev / GUI-JEV-style)
    if "pointer_only" in config.paradigms:
        assert fused_heads is not None
        ptr_pred = PointerOnlyBaseline(
            fused_model,
            fused_heads,
            encoder,
            benchmark=config.benchmark,
            device=dev,
        )
        ptr_pred.fit_calibration_and_policy(
            valid_samples,
            fit_calibration=config.eval.fit_calibration,
            fit_policy=config.eval.fit_policy,
            tau=config.eval.tau,
        )
        paradigm_results["pointer_only"] = evaluate_predictor_suite(
            config.benchmark,
            ptr_pred,
            test_samples,
            config.eval,
            precision="bf16",
        )

    # 3. Full Two-Stage PSD (BF16 / W4A16 PTQ / W4A16 Self-OPD QAT)
    if "psd" in config.paradigms:
        assert fused_heads is not None
        for prec in config.precision_variants:
            if prec == "bf16":
                eval_model = fused_model
                eval_heads = fused_heads
            elif prec == "ptq_w4a16":
                eval_model = prepare_w4a16_eval_model(
                    fused_model,
                    bits=config.train.quant_bits,
                    group_size=config.train.quant_group_size,
                    quantize_embed=config.train.quantize_embed,
                    device=dev,
                )
                eval_heads = fused_heads
            else:
                assert qat_model is not None and qat_heads is not None
                eval_model = prepare_w4a16_eval_model(
                    qat_model,
                    bits=config.train.quant_bits,
                    group_size=config.train.quant_group_size,
                    quantize_embed=config.train.quantize_embed,
                    device=dev,
                )
                eval_heads = qat_heads

            psd_pred = PSDPredictor(
                eval_model,
                eval_heads,
                encoder,
                tokenizer,
                benchmark=config.benchmark,
                precision=prec,
                max_stage2_steps=config.eval.max_stage2_steps,
                device=dev,
                bfcl_syntax_mode=config.dataset.bfcl_syntax_mode,
            )
            psd_pred.fit_calibration_and_policy(
                valid_samples,
                fit_calibration=config.eval.fit_calibration,
                fit_policy=config.eval.fit_policy,
                tau=config.eval.tau,
            )
            psd_entry = evaluate_predictor_suite(
                config.benchmark,
                psd_pred,
                test_samples,
                config.eval,
                precision=prec,
            )
            if prec == "qat_w4a16":
                attach_qat_selection_provenance(psd_entry, training_summary.get("stage_3c"))
            paradigm_results[f"psd_{prec}"] = psd_entry

    summary: Dict[str, Any] = {
        "schema_version": RESULTS_SCHEMA_VERSION,
        "experiment_name": config.experiment_name,
        "benchmark": config.benchmark,
        "model_name_or_path": config.model_name_or_path,
        "scale_tag": config.scale_tag,
        "ablation_axis": config.ablation_axis,
        "split_counts": {
            "train": len(train_samples),
            "valid": len(valid_samples),
            "test": len(test_samples),
        },
        "config": config.to_dict(),
        "leakage_audit": leakage_report,
        "training_summary": training_summary,
        "paradigms": paradigm_results,
    }
    if config.benchmark == "bfcl_official":
        summary["quantization_drop"] = {
            "psd": compute_bfcl_quantization_drop(
                paradigm_results.get("psd_bf16"),
                paradigm_results.get("psd_ptq_w4a16"),
                paradigm_results.get("psd_qat_w4a16"),
            ),
            "ar_gbnf": compute_bfcl_quantization_drop(
                paradigm_results.get("ar_gbnf"),
                paradigm_results.get("ar_gbnf_ptq_w4a16"),
                paradigm_results.get("ar_gbnf_qat_w4a16"),
            ),
        }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Unified 3-paradigm PSD benchmark runner (BFCL/MCP & GUI Control)."
    )
    ap.add_argument("--config", type=Path, required=True, help="Path to experiment or ablation YAML config.")
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate YAML schema against PSDTrainConfig + runner dataclasses and exit (zero GPU).",
    )
    ap.add_argument("--variant", default=None, help="Run a single named variant from an ablation suite YAML.")
    ap.add_argument("--device", default="cpu", help="PyTorch device (e.g., cpu, cuda, mps).")
    ap.add_argument("--skip-training", action="store_true", help="Skip 3A/3B/3C training and run eval only.")
    ap.add_argument("--out", type=Path, default=None, help="Output path for canonical results_summary.json.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    loaded = load_config_yaml(args.config)
    if args.validate_only:
        if isinstance(loaded, AblationSuiteConfig):
            resolved = loaded.resolve_variants()
            print(
                f"[VALID] AblationSuiteConfig {loaded.suite_name!r} (axis={loaded.ablation_axis}, "
                f"{len(resolved)} variants validated against PSDTrainConfig)"
            )
        else:
            print(
                f"[VALID] ExperimentConfig {loaded.experiment_name!r} "
                f"(benchmark={loaded.benchmark}, scale={loaded.scale_tag}, paradigms={list(loaded.paradigms)})"
            )
        return 0

    if isinstance(loaded, AblationSuiteConfig):
        variants = loaded.resolve_variants()
        if args.variant:
            variants = [v for v in variants if v.experiment_name.endswith(f"__{args.variant}")]
            if not variants:
                raise SystemExit(f"Variant {args.variant!r} not found in {args.config}")
        all_out: List[Dict[str, Any]] = []
        for cfg in variants:
            res = run_experiment(cfg, device=args.device, run_training=not args.skip_training)
            all_out.append(res)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"suite": loaded.suite_name, "runs": all_out}, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Completed ablation suite {loaded.suite_name!r} ({len(all_out)} run(s))")
        return 0

    summary = run_experiment(
        loaded,
        out_path=args.out,
        device=args.device,
        run_training=not args.skip_training,
    )
    print(
        f"[OK] Completed {summary['experiment_name']!r} "
        f"(benchmark={summary['benchmark']}, leakage_passed={summary['leakage_audit']['passed']}, "
        f"paradigms={list(summary['paradigms'].keys())})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
