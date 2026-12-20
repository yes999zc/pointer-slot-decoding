"""Domain-agnostic zero-leakage split auditor for Pointer-Slot Decoding (PSD).

Audits train/valid vs evaluation splits for:
  1. Disjoint candidate ``item_id`` sets (zero candidate ID leakage).
  2. Disjoint catalog signatures (frozenset of ``item_id``s per sample).
  3. Disjoint exact and normalized queries.
  4. Substring containment and character n-gram Jaccard near-duplicate queries.
  5. Disjoint query/task template IDs (from ``sample.metadata[template_key]``).

Outputs a structured JSON-serializable audit report.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ptrslot.core.schema import CatalogSample

_PUNCT_SPACE_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CONTEXT_LEAK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("bfcl_category", re.compile(r"bfcl_category", re.IGNORECASE)),
    ("bfcl_subset_label", re.compile(r"\b(?:live_irrelevance|parallel_multiple|live_multiple|live_parallel|irrelevance)\b", re.IGNORECASE)),
    ("split_env_leak", re.compile(r"\benvironment=(?:train|valid|test)_|\b(?:train|valid|test)_mcp_gateway\b", re.IGNORECASE)),
    ("oracle_kv_label", re.compile(r"\b(?:category|subset|split|route_idx|action_idx|target_slots|gold_calls|is_counterfactual)\s*=", re.IGNORECASE)),
)


def normalize_query_text(text: str) -> str:
    """Lowercase and strip punctuation/whitespace for robust duplicate detection."""
    return _PUNCT_SPACE_RE.sub("", str(text).strip().lower())


def char_ngrams(text: str, n: int = 5) -> Set[str]:
    if len(text) < n:
        return {text} if text else set()
    return {text[i : i + n] for i in range(len(text) - n + 1)}


def audit_split_leakage(
    train_samples: Sequence[CatalogSample],
    eval_samples: Sequence[CatalogSample],
    *,
    valid_samples: Optional[Sequence[CatalogSample]] = None,
    template_key: str = "template_id",
    jaccard_threshold: float = 0.80,
    ngram_size: int = 5,
    min_substring_len: int = 5,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Audit ``(train + valid)`` against ``eval`` for candidate, catalog, query, and template leakage."""
    tv_samples: List[Tuple[str, CatalogSample]] = [("train", s) for s in train_samples]
    if valid_samples:
        tv_samples.extend(("valid", s) for s in valid_samples)

    tv_item_ids: Set[str] = {c.item_id for _, s in tv_samples for c in s.candidates}
    eval_item_ids: Set[str] = {c.item_id for s in eval_samples for c in s.candidates}
    item_overlap = sorted(tv_item_ids & eval_item_ids)

    tv_catalog_sigs: Set[frozenset[str]] = {
        frozenset(c.item_id for c in s.candidates) for _, s in tv_samples if s.candidates
    }
    eval_catalog_sigs: Set[frozenset[str]] = {
        frozenset(c.item_id for c in s.candidates) for s in eval_samples if s.candidates
    }
    catalog_overlap_count = len(tv_catalog_sigs & eval_catalog_sigs)

    tv_templates: Set[str] = {
        str(s.metadata[template_key])
        for _, s in tv_samples
        if template_key in s.metadata and s.metadata[template_key] is not None
    }
    eval_templates: Set[str] = {
        str(s.metadata[template_key])
        for s in eval_samples
        if template_key in s.metadata and s.metadata[template_key] is not None
    }
    template_overlap = sorted(tv_templates & eval_templates)

    # Audit sample.context for split/category/oracle metadata leaks across ALL splits (P0-1 / P1-6 / P2-12)
    context_leaks: List[Dict[str, str]] = []
    for sp_lbl, s in [*tv_samples, *[("eval", es) for es in eval_samples]]:
        if not s.context:
            continue
        for rule, pat in _CONTEXT_LEAK_PATTERNS:
            m = pat.search(s.context)
            if m:
                context_leaks.append({"split": sp_lbl, "sample_id": s.sample_id, "rule": rule, "match": m.group(0)})
                break

    # Audit train vs valid overlap when valid_samples is supplied (P2-12 OOF independence check)
    tr_vs_va_item_overlap: List[str] = []
    tr_vs_va_template_overlap: List[str] = []
    tr_vs_va_query_overlap: List[Dict[str, str]] = []
    if valid_samples:
        tr_ids = {c.item_id for s in train_samples for c in s.candidates}
        va_ids = {c.item_id for s in valid_samples for c in s.candidates}
        tr_vs_va_item_overlap = sorted(tr_ids & va_ids)

        tr_tpl = {
            str(s.metadata[template_key])
            for s in train_samples
            if template_key in s.metadata and s.metadata[template_key] is not None
        }
        va_tpl = {
            str(s.metadata[template_key])
            for s in valid_samples
            if template_key in s.metadata and s.metadata[template_key] is not None
        }
        tr_vs_va_template_overlap = sorted(tr_tpl & va_tpl)

        va_norm = {normalize_query_text(s.query): s.sample_id for s in valid_samples if normalize_query_text(s.query)}
        for s in train_samples:
            nq_tr = normalize_query_text(s.query)
            if nq_tr and nq_tr in va_norm:
                tr_vs_va_query_overlap.append({"train_sample_id": s.sample_id, "valid_sample_id": va_norm[nq_tr]})

    # Query exact, normalized, substring, and n-gram Jaccard checks
    sub_ngram = max(1, min(int(ngram_size), int(min_substring_len)))
    eval_exact: Set[str] = {s.query.strip() for s in eval_samples if s.query.strip()}
    eval_norm_map: Dict[str, str] = {}
    eval_gram_index: Dict[str, List[int]] = {}
    eval_sub_index: Dict[str, List[int]] = {}
    eval_gram_entries: List[Tuple[str, str, Set[str]]] = []

    for s in eval_samples:
        nq = normalize_query_text(s.query)
        if not nq:
            continue
        if nq not in eval_norm_map:
            eval_norm_map[nq] = s.sample_id
            gs = char_ngrams(nq, n=ngram_size)
            idx = len(eval_gram_entries)
            eval_gram_entries.append((s.sample_id, nq, gs))
            for g in gs:
                eval_gram_index.setdefault(g, []).append(idx)
            if sub_ngram != ngram_size:
                for sg in char_ngrams(nq, n=sub_ngram):
                    eval_sub_index.setdefault(sg, []).append(idx)

    exact_hits: List[Dict[str, str]] = []
    norm_hits: List[Dict[str, str]] = []
    substring_hits: List[Dict[str, str]] = []
    jaccard_hits: List[Dict[str, Any]] = []

    for split_name, s in tv_samples:
        raw_q = s.query.strip()
        if raw_q in eval_exact:
            exact_hits.append({"split": split_name, "sample_id": s.sample_id})
        nq = normalize_query_text(raw_q)
        if not nq:
            continue
        if nq in eval_norm_map:
            norm_hits.append({"split": split_name, "sample_id": s.sample_id, "eval_sample_id": eval_norm_map[nq]})
            continue

        gs = char_ngrams(nq, n=ngram_size)
        cand_counts: Dict[int, int] = {}
        for g in gs:
            for idx in eval_gram_index.get(g, ()):
                cand_counts[idx] = cand_counts.get(idx, 0) + 1

        sub_cand_idxs: Set[int] = set(cand_counts.keys())
        if sub_ngram != ngram_size:
            for sg in char_ngrams(nq, n=sub_ngram):
                sub_cand_idxs.update(eval_sub_index.get(sg, ()))

        best_j = 0.0
        best_eval_id = ""
        sub_matched_eval_id: Optional[str] = None
        for idx in sub_cand_idxs:
            e_id, e_nq, _e_gs = eval_gram_entries[idx]
            if (
                len(e_nq) >= min_substring_len
                and len(nq) >= min_substring_len
                and (e_nq in nq or nq in e_nq)
            ):
                sub_matched_eval_id = e_id
                break
        for idx, inter in cand_counts.items():
            e_id, _e_nq, e_gs = eval_gram_entries[idx]
            union = len(gs) + len(e_gs) - inter
            if union > 0:
                j = inter / union
                if j >= jaccard_threshold and j > best_j:
                    best_j = j
                    best_eval_id = e_id

        if sub_matched_eval_id is not None:
            substring_hits.append(
                {"split": split_name, "sample_id": s.sample_id, "eval_sample_id": sub_matched_eval_id}
            )
        if best_j >= jaccard_threshold:
            jaccard_hits.append(
                {
                    "split": split_name,
                    "sample_id": s.sample_id,
                    "eval_sample_id": best_eval_id,
                    "jaccard": round(best_j, 4),
                }
            )

    checks = {
        "item_id_overlap_count": len(item_overlap),
        "catalog_signature_overlap_count": catalog_overlap_count,
        "template_id_overlap_count": len(template_overlap),
        "exact_query_overlap_count": len(exact_hits),
        "normalized_query_overlap_count": len(norm_hits),
        "substring_query_overlap_count": len(substring_hits),
        "near_duplicate_query_overlap_count": len(jaccard_hits),
        "context_oracle_leak_count": len(context_leaks),
        "train_vs_valid_item_overlap_count": len(tr_vs_va_item_overlap),
        "train_vs_valid_template_overlap_count": len(tr_vs_va_template_overlap),
        "train_vs_valid_query_overlap_count": len(tr_vs_va_query_overlap),
    }
    passed = all(v == 0 for v in checks.values())

    report: Dict[str, Any] = {
        "passed": passed,
        "counts": {
            "train_samples": len(train_samples),
            "valid_samples": len(valid_samples) if valid_samples else 0,
            "eval_samples": len(eval_samples),
            "train_valid_unique_items": len(tv_item_ids),
            "eval_unique_items": len(eval_item_ids),
        },
        "thresholds": {
            "jaccard_threshold": float(jaccard_threshold),
            "ngram_size": int(ngram_size),
            "min_substring_len": int(min_substring_len),
        },
        "checks": checks,
        "violations_preview": {
            "item_ids": item_overlap[:20],
            "template_ids": template_overlap[:20],
            "exact_queries": exact_hits[:20],
            "normalized_queries": norm_hits[:20],
            "substring_queries": substring_hits[:20],
            "near_duplicate_queries": jaccard_hits[:20],
            "context_leaks": context_leaks[:20],
            "train_vs_valid_items": tr_vs_va_item_overlap[:20],
            "train_vs_valid_templates": tr_vs_va_template_overlap[:20],
            "train_vs_valid_queries": tr_vs_va_query_overlap[:20],
        },
    }

    if out_json is not None:
        out_json = Path(out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return report
