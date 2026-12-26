"""3-seed catalog permutation invariance evaluator for Pointer-Slot Decoding (PSD).

Measures position bias by permuting each sample's candidate catalog under deterministic
seeds (default ``101, 202, 303``) and computing:
  - ``pairwise_flip_rate_pct``: mean over seeds of fraction of samples whose canonical
    prediction differs from the unpermuted baseline.
  - ``any_flip_rate_pct``: fraction of samples whose prediction flipped on at least one seed.
  - ``inter_seed_flip_rate_pct``: mean pairwise disagreement across all distinct seed pairs.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ptrslot.core.schema import Candidate, CatalogSample

DEFAULT_PERMUTATION_SEEDS: Tuple[int, ...] = (101, 202, 303)
_SLOT_TAG_RE = re.compile(r"#(\d{2,})")


def canonical_prediction_signature(prediction: Any) -> str:
    """Create a deterministic, order-invariant JSON signature for flip comparison."""
    if isinstance(prediction, set):
        return json.dumps(sorted(prediction), ensure_ascii=False, sort_keys=True)
    if isinstance(prediction, list) and all(isinstance(x, dict) for x in prediction):
        canon = sorted(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in prediction)
        return json.dumps(canon, ensure_ascii=False)
    return json.dumps(prediction, ensure_ascii=False, sort_keys=True)


def permute_sample_candidates(sample: CatalogSample, seed: int) -> CatalogSample:
    """Return a copy of ``sample`` with candidates shuffled deterministically under ``seed``."""
    order = list(range(len(sample.candidates)))
    random.Random(seed).shuffle(order)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(order)}
    new_cands = [
        Candidate(
            slot_id=new_i,
            item_id=sample.candidates[old_i].item_id,
            text=sample.candidates[old_i].text,
            group_id=sample.candidates[old_i].group_id,
            metadata=dict(sample.candidates[old_i].metadata),
        )
        for new_i, old_i in enumerate(order)
    ]
    new_targets = sorted(old_to_new[s] for s in sample.target_slots if s in old_to_new)
    if (
        sample.stage2_segments
        and sample.stage2_segments[0][1] is False
        and sample.stage2_segments[0][0].endswith("<s2>bfcl_json:[")
    ):
        remapped_s2 = list(sample.stage2_segments)
    else:
        remapped_s2 = [
            (
                text
                if flag
                else _SLOT_TAG_RE.sub(lambda m: f"#{old_to_new.get(int(m.group(1)), int(m.group(1))):02d}", text),
                flag,
            )
            for text, flag in sample.stage2_segments
        ]
    return CatalogSample(
        sample_id=sample.sample_id,
        candidates=new_cands,
        query=sample.query,
        context=sample.context,
        target_slots=new_targets,
        route_idx=sample.route_idx,
        action_idx=sample.action_idx,
        stage2_segments=remapped_s2,
        system_header=sample.system_header,
        is_counterfactual=sample.is_counterfactual,
        metadata=dict(sample.metadata),
    )


def evaluate_catalog_permutation(
    samples: Sequence[CatalogSample],
    predict_fn: Callable[[CatalogSample], Any],
    *,
    seeds: Sequence[int] = DEFAULT_PERMUTATION_SEEDS,
    score_fn: Optional[Callable[[CatalogSample, Any], bool]] = None,
    signature_fn: Callable[[Any], str] = canonical_prediction_signature,
    base_preds: Optional[Sequence[Any]] = None,
    predict_batch_fn: Optional[Callable[[Sequence[CatalogSample]], Sequence[Any]]] = None,
) -> Dict[str, Any]:
    """Run 3-seed (default ``101, 202, 303``) catalog permutation flip-rate evaluation."""
    n = len(samples)
    if n == 0:
        return {
            "n_cases": 0,
            "seeds": [int(s) for s in seeds],
            "pairwise_flip_rate_pct": 0.0,
            "any_flip_rate_pct": 0.0,
            "inter_seed_flip_rate_pct": 0.0,
            "seed_acc_pct": {},
        }

    base_sigs: List[str] = []
    base_ok = 0
    if base_preds is not None and len(base_preds) == n:
        unperm_preds = list(base_preds)
    elif predict_batch_fn is not None:
        unperm_preds = list(predict_batch_fn(samples))
    else:
        unperm_preds = [predict_fn(s) for s in samples]

    for s, pred in zip(samples, unperm_preds):
        base_sigs.append(signature_fn(pred))
        if score_fn is not None and score_fn(s, pred):
            base_ok += 1

    seed_sigs: Dict[int, List[str]] = {}
    seed_flip_rates: List[float] = []
    seed_acc_pct: Dict[str, float] = {}
    any_flipped = [False] * n

    for seed in seeds:
        s_int = int(seed)
        sigs: List[str] = []
        flips = 0
        ok_cnt = 0
        perm_samples = [permute_sample_candidates(sample, seed=s_int * 1000 + idx) for idx, sample in enumerate(samples)]
        if predict_batch_fn is not None:
            perm_preds = list(predict_batch_fn(perm_samples))
        else:
            perm_preds = [predict_fn(ps) for ps in perm_samples]
        for idx, (perm_sample, pred) in enumerate(zip(perm_samples, perm_preds)):
            sig = signature_fn(pred)
            sigs.append(sig)
            if sig != base_sigs[idx]:
                flips += 1
                any_flipped[idx] = True
            if score_fn is not None and score_fn(perm_sample, pred):
                ok_cnt += 1
        seed_sigs[s_int] = sigs
        seed_flip_rates.append(flips / n)
        if score_fn is not None:
            seed_acc_pct[str(s_int)] = round(100.0 * ok_cnt / n, 2)

    # Inter-seed pairwise disagreement across all distinct seed pairs
    seed_list = [int(s) for s in seeds]
    pair_rates: List[float] = []
    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            a, b = seed_sigs[seed_list[i]], seed_sigs[seed_list[j]]
            diff = sum(1 for x, y in zip(a, b) if x != y)
            pair_rates.append(diff / n)

    res: Dict[str, Any] = {
        "n_cases": n,
        "seeds": seed_list,
        "pairwise_flip_rate_pct": round(100.0 * float(np.mean(seed_flip_rates)), 2) if seed_flip_rates else 0.0,
        "any_flip_rate_pct": round(100.0 * sum(any_flipped) / n, 2),
        "inter_seed_flip_rate_pct": round(100.0 * float(np.mean(pair_rates)), 2) if pair_rates else 0.0,
    }
    if score_fn is not None:
        res["baseline_acc_pct"] = round(100.0 * base_ok / n, 2)
        res["seed_acc_pct"] = seed_acc_pct
    return res
