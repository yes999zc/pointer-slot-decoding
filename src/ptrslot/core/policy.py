"""Domain-agnostic calibrated pointer slot selection policy (valid-only fitting).

Generalizes the multi-slot selection policy from the reference edge runtime to arbitrary
candidate catalogs using ``Candidate.group_id`` and generic action names:
  - ``action_tau_offset``: per-action additive threshold margin over base ``tau``.
  - ``count_tau_deltas``: additive margin buckets ``[[min_candidates, delta], ...]``
    to curb over-selection on larger catalogs.
  - ``probability_gap``: drops candidates whose probability falls more than ``gap``
    below the top selected candidate probability.
  - ``protect_distinct_groups``: applies ``probability_gap`` independently within
    each ``group_id`` so multi-group selections are never trimmed across groups.
  - ``max_slots``: hard per-action cap on selected candidate slots.
  - ``fill_floor``: optional fallback floor to select the single top candidate if
    nothing passed threshold yet ``max_p >= fill_floor``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


class PointerSelectionPolicy:
    """Additive margin and group-aware gap-gating policy for multi-label pointer selection."""

    def __init__(
        self,
        action_tau_offset: Optional[Dict[str, float]] = None,
        count_tau_deltas: Optional[Sequence[Sequence[float]]] = None,
        probability_gap: float = 0.0,
        max_slots: Optional[Dict[str, int]] = None,
        fill_floor: float = 0.0,
        protect_distinct_groups: bool = True,
    ) -> None:
        self.action_tau_offset = {str(k): float(v) for k, v in (action_tau_offset or {}).items()}
        self.count_tau_deltas = [[int(b[0]), float(b[1])] for b in (count_tau_deltas or [])]
        self.probability_gap = float(probability_gap)
        self.max_slots = {str(k): int(v) for k, v in (max_slots or {}).items()}
        self.fill_floor = float(fill_floor)
        self.protect_distinct_groups = bool(protect_distinct_groups)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_tau_offset": dict(self.action_tau_offset),
            "count_tau_deltas": [list(x) for x in self.count_tau_deltas],
            "probability_gap": self.probability_gap,
            "max_slots": dict(self.max_slots),
            "fill_floor": self.fill_floor,
            "protect_distinct_groups": self.protect_distinct_groups,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PointerSelectionPolicy":
        # Accept both canonical keys and legacy reference edge runtime keys
        offsets = d.get("action_tau_offset")
        if offsets is None:
            offsets = d.get("tool_tau_offset") or {}
        protect = d.get("protect_distinct_groups")
        if protect is None:
            protect = d.get("protect_distinct_room_groups", True)
        return cls(
            action_tau_offset=offsets,
            count_tau_deltas=d.get("count_tau_deltas") or [],
            probability_gap=float(d.get("probability_gap", 0.0)),
            max_slots=d.get("max_slots") or {},
            fill_floor=float(d.get("fill_floor", 0.0)),
            protect_distinct_groups=bool(protect),
        )

    def save_json(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> Optional["PointerSelectionPolicy"]:
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            return None
        return cls.from_dict(d)

    def threshold_for(self, base_tau: float, action: str = "", n_real_slots: int = 0) -> float:
        eff = float(base_tau) + float(self.action_tau_offset.get(str(action), 0.0))
        for min_slots, delta in self.count_tau_deltas:
            if n_real_slots >= min_slots:
                eff += delta
        return eff


def select_pointer_slots(
    real_probs: Any,
    *,
    tau: float,
    action: str = "",
    policy: Optional[PointerSelectionPolicy] = None,
    indices: Optional[Sequence[int]] = None,
    slot_groups: Optional[Sequence[Optional[str]]] = None,
) -> List[int]:
    """Select candidate slot indices from real-candidate probabilities (NONE already stripped).

    When ``policy=None``, reduces exactly to ``sorted(i for i in cand if p[i] >= tau)``.
    When ``slot_groups`` is provided and ``policy.protect_distinct_groups=True``,
    probability-gap gating operates independently per group.
    """
    probs = np.asarray(real_probs, dtype=np.float64).reshape(-1)
    cand = list(range(len(probs))) if indices is None else [int(i) for i in indices]
    if not cand:
        return []
    if policy is None:
        return sorted(i for i in cand if float(probs[i]) >= float(tau))

    eff_tau = policy.threshold_for(float(tau), action=action, n_real_slots=len(probs))
    sel = [i for i in cand if float(probs[i]) >= eff_tau]

    if policy.probability_gap > 0.0 and sel:
        if (
            policy.protect_distinct_groups
            and slot_groups is not None
            and len(slot_groups) >= len(probs)
        ):
            by_group: Dict[str, List[int]] = {}
            for i in sel:
                grp = str(slot_groups[i]) if slot_groups[i] is not None else f"__ungrouped_{i}"
                by_group.setdefault(grp, []).append(i)
            kept: List[int] = []
            for idxs in by_group.values():
                top = max(float(probs[i]) for i in idxs)
                kept.extend(i for i in idxs if float(probs[i]) >= top - policy.probability_gap)
            sel = sorted(kept)
        else:
            top = max(float(probs[i]) for i in sel)
            sel = [i for i in sel if float(probs[i]) >= top - policy.probability_gap]

    cap = policy.max_slots.get(str(action))
    if cap is not None and len(sel) > cap:
        sel = sorted(sorted(sel, key=lambda i: (-float(probs[i]), i))[:cap])

    if not sel and policy.fill_floor > 0.0:
        best = max(cand, key=lambda i: (float(probs[i]), -i))
        if float(probs[best]) >= policy.fill_floor:
            sel = [best]

    return sorted(sel)


def fit_pointer_selection_policy(
    records: Sequence[Dict[str, Any]],
    *,
    base_tau: float = 0.5,
    gap_grid: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20),
    count_buckets: Tuple[int, ...] = (30, 45, 55),
    count_delta_grid: Tuple[float, ...] = (0.0, 0.02, 0.04, 0.06),
    action_offset_grid: Tuple[float, ...] = (-0.05, -0.02, 0.0, 0.02, 0.05),
    fill_floor_grid: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30),
    max_slots: Optional[Dict[str, int]] = None,
    protect_distinct_groups: bool = True,
    min_bucket_count: int = 10,
    min_action_count: int = 15,
) -> Dict[str, Any]:
    """Fit a ``PointerSelectionPolicy`` strictly on validation-split records (never test data).

    Each record dict should provide:
      - ``real_probs``: 1D sequence of probabilities for real candidates (NONE stripped)
      - ``target_slots``: iterable of gold 0-based slot indices
      - ``action`` (or legacy ``tool``): action/tool identifier string
      - ``slot_groups`` (optional): group_id per real candidate
    """
    if not records:
        return {
            "base_tau": round(float(base_tau), 3),
            "valid_records": 0,
            "valid_slot_exact_pct_before": 0.0,
            "valid_slot_exact_pct_after": 0.0,
            "policy": PointerSelectionPolicy(
                max_slots=max_slots, protect_distinct_groups=protect_distinct_groups
            ).to_dict(),
        }

    norm_records: List[Dict[str, Any]] = []
    for rec in records:
        probs = np.asarray(rec["real_probs"], dtype=np.float64).reshape(-1)
        groups = rec.get("slot_groups")
        act = rec.get("action") if "action" in rec else rec.get("tool", "")
        norm_records.append(
            {
                "probs": probs,
                "target": {int(x) for x in (rec.get("target_slots") or [])},
                "action": str(act),
                "slot_groups": list(groups) if groups is not None else None,
            }
        )

    def _score(pol: PointerSelectionPolicy) -> Tuple[int, int]:
        exact = 0
        slot_errors = 0
        for rec in norm_records:
            got = set(
                select_pointer_slots(
                    rec["probs"],
                    tau=base_tau,
                    action=rec["action"],
                    policy=pol,
                    slot_groups=rec["slot_groups"],
                )
            )
            tgt = rec["target"]
            if got == tgt:
                exact += 1
            slot_errors += len(got ^ tgt)
        return exact, -slot_errors

    resolved_max_slots = dict(max_slots or {})
    best_pol = PointerSelectionPolicy(
        max_slots=resolved_max_slots,
        protect_distinct_groups=protect_distinct_groups,
    )
    base_exact, _ = _score(PointerSelectionPolicy(protect_distinct_groups=protect_distinct_groups))
    best_score = _score(best_pol)

    # 1. Probability-gap gating
    for gap in gap_grid:
        pol = PointerSelectionPolicy(
            max_slots=resolved_max_slots,
            probability_gap=gap,
            protect_distinct_groups=protect_distinct_groups,
        )
        sc = _score(pol)
        if sc > best_score or (sc == best_score and gap < best_pol.probability_gap):
            best_score, best_pol = sc, pol

    # 2. Catalog-size additive threshold margins
    for bucket in count_buckets:
        n_bucket = sum(1 for r in norm_records if len(r["probs"]) >= bucket)
        if n_bucket < min_bucket_count:
            continue
        cur = best_pol.to_dict()
        base_deltas = [list(x) for x in cur["count_tau_deltas"]]
        for delta in count_delta_grid:
            if abs(delta) < 1e-12:
                continue
            trial = PointerSelectionPolicy(
                action_tau_offset=cur["action_tau_offset"],
                count_tau_deltas=[*base_deltas, [bucket, delta]],
                probability_gap=cur["probability_gap"],
                max_slots=resolved_max_slots,
                fill_floor=cur["fill_floor"],
                protect_distinct_groups=protect_distinct_groups,
            )
            sc = _score(trial)
            if sc > best_score:
                best_score, best_pol = sc, trial

    # 3. Per-action threshold offsets
    action_counts: Dict[str, int] = {}
    for rec in norm_records:
        action_counts[rec["action"]] = action_counts.get(rec["action"], 0) + 1

    for act_name, cnt in sorted(action_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if cnt < min_action_count:
            continue
        cur = best_pol.to_dict()
        for delta in action_offset_grid:
            if abs(delta) < 1e-12:
                continue
            offs = dict(cur["action_tau_offset"])
            offs[act_name] = round(float(delta), 4)
            trial = PointerSelectionPolicy(
                action_tau_offset=offs,
                count_tau_deltas=cur["count_tau_deltas"],
                probability_gap=cur["probability_gap"],
                max_slots=resolved_max_slots,
                fill_floor=cur["fill_floor"],
                protect_distinct_groups=protect_distinct_groups,
            )
            sc = _score(trial)
            if sc > best_score:
                best_score, best_pol = sc, trial
                cur = best_pol.to_dict()

    # 4. Top-1 fallback fill_floor (avoids illegal empty slot set when route == exec)
    cur = best_pol.to_dict()
    for ff in fill_floor_grid:
        trial = PointerSelectionPolicy(
            action_tau_offset=cur["action_tau_offset"],
            count_tau_deltas=cur["count_tau_deltas"],
            probability_gap=cur["probability_gap"],
            max_slots=resolved_max_slots,
            fill_floor=float(ff),
            protect_distinct_groups=protect_distinct_groups,
        )
        sc = _score(trial)
        if sc > best_score:
            best_score, best_pol = sc, trial
            cur = best_pol.to_dict()

    multi_total = multi_before = multi_after = 0
    for rec in norm_records:
        if len(rec["target"]) < 2:
            continue
        multi_total += 1
        b_got = set(select_pointer_slots(rec["probs"], tau=base_tau, action=rec["action"], policy=None))
        a_got = set(
            select_pointer_slots(
                rec["probs"],
                tau=base_tau,
                action=rec["action"],
                policy=best_pol,
                slot_groups=rec["slot_groups"],
            )
        )
        multi_before += int(b_got == rec["target"])
        multi_after += int(a_got == rec["target"])

    final_dict = best_pol.to_dict()
    diag: Dict[str, Any] = {
        "base_tau": round(float(base_tau), 3),
        "valid_records": len(norm_records),
        "valid_slot_exact_before": base_exact,
        "valid_slot_exact_pct_before": round(100.0 * base_exact / len(norm_records), 2),
        "valid_slot_exact_after": best_score[0],
        "valid_slot_exact_pct_after": round(100.0 * best_score[0] / len(norm_records), 2),
        "valid_multi_slot_records": multi_total,
        "valid_multi_slot_exact_before": multi_before,
        "valid_multi_slot_exact_after": multi_after,
        "valid_action_counts": action_counts,
        "policy": final_dict,
    }
    diag.update(final_dict)
    return diag
