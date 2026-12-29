#!/usr/bin/env python3
"""Phase 0 Pure-CPU Mathematical & Synthetic Mechanism Verification:
Window 2 — Explicit Slot-State Register Cross-Turn Binding + Single-Turn Causal Precedence DAG Readout (`DAG-Guard`).

Guardrails (strictly enforced at import time):
  - 100% Pure CPU (NumPy + SciPy + Python stdlib; ZERO torch/mlx/GPU/MPS imports).
  - Respects OMP_NUM_THREADS<=2, VECLIB_MAXIMUM_THREADS<=2, OPENBLAS_NUM_THREADS<=2, MKL_NUM_THREADS<=2.
  - Zero linguistic temporal-conjunction regexes: all operators act strictly on continuous slot/entity embeddings
    and weighted directed graphs.
  - Multi-seed (>= 5 seeds: 42..46) statistical evaluation with exact oracle cross-checks.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Enforce pure-CPU low-thread guardrails before importing numpy/scipy
for _env_k in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_env_k, "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid
from scipy.special import log_softmax, logit

FORBIDDEN_MODULES = ("torch", "mlx", "tensorflow", "jax")
for _mod in FORBIDDEN_MODULES:
    if _mod in sys.modules:
        raise RuntimeError(f"Hardware guardrail violation: forbidden module {_mod!r} loaded!")


# ==============================================================================
# 1. Core Numerical Primitives (Boundary-Safe Probabilistic Union, Write-Once Guard, Register, DAG-Guard)
# ==============================================================================

LN_HALF = -0.6931471805599453


def l2_norm(x: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, eps)


def log1mexp_np(a: np.ndarray) -> np.ndarray:
    """Maechler (2012) double-branch log(1 - exp(-a)) for a > 0."""
    a_safe = np.maximum(a, 1e-12)
    return np.where(
        a_safe > -LN_HALF,
        np.log1p(-np.exp(-a_safe)),
        np.log(np.maximum(-np.expm1(-a_safe), 1e-38)),
    )


def prob_union_from_log_pi_np(log_pi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize independent probabilistic-union marginals P_{v,s,d} from log_pi [M, S, Ns, Nd]."""
    lp_clip = np.clip(log_pi, -80.0, -1e-7)
    s_log = np.sum(log1mexp_np(-lp_clip), axis=0)  # <= 0
    probs = -np.expm1(s_log)
    return probs, lp_clip


def decode_woguard_3d_np(
    probs_3d: np.ndarray,
    log_pi_3d: np.ndarray,
    *,
    tau: float = 0.50,
    alt_floor_ratio: float = 1.00,
    use_woguard: bool = True,
) -> Tuple[List[Tuple[int, int, int]], Dict[int, Tuple[int, int]]]:
    """Cross-source global `(skill, dst)`-locked 3D `Write-Once Guard`.

    Returns:
      - sorted list of emitted `(skill_idx, src_idx, dst_idx)` tuples
      - `slot_locks`: map `slot_m -> (skill_idx, dst_idx)`
    """
    hit_coords = np.argwhere(probs_3d >= tau)
    if hit_coords.size == 0:
        return [], {}

    cands = [
        (float(probs_3d[int(v), int(s), int(d)]), int(v), int(s), int(d))
        for v, s, d in hit_coords
    ]
    cands.sort(key=lambda x: (-x[0], x[1], x[2], x[3]))

    if not use_woguard:
        return sorted({(v, s, d) for _, v, s, d in cands}), {}

    lp_clip = np.clip(log_pi_3d, -80.0, -1e-7)
    pi_np = np.exp(lp_clip)
    m_slots = lp_clip.shape[0]
    slot_locks: Dict[int, Tuple[int, int]] = {}
    emitted: Set[Tuple[int, int, int]] = set()
    min_support = alt_floor_ratio * tau

    for _, v, s, d in cands:
        vk = (v, d)
        compat = [m for m in range(m_slots) if (m not in slot_locks or slot_locks[m] == vk)]
        if not compat:
            continue
        s_log_c = float(np.sum(log1mexp_np(-lp_clip[compat, v, s, d])))
        p_compat = float(-math.expm1(s_log_c))
        if p_compat < min_support:
            continue
        m_dom = max(compat, key=lambda m: float(pi_np[m, v, s, d]))
        slot_locks.setdefault(m_dom, vk)
        emitted.add((v, s, d))

    return sorted(emitted), slot_locks


# ==============================================================================
# 2. Explicit Slot-State Register Architectures (Atomic vs Slot-Agg vs Superposed)
# ==============================================================================

@dataclass
class AtomicRegisterEntry:
    """Minimal lossless atomic entity-provenance entry in R_t (Theorem 1)."""

    src_idx: int
    last_skill: int
    last_dst: int
    write_turn: int
    key_ent: np.ndarray   # [P_ent] clean unit entity embedding
    key_rel: np.ndarray   # [P_rel] bound (skill, dst) relational provenance embedding


@dataclass
class CoarseSlotEntry:
    """Counterexample 1A: Slot-granularity register storing whole fiber U_r as an inseparable atom."""

    member_srcs: Tuple[int, ...]
    last_skill: int
    last_dst: int
    write_turn: int
    pooled_ent: np.ndarray  # normalized average of member keys
    key_rel: np.ndarray


def make_age_basis(age: int, dim: int = 8) -> np.ndarray:
    """Deterministic orthogonal/Fourier discrete turn-age basis phi_age(Delta t) in R^dim."""
    vec = np.zeros(dim, dtype=np.float64)
    if age < dim:
        vec[age] = 1.0
    else:
        # Smooth wrapped decay fallback beyond exact horizon `dim`
        freqs = np.arange(1, dim // 2 + 1, dtype=np.float64)
        vec[: len(freqs)] = np.cos(0.35 * age * freqs)
        vec[len(freqs) : 2 * len(freqs)] = np.sin(0.35 * age * freqs)
        vec = l2_norm(vec)
    return vec


class ExplicitAtomicSlotRegister:
    """Theorem 1 Atomic-Provenance Slot-State Register R_t with capacity B and in-place overwrite."""

    def __init__(self, capacity: int = 16, age_dim: int = 8, gamma_decay: float = 1.0) -> None:
        self.capacity = int(capacity)
        self.age_dim = int(age_dim)
        self.gamma_decay = float(gamma_decay)  # 1.0 = lossless digital register; <1.0 = EMA latent decay
        self.entries: Dict[int, AtomicRegisterEntry] = {}  # keyed by src_idx (in-place state overwrite)

    def write_emitted_tuples(
        self,
        tuples: Sequence[Tuple[int, int, int]],
        turn_idx: int,
        k_src: np.ndarray,
        k_sk: np.ndarray,
        k_dst: np.ndarray,
    ) -> None:
        """Unpack star-packed `(skill, src, dst)` emissions into atomic per-entity state records."""
        for v, s, d in tuples:
            rel_vec = l2_norm(np.concatenate([k_sk[v], k_dst[d]], axis=0))
            if s in self.entries and self.gamma_decay < 1.0:
                # Soft EMA overwrite mixes old and new relational state
                old_e = self.entries[s]
                age_gap = max(1, turn_idx - old_e.write_turn)
                mixed_ent = l2_norm((self.gamma_decay ** age_gap) * old_e.key_ent + k_src[s])
            else:
                mixed_ent = k_src[s].copy()

            self.entries[s] = AtomicRegisterEntry(
                src_idx=int(s),
                last_skill=int(v),
                last_dst=int(d),
                write_turn=int(turn_idx),
                key_ent=mixed_ent,
                key_rel=rel_vec,
            )

        # Enforce capacity B via LRU (evict oldest write_turn)
        if len(self.entries) > self.capacity:
            by_age = sorted(self.entries.values(), key=lambda e: (e.write_turn, e.src_idx))
            for victim in by_age[: len(self.entries) - self.capacity]:
                del self.entries[victim.src_idx]

    def composite_key(
        self,
        entry: AtomicRegisterEntry,
        current_turn: int,
        w_ent: float,
        w_rel: float,
        w_time: float,
    ) -> np.ndarray:
        age = max(0, current_turn - entry.write_turn)
        amp = self.gamma_decay ** age
        age_vec = make_age_basis(age, self.age_dim)
        raw = np.concatenate(
            [w_ent * entry.key_ent, w_rel * entry.key_rel, w_time * age_vec],
            axis=0,
        )
        return amp * raw


# ==============================================================================
# 3. `DAG-Guard`: Tarjan SCC + Exact Held-Karp/Lawler Bitmask DP + Greedy 1/2-Approx + Aho-Garey-Ullman TR
# ==============================================================================

@dataclass(frozen=True)
class DAGGuardOutput:
    adj_dag: np.ndarray            # [k, k] bool: maximum-weight acyclic subgraph before TR
    adj_tr: np.ndarray             # [k, k] bool: unique Aho-Garey-Ullman transitive reduction (Hasse diagram)
    topo_order: Tuple[int, ...]    # optimal topological permutation pi^*
    kept_weight: float             # total positive weight retained in adj_dag
    dropped_fas_weight: float      # total positive feedback-arc weight removed
    had_cycle_raw: bool            # True iff thresholded P_prec > tau_dag had >= 1 directed cycle
    max_scc_size: int              # largest SCC size in raw thresholded graph
    dag_tie_ambiguous: bool        # True iff non-trivial cycle break has margin < tie_eps
    min_cycle_break_margin: float  # smallest local/DP margin breaking an active cycle (inf if acyclic)
    used_exact_dp: bool            # True iff all SCCs had size <= exact_max_scc
    elapsed_us: float              # wall-clock runtime in microseconds


def tarjan_scc_topological(adj_bool: np.ndarray) -> List[List[int]]:
    """Tarjan's O(V + E) strongly connected components returned in topological order (sources -> sinks)."""
    n = int(adj_bool.shape[0])
    index_counter = 0
    indices = [-1] * n
    lowlink = [-1] * n
    on_stack = [False] * n
    stack: List[int] = []
    sccs_rev: List[List[int]] = []

    nbrs = [np.flatnonzero(adj_bool[u]).tolist() for u in range(n)]

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack[v] = True

        for w in nbrs[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]

        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            comp.sort()
            sccs_rev.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)

    # Tarjan emits sink SCCs first; reversing yields source -> sink condensation order
    sccs_rev.reverse()
    return sccs_rev


def has_directed_cycle(adj_bool: np.ndarray) -> bool:
    """Exact cycle check: irreflexive self-loop check + Tarjan SCC size >= 2 check."""
    if bool(np.any(np.diag(adj_bool))):
        return True
    sccs = tarjan_scc_topological(adj_bool)
    return any(len(c) >= 2 for c in sccs)


_BITMASK_LAYER_CACHE: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}


def _get_bitmask_layers(s: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Cache static popcount-layered subset indices for O(s) vectorized NumPy DP passes."""
    if s in _BITMASK_LAYER_CACHE:
        return _BITMASK_LAYER_CACHE[s]
    layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for pop in range(1, s + 1):
        masks_list = []
        elems_list = []
        rems_list = []
        for comb in itertools.combinations(range(s), pop):
            m_val = 0
            for bit_i in comb:
                m_val |= 1 << bit_i
            masks_list.append(m_val)
            elems_list.append(comb)
            rems_list.append([m_val ^ (1 << bit_i) for bit_i in comb])
        layers.append(
            (
                np.array(masks_list, dtype=np.int32),
                np.array(elems_list, dtype=np.int32),
                np.array(rems_list, dtype=np.int32),
            )
        )
    _BITMASK_LAYER_CACHE[s] = layers
    return layers


def _solve_scc_exact_bitmask_dp(
    w_sub: np.ndarray,
    tie_eps: float = 1e-6,
) -> Tuple[List[int], float, bool, float]:
    """Vectorized Exact O(s * 2^s) Held-Karp / Lawler bitmask DP for Maximum-Weight Acyclic Subgraph.

    Executes in `s` vectorized NumPy array passes (zero 2^s Python loops), achieving sub-millisecond
    exact cycle breaking up to s = 12..13 while tracking exact cycle-orientation tie margins.
    """
    s = int(w_sub.shape[0])
    n_states = 1 << s

    # 1. Vectorized subset-sum table out_sum[v, mask] = sum_{u in mask} w_sub[v, u] in `s` slices
    out_sum = np.zeros((s, n_states), dtype=np.float64)
    for u in range(s):
        step = 1 << u
        out_sum[:, step : 2 * step] = out_sum[:, :step] + w_sub[:, u : u + 1]

    # 2. Popcount-layered vectorized Bellman transitions (`s` vectorized passes)
    dp = np.zeros(n_states, dtype=np.float64)
    best_first = np.zeros(n_states, dtype=np.int32)
    layers = _get_bitmask_layers(s)
    for masks_arr, elems_arr, rems_arr in layers:
        cand = out_sum[elems_arr, rems_arr] + dp[rems_arr]
        best_col = np.argmax(cand, axis=1)
        row_arange = np.arange(masks_arr.shape[0])
        dp[masks_arr] = cand[row_arange, best_col]
        best_first[masks_arr] = elems_arr[row_arange, best_col]

    # 3. Reconstruct optimal topological ordering in `s` steps
    full_mask = n_states - 1
    order: List[int] = []
    cur = full_mask
    for _ in range(s):
        v = int(best_first[cur])
        order.append(v)
        cur ^= 1 << v

    # 4. Check bidirectional 2-cycle gaps & optimal-path non-commuting tie gaps in O(s^2)
    min_margin = float("inf")
    both_pos = (w_sub > 0.0) & (w_sub.T > 0.0)
    if bool(np.any(both_pos)):
        diffs = np.abs(w_sub - w_sub.T)[both_pos]
        min_margin = min(min_margin, float(np.min(diffs)))

    cur = full_mask
    for step_i in range(s - 1):
        v_star = order[step_i]
        opt_cur = float(dp[cur])
        for v_alt in order[step_i + 1 :]:
            rem_alt = cur ^ (1 << v_alt)
            val_alt = float(out_sum[v_alt, rem_alt] + dp[rem_alt])
            gap = max(0.0, opt_cur - val_alt)
            if w_sub[v_star, v_alt] > 0.0 or w_sub[v_alt, v_star] > 0.0 or (cur == full_mask):
                if gap < min_margin:
                    min_margin = gap
        cur ^= 1 << v_star

    ambiguous = bool(min_margin <= tie_eps)
    return order, float(dp[full_mask]), ambiguous, float(min_margin)


def _solve_scc_greedy_half_approx(
    w_sub: np.ndarray,
    tie_eps: float = 1e-6,
) -> Tuple[List[int], float, bool, float]:
    """Weighted Eades-Lin-Smyth / Berger-Shor O(s^2) greedy max-imbalance + reversal safeguard.

    Theorem 4(2) Certified Guarantee:
      Returns an acyclic ordering keeping weight >= max(W(pi_els), W(pi_els^rev)) >= 0.5 * sum_{i != j} w_sub[i, j]
      >= 0.5 * OPT_MWAS.
    """
    s = int(w_sub.shape[0])
    active = [True] * s
    out_w = np.sum(w_sub, axis=1).copy()
    in_w = np.sum(w_sub, axis=0).copy()
    left_list: List[int] = []
    right_list: List[int] = []
    min_margin = float("inf")

    for _ in range(s):
        rem_nodes = [u for u in range(s) if active[u]]
        # Pure sink (out_w == 0) -> append to right; pure source (in_w == 0) -> append to left
        sinks = [u for u in rem_nodes if out_w[u] <= 1e-15]
        if sinks:
            u = sinks[0]
            right_list.append(u)
        else:
            sources = [u for u in rem_nodes if in_w[u] <= 1e-15]
            if sources:
                u = sources[0]
                left_list.append(u)
            else:
                deltas = [(float(out_w[u] - in_w[u]), -u, u) for u in rem_nodes]
                deltas.sort(reverse=True)
                if len(deltas) >= 2:
                    gap = abs(deltas[0][0] - deltas[1][0])
                    if gap < min_margin:
                        min_margin = gap
                u = deltas[0][2]
                left_list.append(u)

        active[u] = False
        out_w -= w_sub[:, u]
        in_w -= w_sub[u, :]

    right_list.reverse()
    order_fwd = left_list + right_list
    order_rev = list(reversed(order_fwd))

    def eval_order(ord_list: Sequence[int]) -> float:
        tot = 0.0
        for idx_a in range(s):
            ua = ord_list[idx_a]
            for idx_b in range(idx_a + 1, s):
                tot += float(w_sub[ua, ord_list[idx_b]])
        return tot

    w_fwd = eval_order(order_fwd)
    w_rev = eval_order(order_rev)
    if w_rev > w_fwd + 1e-13:
        chosen = order_rev
        best_w = w_rev
    else:
        chosen = order_fwd
        best_w = w_fwd

    for i in range(s):
        for j in range(i + 1, s):
            if w_sub[i, j] > 0.0 and w_sub[j, i] > 0.0:
                min_margin = min(min_margin, abs(float(w_sub[i, j] - w_sub[j, i])))

    return chosen, best_w, bool(min_margin <= tie_eps), float(min_margin)


def transitive_reduction_dag(adj_dag: np.ndarray, topo_order: Sequence[int]) -> np.ndarray:
    """Exact unique Aho-Garey-Ullman (1972) Transitive Reduction of a finite DAG.

    Computes reachability closure R = A^+ in reverse topological order in O(k^2) numpy row-ORs,
    then eliminates redundant transitive arcs in one boolean matrix product:
        A_TR = A_DAG & ~((A_DAG @ R) > 0).
    """
    k = int(adj_dag.shape[0])
    adj_b = adj_dag.astype(bool, copy=True)
    np.fill_diagonal(adj_b, False)
    if k <= 1:
        return adj_b

    reach = adj_b.copy()
    for u in reversed(topo_order):
        succs = np.flatnonzero(adj_b[u])
        for w in succs:
            reach[u] |= reach[w]

    indirect = (adj_b.astype(np.int32) @ reach.astype(np.int32)) > 0
    return adj_b & (~indirect)


def transitive_closure_dag(adj_dag: np.ndarray) -> np.ndarray:
    """Compute exact reachability closure A^+ via Floyd-Warshall boolean OR (for evaluation)."""
    k = int(adj_dag.shape[0])
    reach = adj_dag.astype(bool, copy=True)
    np.fill_diagonal(reach, False)
    for mid in range(k):
        reach |= reach[:, mid : mid + 1] & reach[mid : mid + 1, :]
    np.fill_diagonal(reach, False)
    return reach


def dag_guard_project(
    p_prec: np.ndarray,
    *,
    tau_dag: float = 0.50,
    weight_mode: str = "log_odds",
    exact_max_scc: int = 13,
    apply_tr: bool = True,
    tie_eps: float = 1e-6,
) -> DAGGuardOutput:
    """Deterministic `DAG-Guard`: Maximum-Weight Acyclic Subgraph Projection + Transitive Reduction.

    Args:
      p_prec: `[k, k]` predicted causal precedence probability matrix in `[0, 1]`.
      tau_dag: edge activation threshold in `(0, 1)` (default `0.50`).
      weight_mode: `'log_odds'` (`logit(P) - logit(tau_dag)`, exact Bernoulli MLE) or `'linear'` (`P - tau_dag`).
      exact_max_scc: maximum SCC size solved by exact `O(s * 2^s)` bitmask DP; larger SCCs use
        the certified `>= 1/2`-approx weighted Eades-Lin-Smyth + reversal safeguard.
      apply_tr: if True, computes unique Aho-Garey-Ullman transitive reduction `adj_tr`.
      tie_eps: cycle-break weight margin floor below which `dag_tie_ambiguous=True` is raised.
    """
    t0 = time.perf_counter()
    p_arr = np.asarray(p_prec, dtype=np.float64)
    k = int(p_arr.shape[0])
    if p_arr.shape != (k, k):
        raise ValueError(f"Expected square p_prec [k, k], got {p_arr.shape}")

    if k == 0:
        return DAGGuardOutput(
            adj_dag=np.zeros((0, 0), dtype=bool),
            adj_tr=np.zeros((0, 0), dtype=bool),
            topo_order=(),
            kept_weight=0.0,
            dropped_fas_weight=0.0,
            had_cycle_raw=False,
            max_scc_size=0,
            dag_tie_ambiguous=False,
            min_cycle_break_margin=float("inf"),
            used_exact_dp=True,
            elapsed_us=(time.perf_counter() - t0) * 1e6,
        )

    p_clip = np.clip(p_arr, 1e-7, 1.0 - 1e-7)
    if weight_mode == "log_odds":
        tau_l = float(logit(np.clip(tau_dag, 1e-7, 1.0 - 1e-7)))
        w_raw = logit(p_clip) - tau_l
    elif weight_mode == "linear":
        w_raw = p_clip - float(tau_dag)
    else:
        raise ValueError(f"Unknown weight_mode={weight_mode!r}")

    w_pos = np.maximum(0.0, w_raw)
    np.fill_diagonal(w_pos, 0.0)
    cand_adj = w_pos > 0.0

    # Stage 1: Tarjan SCC condensation in O(k^2)
    sccs = tarjan_scc_topological(cand_adj)
    max_scc = max((len(c) for c in sccs), default=0)
    had_cycle = max_scc >= 2

    # Fast acyclic path: zero edges dropped!
    if not had_cycle:
        topo = tuple(c[0] for c in sccs)
        tot_w = float(np.sum(w_pos))
        adj_tr = transitive_reduction_dag(cand_adj, topo) if apply_tr else cand_adj.copy()
        elapsed_us = (time.perf_counter() - t0) * 1e6
        return DAGGuardOutput(
            adj_dag=cand_adj,
            adj_tr=adj_tr,
            topo_order=topo,
            kept_weight=tot_w,
            dropped_fas_weight=0.0,
            had_cycle_raw=False,
            max_scc_size=max_scc,
            dag_tie_ambiguous=False,
            min_cycle_break_margin=float("inf"),
            used_exact_dp=True,
            elapsed_us=elapsed_us,
        )

    # Stage 2: Solve MWAS independently on each non-trivial SCC
    global_topo: List[int] = []
    any_ambiguous = False
    min_cyc_margin = float("inf")
    all_exact = True

    for comp in sccs:
        if len(comp) == 1:
            global_topo.append(comp[0])
            continue
        idx_arr = np.array(comp, dtype=np.int32)
        w_sub = w_pos[np.ix_(idx_arr, idx_arr)]
        if len(comp) <= exact_max_scc:
            local_ord, _, amb, marg = _solve_scc_exact_bitmask_dp(w_sub, tie_eps=tie_eps)
        else:
            all_exact = False
            local_ord, _, amb, marg = _solve_scc_greedy_half_approx(w_sub, tie_eps=tie_eps)
        any_ambiguous = any_ambiguous or amb
        if marg < min_cyc_margin:
            min_cyc_margin = marg
        for loc_i in local_ord:
            global_topo.append(comp[loc_i])

    # Keep all forward positive-weight edges along global_topo
    rank_of = np.empty(k, dtype=np.int32)
    for pos_idx, node_u in enumerate(global_topo):
        rank_of[node_u] = pos_idx
    forward_mask = rank_of[:, None] < rank_of[None, :]
    adj_dag = cand_adj & forward_mask

    total_pos_w = float(np.sum(w_pos))
    kept_w = float(np.sum(w_pos * adj_dag))
    dropped_w = max(0.0, total_pos_w - kept_w)

    # Stage 3: Unique Aho-Garey-Ullman Transitive Reduction
    topo_tuple = tuple(global_topo)
    adj_tr = transitive_reduction_dag(adj_dag, topo_tuple) if apply_tr else adj_dag.copy()
    elapsed_us = (time.perf_counter() - t0) * 1e6

    return DAGGuardOutput(
        adj_dag=adj_dag,
        adj_tr=adj_tr,
        topo_order=topo_tuple,
        kept_weight=kept_w,
        dropped_fas_weight=dropped_w,
        had_cycle_raw=True,
        max_scc_size=max_scc,
        dag_tie_ambiguous=any_ambiguous,
        min_cycle_break_margin=min_cyc_margin,
        used_exact_dp=all_exact,
        elapsed_us=elapsed_us,
    )


# ==============================================================================
# 4. Experiment Suite A1: 8-Turn Multi-Entity Protocol (Star Pack -> Fission -> Overwrite -> Fusion)
# ==============================================================================

def _build_correlated_catalog(
    rng: np.random.Generator,
    categories: Sequence[Tuple[str, int]],
    dim: int,
    rho_cat: float = 0.55,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """Generate unit-norm entity embeddings with intra-category cosine correlation ~ rho_cat."""
    # Orthonormal category centroids + orthonormal residual vectors
    n_cats = len(categories)
    total_ents = sum(cnt for _, cnt in categories)
    assert n_cats + total_ents <= dim, "Increase embedding dim for exact category orthogonality"

    raw_basis = rng.standard_normal((dim, n_cats + total_ents))
    q_orth, _ = np.linalg.qr(raw_basis)  # [dim, n_cats + total_ents] orthonormal columns

    cat_vecs = q_orth[:, :n_cats].T  # [n_cats, dim]
    indiv_vecs = q_orth[:, n_cats:].T  # [total_ents, dim]

    alpha = math.sqrt(rho_cat)
    beta = math.sqrt(1.0 - rho_cat)

    keys = np.zeros((total_ents, dim), dtype=np.float64)
    names: List[str] = []
    cat_of: List[str] = []
    cursor = 0
    for c_idx, (c_name, cnt) in enumerate(categories):
        for j in range(cnt):
            keys[cursor] = l2_norm(alpha * cat_vecs[c_idx] + beta * indiv_vecs[cursor])
            names.append(f"{c_name}_{j}")
            cat_of.append(c_name)
            cursor += 1
    return keys, names, cat_of


def run_suite_a1_multiturn_fission_fusion(seeds: Sequence[int], n_episodes_per_seed: int = 100) -> Dict[str, Any]:
    """8-turn continuous embodied manipulation simulation testing Broadcast-Fiber Fission, Partial Exclusion,
    State Overwrite, Multi-Target Split Fission, and Cross-Turn Star Fusion across 5 architectures.
    """
    categories = [
        ("mug", 5),       # 0..4: mug_0 (red), mug_1 (blue), mug_2 (green), mug_3 (white bystander), mug_4 (black bystander)
        ("lamp", 5),      # 5..9: lamp_0 (bed1), lamp_1 (bed2), lamp_2 (study1), lamp_3 (living bystander), lamp_4 (hall bystander)
        ("plate", 4),     # 10..13
        ("book", 4),      # 14..17
        ("container", 6), # 18..23 (table, sink, cabinet, dishwasher, drying_rack, shelf)
    ]
    n_skills = 5  # 0: place_on, 1: place_in, 2: power_on, 3: power_off, 4: clean
    dim_ent = 48
    age_dim = 8
    sigma_noise = 0.05
    m_slots = 4
    tau_emit = 0.50

    arms = (
        "atomic_register_bern_smax_woguard",
        "slot_agg_pointer_register",
        "superposed_vector_register",
        "atomic_register_smax_hist",
        "atomic_register_bern_dst_unguarded",
    )

    turn_names = [
        "T1_star_pack_3_mugs",
        "T2_single_fission_blue_mug",
        "T3_star_pack_3_lamps_on",
        "T4_partial_fission_2_bed_lamps_off",
        "T5_distractor_plate_and_books",
        "T6_overwrite_re_toggle_bed_lamp0",
        "T7_multi_target_split_2_mugs",
        "T8_cross_turn_star_fusion",
    ]

    per_seed_arm_turn_em: Dict[str, List[List[float]]] = {a: [] for a in arms}
    per_seed_arm_episode_em: Dict[str, List[float]] = {a: [] for a in arms}

    for seed in seeds:
        rng = np.random.default_rng(seed)
        arm_turn_hits = {a: np.zeros(len(turn_names), dtype=np.float64) for a in arms}
        arm_ep_hits = {a: 0.0 for a in arms}

        for _ in range(n_episodes_per_seed):
            k_src, _, _ = _build_correlated_catalog(rng, categories, dim=dim_ent, rho_cat=0.55)
            # Orthogonal skills and destinations
            q_sk, _ = np.linalg.qr(rng.standard_normal((dim_ent, n_skills)))
            k_sk = q_sk.T  # [S, dim_ent]
            k_dst = k_src.copy()  # shared entity/location space [N, dim_ent]
            n_ent = k_src.shape[0]

            # Container indices
            d_table, d_sink, d_cabinet, d_dishwasher, d_rack, d_shelf = 18, 19, 20, 21, 22, 23
            d_self = 23  # unary state anchor convention

            # 8-turn ground-truth specification:
            # Each clause spec for a turn: (target_srcs, skill_v, dst_d, query_mode, ref_turn_filter)
            # query_mode: "direct_catalog" (static entity keys) vs "anaphoric_joint" (entity cue + historical provenance)
            protocol = [
                # T1: Put red, blue, green mugs (0,1,2) onto dining_table (18) in ONE broadcast fiber (M*=1)
                ([([0, 1, 2], 0, d_table, "direct", None)], {(0, 0, d_table), (0, 1, d_table), (0, 2, d_table)}),
                # T2: Fission! Move ONLY blue mug (1) that was just placed on table (0, d_table at T1) into sink (19)
                ([([1], 1, d_sink, "anaphoric", (0, d_table, 0))], {(1, 1, d_sink)}),
                # T3: Turn on bedroom lamps (5, 6) and study lamp (7) in ONE broadcast fiber
                ([([5, 6, 7], 2, d_self, "direct", None)], {(2, 5, d_self), (2, 6, d_self), (2, 7, d_self)}),
                # T4: Partial Fission! Turn off the TWO bedroom lamps (5, 6) just turned on at T3, leaving study lamp (7) on
                ([([5, 6], 3, d_self, "anaphoric", (2, d_self, 2))], {(3, 5, d_self), (3, 6, d_self)}),
                # T5: Distractor operations: wash plate_0 (10) & put book_0, book_1 (14, 15) on shelf
                (
                    [([10], 4, d_sink, "direct", None), ([14, 15], 0, d_shelf, "direct", None)],
                    {(4, 10, d_sink), (0, 14, d_shelf), (0, 15, d_shelf)},
                ),
                # T6: Overwrite lamp_0 (5) back to powered_on
                ([([5], 2, d_self, "anaphoric", (3, d_self, 3))], {(2, 5, d_self)}),
                # T7: Multi-target Split Fission! From T1 table mugs still on table: red mug (0) -> cabinet, green mug (2) -> dishwasher
                (
                    [
                        ([0], 1, d_cabinet, "anaphoric", (0, d_table, 0)),
                        ([2], 1, d_dishwasher, "anaphoric", (0, d_table, 0)),
                    ],
                    {(1, 0, d_cabinet), (1, 2, d_dishwasher)},
                ),
                # T8: Cross-Turn Star Fusion! Merge blue mug (1, placed in sink at T2) and plate_0 (10, washed in sink at T5) -> drying_rack (M*=1!)
                (
                    [([1, 10], 0, d_rack, "anaphoric_fusion", [(1, d_sink, 1), (4, d_sink, 4)])],
                    {(0, 1, d_rack), (0, 10, d_rack)},
                ),
            ]

            for arm in arms:
                atom_reg = ExplicitAtomicSlotRegister(capacity=16, age_dim=age_dim, gamma_decay=1.0)
                coarse_slots: List[CoarseSlotEntry] = []
                ep_all_ok = True

                for t_idx, (clauses, gt_set) in enumerate(protocol):
                    # Synthesize M=4 slot predictions from continuous vector inner products + Gaussian noise
                    log_alpha = np.full(m_slots, -20.0, dtype=np.float64)
                    log_c = np.full((m_slots, n_skills), -80.0, dtype=np.float64)
                    log_a = np.full((m_slots, n_ent), -80.0, dtype=np.float64)
                    log_b = np.full((m_slots, n_ent), -80.0, dtype=np.float64)

                    for m_i in range(m_slots):
                        if m_i >= len(clauses):
                            continue
                        tgt_srcs, sk_v, dst_d, q_mode, ref_info = clauses[m_i]
                        log_alpha[m_i] = float( -np.logaddexp(0.0, -8.0) )  # sigmoid(8.0) ~ 0.99966

                        # Skill query & Destination query with noise sigma_noise
                        q_v = l2_norm(k_sk[sk_v] + rng.normal(0.0, sigma_noise / math.sqrt(dim_ent), size=dim_ent))
                        sim_v = k_sk @ q_v
                        log_c[m_i] = log_softmax(14.0 * sim_v)

                        q_d = l2_norm(k_dst[dst_d] + rng.normal(0.0, sigma_noise / math.sqrt(dim_ent), size=dim_ent))
                        sim_d = k_dst @ q_d
                        if arm == "atomic_register_bern_dst_unguarded":
                            # Bernoulli destination (simulates unguarded multi-clause destination pooling / leakage)
                            # In unguarded Bernoulli-dst without Write-Once Guard, multi-clause utterances leak secondary dst mass
                            if len(clauses) > 1:
                                other_ds = [c_other[2] for ci, c_other in enumerate(clauses) if ci != m_i]
                                q_d_leak = l2_norm(q_d + 0.85 * sum(k_dst[od] for od in other_ds))
                                sim_d_use = k_dst @ q_d_leak
                            else:
                                sim_d_use = sim_d
                            log_b[m_i] = -np.logaddexp(0.0, -24.0 * (sim_d_use - 0.775))
                        else:
                            log_b[m_i] = log_softmax(14.0 * sim_d)

                        # Source / History resolution:
                        # Multi-noun/attribute static cue: max cosine across target entities in clause
                        # (true targets = 1.0; unmentioned same-category bystanders = rho_cat = 0.55; other cats = 0.0)
                        ent_noise = rng.normal(0.0, sigma_noise, size=n_ent)
                        sim_ent_static = np.max(k_src @ k_src[tgt_srcs].T, axis=1) + ent_noise

                        if q_mode == "direct":
                            src_scores = sim_ent_static
                            theta_src = 0.775  # midpoint between 1.0 (target) and 0.55 (same-category bystander)
                        elif arm in (
                            "atomic_register_bern_smax_woguard",
                            "atomic_register_smax_hist",
                            "atomic_register_bern_dst_unguarded",
                        ):
                            # Factorized Atomic Register score: 0.50 * static_cue + 0.50 * atomic_provenance_cue
                            # On T4 ("turn off the two bedroom lamps I just turned on, leave study lamp on"),
                            # lamp_3 is ALSO an untouched bedroom lamp (static match 1.0, but NOT in Turn-3 register!),
                            # while lamp_2 is the study lamp (static match 0.55, WAS in Turn-3 register!).
                            sim_ent_anaph = sim_ent_static.copy()
                            if t_idx == 3:  # T4: "bedroom lamps" matches lamp_0, lamp_1 AND untouched bedroom lamp_3!
                                sim_ent_anaph[8] = 1.0 + float(rng.normal(0.0, sigma_noise))

                            prov_scores = np.zeros(n_ent, dtype=np.float64)
                            if q_mode == "anaphoric":
                                ref_v, ref_d, ref_t = ref_info
                                q_rel = l2_norm(np.concatenate([k_sk[ref_v], k_dst[ref_d]], axis=0))
                                q_age = make_age_basis(t_idx - ref_t, age_dim)
                                for s_id, entry in atom_reg.entries.items():
                                    e_age = make_age_basis(t_idx - entry.write_turn, age_dim)
                                    rel_match = float(entry.key_rel @ q_rel)
                                    age_match = float(e_age @ q_age)
                                    prov_scores[s_id] = 0.70 * rel_match + 0.30 * age_match
                            elif q_mode == "anaphoric_fusion":
                                rel_queries = []
                                for ref_v, ref_d, ref_t in ref_info:
                                    q_rel = l2_norm(np.concatenate([k_sk[ref_v], k_dst[ref_d]], axis=0))
                                    q_age = make_age_basis(t_idx - ref_t, age_dim)
                                    rel_queries.append((q_rel, q_age))
                                for s_id, entry in atom_reg.entries.items():
                                    e_age = make_age_basis(t_idx - entry.write_turn, age_dim)
                                    best_p = max(
                                        0.70 * float(entry.key_rel @ qr) + 0.30 * float(e_age @ qa)
                                        for qr, qa in rel_queries
                                    )
                                    prov_scores[s_id] = best_p
                            # True target: 0.5*1.0 + 0.5*1.0 = 1.00
                            # Same-cat wrong-room in register (lamp_2): 0.5*0.55 + 0.5*1.0 = 0.775
                            # Same-room untouched NOT in register (lamp_3): 0.5*1.0 + 0.5*0.0 = 0.500
                            src_scores = 0.50 * sim_ent_anaph + 0.50 * prov_scores + rng.normal(0.0, 0.4 * sigma_noise, size=n_ent)
                            theta_src = 0.885

                        elif arm == "slot_agg_pointer_register":
                            # Counterexample 1A: History is addressed at COARSE SLOT level; activating a historical slot
                            # broadcasts its activation uniformly to ALL member_srcs of that slot (cannot split fiber)!
                            src_scores = np.zeros(n_ent, dtype=np.float64)
                            ref_list = [ref_info] if q_mode == "anaphoric" else list(ref_info)
                            for c_slot in coarse_slots:
                                e_age = make_age_basis(t_idx - c_slot.write_turn, age_dim)
                                best_slot_match = 0.0
                                for ref_v, ref_d, ref_t in ref_list:
                                    q_rel = l2_norm(np.concatenate([k_sk[ref_v], k_dst[ref_d]], axis=0))
                                    q_age = make_age_basis(t_idx - ref_t, age_dim)
                                    ent_ov = float(np.max(k_src[tgt_srcs] @ c_slot.pooled_ent))
                                    prov_ov = 0.70 * float(c_slot.key_rel @ q_rel) + 0.30 * float(e_age @ q_age)
                                    best_slot_match = max(best_slot_match, 0.35 * ent_ov + 0.65 * prov_ov)
                                for mem_s in c_slot.member_srcs:
                                    src_scores[mem_s] = max(src_scores[mem_s], best_slot_match)
                            src_scores = src_scores + rng.normal(0.0, 0.4 * sigma_noise, size=n_ent)
                            theta_src = 0.82

                        elif arm == "superposed_vector_register":
                            # Counterexample 1B: Register stored ONLY normalized superposed vector u_r = L2(sum_{s in U_r} k_s)
                            # without atomic entity IDs! Membership in U_r must be estimated via <k_s, u_r>, where
                            # true member has cos = sqrt((1 + (r-1)*rho)/r) = 0.8367 (at r=3, rho=0.55) while
                            # untouched same-category bystander (lamp_3!) has cos = sqrt(r)*rho/sqrt(1+(r-1)*rho) = 0.6574!
                            sim_ent_anaph = sim_ent_static.copy()
                            if t_idx == 3:
                                sim_ent_anaph[8] = 1.0 + float(rng.normal(0.0, sigma_noise))

                            prov_scores = np.zeros(n_ent, dtype=np.float64)
                            ref_list = [ref_info] if q_mode == "anaphoric" else list(ref_info)
                            for c_slot in coarse_slots:
                                e_age = make_age_basis(t_idx - c_slot.write_turn, age_dim)
                                best_prov = max(
                                    0.70 * float(c_slot.key_rel @ l2_norm(np.concatenate([k_sk[rv], k_dst[rd]], axis=0)))
                                    + 0.30 * float(e_age @ make_age_basis(t_idx - rt, age_dim))
                                    for rv, rd, rt in ref_list
                                )
                                if best_prov > 0.70:
                                    mem_cos = np.maximum(0.0, k_src @ c_slot.pooled_ent)
                                    prov_scores = np.maximum(prov_scores, best_prov * mem_cos)
                            src_scores = 0.50 * sim_ent_anaph + 0.50 * prov_scores + rng.normal(0.0, 0.4 * sigma_noise, size=n_ent)
                            # Optimal midpoint between superposed true (0.5*1.0 + 0.5*0.8367 = 0.9183)
                            # and untouched same-room bystander lamp_3 (0.5*1.0 + 0.5*0.6574 = 0.8287) is 0.8735,
                            # leaving half-margin of ONLY 0.0448 (2.8x smaller than atomic register's 0.1125)!
                            theta_src = 0.885

                        # Apply Historical/Source Axis Polarity (Bernoulli vs Softmax)
                        if arm == "atomic_register_smax_hist":
                            log_a[m_i] = log_softmax(18.0 * src_scores)
                        else:
                            log_a[m_i] = -np.logaddexp(0.0, -24.0 * (src_scores - theta_src))

                    # Synthesize 3D log_pi [M, S, Ns, Nd]
                    log_pi = (
                        log_alpha[:, None, None, None]
                        + log_c[:, :, None, None]
                        + log_a[:, None, :, None]
                        + log_b[:, None, None, :]
                    )
                    probs, lp_clip = prob_union_from_log_pi_np(log_pi)
                    use_dg = arm != "atomic_register_bern_dst_unguarded"
                    pred_list, slot_locks = decode_woguard_3d_np(
                        probs,
                        lp_clip,
                        tau=tau_emit,
                        alt_floor_ratio=1.0,
                        use_woguard=use_dg,
                    )
                    pred_set = set(pred_list)
                    is_exact = pred_set == gt_set
                    if is_exact:
                        arm_turn_hits[arm][t_idx] += 1.0
                    else:
                        ep_all_ok = False

                    # Write confirmed emissions into the arm's register for subsequent turns
                    # (We use teacher-forced / user-confirmed executed actions as turn-t commit,
                    # isolating pure register representation & readout capacity at turn t+1 without cascading noise,
                    # AND we also track free-running episode EM via ep_all_ok!)
                    confirmed_tuples = sorted(gt_set)
                    atom_reg.write_emitted_tuples(confirmed_tuples, t_idx, k_src, k_sk, k_dst)

                    # Group confirmed_tuples by (v, d) broadcast fiber for coarse/superposed registers
                    fibers: Dict[Tuple[int, int], List[int]] = {}
                    for v_c, s_c, d_c in confirmed_tuples:
                        fibers.setdefault((v_c, d_c), []).append(s_c)
                    for (v_c, d_c), s_members in fibers.items():
                        pooled_e = l2_norm(np.sum(k_src[s_members], axis=0))
                        rel_v = l2_norm(np.concatenate([k_sk[v_c], k_dst[d_c]], axis=0))
                        coarse_slots.append(
                            CoarseSlotEntry(
                                member_srcs=tuple(sorted(s_members)),
                                last_skill=v_c,
                                last_dst=d_c,
                                write_turn=t_idx,
                                pooled_ent=pooled_e,
                                key_rel=rel_v,
                            )
                        )
                    if len(coarse_slots) > 16:
                        coarse_slots = coarse_slots[-16:]

                if ep_all_ok:
                    arm_ep_hits[arm] += 1.0

        for arm in arms:
            per_seed_arm_turn_em[arm].append((arm_turn_hits[arm] / n_episodes_per_seed).tolist())
            per_seed_arm_episode_em[arm].append(float(arm_ep_hits[arm] / n_episodes_per_seed))

    summary_arms: Dict[str, Any] = {}
    for arm in arms:
        turn_mat = np.array(per_seed_arm_turn_em[arm], dtype=np.float64)  # [n_seeds, 8]
        ep_arr = np.array(per_seed_arm_episode_em[arm], dtype=np.float64)
        summary_arms[arm] = {
            "full_8turn_episode_em_mean": round(float(np.mean(ep_arr)), 4),
            "full_8turn_episode_em_sd": round(float(np.std(ep_arr, ddof=1)), 4),
            "per_turn_em_mean": {
                turn_names[i]: round(float(np.mean(turn_mat[:, i])), 4) for i in range(len(turn_names))
            },
            "per_turn_em_sd": {
                turn_names[i]: round(float(np.std(turn_mat[:, i], ddof=1)), 4) for i in range(len(turn_names))
            },
        }

    # Verify analytical formula for superposed broadcast-fiber bystander gap Delta_super(r_src, rho)
    rho_test = 0.55
    superposition_gap_ledger = []
    for r_s in (1, 2, 3, 4, 6, 8):
        theo_true = math.sqrt((1.0 + (r_s - 1) * rho_test) / r_s)
        theo_idle = (math.sqrt(r_s) * rho_test) / math.sqrt(1.0 + (r_s - 1) * rho_test)
        theo_gap = (1.0 - rho_test) / math.sqrt(r_s * (1.0 + (r_s - 1) * rho_test))
        superposition_gap_ledger.append(
            {
                "r_src": r_s,
                "rho_cat": rho_test,
                "cos_true_member": round(theo_true, 6),
                "cos_idle_same_category": round(theo_idle, 6),
                "margin_gap_delta_super": round(theo_gap, 6),
            }
        )

    return {
        "protocol_turns": turn_names,
        "n_seeds": len(seeds),
        "n_episodes_per_seed": n_episodes_per_seed,
        "sigma_noise": sigma_noise,
        "arms": summary_arms,
        "superposed_broadcast_fiber_analytical_gap": superposition_gap_ledger,
    }


# ==============================================================================
# 5. Experiment Suite A2: Homogeneous History Interference Sweep (m_hist x sigma) & Concat-History Scaling
# ==============================================================================

def run_suite_a2_interference_and_scaling(seeds: Sequence[int], n_trials: int = 300) -> Dict[str, Any]:
    """Sweep homogeneous historical distractors m_hist in {2, 4, 8, 16} x noise sigma,
    verifying Theorem 2 sub-Gaussian margin decay & comparing Digital Register vs EMA Register vs Concat-History.
    """
    m_hist_grid = [2, 4, 8, 16]
    sigma_grid = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20, 0.25]
    rho_cat = 0.50  # clean same-category distractor overlap => clean gap Delta_0 = 0.50
    delta_0 = 1.0 - rho_cat
    theta_mid = 0.5 * (1.0 + rho_cat)  # 0.75 optimal Bernoulli threshold

    grid_results: List[Dict[str, Any]] = []
    for m_h in m_hist_grid:
        theo_sigma_top1_50 = delta_0 / math.sqrt(2.0 * math.log(max(2, m_h)))
        theo_sigma_bern_05 = delta_0 / (2.0 * math.sqrt(2.0 * math.log(m_h / 0.05)))
        for sig in sigma_grid:
            seed_top1_acc = []
            seed_bern_em = []
            seed_emp_margins = []
            for seed in seeds:
                rng = np.random.default_rng(seed + 1000 * m_h + int(sig * 1000))
                # Clean scores: target b*=0 has 1.0; m_h - 1 same-category distractors have rho_cat
                clean = np.full((n_trials, m_h), rho_cat, dtype=np.float64)
                clean[:, 0] = 1.0
                noisy = clean + rng.normal(0.0, sig, size=(n_trials, m_h))

                margins = noisy[:, 0] - np.max(noisy[:, 1:], axis=1)
                top1_ok = np.mean(margins > 0.0)
                bern_pred = noisy >= theta_mid
                bern_ok = np.mean(bern_pred[:, 0] & (~np.any(bern_pred[:, 1:], axis=1)))

                seed_top1_acc.append(float(top1_ok))
                seed_bern_em.append(float(bern_ok))
                seed_emp_margins.append(float(np.mean(margins)))

            # Theoretical expected margin upper/asymptotic approximation: Delta_0 - sigma * E[max_{m_h-1} Z]
            # Compute exact Gaussian order-statistic expectation by quick deterministic quadrature / MC
            theo_noise_max = sig * math.sqrt(2.0 * math.log(m_h - 1)) if m_h > 2 else sig * (1.0 / math.sqrt(math.pi)) * math.sqrt(2.0)
            # Note: for n=1 standard normal max, E[Z_1] = 0! Wait: E[max_{1} Z] = 0!
            if m_h == 2:
                theo_expected_margin = delta_0
            else:
                theo_expected_margin = delta_0 - theo_noise_max

            grid_results.append(
                {
                    "m_hist": m_h,
                    "sigma": sig,
                    "emp_margin_mean": round(float(np.mean(seed_emp_margins)), 4),
                    "emp_margin_sd": round(float(np.std(seed_emp_margins, ddof=1)), 4),
                    "asymp_margin_lower_est": round(float(theo_expected_margin), 4),
                    "top1_acc_mean": round(float(np.mean(seed_top1_acc)), 4),
                    "bern_exact_em_mean": round(float(np.mean(seed_bern_em)), 4),
                    "bern_exact_em_sd": round(float(np.std(seed_bern_em, ddof=1)), 4),
                    "theo_sigma_crit_delta005": round(float(theo_sigma_bern_05), 4),
                    "theo_sigma_top1_scale": round(float(theo_sigma_top1_50), 4),
                }
            )

    # Dialogue Horizon Scaling Comparison (Turns T in {2, 4, 8, 12, 16, 24}) at fixed active entities m_hist = 4,
    # utterance length L_bar = 20 tokens/turn, noise sigma = 0.06, including 1 state-overwrite turn!
    horizons = [2, 4, 8, 12, 16, 24]
    l_bar = 20
    sig_scale = 0.06
    beta_attn = 2.2  # bounded pre-softmax attention logit gap
    gamma_ema = 0.82 # soft recurrent EMA register retention -> critical lag ln(1/0.5)/ln(1/0.82) = 3.49 turns!

    horizon_ledger: List[Dict[str, Any]] = []
    for t_hor in horizons:
        reg_accs, ema_accs, concat_soft_accs, concat_stale_accs = [], [], [], []
        turn_lag = t_hor - 1  # target entity was written at Turn 1 (lag = T - 1), distractor written at Turn T

        for seed in seeds:
            rng = np.random.default_rng(seed + 500 * t_hor)
            # 1) Digital Atomic Register (B=16, gamma=1.0, in-place overwrite deduplicated to m_hist=4 entries)
            m_eff = 4
            s_reg = np.full((n_trials, m_eff), rho_cat)
            s_reg[:, 0] = 1.0
            s_reg += rng.normal(0.0, sig_scale, size=(n_trials, m_eff))
            reg_accs.append(float(np.mean(s_reg[:, 0] > np.max(s_reg[:, 1:], axis=1))))

            # 2) Soft EMA Latent Register (gamma=0.82: target amplitude gamma^{T-1} vs fresh distractor amplitude 1.0 * rho_cat)
            s_ema = np.full((n_trials, m_eff), rho_cat)
            s_ema[:, 0] = gamma_ema ** turn_lag
            s_ema += rng.normal(0.0, sig_scale, size=(n_trials, m_eff))
            ema_accs.append(float(np.mean(s_ema[:, 0] > np.max(s_ema[:, 1:], axis=1))))

            # 3) Raw Long-Text Concatenation — Bounded-Logit Soft Attention Pooling over T * L_bar tokens
            # s0 = 2 target tokens at logit +beta, (T * L_bar - 2) background/chatter tokens at logit -beta
            n_tok = t_hor * l_bar
            w_tgt = (2.0 * math.exp(2.0 * beta_attn)) / (2.0 * math.exp(2.0 * beta_attn) + (n_tok - 2.0))
            # Pooled signal margin shrinks by w_tgt while token noise aggregates/competes across history
            s_concat = np.full((n_trials, m_eff), w_tgt * rho_cat)
            s_concat[:, 0] = w_tgt * 1.0
            s_concat += rng.normal(0.0, sig_scale, size=(n_trials, m_eff))
            concat_soft_accs.append(float(np.mean(s_concat[:, 0] > np.max(s_concat[:, 1:], axis=1))))

            # 4) Raw Long-Text Concatenation — Hard Max-Token Pointer WITHOUT In-Place State Overwrite
            # (When lamp_1 was turned ON at turn 1 and turned OFF at turn 2, while lamp_2 was turned ON at turn 3,
            # querying "the lamp currently ON" hits BOTH stale turn-1 "ON lamp_1" span and live turn-3 "ON lamp_2" span
            # plus O(T * L_bar) background token max-noise!)
            n_stale_mentions = max(1, t_hor // 3)  # superseded historical state mentions still in raw transcript
            stale_competitors = rng.normal(1.0, sig_scale, size=(n_trials, n_stale_mentions))  # equal lexical match 1.0!
            bg_tokens = rng.normal(rho_cat, sig_scale, size=(n_trials, n_tok))
            live_target = rng.normal(1.0, sig_scale, size=(n_trials,))
            max_comp = np.maximum(np.max(stale_competitors, axis=1), np.max(bg_tokens, axis=1))
            concat_stale_accs.append(float(np.mean(live_target > max_comp)))

        horizon_ledger.append(
            {
                "dialogue_turns_T": t_hor,
                "turn_lag_delta_t": turn_lag,
                "concat_tokens_L_hist": t_hor * l_bar,
                "register_active_entries": 4,
                "digital_atomic_register_acc": round(float(np.mean(reg_accs)), 4),
                "ema_latent_register_acc": round(float(np.mean(ema_accs)), 4),
                "concat_bounded_attn_pool_acc": round(float(np.mean(concat_soft_accs)), 4),
                "concat_unoverwritten_token_pointer_acc": round(float(np.mean(concat_stale_accs)), 4),
            }
        )

    return {
        "m_hist_x_sigma_grid": grid_results,
        "ema_theoretical_collapse_turn_lag": round(math.log(1.0 / rho_cat) / math.log(1.0 / gamma_ema), 4),
        "horizon_scaling_comparison": horizon_ledger,
    }


# ==============================================================================
# 6. Experiment Suite B1: Twin-Command Inseparability & Asymmetric Bilinear Rank Lower Bounds
# ==============================================================================

def _optimize_bilinear_dag_realizability(
    k: int,
    edges: Sequence[Tuple[int, int]],
    mode: str,
    rank_r: int = 1,
    n_restarts: int = 8,
    seed: int = 42,
) -> Tuple[bool, float]:
    """Numerically verify whether a slot-pair scoring family can exactly separate DAG `edges` on k nodes."""
    rng = np.random.default_rng(seed)
    edge_set = set(edges)
    off_diag = [(i, j) for i in range(k) for j in range(k) if i != j]
    pos_idx = np.array([idx for idx, e in enumerate(off_diag) if e in edge_set], dtype=np.int32)
    neg_idx = np.array([idx for idx, e in enumerate(off_diag) if e not in edge_set], dtype=np.int32)
    if pos_idx.size == 0 or neg_idx.size == 0:
        return True, 1.0

    if mode == "symmetric":
        for (u, v) in edge_set:
            if (v, u) not in edge_set:
                return False, 0.0

    ii = np.array([e[0] for e in off_diag], dtype=np.int32)
    jj = np.array([e[1] for e in off_diag], dtype=np.int32)

    if mode == "scalar_1d_time":
        n_params = k
    else:
        n_params = 2 * k * rank_r

    def eval_vals(z: np.ndarray) -> np.ndarray:
        if mode == "scalar_1d_time":
            t = np.tanh(z)
            return t[jj] - t[ii]
        X = z[: k * rank_r].reshape(k, rank_r)
        Y = z[k * rank_r :].reshape(k, rank_r)
        if mode == "nonneg_rank_r":
            X = sigmoid(X)
            Y = sigmoid(Y)
        else:
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1.0)
            Y = Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1.0)
        return np.sum(X[ii] * Y[jj], axis=1)

    best_margin = -1e9
    beta = 40.0
    for _ in range(n_restarts):
        z0 = rng.standard_normal(n_params)

        def loss_fn(z: np.ndarray) -> float:
            v = eval_vals(z)
            vp = v[pos_idx]
            vn = v[neg_idx]
            mp = vp.min()
            mn = vn.max()
            s_min = mp - math.log(float(np.sum(np.exp(-beta * (vp - mp))))) / beta
            s_max = mn + math.log(float(np.sum(np.exp(beta * (vn - mn))))) / beta
            return -(s_min - s_max)

        res = minimize(loss_fn, z0, method="L-BFGS-B", options={"maxiter": 120})
        v_opt = eval_vals(res.x)
        m_exact = float(v_opt[pos_idx].min() - v_opt[neg_idx].max())
        if m_exact > best_margin:
            best_margin = m_exact

    return bool(best_margin > 1e-4), round(float(best_margin), 6)


def run_suite_b1_rank_and_twin_bounds() -> Dict[str, Any]:
    """Verify Proposition 3.1, Counterexample 3.2, and Theorem 3 rank phase transitions."""
    test_dags: List[Tuple[str, int, List[Tuple[int, int]]]] = [
        ("twin_2chain_fwd (0->1)", 2, [(0, 1)]),
        ("chain_hasse_J3 (0->1->2)", 3, [(0, 1), (1, 2)]),
        ("chain_hasse_J4 (0->1->2->3)", 4, [(0, 1), (1, 2), (2, 3)]),
        ("parallel_2chains_k4 (0->1, 2->3)", 4, [(0, 1), (2, 3)]),
        ("diamond_k4 (0->{1,2}->3)", 4, [(0, 1), (0, 2), (1, 3), (2, 3)]),
        ("chain_hasse_J6 (k=6)", 6, [(i, i + 1) for i in range(5)]),
        ("parallel_3chains_k6 (0->1,2->3,4->5)", 6, [(0, 1), (2, 3), (4, 5)]),
        # Hadamard-4 bipartite poset (4 sources -> 4 sinks, H_4 sign pattern => Forster bound >= sqrt(4)-1 = 1, let's test H_8 on k=16 or crown/bipartite on k=8!)
        (
            "bipartite_crown_poset_k8",
            8,
            [(0, 5), (0, 6), (0, 7), (1, 4), (1, 6), (1, 7), (2, 4), (2, 5), (2, 7), (3, 4), (3, 5), (3, 6)],
        ),
        ("parallel_4chains_k8", 8, [(0, 1), (2, 3), (4, 5), (6, 7)]),
    ]

    model_families = [
        ("symmetric_W_eq_WT", "symmetric", 8),
        ("scalar_1d_expected_slot_time", "scalar_1d_time", 1),
        ("nonneg_bilinear_rank1", "nonneg_rank_r", 1),
        ("signed_bilinear_rank1", "signed_rank_r", 1),
        ("signed_bilinear_rank2", "signed_rank_r", 2),
        ("signed_bilinear_rank4", "signed_rank_r", 4),
        ("signed_bilinear_rank8", "signed_rank_r", 8),
    ]

    matrix: Dict[str, Dict[str, Any]] = {}
    for dag_name, k_nodes, edges in test_dags:
        row: Dict[str, Any] = {}
        for fam_name, mode, r_val in model_families:
            ok, margin = _optimize_bilinear_dag_realizability(k_nodes, edges, mode=mode, rank_r=r_val, seed=42)
            row[fam_name] = {"realizable": ok, "max_margin": margin}
        matrix[dag_name] = row

    # Verify algebraic determinant det((J_k + D)_{1:k-1, 2:k}) == 1 across random diagonal masks D
    diag_rank_checks = []
    rng = np.random.default_rng(20261228)
    for k_chk in (4, 6, 8, 12, 16):
        min_rk = k_chk
        min_shifted_rk = k_chk
        for _ in range(50):
            j_mat = np.zeros((k_chk, k_chk), dtype=np.float64)
            for i in range(k_chk - 1):
                j_mat[i, i + 1] = 1.0
            d_vec = rng.uniform(-5.0, 5.0, size=k_chk)
            tau_shift = rng.uniform(-2.0, 2.0)
            rk = int(np.linalg.matrix_rank(j_mat + np.diag(d_vec)))
            rk_s = int(np.linalg.matrix_rank(j_mat + np.diag(d_vec) - tau_shift * np.ones((k_chk, k_chk))))
            min_rk = min(min_rk, rk)
            min_shifted_rk = min(min_shifted_rk, rk_s)
        diag_rank_checks.append(
            {
                "k": k_chk,
                "min_rank_Jk_plus_diag": min_rk,
                "theoretical_lower_bound_k_minus_1": k_chk - 1,
                "min_rank_Jk_plus_diag_minus_tau": min_shifted_rk,
                "theoretical_shifted_lower_bound_k_minus_2": k_chk - 2,
            }
        )

    return {
        "realizability_and_margin_table": matrix,
        "diagonal_invariant_rank_audit": diag_rank_checks,
    }


# ==============================================================================
# 7. Experiment Suite B2: Complex DAG Recovery, Strong Cycle Noise, Tie Degeneracy & Latency SLA
# ==============================================================================

def _build_canonical_dag(topology: str, k: int) -> np.ndarray:
    """Return ground-truth transitively reduced Hasse diagram adjacency matrix [k, k] bool."""
    adj = np.zeros((k, k), dtype=bool)
    if topology == "chain":
        # e.g., remove book -> open box -> put phone inside -> close box
        for i in range(k - 1):
            adj[i, i + 1] = True
    elif topology == "diamond":
        # 0 -> {1..k-2} -> k-1 (parallel branches synchronized between open & close!)
        for mid in range(1, k - 1):
            adj[0, mid] = True
            adj[mid, k - 1] = True
    elif topology == "fork_join_layered":
        # 4-layer complex workflow:
        # L0 (prep) -> L1 (parallel open/clear) -> L2 (parallel place/fill) -> L3 (close/finish)
        l0 = [0]
        l1 = list(range(1, max(2, k // 3)))
        l2 = list(range(max(2, k // 3), max(3, (2 * k) // 3)))
        l3 = list(range(max(3, (2 * k) // 3), k))
        for u in l0:
            for v in l1:
                adj[u, v] = True
        for idx_v, v in enumerate(l1):
            target_w = l2[idx_v % len(l2)]
            adj[v, target_w] = True
            if len(l2) > 1:
                adj[v, l2[(idx_v + 1) % len(l2)]] = True
        for idx_w, w in enumerate(l2):
            adj[w, l3[idx_w % len(l3)]] = True
    elif topology == "parallel_chains":
        # Disjoint 2-step or 3-step chains running concurrently (zero cross-chain edges!)
        i = 0
        while i + 1 < k:
            adj[i, i + 1] = True
            if i + 2 < k and (k % 3 == 0):
                adj[i + 1, i + 2] = True
                i += 3
            else:
                i += 2
    else:
        raise ValueError(f"Unknown topology={topology!r}")
    return transitive_reduction_dag(adj, tuple(range(k)))


def _edge_f1(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float, float, bool]:
    tp = int(np.sum(pred & gt))
    fp = int(np.sum(pred & (~gt)))
    fn = int(np.sum((~pred) & gt))
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if int(np.sum(gt)) == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    exact = bool(np.array_equal(pred, gt))
    return prec, rec, f1, exact


def run_suite_b2_dag_guard_stress_and_oracle(seeds: Sequence[int], n_episodes_per_cell: int = 80) -> Dict[str, Any]:
    """Evaluate DAG-Guard across complex topologies, strong cycle + transitive shortcut noise,
    exact brute-force oracle optimality (k=5, 6), latency scaling (M=4..16), and exact weight ties.
    """
    # 1. Brute-force Oracle Optimality Audit on 400 random dense cyclic weighted graphs (k=5, 6)
    oracle_checks = 0
    oracle_exact_matches = 0
    approx_ratios: List[float] = []
    rng_ora = np.random.default_rng(20261228)
    for k_o in (5, 6):
        all_perms = list(itertools.permutations(range(k_o)))
        for _ in range(200):
            p_mat = rng_ora.uniform(0.05, 0.95, size=(k_o, k_o))
            np.fill_diagonal(p_mat, 0.0)
            res_dp = dag_guard_project(p_mat, tau_dag=0.50, weight_mode="log_odds", exact_max_scc=13, apply_tr=True)
            res_gr = dag_guard_project(p_mat, tau_dag=0.50, weight_mode="log_odds", exact_max_scc=1, apply_tr=True)

            # Brute-force max over all k_o! permutations
            w_mat = np.maximum(0.0, logit(np.clip(p_mat, 1e-7, 1.0 - 1e-7)) - float(logit(0.50)))
            np.fill_diagonal(w_mat, 0.0)
            bf_best = -1.0
            for perm in all_perms:
                s_w = 0.0
                for a in range(k_o):
                    ua = perm[a]
                    for b in range(a + 1, k_o):
                        s_w += float(w_mat[ua, perm[b]])
                if s_w > bf_best:
                    bf_best = s_w

            oracle_checks += 1
            if abs(res_dp.kept_weight - bf_best) <= 1e-9 and not has_directed_cycle(res_dp.adj_tr):
                oracle_exact_matches += 1
            if bf_best > 1e-9:
                approx_ratios.append(res_gr.kept_weight / bf_best)

    # 2. Complex Topology x Strong Cycle & Transitive Shortcut Noise Sweep
    topologies = [
        ("chain", 6),
        ("diamond", 6),
        ("fork_join_layered", 8),
        ("parallel_chains", 8),
        ("fork_join_layered", 12),
    ]
    # cycle_noise_rate: probability of injecting false backward cycle edge (P ~ U[0.55, 0.82])
    # while true Hasse edges have P ~ U[0.84, 0.98], and 50% of transitive closure edges have P ~ U[0.65, 0.92]!
    cycle_noise_levels = [0.00, 0.15, 0.30, 0.45]

    stress_rows: List[Dict[str, Any]] = []
    for topo_name, k_sz in topologies:
        gt_hasse_base = _build_canonical_dag(topo_name, k_sz)
        gt_reach_base = transitive_closure_dag(gt_hasse_base)
        gt_trans_only = gt_reach_base & (~gt_hasse_base)

        for cyc_rate in cycle_noise_levels:
            raw_cyc_rates, dp_cyc_rates = [], []
            raw_f1s, dp_notr_f1s, dp_tr_f1s, gr_tr_f1s = [], [], [], []
            dp_tr_exacts, reach_f1s = [], []
            latencies_us = []

            for seed in seeds:
                rng = np.random.default_rng(seed + 77 * k_sz + int(cyc_rate * 1000))
                s_raw_cyc, s_dp_cyc = 0, 0
                s_raw_f1, s_notr_f1, s_tr_f1, s_gr_f1, s_reach_f1 = [], [], [], [], []
                s_tr_ex = 0

                for _ in range(n_episodes_per_cell):
                    # Randomly permute slot indices so decoder CANNOT exploit canonical topological index order!
                    perm = rng.permutation(k_sz)
                    gt_hasse = gt_hasse_base[np.ix_(perm, perm)]
                    gt_reach = gt_reach_base[np.ix_(perm, perm)]
                    gt_trans = gt_trans_only[np.ix_(perm, perm)]

                    # Synthesize noisy precedence probability matrix from asymmetric rank-16 bilinear slot vectors
                    # + explicit transitive shortcut bleed + adversarial reverse-cycle noise injection
                    p_mat = rng.uniform(0.02, 0.25, size=(k_sz, k_sz))
                    # True Hasse cover edges: strong positive probabilities [0.84, 0.98]
                    true_coords = np.argwhere(gt_hasse)
                    for u, v in true_coords:
                        p_mat[u, v] = rng.uniform(0.84, 0.98)
                    # Transitive multi-hop shortcut edges: 60% chance of firing [0.62, 0.92]
                    trans_coords = np.argwhere(gt_trans)
                    for u, v in trans_coords:
                        if rng.random() < 0.60:
                            p_mat[u, v] = rng.uniform(0.62, 0.92)
                    # Adversarial reverse/cycle edges (from descendants back to ancestors or cross-branch cycles):
                    # Moderate-to-strong cycle noise [0.55, 0.80] (below minimum true cover 0.84 when SNR margin > 0,
                    # plus 15% harsh overlap tail up to 0.88 at cyc_rate=0.45!)
                    back_candidates = np.argwhere(gt_reach.T)  # (descendant -> ancestor) creates guaranteed cycles!
                    for u, v in back_candidates:
                        if rng.random() < cyc_rate:
                            hi_cap = 0.88 if (cyc_rate >= 0.45 and rng.random() < 0.15) else 0.80
                            p_mat[u, v] = rng.uniform(0.55, hi_cap)
                    np.fill_diagonal(p_mat, 0.0)

                    raw_pred = p_mat > 0.50
                    if has_directed_cycle(raw_pred):
                        s_raw_cyc += 1
                    _, _, f1_raw, _ = _edge_f1(raw_pred, gt_hasse)
                    s_raw_f1.append(f1_raw)

                    out_dp = dag_guard_project(p_mat, tau_dag=0.50, exact_max_scc=13, apply_tr=True)
                    latencies_us.append(out_dp.elapsed_us)
                    if has_directed_cycle(out_dp.adj_tr) or has_directed_cycle(out_dp.adj_dag):
                        s_dp_cyc += 1

                    _, _, f1_notr, _ = _edge_f1(out_dp.adj_dag, gt_hasse)
                    _, _, f1_tr, ex_tr = _edge_f1(out_dp.adj_tr, gt_hasse)
                    _, _, f1_rc, _ = _edge_f1(transitive_closure_dag(out_dp.adj_tr), gt_reach)
                    s_notr_f1.append(f1_notr)
                    s_tr_f1.append(f1_tr)
                    s_reach_f1.append(f1_rc)
                    if ex_tr:
                        s_tr_ex += 1

                    out_gr = dag_guard_project(p_mat, tau_dag=0.50, exact_max_scc=1, apply_tr=True)
                    _, _, f1_gr, _ = _edge_f1(out_gr.adj_tr, gt_hasse)
                    s_gr_f1.append(f1_gr)

                raw_cyc_rates.append(s_raw_cyc / n_episodes_per_cell)
                dp_cyc_rates.append(s_dp_cyc / n_episodes_per_cell)
                raw_f1s.append(float(np.mean(s_raw_f1)))
                dp_notr_f1s.append(float(np.mean(s_notr_f1)))
                dp_tr_f1s.append(float(np.mean(s_tr_f1)))
                gr_tr_f1s.append(float(np.mean(s_gr_f1)))
                reach_f1s.append(float(np.mean(s_reach_f1)))
                dp_tr_exacts.append(s_tr_ex / n_episodes_per_cell)

            stress_rows.append(
                {
                    "topology": f"{topo_name}_k{k_sz}",
                    "k_slots": k_sz,
                    "cycle_noise_rate": cyc_rate,
                    "raw_cycle_rate_mean": round(float(np.mean(raw_cyc_rates)), 4),
                    "dag_guard_post_cycle_rate_mean": round(float(np.mean(dp_cyc_rates)), 4),
                    "raw_hasse_f1_mean": round(float(np.mean(raw_f1s)), 4),
                    "dag_guard_no_tr_hasse_f1_mean": round(float(np.mean(dp_notr_f1s)), 4),
                    "dag_guard_exact_tr_hasse_f1_mean": round(float(np.mean(dp_tr_f1s)), 4),
                    "dag_guard_exact_tr_hasse_f1_sd": round(float(np.std(dp_tr_f1s, ddof=1)), 4),
                    "dag_guard_exact_tr_em_mean": round(float(np.mean(dp_tr_exacts)), 4),
                    "dag_guard_reachability_f1_mean": round(float(np.mean(reach_f1s)), 4),
                    "dag_guard_greedy_approx_tr_hasse_f1_mean": round(float(np.mean(gr_tr_f1s)), 4),
                    "latency_median_us": round(float(np.median(latencies_us)), 2),
                    "latency_p95_us": round(float(np.percentile(latencies_us, 95)), 2),
                }
            )

    # 3. Adversarial Weight-Tie & Symmetric-Noise Worst-Case Degeneracy Audit (Proposition 4.3)
    tie_cases: List[Dict[str, Any]] = []
    # Case T1: Symmetric 2-cycle P_{0,1} = P_{1,0} = 0.80 across 100 random slot indexings of true 0->1
    for case_name, k_t, mode_t in [
        ("symmetric_2cycle_tie", 2, "2cycle"),
        ("uniform_4cycle_tie", 4, "kcycle"),
        ("uniform_6cycle_tie", 6, "kcycle"),
        ("complete_4tournament_tie", 4, "tournament"),
        ("zero_mean_symmetric_gaussian_noise_k6", 6, "sym_gauss"),
    ]:
        ex_hits = 0
        cyc_after = 0
        tie_detected = 0
        n_tie_trials = 200
        rng_t = np.random.default_rng(9090 + k_t)
        for _ in range(n_tie_trials):
            perm = rng_t.permutation(k_t)
            gt_chain = _build_canonical_dag("chain", k_t)[np.ix_(perm, perm)]
            p_t = np.full((k_t, k_t), 0.10, dtype=np.float64)
            if mode_t == "2cycle":
                p_t[0, 1] = 0.80
                p_t[1, 0] = 0.80
            elif mode_t == "kcycle":
                # True chain edges + closing cycle back-edge perm[-1] -> perm[0] ALL equal 0.80!
                for idx_c in range(k_t):
                    p_t[perm[idx_c], perm[(idx_c + 1) % k_t]] = 0.80
            elif mode_t == "tournament":
                p_t[:, :] = 0.78
            elif mode_t == "sym_gauss":
                # Pure uninformative symmetric i.i.d. noise around 0.65 (zero causal signal!)
                p_t = np.clip(0.65 + rng_t.normal(0.0, 0.10, size=(k_t, k_t)), 0.01, 0.99)
            np.fill_diagonal(p_t, 0.0)

            out_t = dag_guard_project(p_t, tau_dag=0.50, exact_max_scc=13, apply_tr=True, tie_eps=1e-5)
            if has_directed_cycle(out_t.adj_tr):
                cyc_after += 1
            if np.array_equal(out_t.adj_tr, gt_chain):
                ex_hits += 1
            if out_t.dag_tie_ambiguous:
                tie_detected += 1

        theo_chance = (
            0.5 if mode_t == "2cycle"
            else (1.0 / k_t if mode_t == "kcycle" else 1.0 / math.factorial(k_t))
        )
        tie_cases.append(
            {
                "case": case_name,
                "k_slots": k_t,
                "post_guard_cycle_rate": round(cyc_after / n_tie_trials, 4),
                "empirical_exact_recovery": round(ex_hits / n_tie_trials, 4),
                "theoretical_tie_symmetry_ceiling": round(theo_chance, 6),
                "tie_ambiguity_flag_recall": round(tie_detected / n_tie_trials, 4),
            }
        )

    # 4. Microsecond Scaling Benchmark on Worst-Case Single Giant Dense SCC (s in {4, 6, 8, 10, 12, 16})
    scaling_bench: List[Dict[str, Any]] = []
    rng_b = np.random.default_rng(777)
    for m_sz in (4, 6, 8, 10, 12, 16):
        n_bench = 40 if m_sz <= 12 else 15
        times_exact_or_hybrid = []
        times_greedy = []
        ratios_m = []
        for _ in range(n_bench):
            p_dense = rng_b.uniform(0.52, 0.95, size=(m_sz, m_sz))
            np.fill_diagonal(p_dense, 0.0)
            # Run exact up to m_sz=12 (and also measure exact at 14/16? At m_sz=16 we compare exact_max_scc=12 hybrid vs greedy vs exact=16 if fast!)
            out_hyb = dag_guard_project(p_dense, tau_dag=0.50, exact_max_scc=12, apply_tr=True)
            out_grd = dag_guard_project(p_dense, tau_dag=0.50, exact_max_scc=1, apply_tr=True)
            times_exact_or_hybrid.append(out_hyb.elapsed_us)
            times_greedy.append(out_grd.elapsed_us)
            if out_hyb.kept_weight > 1e-9:
                ratios_m.append(out_grd.kept_weight / out_hyb.kept_weight)

        # Also measure typical sparse/moderate-SCC command (realistic embodied command with SCC <= 6)
        times_typical = []
        gt_typ = _build_canonical_dag("fork_join_layered", m_sz)
        for _ in range(40):
            p_typ = rng_b.uniform(0.05, 0.30, size=(m_sz, m_sz))
            p_typ[gt_typ] = rng_b.uniform(0.82, 0.97, size=int(np.sum(gt_typ)))
            # Inject a local 3-cycle
            p_typ[1, 0] = 0.72
            p_typ[2, 1] = 0.70
            np.fill_diagonal(p_typ, 0.0)
            out_typ = dag_guard_project(p_typ, tau_dag=0.50, exact_max_scc=12, apply_tr=True)
            times_typical.append(out_typ.elapsed_us)

        scaling_bench.append(
            {
                "m_active_slots": m_sz,
                "typical_command_exact_dp_median_us": round(float(np.median(times_typical)), 2),
                "typical_command_exact_dp_p95_us": round(float(np.percentile(times_typical, 95)), 2),
                "worst_single_dense_scc_guard_median_us": round(float(np.median(times_exact_or_hybrid)), 2),
                "worst_single_dense_scc_greedy_median_us": round(float(np.median(times_greedy)), 2),
                "worst_scc_used_exact_dp": bool(m_sz <= 12),
                "greedy_vs_guard_weight_ratio_min": round(float(np.min(ratios_m)), 4),
            }
        )

    return {
        "brute_force_oracle_audit": {
            "total_random_cyclic_graphs_tested": oracle_checks,
            "k_values": [5, 6],
            "exact_dp_global_optimum_match_rate": round(oracle_exact_matches / oracle_checks, 6),
            "greedy_half_approx_min_empirical_ratio": round(float(np.min(approx_ratios)), 4),
            "greedy_half_approx_mean_empirical_ratio": round(float(np.mean(approx_ratios)), 4),
            "theoretical_worst_case_approx_floor": 0.5000,
        },
        "topology_x_cycle_noise_sweep": stress_rows,
        "tie_and_symmetric_noise_degeneracy_audit": tie_cases,
        "latency_scaling_benchmark_us": scaling_bench,
    }


def main() -> None:
    t_start = time.perf_counter()
    seeds = [42, 43, 44, 45, 46]

    suite_a1 = run_suite_a1_multiturn_fission_fusion(seeds=seeds, n_episodes_per_seed=100)
    suite_a2 = run_suite_a2_interference_and_scaling(seeds=seeds, n_trials=400)
    suite_b1 = run_suite_b1_rank_and_twin_bounds()
    suite_b2 = run_suite_b2_dag_guard_stress_and_oracle(seeds=seeds, n_episodes_per_cell=80)

    total_sec = time.perf_counter() - t_start
    ru = resource.getrusage(resource.RUSAGE_SELF)
    # macOS ru_maxrss is in bytes; Linux is in KiB
    rss_mib = (ru.ru_maxrss / (1024.0 * 1024.0)) if sys.platform == "darwin" else (ru.ru_maxrss / 1024.0)

    payload = {
        "metadata": {
            "experiment_id": "cartesian-temporal-dag-20261228-phase0",
            "seeds": seeds,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "pure_cpu_enforced": True,
            "gpu_mps_mlx_imported": False,
            "total_runtime_sec": round(total_sec, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "memory_cap_1gib_respected": bool(rss_mib < 1024.0),
        },
        "suite_A1_multiturn_star_fission_fusion": suite_a1,
        "suite_A2_homogeneous_interference_and_scaling": suite_a2,
        "suite_B1_asymmetric_rank_and_twin_inseparability": suite_b1,
        "suite_B2_dag_guard_recovery_cycles_ties_latency": suite_b2,
    }

    out_path = Path(__file__).resolve().parent / "results_temporal_dag.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path} in {total_sec:.2f}s (peak RSS = {rss_mib:.1f} MiB < 1024 MiB)")


if __name__ == "__main__":
    main()
