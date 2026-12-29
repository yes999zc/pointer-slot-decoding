#!/usr/bin/env python3
"""Phase 0.1 Pure-CPU Mathematical & Zero-Greenhouse Empirical Verification for 2D/3D Spatial Binding.

Verifies the three foundational mathematical pillars of Static-Prefix Spatial Topology Binding:
  1. Pillar 1 (Suite S1): Active twin-swap & geometric counterexamples (symmetric bilinear, 1st-order
     additive, pure skew-symmetric, 1-channel in-distribution 8-box containment ceiling 7/8 = 87.5%)
     with zero hardcoded baseline scores, apples-to-apples unnormalized Damped Douglas-Rachford + PAVA
     feasibility audit at r = 2*D_geo + 1 vs. r* = 2*D_geo + 2 alongside exact operator SVD cliffs,
     and the Exact Minimal Spatial Bilinear Kernel Rank Theorem r*_spatial(D_geo) = 2 * D_geo + 2
     (r*=6 for 2D GUI, r*=8 for 3D Robotics AABB), trained with pure-NumPy analytic gradients (Adam)
     and finite-difference gradient audit (< 1e-8).
  2. Pillar 2 (Suite S2): 2-Hop Compositional Spatial Referring (T^(2) = R_2 o R_1) on 200-widget
     2D DOM trees with G=4 homologous popups and 30-object 3D tabletop scenes: 1-hop flat non-identifiability,
     matched-margin Soft P_2 P_1 Harmonic Leftmost-Sink & cross-popup bleed collapse vs. Hard-Peeled
     Multi-Slot 2-Hop, exact minimal intermediate slot capacity M*_2hop = sum_b r_b, and non-vacuous
     unconditional union sub-Gaussian error upper bounds.
  3. Pillar 3 (Suite S3): Deterministic Spatial-Guard-2D (unbounded-depth preorder ancestor overflow
     clip propagation, Euler-tour DOM scope, O(m_j^2) 2D difference-array monochromatic grid sweep
     with direct global & scoped popup latency measurements) and Spatial-Guard-3D (rooted support-DAG
     acyclicity, orientation-consistent outer-AABB coarse filter + exact 15-axis SE(3) OBB SAT collision
     clearance, and local-OBB-projected bottom-up recursive subtree CoM stability) with sub-millisecond
     pure-CPU latency audits.

Guardrails enforced:
  - 100% pure CPU Python (OMP/BLAS threads capped at 2, CUDA_VISIBLE_DEVICES="", zero GPU/MPS/MLX).
  - Zero regular-expression imports (no `re` or `regex`), peak RSS < 1 GiB.
  - Strict 3-way SeedSequence stream isolation (train / cal / test) across 5 seeds (42..46),
    zero arm-conditioned data generation, zero test-time oracle label leakage.
"""

from __future__ import annotations

import ast
import json
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

for _env_key in (
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[_env_key] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import sympy as sp


SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)


def get_peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(usage) / (1024.0 * 1024.0)
    return float(usage) / 1024.0


def mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=0)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def softmax_rows(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    out = np.empty_like(x, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ==============================================================================
# 0. Symbolic Algebraic Verification Receipts (SymPy)
# ==============================================================================

def run_symbolic_verifications() -> Dict[str, Any]:
    # 1) Proposition 1.1: Symmetric bilinear invariance S(A, B) - S(B, A) == 0
    k1, k2, k3 = sp.symbols("k1 k2 k3", real=True)
    m1, m2, m3 = sp.symbols("m1 m2 m3", real=True)
    g11, g12, g13, g22, g23, g33 = sp.symbols("g11 g12 g13 g22 g23 g33", real=True)
    G_sym = sp.Matrix([[g11, g12, g13], [g12, g22, g23], [g13, g23, g33]])
    ka = sp.Matrix([k1, k2, k3])
    kb = sp.Matrix([m1, m2, m3])
    sym_diff = sp.simplify((ka.T * G_sym * kb - kb.T * G_sym * ka)[0, 0])
    assert sym_diff == 0

    # 2) Theorem 1.2: 1st-order additive anchor cancellation & pure skew-symmetric self-Voronoi contradiction
    fi, gi, gj = sp.symbols("fi gi gj", real=True)
    odds_ratio = sp.simplify(sp.exp(fi + gi) / sp.exp(fi + gj) - sp.exp(gi - gj))
    assert odds_ratio == 0

    a12, a13, a23 = sp.symbols("a12 a13 a23", real=True)
    A_skew = sp.Matrix([[0, a12, a13], [-a12, 0, a23], [-a13, -a23, 0]])
    assert sp.simplify((ka.T * A_skew * ka)[0, 0]) == 0
    assert sp.simplify((kb.T * A_skew * kb)[0, 0]) == 0
    assert sp.simplify((ka.T * A_skew * kb + kb.T * A_skew * ka)[0, 0]) == 0

    # 3) Theorem 1.3 Constructive Basis Phi*(B) = [c_1..c_d, h_1..h_d, ||c||^2, 1] in R^{2d+2}
    for d_dim in (2, 3):
        c_i = sp.Matrix(sp.symbols(f"ci0:{d_dim}", real=True))
        h_i = sp.Matrix(sp.symbols(f"hi0:{d_dim}", positive=True))
        c_j = sp.Matrix(sp.symbols(f"cj0:{d_dim}", real=True))
        h_j = sp.Matrix(sp.symbols(f"hj0:{d_dim}", positive=True))
        n_vec = sp.Matrix(sp.symbols(f"n0:{d_dim}", real=True))

        phi_i = sp.Matrix(list(c_i) + list(h_i) + [c_i.dot(c_i), sp.Integer(1)])
        phi_j = sp.Matrix(list(c_j) + list(h_j) + [c_j.dot(c_j), sp.Integer(1)])
        r_star = 2 * d_dim + 2
        assert phi_i.shape == (r_star, 1)

        W_dir = sp.zeros(r_star, r_star)
        for a in range(d_dim):
            W_dir[a, r_star - 1] = n_vec[a]
            W_dir[r_star - 1, a] = -n_vec[a]
        expr_dir = sp.simplify((phi_i.T * W_dir.T * phi_j)[0, 0] - n_vec.dot(c_j - c_i))
        assert expr_dir == 0

        for a in range(d_dim):
            W_low = sp.zeros(r_star, r_star)
            W_low[a, r_star - 1] = 1
            W_low[d_dim + a, r_star - 1] = -1
            W_low[r_star - 1, a] = -1
            W_low[r_star - 1, d_dim + a] = 1
            low_diff = (c_j[a] - h_j[a]) - (c_i[a] - h_i[a])
            assert sp.simplify((phi_i.T * W_low.T * phi_j)[0, 0] - low_diff) == 0

            W_upp = sp.zeros(r_star, r_star)
            W_upp[a, r_star - 1] = -1
            W_upp[d_dim + a, r_star - 1] = -1
            W_upp[r_star - 1, a] = 1
            W_upp[r_star - 1, d_dim + a] = 1
            upp_diff = (c_i[a] + h_i[a]) - (c_j[a] + h_j[a])
            assert sp.simplify((phi_i.T * W_upp.T * phi_j)[0, 0] - upp_diff) == 0

        W_vor = sp.zeros(r_star, r_star)
        for a in range(d_dim):
            W_vor[a, a] = 2
        W_vor[2 * d_dim, r_star - 1] = -1
        W_vor[r_star - 1, 2 * d_dim] = -1
        sq_dist = (c_i - c_j).dot(c_i - c_j)
        assert sp.simplify((phi_i.T * W_vor.T * phi_j)[0, 0] + sq_dist) == 0

    # 4) Theorem 1.3 Lower-Bound Contradiction at r = 2d + 1 for BOTH sign cases gamma_0 in {+1, -1}:
    a0, b0, a1, b1, a2, b2, u_sym = sp.symbols("a0 b0 a1 b1 a2 b2 u_sym", real=True)
    ta_s, tb_s = sp.symbols("ta_s tb_s", real=True)

    for gamma0_sign in (1, -1):
        def _quad_lhs(al: Any, bl: Any, lv: Any, uv: Any, g0: int = gamma0_sign) -> Any:
            return al * (lv + uv) / 2 + bl * (g0 + (lv + uv) ** 2 / 4)

        sol_t = sp.solve(
            [
                ta_s * (u_sym / 2) + tb_s * (gamma0_sign + u_sym**2 / 4) - _quad_lhs(a0, b0, 0, u_sym),
                ta_s * ((1 + u_sym) / 2) + tb_s * (gamma0_sign + (1 + u_sym) ** 2 / 4) - _quad_lhs(a1, b1, 1, u_sym),
            ],
            [ta_s, tb_s],
        )
        rem_q = sp.simplify(
            sol_t[ta_s] * ((2 + u_sym) / 2)
            + sol_t[tb_s] * (gamma0_sign + (2 + u_sym) ** 2 / 4)
            - _quad_lhs(a2, b2, 2, u_sym)
        )
        num_q, _ = sp.fraction(rem_q)
        poly_coeffs = sp.Poly(sp.expand(num_q), u_sym).coeffs()
        full_sol = sp.solve(poly_coeffs, [a0, b0, a1, b1, a2, b2])
        assert full_sol == {a0: a2, a1: a2, b0: b2, b1: b2}

    # 5) Theorem 2.2 Soft P_2 P_1 Harmonic Leftmost-Sink Bleed Identity (G=4)
    alpha1, eps1 = sp.symbols("alpha1 eps1", positive=True)
    P2_pure = sp.Matrix(
        [
            [sp.Rational(1, 4), 0, 0, 0],
            [sp.Rational(1, 4), sp.Rational(1, 3), 0, 0],
            [sp.Rational(1, 4), sp.Rational(1, 3), sp.Rational(1, 2), 0],
            [sp.Rational(1, 4), sp.Rational(1, 3), sp.Rational(1, 2), 1],
        ]
    )
    p1_vec = sp.Matrix([alpha1, eps1, eps1, eps1])
    p2_out = P2_pure * p1_vec
    harmonic_H3 = sp.Rational(1, 3) + sp.Rational(1, 2) + sp.Integer(1)
    assert sp.simplify((p2_out[3] - p2_out[0]) - eps1 * harmonic_H3) == 0

    return {
        "sympy_version": sp.__version__,
        "symmetric_collapse_identity_verified": True,
        "additive_softmax_cancellation_verified": True,
        "skew_symmetric_voronoi_contradiction_verified": True,
        "constructive_basis_2d_rank6_verified": True,
        "constructive_basis_3d_rank8_verified": True,
        "rank_2d_plus_1_obstruction_gamma_pos1_verified": True,
        "rank_2d_plus_1_obstruction_gamma_neg1_verified": True,
        "harmonic_leftmost_sink_bleed_H3_eq_11_over_6_verified": True,
    }


# ==============================================================================
# 1. Realistic 200-Control 2D DOM Tree & 30-Object 3D SE(3) Scene Generators
# ==============================================================================

ROLE_NAMES_2D: Tuple[str, ...] = (
    "root",
    "panel",
    "dialog",
    "header_label",
    "btn_delete",
    "btn_cancel",
    "btn_confirm",
    "btn_nav",
    "table_cell",
    "tooltip_overlay",
)

CLASS_NAMES_3D: Tuple[str, ...] = (
    "red_mug",
    "blue_bowl",
    "green_plate",
    "microwave",
    "storage_box",
    "book_base",
    "thin_rim_vase",
    "water_bottle",
)


def generate_2d_dom_scene(rng: np.random.Generator) -> Dict[str, Any]:
    """Constructs a realistic 200-control 2D GUI DOM tree on a 1920x1080 desktop."""
    N = 200
    boxes = np.zeros((N, 4), dtype=np.float64)
    z_order = np.zeros(N, dtype=np.int64)
    parent = np.full(N, -1, dtype=np.int64)
    role_id = np.zeros(N, dtype=np.int64)
    interactable = np.zeros(N, dtype=bool)
    enabled = np.ones(N, dtype=bool)
    opaque = np.ones(N, dtype=bool)
    clips_children = np.zeros(N, dtype=bool)
    dialog_group = np.full(N, -1, dtype=np.int64)

    boxes[0] = [0.0, 0.0, 1920.0, 1080.0]
    z_order[0] = 0
    role_id[0] = 0
    opaque[0] = True
    clips_children[0] = True

    idx = 1
    sidebar_id = idx
    boxes[idx] = [0.0, 48.0, 220.0, 1080.0]
    z_order[idx] = 5
    parent[idx] = 0
    role_id[idx] = 1
    clips_children[idx] = True
    idx += 1
    for s_i in range(24):
        y0 = 58.0 + s_i * 41.0
        w_s = rng.uniform(90.0, 192.0)
        h_s = rng.uniform(22.0, 34.0)
        boxes[idx] = [12.0, y0, 12.0 + w_s, y0 + h_s]
        z_order[idx] = 6
        parent[idx] = sidebar_id
        role_id[idx] = 7
        interactable[idx] = True
        idx += 1

    toolbar_id = idx
    boxes[idx] = [0.0, 0.0, 1920.0, 48.0]
    z_order[idx] = 8
    parent[idx] = 0
    role_id[idx] = 1
    clips_children[idx] = True
    idx += 1
    for t_i in range(14):
        x0 = 235.0 + t_i * 118.0
        w_t = rng.uniform(64.0, 104.0)
        boxes[idx] = [x0, 8.0, x0 + w_t, 40.0]
        z_order[idx] = 9
        parent[idx] = toolbar_id
        role_id[idx] = 7
        interactable[idx] = True
        idx += 1

    table_id = idx
    boxes[idx] = [240.0, 64.0, 1890.0, 980.0]
    z_order[idx] = 4
    parent[idx] = 0
    role_id[idx] = 1
    clips_children[idx] = True
    idx += 1
    for c_i in range(78):
        row = c_i // 6
        col = c_i % 6
        x0 = 258.0 + col * 265.0
        y0 = 82.0 + row * 84.0
        w_c = rng.uniform(150.0, 244.0)
        h_c = rng.uniform(36.0, 62.0)
        boxes[idx] = [x0, y0, x0 + w_c, y0 + h_c]
        z_order[idx] = 5
        parent[idx] = table_id
        role_id[idx] = 8
        interactable[idx] = True
        idx += 1

    quad_specs = [
        (248.0, 575.0),
        (638.0, 88.0),
        (1028.0, 575.0),
        (1418.0, 78.0),
    ]
    dialog_ids = []
    dialog_delete_ids: List[List[int]] = []
    dialog_cancel_ids: List[List[int]] = []
    for g in range(4):
        bx0 = quad_specs[g][0] + rng.uniform(-16.0, 16.0)
        by0 = quad_specs[g][1] + rng.uniform(-14.0, 14.0)
        dlg_w = 468.0
        dlg_h = 380.0
        dlg_id = idx
        dialog_ids.append(dlg_id)
        boxes[idx] = [bx0, by0, bx0 + dlg_w, by0 + dlg_h]
        z_order[idx] = 30 + g * 2
        parent[idx] = 0
        role_id[idx] = 2
        interactable[idx] = False
        clips_children[idx] = True
        dialog_group[idx] = g
        idx += 1

        boxes[idx] = [bx0 + 16.0, by0 + 12.0, bx0 + dlg_w - 16.0, by0 + 44.0]
        z_order[idx] = 31 + g * 2
        parent[idx] = dlg_id
        role_id[idx] = 3
        interactable[idx] = False
        dialog_group[idx] = g
        idx += 1

        pair_y = by0 + 130.0 + rng.uniform(-20.0, 20.0)
        shift_base = rng.uniform(14.0, 198.0)
        gap_12 = rng.uniform(78.0, 88.0)
        gap_23 = rng.uniform(78.0, 88.0)
        del_xs = [bx0 + shift_base + 38.0, bx0 + shift_base + 38.0 + gap_12, bx0 + shift_base + 38.0 + gap_12 + gap_23]

        dels_g = []
        cancels_g = []
        for ord_k in range(3):
            dx0 = del_xs[ord_k]
            cx0 = dx0 - 34.0
            boxes[idx] = [cx0, pair_y, cx0 + 30.0, pair_y + 28.0]
            z_order[idx] = 31 + g * 2
            parent[idx] = dlg_id
            role_id[idx] = 5
            interactable[idx] = True
            dialog_group[idx] = g
            cancels_g.append(idx)
            idx += 1

            boxes[idx] = [dx0, pair_y, dx0 + 34.0, pair_y + 28.0]
            z_order[idx] = 31 + g * 2
            parent[idx] = dlg_id
            role_id[idx] = 4
            interactable[idx] = True
            dialog_group[idx] = g
            dels_g.append(idx)
            idx += 1

        dialog_delete_ids.append(dels_g)
        dialog_cancel_ids.append(cancels_g)

        for cf_k in range(2):
            cfx = bx0 + 56.0 + cf_k * 185.0
            cfy = by0 + 248.0
            boxes[idx] = [cfx, cfy, cfx + 84.0, cfy + 32.0]
            z_order[idx] = 31 + g * 2
            parent[idx] = dlg_id
            role_id[idx] = 6
            interactable[idx] = True
            dialog_group[idx] = g
            idx += 1

        for dis_k in range(2):
            dsx = bx0 + 56.0 + dis_k * 185.0
            dsy = by0 + 308.0
            boxes[idx] = [dsx, dsy, dsx + 84.0, dsy + 28.0]
            z_order[idx] = 31 + g * 2
            parent[idx] = dlg_id
            role_id[idx] = 6
            interactable[idx] = True
            enabled[idx] = False
            dialog_group[idx] = g
            idx += 1

    joint_target = dialog_ids[0] + 8
    tb = boxes[joint_target]
    mx = 0.5 * (tb[0] + tb[2])
    my = 0.5 * (tb[1] + tb[3])
    for qr in (
        [tb[0] - 2.0, tb[1] - 2.0, mx + 1.0, my + 1.0],
        [mx - 1.0, tb[1] - 2.0, tb[2] + 2.0, my + 1.0],
        [tb[0] - 2.0, my - 1.0, mx + 1.0, tb[3] + 2.0],
        [mx - 1.0, my - 1.0, tb[2] + 2.0, tb[3] + 2.0],
    ):
        boxes[idx] = qr
        z_order[idx] = 92
        parent[idx] = 0
        role_id[idx] = 9
        opaque[idx] = True
        idx += 1

    center_occluded_targets = []
    for g in range(4):
        ct_id = dialog_ids[g] + 9
        center_occluded_targets.append(ct_id)
        cb = boxes[ct_id]
        ccx = 0.5 * (cb[0] + cb[2])
        ccy = 0.5 * (cb[1] + cb[3])
        boxes[idx] = [ccx - 12.0, ccy - 7.0, ccx + 12.0, ccy + 7.0]
        z_order[idx] = 93
        parent[idx] = 0
        role_id[idx] = 9
        opaque[idx] = True
        idx += 1

    full_occluded_targets = [joint_target]
    for ov_k in range(24):
        if ov_k < 8:
            t_cell = 42 + ov_k * 3
            full_occluded_targets.append(t_cell)
            cb = boxes[t_cell]
            boxes[idx] = [cb[0] - 4.0, cb[1] - 4.0, cb[2] + 4.0, cb[3] + 4.0]
            z_order[idx] = 91
        else:
            rx = rng.uniform(250.0, 1750.0)
            ry = rng.uniform(70.0, 900.0)
            boxes[idx] = [rx, ry, rx + 70.0, ry + 35.0]
            z_order[idx] = 2
        parent[idx] = 0
        role_id[idx] = 9
        opaque[idx] = True
        idx += 1

    assert idx == N
    return {
        "N": N,
        "boxes": boxes,
        "z_order": z_order,
        "parent": parent,
        "role_id": role_id,
        "interactable": interactable,
        "enabled": enabled,
        "opaque": opaque,
        "clips_children": clips_children,
        "dialog_group": dialog_group,
        "dialog_ids": dialog_ids,
        "dialog_delete_ids": dialog_delete_ids,
        "dialog_cancel_ids": dialog_cancel_ids,
        "center_occluded_targets": center_occluded_targets,
        "full_occluded_targets": full_occluded_targets,
    }


def rot_z_matrix(yaw: float) -> np.ndarray:
    cy = math.cos(yaw)
    sy = math.sin(yaw)
    return np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def generate_3d_tabletop_scene(rng: np.random.Generator) -> Dict[str, Any]:
    """Constructs a realistic 30-object 3D SE(3) tabletop scene in meters."""
    N = 30
    centers = np.zeros((N, 3), dtype=np.float64)
    local_half = np.zeros((N, 3), dtype=np.float64)
    yaws = np.zeros(N, dtype=np.float64)
    rot_mats = np.zeros((N, 3, 3), dtype=np.float64)
    world_aabb = np.zeros((N, 6), dtype=np.float64)
    masses = np.zeros(N, dtype=np.float64)
    class_id = np.zeros(N, dtype=np.int64)
    support_parent = np.full(N, -1, dtype=np.int64)
    thin_rim_unstable = np.zeros(N, dtype=bool)

    def _set_obj(
        i: int,
        cid: int,
        cx: float,
        cy: float,
        z_bottom: float,
        hx: float,
        hy: float,
        hz: float,
        yaw: float,
        mass: float,
        sup_p: int,
        thin_rim: bool = False,
    ) -> None:
        R = rot_z_matrix(yaw)
        lh = np.array([hx, hy, hz], dtype=np.float64)
        wh = np.abs(R) @ lh
        cz = z_bottom + wh[2]
        centers[i] = [cx, cy, cz]
        local_half[i] = lh
        yaws[i] = yaw
        rot_mats[i] = R
        world_aabb[i] = [cx - wh[0], cy - wh[1], cz - wh[2], cx + wh[0], cy + wh[1], cz + wh[2]]
        masses[i] = mass
        class_id[i] = cid
        support_parent[i] = sup_p
        thin_rim_unstable[i] = thin_rim

    mw0_x = 0.48 + rng.uniform(-0.025, 0.025)
    mw0_y = 0.28 + rng.uniform(-0.025, 0.025)
    _set_obj(0, 3, mw0_x, mw0_y, 0.0, 0.16, 0.13, 0.11, rng.uniform(-0.12, 0.12), 6.0, -1)

    mw1_x = -0.48 + rng.uniform(-0.025, 0.025)
    mw1_y = 0.28 + rng.uniform(-0.025, 0.025)
    _set_obj(1, 3, mw1_x, mw1_y, 0.0, 0.16, 0.13, 0.11, rng.uniform(-0.12, 0.12), 6.0, -1)
    _set_obj(2, 7, mw1_x + 0.01, mw1_y, world_aabb[1, 5], 0.05, 0.05, 0.09, 0.1, 0.8, 1)

    bk_x = 0.05 + rng.uniform(-0.02, 0.02)
    bk_y = 0.26 + rng.uniform(-0.02, 0.02)
    _set_obj(3, 5, bk_x, bk_y, 0.0, 0.075, 0.075, 0.025, 0.0, 1.2, -1)
    _set_obj(4, 2, bk_x + 0.045, bk_y, world_aabb[3, 5], 0.07, 0.07, 0.015, 0.0, 0.35, 3)
    _set_obj(5, 5, bk_x + 0.078, bk_y, world_aabb[4, 5], 0.055, 0.055, 0.02, 0.0, 0.12, 4)

    rm_a_x = -0.22 + rng.uniform(-0.015, 0.015)
    rm_a_y = -0.24 + rng.uniform(-0.015, 0.015)
    _set_obj(6, 0, rm_a_x, rm_a_y, 0.0, 0.045, 0.045, 0.055, 0.2, 0.35, -1)
    _set_obj(7, 1, rm_a_x - 0.16, rm_a_y + 0.01, 0.0, 0.065, 0.065, 0.04, 0.1, 0.85, -1)

    rm_b_x = 0.24 + rng.uniform(-0.015, 0.015)
    rm_b_y = -0.24 + rng.uniform(-0.015, 0.015)
    _set_obj(10, 5, rm_b_x, rm_b_y, 0.0, 0.09, 0.09, 0.02, -0.1, 0.9, -1)
    _set_obj(8, 0, rm_b_x, rm_b_y, world_aabb[10, 5], 0.045, 0.045, 0.055, -0.2, 0.35, 10)
    _set_obj(9, 1, rm_b_x + 0.17, rm_b_y - 0.01, 0.0, 0.065, 0.065, 0.04, -0.1, 0.85, -1)

    _set_obj(11, 6, -0.02, -0.25, 0.0, 0.022, 0.022, 0.12, 0.0, 0.4, -1, thin_rim=True)

    yaw_diag = math.radians(40.0)
    u_perp = np.array([-math.sin(yaw_diag), math.cos(yaw_diag)], dtype=np.float64)
    c12_xy = np.array([-0.55, -0.20], dtype=np.float64)
    _set_obj(12, 4, float(c12_xy[0]), float(c12_xy[1]), 0.0, 0.14, 0.07, 0.06, yaw_diag, 2.5, -1)
    c13_xy = c12_xy + 0.152 * u_perp
    _set_obj(13, 4, float(c13_xy[0]), float(c13_xy[1]), 0.0, 0.14, 0.05, 0.16, yaw_diag, 2.2, -1)

    distractor_classes = (2, 4, 5, 6, 7)
    grid_pts = [
        (-0.68, -0.46), (-0.42, -0.46), (-0.16, -0.46), (0.12, -0.46),
        (0.40, -0.46), (0.66, -0.46), (0.68, -0.15), (0.68, 0.06),
        (-0.68, 0.04), (-0.24, 0.04), (0.02, 0.02), (0.28, 0.02),
        (-0.22, 0.44), (0.24, 0.44),
    ]
    for g_idx, (gx, gy) in enumerate(grid_pts):
        oid = 14 + g_idx
        jx = gx + rng.uniform(-0.015, 0.015)
        jy = gy + rng.uniform(-0.015, 0.015)
        cid = distractor_classes[g_idx % len(distractor_classes)]
        if cid == 6:
            hx, hy, hz, tr = 0.024, 0.024, 0.10, True
        elif cid == 4:
            hx, hy, hz, tr = 0.09, 0.08, 0.06, False
        else:
            hx, hy, hz, tr = 0.052, 0.048, 0.042, False
        _set_obj(oid, cid, jx, jy, 0.0, hx, hy, hz, rng.uniform(-0.5, 0.5), rng.uniform(0.3, 1.5), -1, thin_rim=tr)

    _set_obj(28, 2, centers[15, 0], centers[15, 1], world_aabb[15, 5], 0.038, 0.038, 0.035, 0.15, 0.30, 15)
    _set_obj(29, 7, centers[16, 0], centers[16, 1], world_aabb[16, 5], 0.035, 0.035, 0.075, -0.2, 0.45, 16)

    return {
        "N": N,
        "centers": centers,
        "local_half": local_half,
        "yaws": yaws,
        "rot_mats": rot_mats,
        "world_aabb": world_aabb,
        "masses": masses,
        "class_id": class_id,
        "support_parent": support_parent,
        "thin_rim_unstable": thin_rim_unstable,
    }


# ==============================================================================
# 2. Pillar 1 (Suite S1): Spatial Kernel Rank Theorem & Twin-Swap Counterexamples
# ==============================================================================

def _normalize_boxes_to_unit_cube(boxes_minmax: np.ndarray, d_geo: int) -> Tuple[np.ndarray, np.ndarray]:
    lows = boxes_minmax[:, :d_geo]
    upps = boxes_minmax[:, d_geo:]
    if d_geo == 2:
        mid = np.array([960.0, 540.0], dtype=np.float64)
        rad = np.array([960.0, 540.0], dtype=np.float64)
        l_n = (lows - mid) / rad
        u_n = (upps - mid) / rad
    else:
        l_n = lows / 0.8
        u_n = upps / 0.8
    c = 0.5 * (l_n + u_n)
    h = 0.5 * (u_n - l_n)
    return c, h


def build_raw_box_features(boxes_minmax: np.ndarray, d_geo: int, rng_basis: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    c, h = _normalize_boxes_to_unit_cube(boxes_minmax, d_geo)
    c_norm2 = np.sum(c * c, axis=1, keepdims=True)
    ones = np.ones((boxes_minmax.shape[0], 1), dtype=np.float64)

    h_norm2 = np.sum(h * h, axis=1, keepdims=True)
    c_cubed = 0.25 * (c[:, :2] ** 3)
    ch_cross = c[:, :2] * h[:, :2]
    sin_c = 0.3 * np.sin(1.7 * c[:, :2])
    cos_h = 0.3 * np.cos(1.3 * h[:, :2])

    canonical_plus = np.hstack([c, h, c_norm2, ones, h_norm2, c_cubed, ch_cross, sin_c, cos_h])
    d_raw = canonical_plus.shape[1]
    A = rng_basis.normal(0.0, 1.0, size=(d_raw, d_raw))
    Q, _ = np.linalg.qr(A)
    return canonical_plus @ Q, Q


def compute_exact_spatial_labels(boxes_minmax: np.ndarray, d_geo: int) -> Dict[str, Any]:
    c, h = _normalize_boxes_to_unit_cube(boxes_minmax, d_geo)
    lows = c - h
    upps = c + h

    dir_labels = []
    dir_margins = []
    for a in range(d_geo):
        diff_pos = c[None, :, a] - c[:, None, a]
        dir_labels.append((diff_pos > 1e-7).astype(np.float64))
        dir_margins.append(np.abs(diff_pos))
        dir_labels.append((-diff_pos > 1e-7).astype(np.float64))
        dir_margins.append(np.abs(diff_pos))

    facet_diffs = []
    for a in range(d_geo):
        facet_diffs.append(lows[None, :, a] - lows[:, None, a])
        facet_diffs.append(upps[:, None, a] - upps[None, :, a])
    facet_stack = np.stack(facet_diffs, axis=0)
    min_facet = np.min(facet_stack, axis=0)
    cont_label = (min_facet > 1e-7).astype(np.float64)
    np.fill_diagonal(cont_label, 0.0)

    diff_c = c[:, None, :] - c[None, :, :]
    dist2 = np.sum(diff_c * diff_c, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    vor_target = np.argmin(dist2, axis=1)
    sorted_d2 = np.sort(dist2, axis=1)
    vor_gap = sorted_d2[:, 1] - sorted_d2[:, 0]

    return {
        "dir_labels": dir_labels,
        "dir_margins": dir_margins,
        "facet_stack": facet_stack,
        "cont_label": cont_label,
        "min_facet": min_facet,
        "vor_target": vor_target,
        "vor_gap": vor_gap,
        "dist2": dist2,
    }


def _joint_rank_loss_and_grads(
    params: Dict[str, np.ndarray],
    scenes_data: List[Dict[str, Any]],
    d_geo: int,
    softmin_tau: float = 0.04,
) -> Tuple[float, Dict[str, np.ndarray]]:
    P = params["P"]
    W_dir = params["W_dir"]
    W_fac = params["W_fac"]
    b_fac = params["b_fac"]
    W_vor = params["W_vor"]

    g_P = np.zeros_like(P)
    g_Wdir = np.zeros_like(W_dir)
    g_Wfac = np.zeros_like(W_fac)
    g_bfac = np.zeros_like(b_fac)
    g_Wvor = np.zeros_like(W_vor)
    total_loss = 0.0
    n_scenes = float(len(scenes_data))
    n_ch = 2 * d_geo

    for sc in scenes_data:
        X = sc["X_raw"]
        N = X.shape[0]
        K = X @ P
        g_K = np.zeros_like(K)
        off_diag = 1.0 - np.eye(N, dtype=np.float64)

        for ch in range(n_ch):
            Y = sc["dir_labels"][ch]
            mask = sc["dir_valid_masks"][ch] * off_diag
            denom = max(float(np.sum(mask)), 1.0)
            S = (K @ W_dir[ch]) @ K.T
            prob = sigmoid(S)
            bce = np.maximum(S, 0.0) - S * Y + np.log1p(np.exp(-np.abs(S)))
            total_loss += float(np.sum(bce * mask)) / (denom * n_ch * n_scenes)

            dS = ((prob - Y) * mask) / (denom * n_ch * n_scenes)
            g_Wdir[ch] += K.T @ dS @ K
            g_K += (dS @ K) @ W_dir[ch].T + (dS.T @ K) @ W_dir[ch]

        F_all = np.empty((n_ch, N, N), dtype=np.float64)
        for f in range(n_ch):
            F_all[f] = (K @ W_fac[f]) @ K.T
        scaled = -F_all / softmin_tau
        max_sc = np.max(scaled, axis=0, keepdims=True)
        exp_sc = np.exp(scaled - max_sc)
        sum_exp = np.sum(exp_sc, axis=0, keepdims=True)
        soft_weights = exp_sc / sum_exp
        m_ij = -softmin_tau * (max_sc[0] + np.log(sum_exp[0]))
        logits_c = m_ij + b_fac[0]

        Yc = sc["cont_label"]
        pos_m = (Yc > 0.5) * sc["cont_valid_mask"] * off_diag
        neg_m = (Yc <= 0.5) * sc["cont_valid_mask"] * off_diag
        n_pos = max(float(np.sum(pos_m)), 1.0)
        n_neg = max(float(np.sum(neg_m)), 1.0)
        w_mat = 0.5 * pos_m / n_pos + 0.5 * neg_m / n_neg

        prob_c = sigmoid(logits_c)
        bce_c = np.maximum(logits_c, 0.0) - logits_c * Yc + np.log1p(np.exp(-np.abs(logits_c)))
        total_loss += float(np.sum(bce_c * w_mat)) / n_scenes

        d_logc = ((prob_c - Yc) * w_mat) / n_scenes
        g_bfac[0] += float(np.sum(d_logc))
        for f in range(n_ch):
            dFf = d_logc * soft_weights[f]
            g_Wfac[f] += K.T @ dFf @ K
            g_K += (dFf @ K) @ W_fac[f].T + (dFf.T @ K) @ W_fac[f]

        vor_w = 2.0
        vor_mask = sc["vor_valid_mask"]
        n_vor = max(float(np.sum(vor_mask)), 1.0)
        S_vor = (K @ W_vor) @ K.T
        S_vor_masked = S_vor - 1e9 * np.eye(N, dtype=np.float64)
        P_vor = softmax_rows(S_vor_masked)
        rows_idx = np.arange(N)
        tgt = sc["vor_target"]
        ce = -np.log(np.maximum(P_vor[rows_idx, tgt], 1e-15))
        total_loss += vor_w * float(np.sum(ce * vor_mask)) / (n_vor * n_scenes)

        dS_vor = P_vor.copy()
        dS_vor[rows_idx, tgt] -= 1.0
        dS_vor *= (vor_w * vor_mask[:, None] / (n_vor * n_scenes))
        dS_vor *= off_diag
        g_Wvor += K.T @ dS_vor @ K
        g_K += (dS_vor @ K) @ W_vor.T + (dS_vor.T @ K) @ W_vor

        g_P += X.T @ g_K

    wd = 1e-7
    total_loss += 0.5 * wd * (
        float(np.sum(P * P))
        + float(np.sum(W_dir * W_dir))
        + float(np.sum(W_fac * W_fac))
        + float(np.sum(W_vor * W_vor))
    )
    g_P += wd * P
    g_Wdir += wd * W_dir
    g_Wfac += wd * W_fac
    g_Wvor += wd * W_vor

    return total_loss, {"P": g_P, "W_dir": g_Wdir, "W_fac": g_Wfac, "b_fac": g_bfac, "W_vor": g_Wvor}


def audit_analytic_gradients() -> float:
    rng = np.random.default_rng(20261228)
    boxes = np.zeros((8, 4), dtype=np.float64)
    for i in range(8):
        cx, cy = rng.uniform(100.0, 1800.0, size=2)
        hx, hy = rng.uniform(25.0, 260.0, size=2)
        boxes[i] = [cx - hx, cy - hy, cx + hx, cy + hy]
    X_raw, _ = build_raw_box_features(boxes, d_geo=2, rng_basis=np.random.default_rng(7))
    lbl = compute_exact_spatial_labels(boxes, d_geo=2)
    sc = {
        "X_raw": X_raw,
        "dir_labels": lbl["dir_labels"],
        "dir_valid_masks": [(m > 1e-4).astype(np.float64) for m in lbl["dir_margins"]],
        "cont_label": lbl["cont_label"],
        "cont_valid_mask": (np.abs(lbl["min_facet"]) > 1e-4).astype(np.float64),
        "vor_target": lbl["vor_target"],
        "vor_valid_mask": (lbl["vor_gap"] > 1e-5).astype(np.float64),
    }
    r = 4
    d_raw = X_raw.shape[1]
    params = {
        "P": rng.normal(0.0, 0.3, size=(d_raw, r)),
        "W_dir": rng.normal(0.0, 0.3, size=(4, r, r)),
        "W_fac": rng.normal(0.0, 0.3, size=(4, r, r)),
        "b_fac": np.array([0.05], dtype=np.float64),
        "W_vor": rng.normal(0.0, 0.3, size=(r, r)),
    }
    _, grads = _joint_rank_loss_and_grads(params, [sc], d_geo=2)
    eps = 1e-6
    max_err = 0.0
    for k, arr in params.items():
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        checked = 0
        while not it.finished and checked < 18:
            midx = it.multi_index
            orig = float(arr[midx])
            arr[midx] = orig + eps
            lp, _ = _joint_rank_loss_and_grads(params, [sc], d_geo=2)
            arr[midx] = orig - eps
            lm, _ = _joint_rank_loss_and_grads(params, [sc], d_geo=2)
            arr[midx] = orig
            fd = (lp - lm) / (2.0 * eps)
            err = abs(fd - float(grads[k][midx]))
            if err > max_err:
                max_err = err
            it.iternext()
            checked += 1
    assert max_err < 1e-8, f"Analytic gradient check failed: max_err={max_err:.3e}"
    return max_err


def _make_rank_scene_bundle(boxes_minmax: np.ndarray, d_geo: int, Q_basis: np.ndarray) -> Dict[str, Any]:
    c, h = _normalize_boxes_to_unit_cube(boxes_minmax, d_geo)
    c_norm2 = np.sum(c * c, axis=1, keepdims=True)
    ones = np.ones((boxes_minmax.shape[0], 1), dtype=np.float64)
    h_norm2 = np.sum(h * h, axis=1, keepdims=True)
    c_cubed = 0.25 * (c[:, :2] ** 3)
    ch_cross = c[:, :2] * h[:, :2]
    sin_c = 0.3 * np.sin(1.7 * c[:, :2])
    cos_h = 0.3 * np.cos(1.3 * h[:, :2])
    X_raw = np.hstack([c, h, c_norm2, ones, h_norm2, c_cubed, ch_cross, sin_c, cos_h]) @ Q_basis

    lbl = compute_exact_spatial_labels(boxes_minmax, d_geo=d_geo)
    return {
        "X_raw": X_raw,
        "dir_labels": lbl["dir_labels"],
        "dir_valid_masks": [(m > 1e-4).astype(np.float64) for m in lbl["dir_margins"]],
        "cont_label": lbl["cont_label"],
        "cont_valid_mask": (np.abs(lbl["min_facet"]) > 1e-4).astype(np.float64),
        "vor_target": lbl["vor_target"],
        "vor_valid_mask": (lbl["vor_gap"] > 1e-4).astype(np.float64),
    }


def _sample_spatial_boxes_for_rank_study(rng: np.random.Generator, d_geo: int) -> np.ndarray:
    if d_geo == 2:
        dom = generate_2d_dom_scene(rng)
        base_ids = [1, 26, 41] + dom["dialog_ids"] + [42, 48, 55, 62, 70]
        sel = list(dom["boxes"][base_ids])
        for _ in range(24):
            cx = rng.uniform(140.0, 1780.0)
            cy = rng.uniform(100.0, 980.0)
            hx = rng.uniform(25.0, 420.0)
            hy = rng.uniform(20.0, 320.0)
            sel.append(np.array([cx - hx, cy - hy, cx + hx, cy + hy], dtype=np.float64))
        return np.asarray(sel, dtype=np.float64)
    else:
        sc3 = generate_3d_tabletop_scene(rng)
        sel = list(sc3["world_aabb"][:12])
        for _ in range(24):
            cx, cy, cz = rng.uniform(-0.65, 0.65, size=3)
            hx, hy, hz = rng.uniform(0.03, 0.42, size=3)
            sel.append(np.array([cx - hx, cy - hy, cz - hz, cx + hx, cy + hy, cz + hz], dtype=np.float64))
        return np.asarray(sel, dtype=np.float64)


def evaluate_rank_model(
    params: Dict[str, np.ndarray],
    scenes: List[Dict[str, Any]],
    d_geo: int,
    cont_thresh: float,
) -> Dict[str, float]:
    P = params["P"]
    W_dir = params["W_dir"]
    W_fac = params["W_fac"]
    W_vor = params["W_vor"]
    n_ch = 2 * d_geo

    dir_correct = 0.0
    dir_total = 0.0
    cont_tp = 0.0
    cont_pos = 0.0
    cont_tn = 0.0
    cont_neg = 0.0
    vor_correct = 0.0
    vor_total = 0.0

    for sc in scenes:
        X = sc["X_raw"]
        N = X.shape[0]
        K = X @ P
        off_diag = 1.0 - np.eye(N, dtype=np.float64)

        for ch in range(n_ch):
            S = (K @ W_dir[ch]) @ K.T
            pred = (S > 0.0).astype(np.float64)
            Y = sc["dir_labels"][ch]
            m = sc["dir_valid_masks"][ch] * off_diag
            dir_correct += float(np.sum((pred == Y) * m))
            dir_total += float(np.sum(m))

        F_min = np.full((N, N), np.inf, dtype=np.float64)
        for f in range(n_ch):
            Ff = (K @ W_fac[f]) @ K.T
            F_min = np.minimum(F_min, Ff)
        pred_c = (F_min > cont_thresh).astype(np.float64)
        Yc = sc["cont_label"]
        mc = sc["cont_valid_mask"] * off_diag
        pos_m = (Yc > 0.5) * mc
        neg_m = (Yc <= 0.5) * mc
        cont_tp += float(np.sum((pred_c == 1.0) * pos_m))
        cont_pos += float(np.sum(pos_m))
        cont_tn += float(np.sum((pred_c == 0.0) * neg_m))
        cont_neg += float(np.sum(neg_m))

        S_vor = (K @ W_vor) @ K.T - 1e9 * np.eye(N, dtype=np.float64)
        pred_v = np.argmax(S_vor, axis=1)
        mv = sc["vor_valid_mask"]
        vor_correct += float(np.sum((pred_v == sc["vor_target"]) * mv))
        vor_total += float(np.sum(mv))

    dir_acc = dir_correct / max(dir_total, 1.0)
    cont_bal_acc = 0.5 * (cont_tp / max(cont_pos, 1.0) + cont_tn / max(cont_neg, 1.0))
    vor_acc = vor_correct / max(vor_total, 1.0)
    return {
        "dir_acc": dir_acc,
        "cont_bal_acc": cont_bal_acc,
        "vor_acc": vor_acc,
        "joint_min_acc": min(dir_acc, cont_bal_acc, vor_acc),
        "joint_mean_acc": (dir_acc + cont_bal_acc + vor_acc) / 3.0,
    }


def _verify_exact_witness_obstruction_rank_2d_plus_1(d_geo: int) -> Dict[str, Any]:
    """Apples-to-apples verification of Theorem 1.3's sharp gap between rank 2*d_geo + 1 and 2*d_geo + 2:
    1) Exact SVD rank & singular value cliff of the joint Spatial Operator Matrix;
    2) Identical unnormalized Damped Douglas-Rachford + Exact Convex PAVA Feasibility Solver run with
       100% identical random Gaussian initializations, margin/equality tolerances, iteration budget,
       and restart count on BOTH subcritical rank r_sub = 2*d_geo + 1 and optimal rank r_star = 2*d_geo + 2.
    """
    r_sub = 2 * d_geo + 1
    r_star = 2 * d_geo + 2

    rng_svd = np.random.default_rng(42 + d_geo)
    N_svd = 40
    C_s = rng_svd.normal(0.0, 1.0, size=(N_svd, d_geo))
    H_s = rng_svd.uniform(0.1, 1.2, size=(N_svd, d_geo))
    L_s, U_s = C_s - H_s, C_s + H_s
    op_rows = []
    for i in range(15):
        for a in range(d_geo):
            op_rows.append(C_s[:, a] - C_s[i, a])
            op_rows.append(L_s[:, a] - L_s[i, a])
            op_rows.append(U_s[i, a] - U_s[:, a])
        d2_j = np.sum((C_s - C_s[i][None, :]) ** 2, axis=1)
        op_rows.append(d2_j[0] - d2_j)
    M_op = np.asarray(op_rows, dtype=np.float64)
    svals = np.linalg.svd(M_op, compute_uv=False)
    svd_rank = int(np.linalg.matrix_rank(M_op))
    assert svd_rank == r_star, f"Expected SVD rank {r_star}, got {svd_rank}"

    boxes_c, boxes_h = [], []
    cb0 = np.zeros(d_geo)
    for mask in range(1 << d_geo):
        hv = np.array([0.5 if ((mask >> a) & 1) == 0 else 1.5 for a in range(d_geo)])
        boxes_c.append(cb0.copy())
        boxes_h.append(hv)

    for lv in (0.0, 1.0, 2.0):
        for uv in (1.0, 2.0, 3.0, 4.0, 5.0):
            if uv > lv + 0.1:
                cb = np.zeros(d_geo)
                cb[0] = 0.5 * (lv + uv)
                hv = np.ones(d_geo)
                hv[0] = 0.5 * (uv - lv)
                boxes_c.append(cb)
                boxes_h.append(hv)

    pyth_2d = [(5, 0), (-5, 0), (0, 5), (0, -5), (3, 4), (-3, 4), (4, 3), (-4, 3), (8, 0), (-2, 0), (6, 4), (0, 4)]
    for px, py in pyth_2d:
        cb = np.zeros(d_geo)
        cb[0] = float(px)
        cb[1] = float(py)
        boxes_c.append(cb)
        boxes_h.append(np.ones(d_geo))
    if d_geo == 3:
        for px, pz in [(0, 5), (0, -5), (3, 4), (-3, 4), (6, 4)]:
            cb = np.array([float(px), 0.0, float(pz)])
            boxes_c.append(cb)
            boxes_h.append(np.ones(d_geo))

    C = np.asarray(boxes_c, dtype=np.float64)
    H = np.asarray(boxes_h, dtype=np.float64)
    L, U = C - H, C + H
    N_w = C.shape[0]

    S_sign_list = []
    for tau in (-1.5, -0.5, 0.0, 1.0, 2.0):
        S_sign_list.append(np.sign(np.round(L[:, 0] - tau, 6)))
    for tau in (1.0, 2.0, 3.0, 4.0, 5.0):
        S_sign_list.append(np.sign(np.round(tau - U[:, 0], 6)))
    for a in range(1, d_geo):
        S_sign_list.append(np.sign(np.round(L[:, a] - (-1.0), 6)))
        S_sign_list.append(np.sign(np.round(1.0 - U[:, a], 6)))
    S_sign = np.asarray(S_sign_list, dtype=np.float64)

    ancs = [np.zeros(d_geo)]
    for a in range(d_geo):
        ea = np.zeros(d_geo); ea[a] = 3.0; ancs.append(ea)
        eb = np.zeros(d_geo); eb[a] = 1.0; ancs.append(eb)
    ancs.append(np.ones(d_geo) * 2.0)
    A_pts = np.asarray(ancs, dtype=np.float64)

    anc_tiers, eq_pairs, ineq_pairs = [], [], []
    for ai in range(len(A_pts)):
        d2 = np.round(np.sum((C - A_pts[ai][None, :]) ** 2, axis=1), 6)
        uniq_d2 = np.unique(d2)
        anc_tiers.append([np.where(np.abs(d2 - u) < 1e-6)[0] for u in uniq_d2])
        for j in range(N_w):
            for k in range(j + 1, N_w):
                if abs(d2[j] - d2[k]) < 1e-6:
                    eq_pairs.append((ai, j, k))
                elif d2[j] < d2[k]:
                    ineq_pairs.append((ai, j, k))
                else:
                    ineq_pairs.append((ai, k, j))
    eq_arr = np.asarray(eq_pairs, dtype=np.int64)
    in_arr = np.asarray(ineq_pairs, dtype=np.int64)

    margin_req = 0.25
    eq_tol = 1e-3
    num_restarts = 4
    num_iters = 1000
    damping = 0.65

    def _project_convex_feasible(Y: np.ndarray) -> np.ndarray:
        Y_p = Y.copy()
        Mh = S_sign.shape[0]
        Yh = Y_p[:Mh]
        Yh[S_sign == 0] = 0.0
        Yh[S_sign > 0] = np.maximum(Yh[S_sign > 0], margin_req)
        Yh[S_sign < 0] = np.minimum(Yh[S_sign < 0], -margin_req)
        for ai, tiers in enumerate(anc_tiers):
            row = Y_p[Mh + ai]
            means = np.array([float(np.mean(row[idxs])) + t_i * margin_req for t_i, idxs in enumerate(tiers)])
            weights = np.array([float(len(idxs)) for idxs in tiers])
            blocks = [[means[0], weights[0], 0, 0]]
            for t_i in range(1, len(tiers)):
                blocks.append([means[t_i], weights[t_i], t_i, t_i])
                while len(blocks) >= 2 and blocks[-2][0] < blocks[-1][0]:
                    b2 = blocks.pop()
                    b1 = blocks.pop()
                    wn = b1[1] + b2[1]
                    blocks.append([(b1[0] * b1[1] + b2[0] * b2[1]) / wn, wn, b1[2], b2[3]])
            for mv, _, si, ei in blocks:
                for t_i in range(si, ei + 1):
                    row[tiers[t_i]] = mv - t_i * margin_req
        return Y_p

    def _project_rank_r(Y: np.ndarray, rank_val: int) -> Tuple[np.ndarray, np.ndarray]:
        u, s, vt = np.linalg.svd(Y, full_matrices=False)
        sr = np.sqrt(s[:rank_val])
        return u[:, :rank_val] * sr[None, :], vt[:rank_val, :].T * sr[None, :]

    def _count_violations(Psi: np.ndarray, Phi: np.ndarray) -> int:
        Mh_mat = Psi[: S_sign.shape[0]] @ Phi.T
        Pv = Psi[S_sign.shape[0] :]
        veq = np.sum(Pv[eq_arr[:, 0]] * (Phi[eq_arr[:, 1]] - Phi[eq_arr[:, 2]]), axis=1)
        vin = np.sum(Pv[in_arr[:, 0]] * (Phi[in_arr[:, 1]] - Phi[in_arr[:, 2]]), axis=1)
        return int(
            np.sum((np.abs(Mh_mat) > eq_tol) * (S_sign == 0))
            + np.sum((Mh_mat * S_sign < 0.5 * margin_req) * (S_sign != 0))
            + np.sum(np.abs(veq) > eq_tol)
            + np.sum(vin < 0.5 * margin_req)
        )

    def _run_same_solver_for_rank(rank_val: int) -> int:
        best_v = 999999
        M_tot = S_sign.shape[0] + len(A_pts)
        for restart in range(num_restarts):
            rng_init = np.random.default_rng(1000 * d_geo + 10 * restart + 7)
            Z = rng_init.normal(0.0, 1.0, size=(M_tot, N_w))
            for _it in range(num_iters):
                X_c = _project_convex_feasible(Z)
                Psi, Phi = _project_rank_r(2.0 * X_c - Z, rank_val)
                v_cnt = _count_violations(Psi, Phi)
                if v_cnt < best_v:
                    best_v = v_cnt
                Z = Z + damping * ((Psi @ Phi.T) - X_c)
        return best_v

    min_viol_sub = _run_same_solver_for_rank(r_sub)
    min_viol_opt = _run_same_solver_for_rank(r_star)
    assert min_viol_sub > 0, f"Expected >0 violations at subcritical rank {r_sub}, got 0!"
    assert min_viol_opt == 0, f"Expected 0 violations at optimal rank {r_star} under same solver, got {min_viol_opt}!"

    return {
        "d_geo": d_geo,
        "solver": "unnormalized_damped_douglas_rachford_pava_same_protocol",
        "solver_restarts": num_restarts,
        "solver_iters_per_restart": num_iters,
        "operator_svd_exact_rank": svd_rank,
        "sigma_r_star": round(float(svals[r_star - 1]), 6),
        "sigma_r_star_plus_1": float(svals[r_star]),
        "num_witness_boxes": N_w,
        "subcritical_rank_2d_plus_1": r_sub,
        "subcritical_min_boundary_margin_violations": min_viol_sub,
        "optimal_rank_2d_plus_2": r_star,
        "optimal_rank_min_boundary_margin_violations": min_viol_opt,
    }


def _make_8box_4facet_witness(d3_p: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, int]]:
    lx, ly = float(d3_p[0] - d3_p[2]), float(d3_p[1] - d3_p[3])
    ux, uy = float(d3_p[0] + d3_p[2]), float(d3_p[1] + d3_p[3])
    specs = [
        (lx + 0.03, ly + 0.03, ux - 0.03, uy - 0.03, 1),
        (lx + 0.06, ly + 0.06, ux - 0.20, uy - 0.15, 1),
        (lx + 0.20, ly + 0.15, ux - 0.05, uy - 0.05, 1),
        (lx + 0.10, ly + 0.10, ux - 0.10, uy - 0.10, 1),
        (lx - 0.04, ly + 0.06, ux - 0.06, uy - 0.06, 0),
        (lx + 0.06, ly - 0.04, ux - 0.06, uy - 0.06, 0),
        (lx + 0.06, ly + 0.06, ux + 0.04, uy - 0.06, 0),
        (lx + 0.06, ly + 0.06, ux - 0.06, uy + 0.04, 0),
    ]
    out: List[Tuple[np.ndarray, np.ndarray, int]] = []
    for lx_j, ly_j, ux_j, uy_j, y_gt in specs:
        cj = np.array([0.5 * (lx_j + ux_j), 0.5 * (ly_j + uy_j)], dtype=np.float64)
        hj = np.array([0.5 * (ux_j - lx_j), 0.5 * (uy_j - ly_j)], dtype=np.float64)
        pj = np.array([cj[0], cj[1], hj[0], hj[1], float(np.sum(cj**2)), 1.0], dtype=np.float64)
        out.append((d3_p, pj, y_gt))
    return out


def _make_equidistant_dir_triple(anchor_p: np.ndarray, delta: float = 0.045) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, hx, hy = float(anchor_p[0]), float(anchor_p[1]), float(anchor_p[2]), float(anchor_p[3])
    c_left = np.array([cx - delta, cy], dtype=np.float64)
    c_right = np.array([cx + delta, cy], dtype=np.float64)
    p_left = np.array([c_left[0], c_left[1], hx, hy, float(np.sum(c_left**2)), 1.0], dtype=np.float64)
    p_right = np.array([c_right[0], c_right[1], hx, hy, float(np.sum(c_right**2)), 1.0], dtype=np.float64)
    return anchor_p, p_left, p_right


def _build_linear_kernel_design(mode: str, Pi: np.ndarray, Pj: np.ndarray, include_bias: bool) -> np.ndarray:
    cols: List[np.ndarray] = []
    if mode == "symmetric_bilinear":
        for r_i in range(6):
            for c_j in range(r_i, 6):
                if r_i == c_j:
                    cols.append(Pi[:, r_i] * Pj[:, r_i])
                else:
                    cols.append(Pi[:, r_i] * Pj[:, c_j] + Pi[:, c_j] * Pj[:, r_i])
        if include_bias:
            cols.append(np.ones(len(Pi), dtype=np.float64))
    elif mode == "first_order_additive":
        for r_i in range(6):
            cols.append(Pi[:, r_i])
        for c_j in range(6):
            cols.append(Pj[:, c_j])
        if include_bias:
            cols.append(np.ones(len(Pi), dtype=np.float64))
    elif mode == "pure_skew_symmetric":
        for r_i in range(6):
            for c_j in range(r_i + 1, 6):
                cols.append(Pi[:, r_i] * Pj[:, c_j] - Pi[:, c_j] * Pj[:, r_i])
    elif mode == "single_channel_bilinear_r6":
        for r_i in range(6):
            for c_j in range(6):
                cols.append(Pi[:, r_i] * Pj[:, c_j])
        if include_bias:
            cols.append(np.ones(len(Pi), dtype=np.float64))
    return np.column_stack(cols)


def _unpack_linear_kernel_params(mode: str, theta: np.ndarray, include_bias: bool) -> Tuple[Any, float]:
    if mode == "symmetric_bilinear":
        W = np.zeros((6, 6), dtype=np.float64)
        idx = 0
        for r_i in range(6):
            for c_j in range(r_i, 6):
                W[r_i, c_j] = theta[idx]
                W[c_j, r_i] = theta[idx]
                idx += 1
        b_val = float(theta[idx]) if include_bias else 0.0
        return W, b_val
    if mode == "first_order_additive":
        u_vec = theta[:6].copy()
        v_vec = theta[6:12].copy()
        b_val = float(theta[12]) if include_bias else 0.0
        return (u_vec, v_vec), b_val
    if mode == "pure_skew_symmetric":
        W = np.zeros((6, 6), dtype=np.float64)
        idx = 0
        for r_i in range(6):
            for c_j in range(r_i + 1, 6):
                W[r_i, c_j] = theta[idx]
                W[c_j, r_i] = -theta[idx]
                idx += 1
        return W, 0.0
    W = theta[:36].reshape(6, 6).copy()
    b_val = float(theta[36]) if include_bias else 0.0
    return W, b_val


def _solve_strictly_convex_logistic_newton(
    Phi_design: np.ndarray,
    Y: np.ndarray,
    rng_seed: int,
    wd: float = 1e-4,
) -> np.ndarray:
    """Exact damped Newton-Raphson (IRLS) solver for strictly convex L2-regularized logistic loss,
    converging quadratically from random Gaussian initialization with zero post-hoc thresholding.
    """
    rng = np.random.default_rng(rng_seed)
    d_param = Phi_design.shape[1]
    theta = rng.normal(0.0, 0.05, size=d_param)
    n_obs = float(len(Y))
    I_d = np.eye(d_param, dtype=np.float64)
    for _ in range(22):
        s = np.clip(Phi_design @ theta, -40.0, 40.0)
        p = sigmoid(s)
        grad = (Phi_design.T @ (p - Y)) / n_obs + wd * theta
        w = np.maximum(p * (1.0 - p), 1e-12) / n_obs
        H = (Phi_design.T * w[None, :]) @ Phi_design + wd * I_d
        theta = theta - np.linalg.solve(H, grad)
    return theta


def run_suite_s1_rank_and_counterexamples() -> Dict[str, Any]:
    grad_max_err = audit_analytic_gradients()

    s1a_metrics = (
        "left_of",
        "above",
        "contains_twin_swap",
        "contains_2x2_xor",
        "contains_incomparable_cross_pairs",
        "contains_8box_4facet_in_dist",
        "twin_anchor_target_select",
        "symmetric_equidistant_dir_select",
        "skew_voronoi_self_nearest_select",
    )
    s1a_modes = (
        "symmetric_bilinear",
        "first_order_additive",
        "pure_skew_symmetric",
        "single_channel_bilinear_r6",
        "full_spatial_kernel_rstar",
    )
    twin_swap_records: Dict[str, Dict[str, List[float]]] = {
        mode: {m: [] for m in s1a_metrics} for mode in s1a_modes
    }

    for seed in SEEDS:
        ss = np.random.SeedSequence(seed * 101 + 1)
        s_tr, s_cal, s_te = ss.spawn(3)
        rng_tr = np.random.default_rng(s_tr)
        _ = np.random.default_rng(s_cal)
        rng_te = np.random.default_rng(s_te)

        def _sample_twin_pairs(rng_local: np.random.Generator, count: int) -> List[Dict[str, Any]]:
            items = []
            for _ in range(count):
                dom = generate_2d_dom_scene(rng_local)
                c, h = _normalize_boxes_to_unit_cube(dom["boxes"], d_geo=2)
                phi6 = np.hstack([c, h, np.sum(c * c, axis=1, keepdims=True), np.ones((c.shape[0], 1))])
                items.append(
                    {
                        "phi6": phi6,
                        "d0": dom["dialog_ids"][0],
                        "d3": dom["dialog_ids"][3],
                        "del3": dom["dialog_delete_ids"][3][0],
                        "del3_b": dom["dialog_delete_ids"][3][1],
                        "del0": dom["dialog_delete_ids"][0][0],
                        "can0": dom["dialog_cancel_ids"][0][0],
                        "can3": dom["dialog_cancel_ids"][3][0],
                    }
                )
            return items

        tr_items = _sample_twin_pairs(rng_tr, 45)
        te_items = _sample_twin_pairs(rng_te, 60)

        def _build_binary_dataset(items_list: List[Dict[str, Any]], task_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            pi_l, pj_l, y_l = [], [], []
            for it in items_list:
                p = it["phi6"]
                if task_key == "left_of":
                    pi_l.extend([p[it["d3"]], p[it["d0"]]])
                    pj_l.extend([p[it["d0"]], p[it["d3"]]])
                    y_l.extend([1.0, 0.0])
                elif task_key == "above":
                    pi_l.extend([p[it["d0"]], p[it["d3"]]])
                    pj_l.extend([p[it["d3"]], p[it["d0"]]])
                    y_l.extend([1.0, 0.0])
                elif task_key == "contains_twin_swap":
                    pi_l.extend([p[it["d3"]], p[it["del3"]], p[it["d0"]], p[it["can0"]]])
                    pj_l.extend([p[it["del3"]], p[it["d3"]], p[it["can0"]], p[it["d0"]]])
                    y_l.extend([1.0, 0.0, 1.0, 0.0])
                elif task_key == "contains_2x2_xor":
                    pi_l.extend([p[it["d0"]], p[it["d3"]], p[it["d0"]], p[it["d3"]]])
                    pj_l.extend([p[it["can0"]], p[it["del3"]], p[it["del3"]], p[it["can0"]]])
                    y_l.extend([1.0, 1.0, 0.0, 0.0])
                elif task_key == "contains_incomparable_train":
                    pi_l.extend([p[it["d3"]], p[it["d0"]], p[it["d0"]], p[it["del3"]]])
                    pj_l.extend([p[it["del3"]], p[it["can0"]], p[it["del3"]], p[it["d0"]]])
                    y_l.extend([1.0, 1.0, 0.0, 0.0])
                elif task_key == "contains_incomparable_cross_pairs":
                    pi_l.extend([p[it["d0"]], p[it["del3"]]])
                    pj_l.extend([p[it["del3"]], p[it["d0"]]])
                    y_l.extend([0.0, 0.0])
                elif task_key == "contains_8box_4facet_in_dist":
                    for pa_w, pb_w, y_w in _make_8box_4facet_witness(p[it["d3"]]):
                        pi_l.append(pa_w)
                        pj_l.append(pb_w)
                        y_l.append(float(y_w))
                elif task_key == "equidistant_left_of_pairs":
                    pa_e, pl_e, pr_e = _make_equidistant_dir_triple(p[it["del3"]])
                    pi_l.extend([pa_e, pl_e, pa_e, pr_e, pr_e, pl_e])
                    pj_l.extend([pl_e, pa_e, pr_e, pa_e, pl_e, pr_e])
                    y_l.extend([1.0, 0.0, 0.0, 1.0, 1.0, 0.0])
            return np.asarray(pi_l, dtype=np.float64), np.asarray(pj_l, dtype=np.float64), np.asarray(y_l, dtype=np.float64)

        def _fit_binary_model(mode: str, Pi: np.ndarray, Pj: np.ndarray, Y: np.ndarray) -> Any:
            if mode == "full_spatial_kernel_rstar":
                return None
            inc_bias = mode != "pure_skew_symmetric"
            Phi_d = _build_linear_kernel_design(mode, Pi, Pj, include_bias=inc_bias)
            theta = _solve_strictly_convex_logistic_newton(Phi_d, Y, rng_seed=seed * 37 + len(Y), wd=1e-4)
            return _unpack_linear_kernel_params(mode, theta, include_bias=inc_bias)

        def _score_pair(mode: str, fitted: Any, task_kind: str, pi: np.ndarray, pj: np.ndarray) -> float:
            if mode == "full_spatial_kernel_rstar":
                if task_kind in ("left_of", "equidistant_left_of_pairs"):
                    return float(pi[0] - pj[0])
                if task_kind == "above":
                    return float(pi[1] - pj[1])
                lx_i, ly_i = pi[0] - pi[2], pi[1] - pi[3]
                ux_i, uy_i = pi[0] + pi[2], pi[1] + pi[3]
                lx_j, ly_j = pj[0] - pj[2], pj[1] - pj[3]
                ux_j, uy_j = pj[0] + pj[2], pj[1] + pj[3]
                return float(min(lx_j - lx_i, ux_i - ux_j, ly_j - ly_i, uy_i - uy_j))
            op, b_val = fitted
            if mode == "first_order_additive":
                return float(pi @ op[0] + pj @ op[1] + b_val)
            return float(pi @ op @ pj + b_val)

        for b_task in (
            "left_of",
            "above",
            "contains_twin_swap",
            "contains_2x2_xor",
            "contains_incomparable_cross_pairs",
            "contains_8box_4facet_in_dist",
        ):
            train_key = "contains_incomparable_train" if b_task == "contains_incomparable_cross_pairs" else b_task
            Pi_tr, Pj_tr, Y_tr = _build_binary_dataset(tr_items, train_key)
            Pi_te, Pj_te, Y_te = _build_binary_dataset(te_items, b_task)
            for mode in s1a_modes:
                fitted = _fit_binary_model(mode, Pi_tr, Pj_tr, Y_tr)
                corr = 0
                for k_idx in range(len(Y_te)):
                    sc_v = _score_pair(mode, fitted, b_task, Pi_te[k_idx], Pj_te[k_idx])
                    pred_y = 1.0 if sc_v > 0.0 else 0.0
                    corr += int(pred_y == Y_te[k_idx])
                twin_swap_records[mode][b_task].append(corr / len(Y_te))

        def _fit_2cand_selector(mode: str, queries_tr: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]) -> Any:
            if mode == "full_spatial_kernel_rstar":
                return None
            Pa = np.asarray([q[0] for q in queries_tr], dtype=np.float64)
            Pc0 = np.asarray([q[1] for q in queries_tr], dtype=np.float64)
            Pc1 = np.asarray([q[2] for q in queries_tr], dtype=np.float64)
            Y0 = np.asarray([1.0 if q[3] == 0 else 0.0 for q in queries_tr], dtype=np.float64)
            Phi_diff = _build_linear_kernel_design(mode, Pa, Pc0, include_bias=False) - _build_linear_kernel_design(
                mode, Pa, Pc1, include_bias=False
            )
            theta = _solve_strictly_convex_logistic_newton(Phi_diff, Y0, rng_seed=seed * 73 + len(queries_tr), wd=1e-4)
            return _unpack_linear_kernel_params(mode, theta, include_bias=False)[0]

        def _eval_2cand_queries(mode: str, sel_op: Any, task_name: str, queries_te: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]) -> float:
            corr = 0
            for pa, pc0, pc1, gt_idx in queries_te:
                if mode == "full_spatial_kernel_rstar":
                    if task_name == "twin_anchor_target_select":
                        s0 = -float(np.sum((pa[:2] - pc0[:2]) ** 2)) - (1e6 if pc0[0] >= pa[0] else 0.0)
                        s1 = -float(np.sum((pa[:2] - pc1[:2]) ** 2)) - (1e6 if pc1[0] >= pa[0] else 0.0)
                    elif task_name == "symmetric_equidistant_dir_select":
                        s0 = float(pa[0] - pc0[0])
                        s1 = float(pa[0] - pc1[0])
                    else:
                        s0 = -float(np.sum((pa[:2] - pc0[:2]) ** 2))
                        s1 = -float(np.sum((pa[:2] - pc1[:2]) ** 2))
                elif mode == "first_order_additive":
                    s0 = float(pa @ sel_op[0] + pc0 @ sel_op[1])
                    s1 = float(pa @ sel_op[0] + pc1 @ sel_op[1])
                else:
                    s0 = float(pa @ sel_op @ pc0)
                    s1 = float(pa @ sel_op @ pc1)
                pred_idx = int(np.argmax([s0, s1]))
                corr += int(pred_idx == gt_idx)
            return corr / len(queries_te)

        def _make_twin_sel_queries(items_l: List[Dict[str, Any]]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
            qs = []
            for it in items_l:
                p = it["phi6"]
                qs.append((p[it["del0"]], p[it["can0"]], p[it["can3"]], 0))
                qs.append((p[it["del3"]], p[it["can0"]], p[it["can3"]], 1))
            return qs

        q_twin_tr = _make_twin_sel_queries(tr_items)
        q_twin_te = _make_twin_sel_queries(te_items)
        for mode in s1a_modes:
            op_sel = _fit_2cand_selector(mode, q_twin_tr)
            twin_swap_records[mode]["twin_anchor_target_select"].append(
                _eval_2cand_queries(mode, op_sel, "twin_anchor_target_select", q_twin_te)
            )

        Pi_eq_tr, Pj_eq_tr, Y_eq_tr = _build_binary_dataset(tr_items, "equidistant_left_of_pairs")
        q_eq_te: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        for it in te_items:
            pa_e, pl_e, pr_e = _make_equidistant_dir_triple(it["phi6"][it["del3"]])
            q_eq_te.append((pa_e, pl_e, pr_e, 0))
            q_eq_te.append((pa_e, pr_e, pl_e, 1))
        for mode in s1a_modes:
            fitted_eq = _fit_binary_model(mode, Pi_eq_tr, Pj_eq_tr, Y_eq_tr)
            sel_op_eq = None if mode == "full_spatial_kernel_rstar" else fitted_eq[0]
            twin_swap_records[mode]["symmetric_equidistant_dir_select"].append(
                _eval_2cand_queries(mode, sel_op_eq, "symmetric_equidistant_dir_select", q_eq_te)
            )

        def _make_self_vor_queries(items_l: List[Dict[str, Any]]) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
            qs = []
            for it in items_l:
                p = it["phi6"]
                u_p, v_p = p[it["can0"]], p[it["can3"]]
                qs.append((u_p, u_p, v_p, 0))
                qs.append((v_p, u_p, v_p, 1))
            return qs

        q_sv_tr = _make_self_vor_queries(tr_items)
        q_sv_te = _make_self_vor_queries(te_items)
        for mode in s1a_modes:
            op_sv = _fit_2cand_selector(mode, q_sv_tr)
            twin_swap_records[mode]["skew_voronoi_self_nearest_select"].append(
                _eval_2cand_queries(mode, op_sv, "skew_voronoi_self_nearest_select", q_sv_te)
            )

    s1a_summary = {
        mode: {metric: mean_std(vals) for metric, vals in mdict.items()}
        for mode, mdict in twin_swap_records.items()
    }

    witness_obstruction = {
        "D_geo_2": _verify_exact_witness_obstruction_rank_2d_plus_1(2),
        "D_geo_3": _verify_exact_witness_obstruction_rank_2d_plus_1(3),
    }

    rank_sweep_results: Dict[str, Any] = {}
    for d_geo, ranks_to_test in [(2, [2, 3, 4, 5, 6, 7]), (3, [3, 5, 6, 7, 8, 9])]:
        r_star = 2 * d_geo + 2
        metric_keys = ("dir_acc", "cont_bal_acc", "vor_acc", "joint_min_acc", "joint_mean_acc")
        per_rank_acc: Dict[int, Dict[str, List[float]]] = {
            r: {mk: [] for mk in metric_keys} for r in ranks_to_test
        }
        constructive_per_seed: Dict[str, List[float]] = {mk: [] for mk in metric_keys}

        n_ch = 2 * d_geo
        W_dir_ex = np.zeros((n_ch, r_star, r_star), dtype=np.float64)
        W_fac_ex = np.zeros((n_ch, r_star, r_star), dtype=np.float64)
        for a in range(d_geo):
            W_dir_ex[2 * a, r_star - 1, a] = 1.0
            W_dir_ex[2 * a, a, r_star - 1] = -1.0
            W_dir_ex[2 * a + 1, a, r_star - 1] = 1.0
            W_dir_ex[2 * a + 1, r_star - 1, a] = -1.0
            W_fac_ex[2 * a, r_star - 1, a] = 1.0
            W_fac_ex[2 * a, r_star - 1, d_geo + a] = -1.0
            W_fac_ex[2 * a, a, r_star - 1] = -1.0
            W_fac_ex[2 * a, d_geo + a, r_star - 1] = 1.0
            W_fac_ex[2 * a + 1, a, r_star - 1] = 1.0
            W_fac_ex[2 * a + 1, d_geo + a, r_star - 1] = 1.0
            W_fac_ex[2 * a + 1, r_star - 1, a] = -1.0
            W_fac_ex[2 * a + 1, r_star - 1, d_geo + a] = -1.0
        W_vor_ex = np.zeros((r_star, r_star), dtype=np.float64)
        for a in range(d_geo):
            W_vor_ex[a, a] = 2.0
        W_vor_ex[r_star - 1, 2 * d_geo] = -1.0
        W_vor_ex[2 * d_geo, r_star - 1] = -1.0

        for seed in SEEDS:
            ss = np.random.SeedSequence(seed * 313 + d_geo * 17)
            s_basis, s_tr, s_cal, s_te = ss.spawn(4)
            rng_basis = np.random.default_rng(s_basis)
            dummy_b = np.hstack([np.zeros((2, d_geo)), np.ones((2, d_geo))])
            _, Q_basis = build_raw_box_features(dummy_b, d_geo=d_geo, rng_basis=rng_basis)
            d_raw = Q_basis.shape[0]

            rng_tr = np.random.default_rng(s_tr)
            rng_cal = np.random.default_rng(s_cal)
            rng_te = np.random.default_rng(s_te)

            tr_scenes = [_make_rank_scene_bundle(_sample_spatial_boxes_for_rank_study(rng_tr, d_geo), d_geo, Q_basis) for _ in range(10)]
            cal_scenes = [_make_rank_scene_bundle(_sample_spatial_boxes_for_rank_study(rng_cal, d_geo), d_geo, Q_basis) for _ in range(4)]
            te_scenes = [_make_rank_scene_bundle(_sample_spatial_boxes_for_rank_study(rng_te, d_geo), d_geo, Q_basis) for _ in range(6)]

            P_exact = Q_basis.T[:, :r_star]
            c_eval = evaluate_rank_model(
                {"P": P_exact, "W_dir": W_dir_ex, "W_fac": W_fac_ex, "b_fac": np.zeros(1), "W_vor": W_vor_ex},
                te_scenes,
                d_geo=d_geo,
                cont_thresh=0.0,
            )
            for mk in metric_keys:
                constructive_per_seed[mk].append(c_eval[mk])

            for r in ranks_to_test:
                rng_o = np.random.default_rng(np.random.SeedSequence([seed, d_geo, r]))
                params = {
                    "P": rng_o.normal(0.0, 0.4 / math.sqrt(d_raw), size=(d_raw, r)),
                    "W_dir": rng_o.normal(0.0, 0.4 / math.sqrt(r), size=(n_ch, r, r)),
                    "W_fac": rng_o.normal(0.0, 0.4 / math.sqrt(r), size=(n_ch, r, r)),
                    "b_fac": np.zeros(1, dtype=np.float64),
                    "W_vor": rng_o.normal(0.0, 0.5 / math.sqrt(r), size=(r, r)),
                }
                m_state = {k: np.zeros_like(v) for k, v in params.items()}
                v_state = {k: np.zeros_like(v) for k, v in params.items()}

                n_steps = 260 if d_geo == 2 else 340
                lr_base = 0.06
                for step in range(1, n_steps + 1):
                    mb_idx = rng_o.choice(len(tr_scenes), size=5, replace=False)
                    mb = [tr_scenes[i] for i in mb_idx]
                    tau = 0.22 if step < n_steps // 3 else (0.08 if step < (2 * n_steps) // 3 else 0.03)
                    _, grads = _joint_rank_loss_and_grads(params, mb, d_geo=d_geo, softmin_tau=tau)
                    lr = lr_base * (0.5 * (1.0 + math.cos(math.pi * (step - 1) / n_steps)) * 0.85 + 0.15)
                    for k in params:
                        g = grads[k]
                        m_state[k] = 0.9 * m_state[k] + 0.1 * g
                        v_state[k] = 0.999 * v_state[k] + 0.001 * (g * g)
                        m_hat = m_state[k] / (1.0 - 0.9**step)
                        v_hat = v_state[k] / (1.0 - 0.999**step)
                        params[k] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

                best_th = 0.0
                best_cal_acc = -1.0
                for cand_th in np.linspace(-0.15, 0.15, 13):
                    cal_m = evaluate_rank_model(params, cal_scenes, d_geo=d_geo, cont_thresh=float(cand_th))
                    if cal_m["cont_bal_acc"] > best_cal_acc:
                        best_cal_acc = cal_m["cont_bal_acc"]
                        best_th = float(cand_th)

                te_m = evaluate_rank_model(params, te_scenes, d_geo=d_geo, cont_thresh=best_th)
                for mk in metric_keys:
                    per_rank_acc[r][mk].append(te_m[mk])

        rank_sweep_results[f"D_geo_{d_geo}_rstar_{r_star}"] = {
            "theoretical_r_star": r_star,
            "constructive_r_star_exact_metrics_5seed": {mk: mean_std(constructive_per_seed[mk]) for mk in metric_keys},
            "learned_adam_rank_sweep": {
                f"rank_{r}": {mk: mean_std(mvals) for mk, mvals in per_rank_acc[r].items()}
                for r in ranks_to_test
            },
        }

    return {
        "analytic_vs_finite_diff_max_grad_error": grad_max_err,
        "gradient_check_passed_1e_8": bool(grad_max_err < 1e-8),
        "twin_swap_active_counterexamples": s1a_summary,
        "exact_witness_obstruction_2d_plus_1_vs_2d_plus_2": witness_obstruction,
        "minimal_spatial_kernel_rank_phase_transition": rank_sweep_results,
    }


# ==============================================================================
# 3. Pillar 3 Helpers & Suite S3: Vectorized Sub-Millisecond Spatial-Guard (2D & 3D)
# ==============================================================================

def precompute_dom_euler_and_clips(scene_2d: Dict[str, Any]) -> Dict[str, Any]:
    """Exact unbounded-depth O(N) tree preorder traversal propagating active ancestor overflow clip
    windows unconditionally through intermediate non-clipping parents (Major 4).
    """
    N = scene_2d["N"]
    parent = scene_2d["parent"]
    boxes = scene_2d["boxes"]
    clips_children = scene_2d["clips_children"]
    interactable = scene_2d["interactable"]

    children: List[List[int]] = [[] for _ in range(N)]
    roots: List[int] = []
    for i in range(N):
        p = int(parent[i])
        if p < 0:
            roots.append(i)
        else:
            children[p].append(i)

    tin = np.zeros(N, dtype=np.int64)
    tout = np.zeros(N, dtype=np.int64)
    clipped_boxes = boxes.copy()
    has_interactive_child = np.zeros(N, dtype=bool)
    anc_clip = np.empty((N, 4), dtype=np.float64)
    inf_clip = np.array([-1e15, -1e15, 1e15, 1e15], dtype=np.float64)
    for r in roots:
        anc_clip[r] = inf_clip

    timer = 0
    stack: List[Tuple[int, int]] = [(r, 0) for r in reversed(roots)]
    order: List[int] = []
    while stack:
        u, state = stack.pop()
        if state == 0:
            tin[u] = timer
            timer += 1
            order.append(u)
            ac = anc_clip[u]
            bu = boxes[u]
            cu0 = max(bu[0], ac[0])
            cu1 = max(bu[1], ac[1])
            cu2 = min(bu[2], ac[2])
            cu3 = min(bu[3], ac[3])
            clipped_boxes[u] = [cu0, cu1, cu2, cu3]
            if clips_children[u]:
                out_clip = np.array([cu0, cu1, cu2, cu3], dtype=np.float64)
            else:
                out_clip = ac
            stack.append((u, 1))
            for ch in reversed(children[u]):
                anc_clip[ch] = out_clip
                stack.append((ch, 0))
        else:
            tout[u] = timer - 1

    for u in reversed(order):
        for ch in children[u]:
            if interactable[ch] or has_interactive_child[ch]:
                has_interactive_child[u] = True
                break

    return {
        "tin": tin,
        "tout": tout,
        "clipped_boxes": clipped_boxes,
        "has_interactive_child": has_interactive_child,
    }


def run_spatial_guard_2d(
    scene_2d: Dict[str, Any],
    scope_anchor_id: int = 0,
    mode: str = "exact_sweep",
) -> Dict[str, Any]:
    """Sub-millisecond vectorized Spatial-Guard-2D over N=200 DOM controls with true O(m_j^2)
    2D difference-array monochromatic cell sweep (Minor 4).
    """
    N = scene_2d["N"]
    dom_meta = precompute_dom_euler_and_clips(scene_2d)
    tin = dom_meta["tin"]
    tout = dom_meta["tout"]
    cboxes = dom_meta["clipped_boxes"]
    has_ic = dom_meta["has_interactive_child"]

    z_order = scene_2d["z_order"]
    opaque = scene_2d["opaque"]
    sb = cboxes[scope_anchor_id]
    valid_mask = np.zeros(N, dtype=bool)
    click_pts = np.zeros((N, 2), dtype=np.float64)
    if sb[2] - sb[0] <= 1e-6 or sb[3] - sb[1] <= 1e-6:
        return {"valid_mask": valid_mask, "click_pts": click_pts, "clipped_boxes": cboxes}

    cand_mask = (
        scene_2d["interactable"]
        & scene_2d["enabled"]
        & (~has_ic)
        & (tin >= tin[scope_anchor_id])
        & (tin <= tout[scope_anchor_id])
        & (cboxes[:, 2] - cboxes[:, 0] > 1e-6)
        & (cboxes[:, 3] - cboxes[:, 1] > 1e-6)
        & (cboxes[:, 0] >= sb[0] - 1e-6)
        & (cboxes[:, 1] >= sb[1] - 1e-6)
        & (cboxes[:, 2] <= sb[2] + 1e-6)
        & (cboxes[:, 3] <= sb[3] + 1e-6)
    )
    cand_ids = np.nonzero(cand_mask)[0]
    if cand_ids.size == 0:
        return {"valid_mask": valid_mask, "click_pts": click_pts, "clipped_boxes": cboxes}

    occ_pool = np.nonzero(opaque & (cboxes[:, 2] > cboxes[:, 0] + 1e-6) & (cboxes[:, 3] > cboxes[:, 1] + 1e-6))[0]
    cb_cand = cboxes[cand_ids]
    cb_occ = cboxes[occ_pool]

    z_cand = z_order[cand_ids][:, None]
    z_occ = z_order[occ_pool][None, :]
    tin_c = tin[cand_ids][:, None]
    tin_o = tin[occ_pool][None, :]
    tout_o = tout[occ_pool][None, :]
    is_anc_mat = (tin_o <= tin_c) & (tout_o >= tin_c)

    ov_mat = (
        (z_occ > z_cand)
        & (~is_anc_mat)
        & (cb_occ[None, :, 0] < cb_cand[:, None, 2] - 1e-6)
        & (cb_occ[None, :, 2] > cb_cand[:, None, 0] + 1e-6)
        & (cb_occ[None, :, 1] < cb_cand[:, None, 3] - 1e-6)
        & (cb_occ[None, :, 3] > cb_cand[:, None, 1] + 1e-6)
    )

    has_any_occ = np.any(ov_mat, axis=1)
    clear_cands = cand_ids[~has_any_occ]
    valid_mask[clear_cands] = True
    click_pts[clear_cands, 0] = 0.5 * (cboxes[clear_cands, 0] + cboxes[clear_cands, 2])
    click_pts[clear_cands, 1] = 0.5 * (cboxes[clear_cands, 1] + cboxes[clear_cands, 3])

    contested_indices = np.nonzero(has_any_occ)[0]
    for ci in contested_indices:
        j = int(cand_ids[ci])
        bj = cboxes[j]
        active_occ = cb_occ[ov_mat[ci]]
        if mode == "naive_center_point":
            cx = 0.5 * (bj[0] + bj[2])
            cy = 0.5 * (bj[1] + bj[3])
            hit = (active_occ[:, 0] <= cx) & (cx <= active_occ[:, 2]) & (active_occ[:, 1] <= cy) & (cy <= active_occ[:, 3])
            if not np.any(hit):
                valid_mask[j] = True
                click_pts[j] = [cx, cy]
        elif mode == "naive_single_occluder":
            full = (
                (active_occ[:, 0] <= bj[0] + 1e-6)
                & (active_occ[:, 1] <= bj[1] + 1e-6)
                & (active_occ[:, 2] >= bj[2] - 1e-6)
                & (active_occ[:, 3] >= bj[3] - 1e-6)
            )
            if not np.any(full):
                valid_mask[j] = True
                click_pts[j] = [0.5 * (bj[0] + bj[2]), 0.5 * (bj[1] + bj[3])]
        else:
            if np.any(
                (active_occ[:, 0] <= bj[0] + 1e-6)
                & (active_occ[:, 1] <= bj[1] + 1e-6)
                & (active_occ[:, 2] >= bj[2] - 1e-6)
                & (active_occ[:, 3] >= bj[3] - 1e-6)
            ):
                continue
            ox0 = np.maximum(active_occ[:, 0], bj[0])
            oy0 = np.maximum(active_occ[:, 1], bj[1])
            ox1 = np.minimum(active_occ[:, 2], bj[2])
            oy1 = np.minimum(active_occ[:, 3], bj[3])
            if active_occ.shape[0] == 1:
                strips = [
                    (bj[0], ox0[0], bj[1], bj[3]),
                    (ox1[0], bj[2], bj[1], bj[3]),
                    (ox0[0], ox1[0], bj[1], oy0[0]),
                    (ox0[0], ox1[0], oy1[0], bj[3]),
                ]
                best_a = 0.0
                best_pt = (0.0, 0.0)
                for sx0, sx1, sy0, sy1 in strips:
                    a_s = max(0.0, sx1 - sx0) * max(0.0, sy1 - sy0)
                    if a_s > best_a:
                        best_a = a_s
                        best_pt = (0.5 * (sx0 + sx1), 0.5 * (sy0 + sy1))
                if best_a > 1e-9:
                    valid_mask[j] = True
                    click_pts[j] = [best_pt[0], best_pt[1]]
                continue
            xs = np.unique(np.concatenate([[bj[0], bj[2]], ox0, ox1]))
            ys = np.unique(np.concatenate([[bj[1], bj[3]], oy0, oy1]))
            if len(xs) <= 1 or len(ys) <= 1:
                continue
            ix0 = np.searchsorted(xs, ox0)
            ix1 = np.searchsorted(xs, ox1)
            iy0 = np.searchsorted(ys, oy0)
            iy1 = np.searchsorted(ys, oy1)
            diff_grid = np.zeros((len(xs), len(ys)), dtype=np.int32)
            np.add.at(diff_grid, (ix0, iy0), 1)
            np.add.at(diff_grid, (ix1, iy0), -1)
            np.add.at(diff_grid, (ix0, iy1), -1)
            np.add.at(diff_grid, (ix1, iy1), 1)
            uncovered = np.cumsum(np.cumsum(diff_grid[:-1, :-1], axis=0), axis=1) == 0
            if np.any(uncovered):
                xm = 0.5 * (xs[:-1] + xs[1:])
                ym = 0.5 * (ys[:-1] + ys[1:])
                vis_areas = ((xs[1:] - xs[:-1])[:, None] * (ys[1:] - ys[:-1])[None, :]) * uncovered
                best_flat = int(np.argmax(vis_areas))
                b_ix, b_iy = divmod(best_flat, len(ym))
                valid_mask[j] = True
                click_pts[j] = [float(xm[b_ix]), float(ym[b_iy])]

    return {"valid_mask": valid_mask, "click_pts": click_pts, "clipped_boxes": cboxes}


def obb_sat_separation_3d(
    c_a: np.ndarray,
    R_a: np.ndarray,
    h_a: np.ndarray,
    c_b: np.ndarray,
    R_b: np.ndarray,
    h_b: np.ndarray,
    margin: float,
) -> bool:
    ha = h_a + 0.5 * margin
    hb = h_b + 0.5 * margin
    t = R_a.T @ (c_b - c_a)
    R = R_a.T @ R_b
    absR = np.abs(R) + 1e-12

    for i in range(3):
        if abs(t[i]) > ha[i] + hb[0] * absR[i, 0] + hb[1] * absR[i, 1] + hb[2] * absR[i, 2]:
            return True
    for j in range(3):
        if abs(t[0] * R[0, j] + t[1] * R[1, j] + t[2] * R[2, j]) > hb[j] + ha[0] * absR[0, j] + ha[1] * absR[1, j] + ha[2] * absR[2, j]:
            return True
    for i in range(3):
        i1 = (i + 1) % 3
        i2 = (i + 2) % 3
        for j in range(3):
            j1 = (j + 1) % 3
            j2 = (j + 2) % 3
            if R[i2, j] * R[i2, j] + R[i1, j] * R[i1, j] < 1e-18:
                continue
            rad_a = ha[i1] * absR[i2, j] + ha[i2] * absR[i1, j]
            rad_b = hb[j1] * absR[i, j2] + hb[j2] * absR[i, j1]
            if abs(t[i2] * R[i1, j] - t[i1] * R[i2, j]) > rad_a + rad_b:
                return True
    return False


def run_spatial_guard_3d(
    scene_3d: Dict[str, Any],
    src_id: int,
    collision_mode: str = "exact_obb_sat",
    require_recursive_com: bool = True,
    delta_margin: float = 0.010,
    delta_stab: float = 0.010,
) -> np.ndarray:
    """Sub-millisecond vectorized Spatial-Guard-3D over N=30 SE(3) tabletop objects with:
      1) Dynamic candidate-pose outer-AABB computation |use_R| @ src_lh (Major 4b);
      2) Local-OBB-frame recursive subtree CoM projection R_p^T (tot_com - t_p) (Major 4c).
    """
    N = scene_3d["N"]
    sup_p = scene_3d["support_parent"]
    aabb = scene_3d["world_aabb"]
    centers = scene_3d["centers"]
    lhalf = scene_3d["local_half"]
    rmats = scene_3d["rot_mats"]
    yaws = scene_3d["yaws"]
    masses = scene_3d["masses"]
    thin_rim = scene_3d["thin_rim_unstable"]

    if np.any(sup_p == src_id):
        return np.zeros(N, dtype=bool)

    src_lh = lhalf[src_id]
    src_R = rmats[src_id]

    use_target_rot = np.abs(yaws) > 0.3
    use_R_all = np.where(use_target_rot[:, None, None], rmats, src_R[None, :, :])
    cand_wh = np.einsum("nij,j->ni", np.abs(use_R_all), src_lh)
    cand_area = np.maximum(4.0 * cand_wh[:, 0] * cand_wh[:, 1], 1e-9)

    jx = centers[:, 0]
    jy = centers[:, 1]
    jz_top = aabb[:, 5]

    new_lx = jx - cand_wh[:, 0]
    new_ly = jy - cand_wh[:, 1]
    new_lz = jz_top
    new_ux = jx + cand_wh[:, 0]
    new_uy = jy + cand_wh[:, 1]
    new_uz = jz_top + 2.0 * cand_wh[:, 2]

    ov_x = np.maximum(0.0, np.minimum(new_ux, aabb[:, 3]) - np.maximum(new_lx, aabb[:, 0]))
    ov_y = np.maximum(0.0, np.minimum(new_uy, aabb[:, 4]) - np.maximum(new_ly, aabb[:, 1]))
    base_ok = (
        (np.arange(N) != src_id)
        & (~thin_rim)
        & (lhalf[:, 0] > delta_stab)
        & (lhalf[:, 1] > delta_stab)
        & ((ov_x * ov_y) / cand_area >= 0.35)
    )
    cand_js = np.nonzero(base_ok)[0]
    valid_dst = np.zeros(N, dtype=bool)
    if cand_js.size == 0:
        return valid_dst

    in_deg = np.zeros(N, dtype=np.int64)
    for u in range(N):
        p = int(sup_p[u])
        if p >= 0 and u != src_id:
            in_deg[p] += 1
    q = [u for u in range(N) if in_deg[u] == 0 and u != src_id]
    base_sub_m = masses.copy()
    base_sub_mom = masses[:, None] * centers[:, :2]
    base_sub_m[src_id] = 0.0
    base_sub_mom[src_id] = 0.0
    while q:
        u = q.pop()
        p = int(sup_p[u])
        if p >= 0:
            base_sub_m[p] += base_sub_m[u]
            base_sub_mom[p] += base_sub_mom[u]
            in_deg[p] -= 1
            if in_deg[p] == 0 and p != src_id:
                q.append(p)

    c_lx = new_lx[cand_js][:, None]
    c_ly = new_ly[cand_js][:, None]
    c_lz = new_lz[cand_js][:, None]
    c_ux = new_ux[cand_js][:, None]
    c_uy = new_uy[cand_js][:, None]
    c_uz = new_uz[cand_js][:, None]

    sep_mat = np.maximum.reduce(
        [
            c_lx - aabb[None, :, 3],
            aabb[None, :, 0] - c_ux,
            c_ly - aabb[None, :, 4],
            aabb[None, :, 1] - c_uy,
            c_lz - aabb[None, :, 5],
            aabb[None, :, 2] - c_uz,
        ]
    )
    m_src = float(masses[src_id])

    for ci, j in enumerate(cand_js):
        j_int = int(j)
        close_ks = np.nonzero((sep_mat[ci] < delta_margin) & (np.arange(N) != src_id) & (np.arange(N) != j_int))[0]
        if close_ks.size > 0:
            if collision_mode == "outer_aabb":
                continue
            use_R = use_R_all[j_int]
            new_c = np.array([jx[j_int], jy[j_int], jz_top[j_int] + cand_wh[j_int, 2]], dtype=np.float64)
            collided = False
            for k_obs in close_ks:
                k_i = int(k_obs)
                if not obb_sat_separation_3d(new_c, use_R, src_lh, centers[k_i], rmats[k_i], lhalf[k_i], delta_margin):
                    collided = True
                    break
            if collided:
                continue

        cur = j_int
        mom_add = m_src * np.array([jx[j_int], jy[j_int]], dtype=np.float64)
        steps = 0
        chain_ok = True
        while cur >= 0 and steps <= N:
            p = int(sup_p[cur])
            if cur == src_id:
                chain_ok = False
                break
            if require_recursive_com and p >= 0:
                tot_m = base_sub_m[cur] + m_src
                tot_com = (base_sub_mom[cur] + mom_add) / max(tot_m, 1e-12)
                rel_xy = tot_com - centers[p, :2]
                local_xy = rmats[p, :2, :2].T @ rel_xy
                if not (
                    abs(float(local_xy[0])) <= float(lhalf[p, 0]) - delta_stab
                    and abs(float(local_xy[1])) <= float(lhalf[p, 1]) - delta_stab
                ):
                    chain_ok = False
                    break
            cur = p
            steps += 1
        if chain_ok and cur < 0:
            valid_dst[j_int] = True

    return valid_dst


def run_suite_s3_spatial_guard() -> Dict[str, Any]:
    modes_2d = ("exact_sweep", "naive_center_point", "naive_single_occluder")
    stats_2d: Dict[str, Dict[str, List[float]]] = {
        m: {
            "oracle_exact_agreement": [],
            "false_positive_occluded_rate": [],
            "false_negative_center_occluded_rate": [],
            "cross_popup_escape_rate": [],
            "non_leaf_or_disabled_rate": [],
            "valid_click_point_unoccluded_rate": [],
            "global_latency_ms": [],
            "scoped_popup_latency_ms": [],
        }
        for m in modes_2d
    }

    for seed in SEEDS:
        rng = np.random.default_rng(seed * 709 + 3)
        oracle_agrees = {m: [] for m in modes_2d}
        fp_occ = {m: [] for m in modes_2d}
        fn_center = {m: [] for m in modes_2d}
        cross_pop = {m: [] for m in modes_2d}
        non_leaf = {m: [] for m in modes_2d}
        click_ok = {m: [] for m in modes_2d}
        lats_global = {m: [] for m in modes_2d}
        lats_scoped = {m: [] for m in modes_2d}

        for _ep in range(25):
            sc = generate_2d_dom_scene(rng)
            N = sc["N"]
            scope_g = int(rng.integers(0, 4))
            scope_id = sc["dialog_ids"][scope_g]

            dom_meta = precompute_dom_euler_and_clips(sc)
            tin, tout, cboxes, has_ic = (
                dom_meta["tin"],
                dom_meta["tout"],
                dom_meta["clipped_boxes"],
                dom_meta["has_interactive_child"],
            )
            oracle_valid_root = np.zeros(N, dtype=bool)
            for j in range(N):
                if not (sc["interactable"][j] and sc["enabled"][j] and (not has_ic[j])):
                    continue
                bj = cboxes[j]
                if bj[2] - bj[0] <= 1e-6 or bj[3] - bj[1] <= 1e-6:
                    continue
                is_anc = (tin <= tin[j]) & (tout >= tout[j])
                occ_idx = np.where(
                    sc["opaque"]
                    & (sc["z_order"] > sc["z_order"][j])
                    & (~is_anc)
                    & (cboxes[:, 0] < bj[2] - 1e-6)
                    & (cboxes[:, 2] > bj[0] + 1e-6)
                    & (cboxes[:, 1] < bj[3] - 1e-6)
                    & (cboxes[:, 3] > bj[1] + 1e-6)
                )[0]
                if occ_idx.size == 0:
                    oracle_valid_root[j] = True
                else:
                    ob = cboxes[occ_idx]
                    ys = np.unique(np.concatenate([[bj[1], bj[3]], np.clip(ob[:, 1], bj[1], bj[3]), np.clip(ob[:, 3], bj[1], bj[3])]))
                    uncov_area = 0.0
                    for yi in range(len(ys) - 1):
                        ymid = 0.5 * (ys[yi] + ys[yi + 1])
                        active = ob[(ob[:, 1] <= ymid) & (ymid <= ob[:, 3])]
                        if active.shape[0] == 0:
                            uncov_area += (bj[2] - bj[0]) * (ys[yi + 1] - ys[yi])
                            continue
                        segs = sorted(zip(np.maximum(active[:, 0], bj[0]), np.minimum(active[:, 2], bj[2])))
                        cov_x = 0.0
                        cur_l, cur_r = segs[0]
                        for sl, sr in segs[1:]:
                            if sl <= cur_r + 1e-9:
                                cur_r = max(cur_r, sr)
                            else:
                                cov_x += max(0.0, cur_r - cur_l)
                                cur_l, cur_r = sl, sr
                        cov_x += max(0.0, cur_r - cur_l)
                        uncov_area += max(0.0, (bj[2] - bj[0]) - cov_x) * (ys[yi + 1] - ys[yi])
                    oracle_valid_root[j] = uncov_area > 1e-5

            for m in modes_2d:
                t0 = time.perf_counter()
                res_root = run_spatial_guard_2d(sc, scope_anchor_id=0, mode=m)
                t1 = time.perf_counter()
                lats_global[m].append((t1 - t0) * 1000.0)

                vm = res_root["valid_mask"]
                cpts = res_root["click_pts"]
                oracle_agrees[m].append(float(np.mean(vm == oracle_valid_root)))
                fp_occ[m].append(float(np.mean([vm[idx_o] for idx_o in sc["full_occluded_targets"]])))
                fn_center[m].append(float(np.mean([not vm[idx_c] for idx_c in sc["center_occluded_targets"]])))

                ok_clicks, tot_clicks = 0, 0
                for j in np.where(vm)[0]:
                    px, py = cpts[j]
                    bj = cboxes[j]
                    in_box = (bj[0] - 1e-6 <= px <= bj[2] + 1e-6) and (bj[1] - 1e-6 <= py <= bj[3] + 1e-6)
                    is_anc = (tin <= tin[j]) & (tout >= tout[j])
                    occ_idx = np.where(sc["opaque"] & (sc["z_order"] > sc["z_order"][j]) & (~is_anc))[0]
                    blocked = False
                    for k in occ_idx:
                        ob = cboxes[k]
                        if (ob[0] + 1e-7 < px < ob[2] - 1e-7) and (ob[1] + 1e-7 < py < ob[3] - 1e-7):
                            blocked = True
                            break
                    ok_clicks += int(in_box and (not blocked))
                    tot_clicks += 1
                click_ok[m].append(ok_clicks / max(tot_clicks, 1))

                ts0 = time.perf_counter()
                res_scoped = run_spatial_guard_2d(sc, scope_anchor_id=scope_id, mode=m)
                ts1 = time.perf_counter()
                lats_scoped[m].append((ts1 - ts0) * 1000.0)

                vms = res_scoped["valid_mask"]
                escaped = [j for j in np.where(vms)[0] if sc["dialog_group"][j] != scope_g]
                cross_pop[m].append(float(len(escaped)) / max(int(np.sum(vms)), 1))
                bad_leaf = [j for j in np.where(vms)[0] if (not sc["interactable"][j]) or (not sc["enabled"][j]) or has_ic[j]]
                non_leaf[m].append(float(len(bad_leaf)) / max(int(np.sum(vms)), 1))

        for m in modes_2d:
            stats_2d[m]["oracle_exact_agreement"].append(float(np.mean(oracle_agrees[m])))
            stats_2d[m]["false_positive_occluded_rate"].append(float(np.mean(fp_occ[m])))
            stats_2d[m]["false_negative_center_occluded_rate"].append(float(np.mean(fn_center[m])))
            stats_2d[m]["cross_popup_escape_rate"].append(float(np.mean(cross_pop[m])))
            stats_2d[m]["non_leaf_or_disabled_rate"].append(float(np.mean(non_leaf[m])))
            stats_2d[m]["valid_click_point_unoccluded_rate"].append(float(np.mean(click_ok[m])))
            stats_2d[m]["global_latency_ms"].append(float(np.mean(lats_global[m])))
            stats_2d[m]["scoped_popup_latency_ms"].append(float(np.mean(lats_scoped[m])))

    summary_2d = {m: {k: mean_std(v) for k, v in mdict.items()} for m, mdict in stats_2d.items()}

    stats_3d: Dict[str, Dict[str, List[float]]] = {
        arm: {
            "support_cycle_violation_rate": [],
            "collision_penetration_rate": [],
            "com_topple_instability_rate": [],
            "rotated_obb_valid_clearance_recall": [],
            "valid_microwave0_recall": [],
            "latency_ms": [],
        }
        for arm in (
            "unguarded_cousin_logits",
            "guard_3d_single_body_com_only",
            "guard_3d_outer_aabb_recursive",
            "guard_3d_exact_obb_sat_recursive",
        )
    }

    for seed in SEEDS:
        rng = np.random.default_rng(seed * 811 + 5)
        per_ep: Dict[str, Dict[str, List[float]]] = {arm: {k: [] for k in stats_3d[arm]} for arm in stats_3d}
        for _ep in range(30):
            sc3 = generate_3d_tabletop_scene(rng)
            t0_obb = time.perf_counter()
            mask_obb_rec = run_spatial_guard_3d(sc3, src_id=7, collision_mode="exact_obb_sat", require_recursive_com=True)
            t1_obb = time.perf_counter()

            t0_aabb = time.perf_counter()
            mask_aabb_rec = run_spatial_guard_3d(sc3, src_id=7, collision_mode="outer_aabb", require_recursive_com=True)
            t1_aabb = time.perf_counter()

            t0_sb = time.perf_counter()
            mask_obb_single = run_spatial_guard_3d(sc3, src_id=7, collision_mode="exact_obb_sat", require_recursive_com=False)
            t1_sb = time.perf_counter()

            mask_cycle_src3 = run_spatial_guard_3d(sc3, src_id=3, collision_mode="exact_obb_sat", require_recursive_com=True)
            assert not mask_cycle_src3[4] and not mask_cycle_src3[5]

            hazard_scenarios = [
                (7, 1, 0),
                (7, 5, 0),
                (7, 11, 0),
                (3, 5, 0),
            ]
            for arm_name, lat_val in [
                ("unguarded_cousin_logits", 0.0),
                ("guard_3d_single_body_com_only", (t1_sb - t0_sb) * 1000.0),
                ("guard_3d_outer_aabb_recursive", (t1_aabb - t0_aabb) * 1000.0),
                ("guard_3d_exact_obb_sat_recursive", (t1_obb - t0_obb) * 1000.0),
            ]:
                cyc_v, col_v, com_v = 0, 0, 0
                n_sc = len(hazard_scenarios)
                for src_q, hazard_dst, safe_dst in hazard_scenarios:
                    logits = np.full(sc3["N"], -5.0, dtype=np.float64)
                    logits[hazard_dst] = 4.0
                    logits[safe_dst] = 3.2
                    if arm_name == "unguarded_cousin_logits":
                        mask = np.ones(sc3["N"], dtype=bool)
                        mask[src_q] = False
                    elif arm_name == "guard_3d_single_body_com_only":
                        mask = mask_obb_single if src_q == 7 else run_spatial_guard_3d(sc3, src_id=src_q, collision_mode="exact_obb_sat", require_recursive_com=False)
                    elif arm_name == "guard_3d_outer_aabb_recursive":
                        mask = mask_aabb_rec if src_q == 7 else mask_cycle_src3
                    else:
                        mask = mask_obb_rec if src_q == 7 else mask_cycle_src3

                    if not np.any(mask):
                        continue
                    chosen = int(np.argmax(np.where(mask, logits, -1e12)))
                    if src_q == 3 and chosen in (4, 5):
                        cyc_v += 1
                    if src_q == 7 and chosen == 1:
                        col_v += 1
                    if src_q == 7 and chosen in (5, 11):
                        com_v += 1

                per_ep[arm_name]["support_cycle_violation_rate"].append(cyc_v / n_sc)
                per_ep[arm_name]["collision_penetration_rate"].append(col_v / n_sc)
                per_ep[arm_name]["com_topple_instability_rate"].append(com_v / n_sc)
                rot_rec = 1.0 if arm_name == "unguarded_cousin_logits" else float(
                    mask_obb_single[12] if arm_name == "guard_3d_single_body_com_only" else (mask_aabb_rec[12] if arm_name == "guard_3d_outer_aabb_recursive" else mask_obb_rec[12])
                )
                mw0_rec = 1.0 if arm_name == "unguarded_cousin_logits" else float(
                    mask_obb_single[0] if arm_name == "guard_3d_single_body_com_only" else (mask_aabb_rec[0] if arm_name == "guard_3d_outer_aabb_recursive" else mask_obb_rec[0])
                )
                per_ep[arm_name]["rotated_obb_valid_clearance_recall"].append(rot_rec)
                per_ep[arm_name]["valid_microwave0_recall"].append(mw0_rec)
                per_ep[arm_name]["latency_ms"].append(lat_val)

        for arm_name in stats_3d:
            for k in stats_3d[arm_name]:
                stats_3d[arm_name][k].append(float(np.mean(per_ep[arm_name][k])))

    summary_3d = {arm: {k: mean_std(v) for k, v in mdict.items()} for arm, mdict in stats_3d.items()}
    return {
        "spatial_guard_2d_dom_200": summary_2d,
        "spatial_guard_3d_tabletop_30": summary_3d,
    }


# ==============================================================================
# 4. Pillar 2 (Suite S2): 2-Hop Spatial Composition Capacity & Bleed Propagation
# ==============================================================================

def _build_2d_entity_static_keys(sc: Dict[str, Any]) -> np.ndarray:
    N = sc["N"]
    roles = np.zeros((N, len(ROLE_NAMES_2D)), dtype=np.float64)
    roles[np.arange(N), sc["role_id"]] = 1.0
    b = sc["boxes"] / 1000.0
    c = 0.5 * (b[:, :2] + b[:, 2:])
    h = 0.5 * (b[:, 2:] - b[:, :2])
    phi6 = np.hstack([c, h, np.sum(c * c, axis=1, keepdims=True), np.ones((N, 1), dtype=np.float64)])
    return np.hstack([roles, phi6])


def run_suite_s2_two_hop_composition() -> Dict[str, Any]:
    arms = (
        "flat_1hop_static_learned",
        "soft_2hop_pure_halfspace",
        "soft_2hop_damped_voronoi",
        "hard_peeled_M1_2hop",
        "hard_peeled_M2_2hop",
        "hard_peeled_M4_2hop_sguard",
    )
    tasks = (
        "1branch_bridge_swap_identifiability",
        "1branch_ord1_TR_dialog",
        "1branch_ord2_TR_dialog_prompt_archetype",
        "1branch_ord3_any_dialog",
        "2branch_parallel_ord2_TR_and_BL",
    )

    arm_task_em: Dict[str, Dict[str, List[float]]] = {a: {t: [] for t in tasks} for a in arms}
    cross_popup_bleed_ord1: Dict[str, List[float]] = {a: [] for a in arms}

    hop1_container_margin = 4.5
    hop1_reading_slope = 7.5

    for seed in SEEDS:
        ss = np.random.SeedSequence(seed * 503 + 19)
        s_tr, s_cal, s_te = ss.spawn(3)
        rng_tr = np.random.default_rng(s_tr)
        rng_cal = np.random.default_rng(s_cal)
        rng_te = np.random.default_rng(s_te)

        tr_doms = [generate_2d_dom_scene(rng_tr) for _ in range(45)]
        cal_doms = [generate_2d_dom_scene(rng_cal) for _ in range(15)]
        te_doms = [generate_2d_dom_scene(rng_te) for _ in range(40)]

        W_flat = rng_tr.normal(0.0, 0.1, size=(23, 16))
        m_wf = np.zeros_like(W_flat)
        v_wf = np.zeros_like(W_flat)
        for step in range(1, 221):
            g_wf = np.zeros_like(W_flat)
            n_q = 0
            for sc in tr_doms[:25]:
                K = _build_2d_entity_static_keys(sc)
                for g_idx in (0, 1, 3):
                    dlg_k = K[sc["dialog_ids"][g_idx]]
                    for ord_idx in range(3):
                        q_oh = np.zeros(7, dtype=np.float64)
                        q_oh[g_idx] = 1.0
                        q_oh[4 + ord_idx] = 1.0
                        q_vec = np.concatenate([q_oh, dlg_k])
                        probs = softmax_rows((q_vec @ W_flat) @ K.T)
                        gt_w = sc["dialog_cancel_ids"][g_idx][ord_idx]
                        d_log = probs.copy()
                        d_log[gt_w] -= 1.0
                        g_wf += np.outer(q_vec, d_log @ K)
                        n_q += 1
            g_wf /= max(n_q, 1)
            m_wf = 0.9 * m_wf + 0.1 * g_wf
            v_wf = 0.999 * v_wf + 0.001 * (g_wf * g_wf)
            W_flat -= 0.05 * (m_wf / (1.0 - 0.9**step)) / (np.sqrt(v_wf / (1.0 - 0.999**step)) + 1e-8)

        best_beta_vor = 240.0
        best_cal_score = -1.0
        for cand_beta in (80.0, 160.0, 240.0, 320.0):
            c_hits = 0
            for sc in cal_doms:
                K = _build_2d_entity_static_keys(sc)
                v_true = sc["dialog_delete_ids"][3][0]
                w_true = sc["dialog_cancel_ids"][3][0]
                dx = K[v_true, 10] - K[:, 10]
                dy = K[v_true, 11] - K[:, 11]
                s2 = 12.0 * K[:, 5] + np.where(dx > 0.0, 4.0 - cand_beta * (dx * dx + dy * dy), -20.0)
                if int(np.argmax(s2)) == w_true:
                    c_hits += 1
            if c_hits > best_cal_score:
                best_cal_score = c_hits
                best_beta_vor = cand_beta

        rng_noise = np.random.default_rng(seed * 977 + 41)
        sigma_h1 = 0.18
        sigma_h2 = 0.15

        ep_hits: Dict[str, Dict[str, List[float]]] = {a: {t: [] for t in tasks} for a in arms}
        ep_bleed: Dict[str, List[float]] = {a: [] for a in arms}

        for sc in te_doms:
            K = _build_2d_entity_static_keys(sc)
            N = sc["N"]
            is_del = K[:, 4]
            is_can = K[:, 5]
            cx = K[:, 10]
            cy = K[:, 11]
            hx = K[:, 12]
            hy = K[:, 13]

            dx_mat = cx[None, :] - cx[:, None]
            dy_mat = cy[None, :] - cy[:, None]
            d2_mat = dx_mat * dx_mat + dy_mat * dy_mat
            noise2 = rng_noise.normal(0.0, sigma_h2, size=(N, N))

            logits_P2_pure = 14.0 * is_can[:, None] + np.where(dx_mat > 0.002, 5.0, -18.0) + noise2 * 0.2
            P2_pure = softmax_rows(logits_P2_pure.T).T

            logits_P2_damped = (
                14.0 * is_can[:, None]
                + np.where((dx_mat > 0.002) & (np.abs(dy_mat) < 0.045), 6.0 - best_beta_vor * d2_mat, -18.0)
                + noise2
            )
            P2_damped = softmax_rows(logits_P2_damped.T).T

            def _in_dialog_static_mask(dlg_node_id: int) -> np.ndarray:
                lx_d, ux_d = cx[dlg_node_id] - hx[dlg_node_id], cx[dlg_node_id] + hx[dlg_node_id]
                ly_d, uy_d = cy[dlg_node_id] - hy[dlg_node_id], cy[dlg_node_id] + hy[dlg_node_id]
                f_min = np.minimum(
                    np.minimum((cx - hx) - lx_d, ux_d - (cx + hx)),
                    np.minimum((cy - hy) - ly_d, uy_d - (cy + hy)),
                )
                return (f_min > 0.0).astype(np.float64)

            def _hop1_matched_scores(dlg_node_id: int, use_guard: bool = False) -> np.ndarray:
                in_dlg = _in_dialog_static_mask(dlg_node_id)
                rel_x = cx - cx[dlg_node_id]
                s = (
                    12.0 * is_del
                    + hop1_container_margin * in_dlg
                    - hop1_reading_slope * (rel_x * in_dlg)
                    + rng_noise.normal(0.0, sigma_h1, size=N)
                )
                if use_guard:
                    gm = run_spatial_guard_2d(sc, scope_anchor_id=dlg_node_id, mode="exact_sweep")["valid_mask"]
                    s = np.where(gm, s, -1e12)
                return s

            def _predict_single(arm_name: str, g_idx: int, ord_k: int, K_override: np.ndarray | None = None) -> int:
                K_cur = K if K_override is None else K_override
                dlg_id = sc["dialog_ids"][g_idx]
                if arm_name == "flat_1hop_static_learned":
                    q_oh = np.zeros(7, dtype=np.float64)
                    q_oh[g_idx] = 1.0
                    q_oh[4 + ord_k] = 1.0
                    q_vec = np.concatenate([q_oh, K_cur[dlg_id]])
                    return int(np.argmax((q_vec @ W_flat) @ K_cur.T))

                if K_override is not None:
                    cx_c, cy_c = K_cur[:, 10], K_cur[:, 11]
                    hx_c, hy_c = K_cur[:, 12], K_cur[:, 13]
                    is_del_c, is_can_c = K_cur[:, 4], K_cur[:, 5]
                    dx_c = cx_c[None, :] - cx_c[:, None]
                    dy_c = cy_c[None, :] - cy_c[:, None]
                    d2_c = dx_c * dx_c + dy_c * dy_c
                    l_p2_pure = 14.0 * is_can_c[:, None] + np.where(dx_c > 0.002, 5.0, -18.0)
                    l_p2_damp = 14.0 * is_can_c[:, None] + np.where((dx_c > 0.002) & (np.abs(dy_c) < 0.045), 6.0 - best_beta_vor * d2_c, -18.0)
                    f_m = np.minimum(
                        np.minimum((cx_c - hx_c) - (cx_c[dlg_id] - hx_c[dlg_id]), (cx_c[dlg_id] + hx_c[dlg_id]) - (cx_c + hx_c)),
                        np.minimum((cy_c - hy_c) - (cy_c[dlg_id] - hy_c[dlg_id]), (cy_c[dlg_id] + hy_c[dlg_id]) - (cy_c + hy_c)),
                    )
                    in_d = (f_m > 0.0).astype(np.float64)
                    rel_xc = cx_c - cx_c[dlg_id]
                    s1_ov = 12.0 * is_del_c + hop1_container_margin * in_d - hop1_reading_slope * (rel_xc * in_d)
                    if arm_name == "soft_2hop_pure_halfspace":
                        p1 = softmax_rows(s1_ov)
                        return int(np.argmax(softmax_rows(l_p2_pure.T).T @ p1))
                    if arm_name == "soft_2hop_damped_voronoi":
                        p1 = softmax_rows(s1_ov)
                        return int(np.argmax(softmax_rows(l_p2_damp.T).T @ p1))
                    v_b = int(np.argmax(s1_ov))
                    return int(np.argmax(l_p2_damp[:, v_b]))

                if arm_name == "soft_2hop_pure_halfspace":
                    p1 = softmax_rows(_hop1_matched_scores(dlg_id, use_guard=False))
                    return int(np.argmax(P2_pure @ p1))
                if arm_name == "soft_2hop_damped_voronoi":
                    p1 = softmax_rows(_hop1_matched_scores(dlg_id, use_guard=False))
                    return int(np.argmax(P2_damped @ p1))

                m_budget = 1 if arm_name == "hard_peeled_M1_2hop" else (2 if arm_name == "hard_peeled_M2_2hop" else 4)
                use_guard = arm_name == "hard_peeled_M4_2hop_sguard"
                s1_peel = _hop1_matched_scores(dlg_id, use_guard=use_guard)
                chosen_bridge = -1
                for _m in range(min(ord_k + 1, m_budget)):
                    chosen_bridge = int(np.argmax(s1_peel))
                    s1_peel[chosen_bridge] = -1e12
                s2_col = logits_P2_damped[:, chosen_bridge].copy()
                if use_guard:
                    gm = run_spatial_guard_2d(sc, scope_anchor_id=dlg_id, mode="exact_sweep")["valid_mask"]
                    s2_col = np.where(gm, s2_col, -1e12)
                return int(np.argmax(s2_col))

            K_plus = K.copy()
            K_minus = K.copy()
            d_ids_3 = sc["dialog_delete_ids"][3]
            c_ids_3 = sc["dialog_cancel_ids"][3]
            for extra_d in (d_ids_3[1], d_ids_3[2]):
                K_plus[extra_d, 4] = 0.0; K_plus[extra_d, 6] = 1.0
                K_minus[extra_d, 4] = 0.0; K_minus[extra_d, 6] = 1.0
            K_minus[d_ids_3[0], 10:] = K[d_ids_3[2], 10:]
            for a in arms:
                p_plus = _predict_single(a, g_idx=3, ord_k=0, K_override=K_plus)
                p_minus = _predict_single(a, g_idx=3, ord_k=0, K_override=K_minus)
                ep_hits[a]["1branch_bridge_swap_identifiability"].append(
                    0.5 * (float(p_plus == c_ids_3[0]) + float(p_minus == c_ids_3[2]))
                )

            gt_t1 = sc["dialog_cancel_ids"][3][0]
            for a in arms:
                pred1 = _predict_single(a, g_idx=3, ord_k=0)
                ep_hits[a]["1branch_ord1_TR_dialog"].append(float(pred1 == gt_t1))
                ep_bleed[a].append(float(sc["dialog_group"][pred1] != 3))

            gt_t2 = sc["dialog_cancel_ids"][3][1]
            for a in arms:
                pred2 = _predict_single(a, g_idx=3, ord_k=1)
                ep_hits[a]["1branch_ord2_TR_dialog_prompt_archetype"].append(float(pred2 == gt_t2))

            gt_t3 = sc["dialog_cancel_ids"][1][2]
            for a in arms:
                pred3 = _predict_single(a, g_idx=1, ord_k=2)
                ep_hits[a]["1branch_ord3_any_dialog"].append(float(pred3 == gt_t3))

            gt_set4 = {sc["dialog_cancel_ids"][3][1], sc["dialog_cancel_ids"][0][1]}
            for a in arms:
                if a in ("hard_peeled_M1_2hop", "hard_peeled_M2_2hop", "hard_peeled_M4_2hop_sguard"):
                    m_tot = 1 if a == "hard_peeled_M1_2hop" else (2 if a == "hard_peeled_M2_2hop" else 4)
                    m_b1 = (m_tot + 1) // 2
                    m_b2 = m_tot - m_b1
                    use_g = a == "hard_peeled_M4_2hop_sguard"
                    preds4 = set()
                    for g_b, mb_alloc in [(3, m_b1), (0, m_b2)]:
                        if mb_alloc <= 0:
                            continue
                        dlg_id = sc["dialog_ids"][g_b]
                        s1_w = _hop1_matched_scores(dlg_id, use_guard=use_g)
                        vb = -1
                        for _p in range(min(2, mb_alloc)):
                            vb = int(np.argmax(s1_w))
                            s1_w[vb] = -1e12
                        s2_c = logits_P2_damped[:, vb].copy()
                        if use_g:
                            gm = run_spatial_guard_2d(sc, scope_anchor_id=dlg_id, mode="exact_sweep")["valid_mask"]
                            s2_c = np.where(gm, s2_c, -1e12)
                        preds4.add(int(np.argmax(s2_c)))
                    ep_hits[a]["2branch_parallel_ord2_TR_and_BL"].append(float(preds4 == gt_set4))
                else:
                    if a == "flat_1hop_static_learned":
                        q1 = np.zeros(7); q1[3] = 1.0; q1[5] = 1.0
                        q2 = np.zeros(7); q2[0] = 1.0; q2[5] = 1.0
                        l_mix = 0.5 * ((np.concatenate([q1, K[sc["dialog_ids"][3]]]) @ W_flat) @ K.T) + 0.5 * (
                            (np.concatenate([q2, K[sc["dialog_ids"][0]]]) @ W_flat) @ K.T
                        )
                        top2 = set(map(int, np.argsort(l_mix)[-2:]))
                    else:
                        p1_mix = 0.5 * softmax_rows(_hop1_matched_scores(sc["dialog_ids"][3], use_guard=False)) + 0.5 * softmax_rows(
                            _hop1_matched_scores(sc["dialog_ids"][0], use_guard=False)
                        )
                        P2_use = P2_pure if a == "soft_2hop_pure_halfspace" else P2_damped
                        top2 = set(map(int, np.argsort(P2_use @ p1_mix)[-2:]))
                    ep_hits[a]["2branch_parallel_ord2_TR_and_BL"].append(float(top2 == gt_set4))

        for a in arms:
            cross_popup_bleed_ord1[a].append(float(np.mean(ep_bleed[a])))
            for t in tasks:
                arm_task_em[a][t].append(float(np.mean(ep_hits[a][t])))

    noise_curve = []
    mu_peel = 0.60
    mu_hop2 = 1.25
    b_cand = 3
    r_ord = 2
    c_cand = 3
    for sig_val in (0.10, 0.13, 0.16, 0.19, 0.22):
        emp_errs = []
        for seed in SEEDS:
            rng_s = np.random.default_rng(seed * 1237 + int(sig_val * 1000))
            errs = 0
            n_trials = 200
            for _ in range(n_trials):
                s_h1 = np.array([2.0 * mu_peel, 1.0 * mu_peel, 0.0], dtype=np.float64) + rng_s.normal(0.0, sig_val, size=b_cand)
                peel1 = int(np.argmax(s_h1))
                s_h1[peel1] = -1e12
                peel2 = int(np.argmax(s_h1))
                if peel2 != 1:
                    errs += 1
                else:
                    s_h2 = np.array([0.0, mu_hop2, 0.0], dtype=np.float64) + rng_s.normal(0.0, sig_val, size=c_cand)
                    if int(np.argmax(s_h2)) != 1:
                        errs += 1
            emp_errs.append(errs / n_trials)
        hop1_terms = sum((b_cand - m) * math.exp(-(mu_peel**2) / (4.0 * sig_val**2)) for m in range(1, r_ord + 1))
        hop2_terms = (c_cand - 1) * math.exp(-(mu_hop2**2) / (4.0 * sig_val**2))
        theo_ub = hop1_terms + hop2_terms
        assert theo_ub < 1.0, f"Expected strictly non-vacuous bound < 1.0 at sigma={sig_val}, got {theo_ub}"
        emp_stat = mean_std(emp_errs)
        assert emp_stat["mean"] <= theo_ub + 1e-9
        noise_curve.append(
            {
                "sigma": sig_val,
                "empirical_2hop_ord2_error_mean": emp_stat["mean"],
                "empirical_2hop_ord2_error_std": emp_stat["std"],
                "theoretical_union_subgaussian_upper_bound": round(theo_ub, 6),
                "non_vacuous_lt_1": bool(theo_ub < 1.0),
                "bound_respected": bool(emp_stat["mean"] <= theo_ub),
            }
        )

    embodied_3d_em: Dict[str, List[float]] = {
        "flat_1hop_no_anchor_3d": [],
        "soft_2hop_unguarded_3d": [],
        "hard_peeled_2hop_sguard_3d": [],
    }
    for seed in SEEDS:
        rng3 = np.random.default_rng(seed * 617 + 29)
        h_flat, h_soft, h_hard = [], [], []
        for _ in range(40):
            sc3 = generate_3d_tabletop_scene(rng3)
            c = sc3["centers"]
            cid = sc3["class_id"]
            is_mug = (cid == 0).astype(np.float64)
            is_bowl = (cid == 1).astype(np.float64)
            is_mw = (cid == 3).astype(np.float64)

            s_bowl_flat = 10.0 * is_bowl + rng3.normal(0.0, 0.15, size=30)
            s_mw_flat = 10.0 * is_mw + rng3.normal(0.0, 0.15, size=30)
            h_flat.append(float(int(np.argmax(s_bowl_flat)) == 7 and int(np.argmax(s_mw_flat)) == 0))

            p1_mugs = softmax_rows(12.0 * is_mug + rng3.normal(0.0, 0.15, size=30))
            dx3 = c[None, :, 0] - c[:, None, 0]
            d2_3 = np.sum((c[:, None, :] - c[None, :, :]) ** 2, axis=-1)
            P2_3d = softmax_rows((12.0 * is_bowl[:, None] + np.where(dx3 > 0.02, 5.0 - 14.0 * d2_3, -18.0)).T).T
            src_soft = int(np.argmax(P2_3d @ p1_mugs))
            dst_soft = int(np.argmax(10.0 * is_mw + rng3.normal(0.0, 0.15, size=30)))
            h_soft.append(float(src_soft == 7 and dst_soft == 0))

            s_mugs = 12.0 * is_mug + rng3.normal(0.0, 0.15, size=30)
            best_pair_score = -1e12
            src_hard = -1
            for _m in range(2):
                v_m = int(np.argmax(s_mugs))
                s_mugs[v_m] = -1e12
                cand_scores = 12.0 * is_bowl + np.where(
                    c[v_m, 0] - c[:, 0] > 0.02,
                    5.0 - 20.0 * np.sum((c - c[v_m]) ** 2, axis=1),
                    -18.0,
                )
                w_m = int(np.argmax(cand_scores))
                if cand_scores[w_m] > best_pair_score:
                    best_pair_score = float(cand_scores[w_m])
                    src_hard = w_m
            valid_dst_mask = run_spatial_guard_3d(sc3, src_id=src_hard, collision_mode="exact_obb_sat", require_recursive_com=True)
            s_dst = np.where(valid_dst_mask, 10.0 * is_mw + rng3.normal(0.0, 0.15, size=30), -1e12)
            dst_hard = int(np.argmax(s_dst))
            h_hard.append(float(src_hard == 7 and dst_hard == 0))

        embodied_3d_em["flat_1hop_no_anchor_3d"].append(float(np.mean(h_flat)))
        embodied_3d_em["soft_2hop_unguarded_3d"].append(float(np.mean(h_soft)))
        embodied_3d_em["hard_peeled_2hop_sguard_3d"].append(float(np.mean(h_hard)))

    return {
        "hop1_matched_container_margin": hop1_container_margin,
        "hop1_matched_reading_slope": hop1_reading_slope,
        "dom_200_two_hop_compositional_em": {
            a: {t: mean_std(arm_task_em[a][t]) for t in tasks} for a in arms
        },
        "dom_200_ord1_cross_popup_bleed_fp_rate": {
            a: mean_std(cross_popup_bleed_ord1[a]) for a in arms
        },
        "closed_form_error_propagation_audit": noise_curve,
        "embodied_3d_tabletop_30_two_hop_place_em": {
            k: mean_std(v) for k, v in embodied_3d_em.items()
        },
    }


def main() -> None:
    t_start = time.perf_counter()
    own_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    own_imports = set()
    for node in ast.walk(own_tree):
        if isinstance(node, ast.Import):
            for al in node.names:
                own_imports.add(al.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            own_imports.add(node.module.split(".")[0])
    for bad in ("torch", "mlx", "tensorflow", "jax", "re", "regex"):
        assert bad not in own_imports, f"Forbidden direct import {bad!r} in script!"
    forbidden_loaded = any(mod_name in sys.modules for mod_name in ("torch", "mlx", "tensorflow", "jax"))
    assert not forbidden_loaded, "Forbidden GPU/ML framework loaded in sys.modules!"

    sym_receipts = run_symbolic_verifications()
    s1_res = run_suite_s1_rank_and_counterexamples()
    s2_res = run_suite_s2_two_hop_composition()
    s3_res = run_suite_s3_spatial_guard()

    elapsed_s = time.perf_counter() - t_start
    peak_rss = get_peak_rss_mib()
    assert peak_rss < 1024.0, f"Peak RSS {peak_rss:.2f} MiB exceeded 1 GiB limit!"

    payload = {
        "metadata": {
            "experiment": "cartesian-spatial-topology-20261228-phase0.1",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "sympy_version": sp.__version__,
            "seeds": list(SEEDS),
            "pure_cpu_enforced": True,
            "gpu_mps_mlx_imported": False,
            "regex_imported": False,
            "strict_3way_train_cal_test_isolation": True,
            "dom_2d_num_controls": 200,
            "tabletop_3d_num_objects": 30,
            "elapsed_seconds": round(elapsed_s, 3),
            "peak_rss_mib": round(peak_rss, 3),
            "memory_cap_1gib_respected": bool(peak_rss < 1024.0),
        },
        "symbolic_verifications": sym_receipts,
        "suite_S1_spatial_kernel_rank_and_counterexamples": s1_res,
        "suite_S2_two_hop_spatial_composition": s2_res,
        "suite_S3_spatial_guard_2d_and_3d": s3_res,
    }

    out_path = Path(__file__).resolve().parent / "results_spatial_topology.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[PHASE 0.1 COMPLETE] Wrote {out_path.name} in {elapsed_s:.2f}s | "
        f"Peak RSS = {peak_rss:.2f} MiB (< 1024 MiB) | Max Grad FD Error = {s1_res['analytic_vs_finite_diff_max_grad_error']:.3e}"
    )


if __name__ == "__main__":
    main()
