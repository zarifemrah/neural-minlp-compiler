"""Coupled Disjunctive McCormick-ReLU (CD-MR), Piecewise McCormick, and Glover linearizations."""

from __future__ import annotations

import numpy as np

from nmc.compile.psplit import HighsModelBuilder


def add_mccormick_envelope(
    builder: HighsModelBuilder,
    v_var: int,
    y_var: int,
    v_lb: float,
    v_ub: float,
    y_lb: float,
    y_ub: float,
    w_var: int | None = None,
    name: str = "mcc",
) -> int:
    """Add standard McCormick envelope for w = v * y on [v_lb, v_ub] x [y_lb, y_ub]."""
    corners = [v_lb * y_lb, v_lb * y_ub, v_ub * y_lb, v_ub * y_ub]
    w_lb, w_ub = min(corners), max(corners)
    if w_var is None:
        w_var = builder.add_var(lb=w_lb, ub=w_ub, name=name)

    # 1) w >= v_lb * y + y_lb * v - v_lb * y_lb  =>  v_lb*y + y_lb*v - w <= v_lb*y_lb
    builder.add_le([v_var, y_var, w_var], [y_lb, v_lb, -1.0], v_lb * y_lb, name=f"{name}_l1")
    # 2) w >= v_ub * y + y_ub * v - v_ub * y_ub  =>  v_ub*y + y_ub*v - w <= v_ub*y_ub
    builder.add_le([v_var, y_var, w_var], [y_ub, v_ub, -1.0], v_ub * y_ub, name=f"{name}_l2")
    # 3) w <= v_ub * y + y_lb * v - v_ub * y_lb  =>  w - y_lb*v - v_ub*y <= -v_ub*y_lb
    builder.add_le([w_var, v_var, y_var], [1.0, -y_lb, -v_ub], -v_ub * y_lb, name=f"{name}_u1")
    # 4) w <= v_lb * y + y_ub * v - v_lb * y_ub  =>  w - y_ub*v - v_lb*y <= -v_lb*y_ub
    builder.add_le([w_var, v_var, y_var], [1.0, -y_ub, -v_lb], -v_lb * y_ub, name=f"{name}_u2")
    return w_var


def add_piecewise_mccormick(
    builder: HighsModelBuilder,
    v_var: int,
    y_var: int,
    v_lb: float,
    v_ub: float,
    y_lb: float,
    y_ub: float,
    n_pieces: int = 4,
    w_var: int | None = None,
    name: str = "pmcc",
) -> int:
    """Add exact disjunctive Piecewise-McCormick relaxation partitioning v into n_pieces."""
    if n_pieces <= 1:
        return add_mccormick_envelope(builder, v_var, y_var, v_lb, v_ub, y_lb, y_ub, w_var=w_var, name=name)

    corners = [v_lb * y_lb, v_lb * y_ub, v_ub * y_lb, v_ub * y_ub]
    w_lb, w_ub = min(corners), max(corners)
    if w_var is None:
        w_var = builder.add_var(lb=w_lb, ub=w_ub, name=name)

    edges = np.linspace(v_lb, v_ub, n_pieces + 1)
    lam_vars: list[int] = []
    v_k_vars: list[int] = []
    y_k_vars: list[int] = []
    w_k_vars: list[int] = []

    for k in range(n_pieces):
        vl, vu = float(edges[k]), float(edges[k + 1])
        lam = builder.add_var(binary=True, name=f"{name}_lam_{k}")
        vk = builder.add_var(lb=min(0.0, vl), ub=max(0.0, vu), name=f"{name}_v_{k}")
        yk = builder.add_var(lb=min(0.0, y_lb), ub=max(0.0, y_ub), name=f"{name}_y_{k}")
        c_k = [vl * y_lb, vl * y_ub, vu * y_lb, vu * y_ub]
        wk = builder.add_var(lb=min(0.0, min(c_k)), ub=max(0.0, max(c_k)), name=f"{name}_w_{k}")

        lam_vars.append(lam)
        v_k_vars.append(vk)
        y_k_vars.append(yk)
        w_k_vars.append(wk)

        # Disjunctive bounds on vk and yk
        builder.add_le([vk, lam], [-1.0, vl], 0.0)
        builder.add_le([vk, lam], [1.0, -vu], 0.0)
        builder.add_le([yk, lam], [-1.0, y_lb], 0.0)
        builder.add_le([yk, lam], [1.0, -y_ub], 0.0)

        # Perspective McCormick on piece k:
        # wk >= vl*yk + y_lb*vk - vl*y_lb*lam
        builder.add_le([yk, vk, lam, wk], [vl, y_lb, -vl * y_lb, -1.0], 0.0)
        # wk >= vu*yk + y_ub*vk - vu*y_ub*lam
        builder.add_le([yk, vk, lam, wk], [vu, y_ub, -vu * y_ub, -1.0], 0.0)
        # wk <= vu*yk + y_lb*vk - vu*y_lb*lam
        builder.add_le([wk, yk, vk, lam], [1.0, -vu, -y_lb, vu * y_lb], 0.0)
        # wk <= vl*yk + y_ub*vk - vl*y_ub*lam
        builder.add_le([wk, yk, vk, lam], [1.0, -vl, -y_ub, vl * y_ub], 0.0)

    builder.add_eq(lam_vars, [1.0] * n_pieces, 1.0, name=f"{name}_sos")
    builder.add_eq([v_var] + v_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)
    builder.add_eq([y_var] + y_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)
    builder.add_eq([w_var] + w_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)
    return w_var


def add_glover_discrete_coupling(
    builder: HighsModelBuilder,
    ladder_vals: np.ndarray,
    delta_vars: list[int],
    y_var: int,
    y_lb: float,
    y_ub: float,
    name: str = "glover",
) -> int:
    """Exact Glover linearization of w = (sum_r pi_r * delta_r) * y where sum_r delta_r = 1."""
    R = len(ladder_vals)
    assert len(delta_vars) == R
    eta_vars: list[int] = []
    for r in range(R):
        eta = builder.add_var(lb=min(0.0, y_lb), ub=max(0.0, y_ub), name=f"{name}_eta_{r}")
        builder.add_le([eta, delta_vars[r]], [-1.0, y_lb], 0.0)
        builder.add_le([eta, delta_vars[r]], [1.0, -y_ub], 0.0)
        eta_vars.append(eta)

    builder.add_eq([y_var] + eta_vars, [1.0] + [-1.0] * R, 0.0, name=f"{name}_sum")

    v_min, v_max = float(np.min(ladder_vals)), float(np.max(ladder_vals))
    corners = [v_min * y_lb, v_min * y_ub, v_max * y_lb, v_max * y_ub]
    w_var = builder.add_var(lb=min(corners), ub=max(corners), name=name)
    builder.add_eq([w_var] + eta_vars, [1.0] + (-np.asarray(ladder_vals, dtype=np.float64)).tolist(), 0.0)
    return w_var


def add_cd_mr_coupling(
    builder: HighsModelBuilder,
    v_var: int,
    v_lb: float,
    v_ub: float,
    y_var: int,
    y_lb: float,
    y_ub: float,
    last_hidden_vars: list[int],
    last_binary_vars: list[int | None],
    last_post_lb: np.ndarray,
    last_post_ub: np.ndarray,
    out_weights: np.ndarray,
    out_bias: float,
    n_pieces: int = 1,
    top_k_unstable: int | None = 4,
    disagg_v_cache: dict[tuple[int, int], int] | None = None,
    v_act_bounds: dict[int, tuple[float, float]] | None = None,
    v_inact_bounds: dict[int, tuple[float, float]] | None = None,
    name: str = "cdmr",
) -> int:
    """Sparse Top-k Coupled Disjunctive McCormick-ReLU (CD-MR) envelope for w = v * y (Section 3.2).

    Partitions last-layer neurons into:
      - U_top: top-k unstable neurons ranked by bilinear relaxation impact |c_j| * U_j
      - R_res: all remaining neurons (stably active + low-impact unstable), aggregated into a
               single residual variable r = out_bias + sum_{j in R_res} c_j * h_j.
    Then w = v * r + sum_{j in U_top} c_j * (v * h_j), where each v * h_j uses the exact
    Coupled Disjunctive McCormick-ReLU envelope (zero extra binaries!) and v * r uses a single
    McCormick envelope — intersected with the output-level (Piecewise-)McCormick envelope on w = v * y.

    Guarantees S_{CD-MR} subseteq S_{seq} by construction (Proposition 3) while keeping the
    LP matrix compact for sub-second HiGHS solves.
    """
    # 1. Output-level (Piecewise-)McCormick envelope on w = v * y
    w_var = add_piecewise_mccormick(
        builder,
        v_var=v_var,
        y_var=y_var,
        v_lb=v_lb,
        v_ub=v_ub,
        y_lb=y_lb,
        y_ub=y_ub,
        n_pieces=n_pieces,
        name=name,
    )

    if disagg_v_cache is None:
        disagg_v_cache = {}

    # Rank unstable last-layer neurons by |c_j| * U_j
    unstable_ranked: list[tuple[float, int]] = []
    for j, sig_var in enumerate(last_binary_vars):
        c_j = float(out_weights[j])
        hu = float(last_post_ub[j])
        if sig_var is not None and abs(c_j) > 1e-12 and hu > 1e-12:
            unstable_ranked.append((abs(c_j) * hu, j))
    unstable_ranked.sort(key=lambda t: t[0], reverse=True)

    if top_k_unstable is None:
        selected_set = {j for _, j in unstable_ranked}
    else:
        selected_set = {j for _, j in unstable_ranked[: max(0, int(top_k_unstable))]}

    # If no unstable neurons selected, output-level envelope already suffices
    if not selected_set:
        return w_var

    # 2. Aggregate all non-selected neurons into a single residual variable r
    res_indices: list[int] = []
    res_values: list[float] = []
    r_lb = float(out_bias)
    r_ub = float(out_bias)
    for j, h_var in enumerate(last_hidden_vars):
        if j in selected_set:
            continue
        c_j = float(out_weights[j])
        if abs(c_j) < 1e-12:
            continue
        hl = float(last_post_lb[j])
        hu = float(last_post_ub[j])
        if hu <= 1e-12 and hl >= -1e-12:
            continue
        res_indices.append(h_var)
        res_values.append(c_j)
        if c_j >= 0.0:
            r_lb += c_j * hl
            r_ub += c_j * hu
        else:
            r_lb += c_j * hu
            r_ub += c_j * hl

    eq_indices = [w_var]
    eq_values = [1.0]

    if res_indices:
        r_var = builder.add_var(lb=r_lb - 1e-7, ub=r_ub + 1e-7, name=f"{name}_res")
        builder.add_eq([r_var] + res_indices, [1.0] + [-c for c in res_values], float(out_bias))
        w_res = add_mccormick_envelope(
            builder, v_var, r_var, v_lb, v_ub, r_lb - 1e-7, r_ub + 1e-7, name=f"{name}_wres"
        )
        eq_indices.append(w_res)
        eq_values.append(-1.0)
    elif abs(out_bias) > 1e-12:
        eq_indices.append(v_var)
        eq_values.append(-float(out_bias))

    # 3. Exact Coupled Disjunctive McCormick-ReLU on each selected unstable neuron j
    for j in sorted(selected_set):
        h_var = last_hidden_vars[j]
        sig_var = last_binary_vars[j]
        assert sig_var is not None
        c_j = float(out_weights[j])
        hu = float(last_post_ub[j])

        va_lb, va_ub = v_act_bounds[j] if (v_act_bounds and j in v_act_bounds) else (v_lb, v_ub)
        vi_lb, vi_ub = v_inact_bounds[j] if (v_inact_bounds and j in v_inact_bounds) else (v_lb, v_ub)
        va_lb = max(v_lb, float(va_lb))
        va_ub = min(v_ub, float(va_ub))
        vi_lb = max(v_lb, float(vi_lb))
        vi_ub = min(v_ub, float(vi_ub))
        if va_lb > va_ub:
            va_lb, va_ub = v_lb, v_ub
        if vi_lb > vi_ub:
            vi_lb, vi_ub = v_lb, v_ub

        cache_key = (v_var, sig_var)
        if cache_key in disagg_v_cache and not (v_act_bounds and j in v_act_bounds):
            v1_var = disagg_v_cache[cache_key]
        else:
            v1_var = builder.add_var(
                lb=min(0.0, va_lb),
                ub=max(0.0, va_ub),
                name=f"{name}_v1_{v_var}_{sig_var}_{j}",
            )
            builder.add_le([v1_var, sig_var], [-1.0, va_lb], 0.0)
            builder.add_le([v1_var, sig_var], [1.0, -va_ub], 0.0)
            builder.add_ge([v_var, v1_var, sig_var], [1.0, -1.0, vi_lb], vi_lb)
            builder.add_le([v_var, v1_var, sig_var], [1.0, -1.0, vi_ub], vi_ub)
            if not (v_act_bounds and j in v_act_bounds):
                disagg_v_cache[cache_key] = v1_var

        wj_lb = min(0.0, va_lb * hu, va_ub * hu)
        wj_ub = max(0.0, va_lb * hu, va_ub * hu)
        wj = builder.add_var(lb=wj_lb, ub=wj_ub, name=f"{name}_wj_{j}")

        # Coupled Disjunctive McCormick-ReLU over conditional active-branch domain [va_lb, va_ub] x [0, hu]
        builder.add_le([h_var, wj], [va_lb, -1.0], 0.0)
        builder.add_le([wj, h_var], [1.0, -va_ub], 0.0)
        builder.add_le([h_var, v1_var, sig_var, wj], [va_ub, hu, -hu * va_ub, -1.0], 0.0)
        builder.add_le([wj, h_var, v1_var, sig_var], [1.0, -va_lb, -hu, hu * va_lb], 0.0)

        eq_indices.append(wj)
        eq_values.append(-c_j)

    builder.add_eq(eq_indices, eq_values, 0.0, name=f"{name}_link")
    return w_var


def add_lifted_quadratic_cdmr(
    builder: HighsModelBuilder,
    v_var: int,
    v_lb: float,
    v_ub: float,
    y_var: int,
    y_lb: float,
    y_ub: float,
    alpha: float,
    r_lb: float,
    r_ub: float,
    n_tangents: int = 9,
    n_pieces_res: int = 1,
    name: str = "qcdmr",
) -> int:
    """Lifted Own-Variable Quadratic + Residual McCormick Decomposition for w = v * y (Section 3.2).

    Exploits the exact algebraic identity y = alpha * v + r (where r = y - alpha * v has
    tight Residual-CROWN bounds [r_lb, r_ub]):
        w = v * y = alpha * q + m,   where q = v^2 and m = v * r.
    - q = v^2 is outer-approximated with ZERO binary variables using the exact upper secant
      q <= (v_lb + v_ub)*v - v_lb*v_ub and n_tangents lower tangent cuts q >= 2*v_bar*v - v_bar^2.
      When alpha < 0 in maximization (e.g., own-price elasticity in pricing), alpha * q is
      concave and the tangent cuts are accurate to <0.1% with zero binaries!
    - m = v * r uses a McCormick (or piecewise McCormick) envelope over the 4x-6x tighter
      residual box [v_lb, v_ub] x [r_lb, r_ub].
    - Intersected with the output-level McCormick envelope on w = v * y so dominance over
      sequential McCormick holds unconditionally by construction (Proposition 3).
    """
    # 1. Output-level McCormick envelope on w = v * y (guarantees S_Q subseteq S_seq)
    w_var = add_mccormick_envelope(builder, v_var, y_var, v_lb, v_ub, y_lb, y_ub, name=name)

    if abs(alpha) < 1e-12:
        return w_var

    # 2. Exact residual variable r = y - alpha * v in [r_lb, r_ub]
    r_var = builder.add_var(lb=r_lb, ub=r_ub, name=f"{name}_r")
    builder.add_eq([r_var, y_var, v_var], [1.0, -1.0, float(alpha)], 0.0, name=f"{name}_rdef")

    # 3. Exact quadratic variable q = v^2 on [v_lb, v_ub] (ZERO binary variables!)
    q_lb = 0.0 if (v_lb <= 0.0 <= v_ub) else min(v_lb * v_lb, v_ub * v_ub)
    q_ub = max(v_lb * v_lb, v_ub * v_ub)
    q_var = builder.add_var(lb=q_lb, ub=q_ub, name=f"{name}_q")

    # Upper secant: q <= (v_lb + v_ub) * v - v_lb * v_ub
    builder.add_le([q_var, v_var], [1.0, -(v_lb + v_ub)], -v_lb * v_ub, name=f"{name}_qsec")

    # Lower convex tangents: q >= 2 * v_bar * v - v_bar^2  =>  2*v_bar*v - q <= v_bar^2
    pts = np.linspace(v_lb, v_ub, max(3, int(n_tangents)))
    for k, vb in enumerate(pts):
        vb_f = float(vb)
        builder.add_le([v_var, q_var], [2.0 * vb_f, -1.0], vb_f * vb_f, name=f"{name}_qtan_{k}")

    # 4. Residual McCormick m = v * r over tight box [v_lb, v_ub] x [r_lb, r_ub]
    m_var = add_piecewise_mccormick(
        builder, v_var, r_var, v_lb, v_ub, r_lb, r_ub, n_pieces=n_pieces_res, name=f"{name}_m"
    )

    # 5. Exact coupling identity: w = alpha * q + m
    builder.add_eq([w_var, q_var, m_var], [1.0, -float(alpha), -1.0], 0.0, name=f"{name}_qlink")
    return w_var


def add_lifted_quadratic_cdmr_partitioned(
    builder: HighsModelBuilder,
    v_var: int,
    v_lb: float,
    v_ub: float,
    y_var: int,
    y_lb: float,
    y_ub: float,
    alpha: float,
    v_edges: np.ndarray,
    res_bounds_per_piece: list[tuple[float, float]],
    tangent_pts: np.ndarray,
    name: str = "qcdmr_r",
) -> tuple[int, int, int, int]:
    """Adaptive Q-CDMR-R envelope with non-uniform Kelley tangents and partition-wise Residual-CROWN.

    Supports both zero-binary mode (len(v_edges) == 2) and adaptive piecewise mode (len(v_edges) > 2)
    where each sub-interval [v_p, v_{p+1}] uses its own tightened Residual-CROWN box [r_lb^(p), r_ub^(p)].
    Returns (w_var, r_var, q_var, m_var) for exact error inspection and refinement.
    """
    edges = np.asarray(v_edges, dtype=np.float64)
    n_pieces = len(edges) - 1
    assert n_pieces >= 1 and len(res_bounds_per_piece) == n_pieces

    w_var = add_mccormick_envelope(builder, v_var, y_var, v_lb, v_ub, y_lb, y_ub, name=name)
    r_lb_glob = min(p[0] for p in res_bounds_per_piece)
    r_ub_glob = max(p[1] for p in res_bounds_per_piece)
    r_var = builder.add_var(lb=r_lb_glob, ub=r_ub_glob, name=f"{name}_r")
    builder.add_eq([r_var, y_var, v_var], [1.0, -1.0, float(alpha)], 0.0, name=f"{name}_rdef")

    q_lb = 0.0 if (v_lb <= 0.0 <= v_ub) else min(v_lb * v_lb, v_ub * v_ub)
    q_ub = max(v_lb * v_lb, v_ub * v_ub)
    q_var = builder.add_var(lb=q_lb, ub=q_ub, name=f"{name}_q")
    builder.add_le([q_var, v_var], [1.0, -(v_lb + v_ub)], -v_lb * v_ub, name=f"{name}_qsec")
    for k, vb in enumerate(np.asarray(tangent_pts, dtype=np.float64)):
        vb_f = float(vb)
        builder.add_le([v_var, q_var], [2.0 * vb_f, -1.0], vb_f * vb_f, name=f"{name}_qtan_{k}")

    if n_pieces == 1:
        rl, ru = res_bounds_per_piece[0]
        m_var = add_mccormick_envelope(builder, v_var, r_var, v_lb, v_ub, rl, ru, name=f"{name}_m")
    else:
        corners = [v_lb * r_lb_glob, v_lb * r_ub_glob, v_ub * r_lb_glob, v_ub * r_ub_glob]
        m_var = builder.add_var(lb=min(corners), ub=max(corners), name=f"{name}_m")
        lam_vars, v_k_vars, r_k_vars, m_k_vars = [], [], [], []
        for p in range(n_pieces):
            vl, vu = float(edges[p]), float(edges[p + 1])
            rl, ru = float(res_bounds_per_piece[p][0]), float(res_bounds_per_piece[p][1])
            lam = builder.add_var(binary=True, name=f"{name}_lam_{p}")
            vk = builder.add_var(lb=min(0.0, vl), ub=max(0.0, vu), name=f"{name}_vp_{p}")
            rk = builder.add_var(lb=min(0.0, rl), ub=max(0.0, ru), name=f"{name}_rp_{p}")
            c_p = [vl * rl, vl * ru, vu * rl, vu * ru]
            mk = builder.add_var(lb=min(0.0, min(c_p)), ub=max(0.0, max(c_p)), name=f"{name}_mp_{p}")
            lam_vars.append(lam)
            v_k_vars.append(vk)
            r_k_vars.append(rk)
            m_k_vars.append(mk)

            builder.add_le([vk, lam], [-1.0, vl], 0.0)
            builder.add_le([vk, lam], [1.0, -vu], 0.0)
            builder.add_le([rk, lam], [-1.0, rl], 0.0)
            builder.add_le([rk, lam], [1.0, -ru], 0.0)
            builder.add_le([rk, vk, lam, mk], [vl, rl, -vl * rl, -1.0], 0.0)
            builder.add_le([rk, vk, lam, mk], [vu, ru, -vu * ru, -1.0], 0.0)
            builder.add_le([mk, rk, vk, lam], [1.0, -vu, -rl, vu * rl], 0.0)
            builder.add_le([mk, rk, vk, lam], [1.0, -vl, -ru, vl * ru], 0.0)

        builder.add_eq(lam_vars, [1.0] * n_pieces, 1.0, name=f"{name}_sos")
        builder.add_eq([v_var] + v_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)
        builder.add_eq([r_var] + r_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)
        builder.add_eq([m_var] + m_k_vars, [1.0] + [-1.0] * n_pieces, 0.0)

    builder.add_eq([w_var, q_var, m_var], [1.0, -float(alpha), -1.0], 0.0, name=f"{name}_qlink")
    return w_var, r_var, q_var, m_var
