"""Dual-ranked budgeted selective OBBT in HiGHS (Section 3.3)."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import highspy

from nmc.compile.psplit import CompiledNetworkHandle, HighsModelBuilder
from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import NetworkBounds


@dataclass
class OBBTStats:
    """Diagnostics from a selective OBBT pass."""

    elapsed_s: float
    neurons_attempted: int
    neurons_stabilized: int
    mean_width_reduction: float
    root_lp_obj_before: float


def dual_ranked_selective_obbt(
    builder: HighsModelBuilder,
    net: ExtractedReLUNet,
    handle: CompiledNetworkHandle,
    bounds: NetworkBounds,
    time_budget_s: float = 0.03,
    max_neurons: int = 32,
    eps: float = 1e-7,
) -> tuple[NetworkBounds, OBBTStats]:
    """Run budgeted dual-ranked selective OBBT on unstable neurons using a warm-started HiGHS LP.

    1. Solves the root LP relaxation of `builder` to get dual sensitivities on each neuron.
    2. Ranks unstable neurons by Score(ell, j) = (|L| * U / (U - L)) * (|nu_LP| + 1e-3).
    3. Reuses a single HiGHS LP instance (zero rebuild overhead, warm-started dual simplex)
       to minimize and maximize pre-activation s_{ell, j} for the top-k neurons until
       `time_budget_s` or `max_neurons` is reached.
    4. Propagates tightened bounds forward to downstream layers via IBP intersection.
    """
    t0 = time.perf_counter()
    new_bounds = bounds.copy()

    # Build relaxed LP once and solve for root duals
    h = builder.build_highs(relax_integrality=True, time_limit=max(1.0, time_budget_s * 5), threads=1)
    h.run()
    info = h.getInfo()
    root_lp_obj = float(info.objective_function_value)
    sol = h.getSolution()
    row_duals = np.array(sol.row_dual, dtype=np.float64) if len(sol.row_dual) == builder.num_rows else np.zeros(builder.num_rows)
    col_primal = np.array(sol.col_value, dtype=np.float64) if len(sol.col_value) == builder.num_vars else np.zeros(builder.num_vars)

    # Score all unstable neurons using exact first-order sensitivity:
    #   nu_U * sigma* * U + nu_L * (1 - sigma*) * |L| + eps_0 * (|L| * U / (U - L))
    scored: list[tuple[float, int, int]] = []
    for (ell, j), r_ids in handle.neuron_row_ids.items():
        L_j = float(new_bounds.pre_lb[ell][j])
        U_j = float(new_bounds.pre_ub[ell][j])
        if L_j >= -1e-9 or U_j <= 1e-9:
            continue
        tri_height = (-L_j * U_j) / (U_j - L_j + 1e-12)
        sig_var = handle.binary_vars[ell][j]
        sig_val = float(np.clip(col_primal[sig_var], 0.0, 1.0)) if sig_var is not None else (-L_j / (U_j - L_j + 1e-12))
        if (ell, j) in handle.neuron_bound_rows:
            r_u, r_l = handle.neuron_bound_rows[(ell, j)]
            nu_u = abs(float(row_duals[r_u]))
            nu_l = abs(float(row_duals[r_l]))
            first_order = nu_u * sig_val * U_j + nu_l * (1.0 - sig_val) * (-L_j)
        else:
            dual_sens = float(np.sum(np.abs(row_duals[r_ids]))) if r_ids else 0.0
            first_order = tri_height * dual_sens
        score = first_order + 1e-3 * tri_height
        scored.append((score, ell, j))

    scored.sort(key=lambda t: t[0], reverse=True)

    # Clear objective once so we can swap sparse objectives cheaply
    n_vars = builder.num_vars
    h.changeColsCost(n_vars, np.arange(n_vars, dtype=np.int32), np.zeros(n_vars, dtype=np.float64))

    attempted = 0
    stabilized = 0
    width_reductions: list[float] = []

    for _, ell, j in scored[:max_neurons]:
        if time.perf_counter() - t0 >= time_budget_s:
            break

        prev_vars = handle.x_vars if ell == 0 else handle.hidden_vars[ell - 1]
        w_j = net.weights[ell][j]
        b_j = float(net.biases[ell][j])
        old_l = float(new_bounds.pre_lb[ell][j])
        old_u = float(new_bounds.pre_ub[ell][j])

        # Set sparse objective = w_j^T h_prev
        idx_arr = np.array(prev_vars, dtype=np.int32)
        h.changeColsCost(len(prev_vars), idx_arr, w_j.astype(np.float64))

        # Minimize
        h.changeObjectiveSense(highspy.ObjSense.kMinimize)
        h.run()
        if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
            cand_l = float(h.getObjectiveValue()) + b_j - eps
            if cand_l > new_bounds.pre_lb[ell][j]:
                new_bounds.pre_lb[ell][j] = cand_l

        # Maximize
        if time.perf_counter() - t0 < time_budget_s:
            h.changeObjectiveSense(highspy.ObjSense.kMaximize)
            h.run()
            if h.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                cand_u = float(h.getObjectiveValue()) + b_j + eps
                if cand_u < new_bounds.pre_ub[ell][j]:
                    new_bounds.pre_ub[ell][j] = cand_u

        # Reset those sparse costs back to 0
        h.changeColsCost(len(prev_vars), idx_arr, np.zeros(len(prev_vars), dtype=np.float64))

        # Update post-activation bounds
        nl = float(new_bounds.pre_lb[ell][j])
        nu = float(new_bounds.pre_ub[ell][j])
        if nl > nu:
            mid = 0.5 * (nl + nu)
            nl, nu = mid - eps, mid + eps
            new_bounds.pre_lb[ell][j] = nl
            new_bounds.pre_ub[ell][j] = nu
        new_bounds.post_lb[ell][j] = max(0.0, nl)
        new_bounds.post_ub[ell][j] = max(0.0, nu)

        attempted += 1
        if nl >= -1e-9 or nu <= 1e-9:
            stabilized += 1
        old_w = max(old_u - old_l, 1e-9)
        width_reductions.append(max(0.0, (old_w - (nu - nl)) / old_w))

    # Forward IBP pass to propagate tightened hidden bounds to deeper layers & outputs
    cur_lb, cur_ub = new_bounds.x_lb, new_bounds.x_ub
    for ell in range(net.num_hidden_layers):
        W = net.weights[ell]
        b = net.biases[ell]
        W_pos = np.maximum(W, 0.0)
        W_neg = np.minimum(W, 0.0)
        ibp_l = W_pos @ cur_lb + W_neg @ cur_ub + b - eps
        ibp_u = W_pos @ cur_ub + W_neg @ cur_lb + b + eps
        new_bounds.pre_lb[ell] = np.maximum(new_bounds.pre_lb[ell], ibp_l)
        new_bounds.pre_ub[ell] = np.minimum(new_bounds.pre_ub[ell], ibp_u)
        new_bounds.post_lb[ell] = np.maximum(0.0, new_bounds.pre_lb[ell])
        new_bounds.post_ub[ell] = np.maximum(0.0, new_bounds.pre_ub[ell])
        cur_lb, cur_ub = new_bounds.post_lb[ell], new_bounds.post_ub[ell]

    W_last = net.weights[-1]
    b_last = net.biases[-1]
    W_pos = np.maximum(W_last, 0.0)
    W_neg = np.minimum(W_last, 0.0)
    new_bounds.out_lb = np.maximum(new_bounds.out_lb, W_pos @ cur_lb + W_neg @ cur_ub + b_last - eps)
    new_bounds.out_ub = np.minimum(new_bounds.out_ub, W_pos @ cur_ub + W_neg @ cur_lb + b_last + eps)

    stats = OBBTStats(
        elapsed_s=time.perf_counter() - t0,
        neurons_attempted=attempted,
        neurons_stabilized=stabilized,
        mean_width_reduction=float(np.mean(width_reductions)) if width_reductions else 0.0,
        root_lp_obj_before=root_lp_obj,
    )
    return new_bounds, stats


def compute_obbt_lagrangian_bound(
    builder_after: HighsModelBuilder,
    row_duals_before: np.ndarray,
) -> float:
    """Compute rigorous Lagrangian lower bound on min LP objective after bound tightening.

    For minimization LP: min c^T v s.t. l_r <= a_r^T v <= u_r, lb <= v <= ub,
    any multiplier vector y (sign-compatible with HiGHS convention) yields a valid
    global lower bound via separable minimization over variable box [lb, ub]:
        z_LP(T) >= min_{v in [lb, ub]} (c - A^T y)^T v + sum_r (y_r^+ * l_r + y_r^- * u_r)
    where y_r^+ = max(y_r, 0), y_r^- = min(y_r, 0).
    Requires builder_after to have the same row/column indexing as builder_before.
    """
    assert builder_after.sense == "minimize"
    n = builder_after.num_vars
    m = builder_after.num_rows
    y = np.asarray(row_duals_before, dtype=np.float64)
    assert len(y) == m

    c_red = np.array(builder_after.col_cost, dtype=np.float64)
    rhs_term = 0.0
    inf_thresh = 1e18
    for r in range(m):
        yr = float(y[r])
        if abs(yr) < 1e-15:
            continue
        if yr > 0.0:
            rlb = builder_after.row_lb[r]
            if rlb <= -inf_thresh:
                return -np.inf
            rhs_term += yr * rlb
        else:
            rub = builder_after.row_ub[r]
            if rub >= inf_thresh:
                return -np.inf
            rhs_term += yr * rub
        idx = builder_after.row_indices[r]
        val = builder_after.row_values[r]
        c_red[idx] -= yr * val

    lb = np.array(builder_after.col_lb, dtype=np.float64)
    ub = np.array(builder_after.col_ub, dtype=np.float64)
    box_term = float(np.sum(np.where(c_red >= 0.0, c_red * lb, c_red * ub)))
    return box_term + rhs_term
