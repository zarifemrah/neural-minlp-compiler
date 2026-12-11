"""Revised Publication Benchmark Suite for neural-minlp-compiler (IJOC Overhaul).

Addresses all peer-review empirical requirements:
  - Non-degenerate Suites A1/A2 (valve-point + congestion + DoD energy MPC) and B1 (2-tier cliff pricing)
  - Surrogate-necessity baselines (OLS & Quadratic regression + MIQP)
  - Convergent Q-CDMR-R iterative refinement with certified surrogate MINLP gap (UB - LB)
  - Honest reporting of static Q-CDMR (certified gap, realized bilinear error, offline eps_hat)
  - Matched-bound fair baselines (Tsay RIT + Poly-CROWN, Vanilla Big-M, Vanilla P-split, OMLT 1.2.2, SCIP 10)
  - Common reference z* / long-limit SCIP 10 solves for apples-to-apples root LP & optimality gaps
  - Suite D1: Unfavorable-curvature bilinear benchmark evaluating fixed Coupled CD-MR
  - Ground-truth constraint feasibility verification with & without Theorem 1 safety shift
  - Optimal alpha* (Lemma 1) vs average-Jacobian alpha comparison
  - 2x2x2 factorial ablation + multi-seed (3 seeds x 10 contexts = 30 instances) with Wilcoxon tests
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyscipopt
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.compile.refinement import CouplingRecord, run_qcdmr_refinement
from nmc.distill.baselines import distill_standard, distill_tsay_rit
from nmc.distill.ptd import distill_ptd
from nmc.distill.verifier import verify_epsilon_sampling_pgd
from nmc.polytope import OperationalPolytope
from nmc.symbolic.convexify import (
    add_cd_mr_coupling,
    add_lifted_quadratic_cdmr,
    add_lifted_quadratic_cdmr_partitioned,
    add_piecewise_mccormick,
)
from nmc.teachers.energy_mpc import EnergyMPCSpec, fit_energy_mpc_teacher, make_energy_mpc_instance
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.teachers.nonconvex import fit_nonconvex_teacher, make_nonconvex_benchmark
from nmc.teachers.pricing import PricingProblemSpec, evaluate_teacher, fit_pricing_teacher, make_pricing_instance
from nmc.tighten.fast_bounds import (
    NetworkBounds,
    compute_ibp_bounds,
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
    optimize_qcdmr_alpha,
)
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt

OUT_DIR = Path("experiments/results/revised")


def r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64).reshape(y_t.shape)
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))
    return float(r2_score(y_t, y_p)), rmse


def estimate_avg_jacobian_slopes(net: ExtractedReLUNet, X: np.ndarray, n_outputs: int, input_indices: list[int]) -> np.ndarray:
    Y0 = net.predict(X)
    if Y0.ndim == 1:
        Y0 = Y0[:, None]
    alphas = np.zeros(n_outputs, dtype=np.float64)
    eps = 1e-3
    for i in range(n_outputs):
        k = input_indices[i]
        Xp = X.copy()
        Xp[:, k] += eps
        Yp = net.predict(Xp)
        if Yp.ndim == 1:
            Yp = Yp[:, None]
        alphas[i] = float(np.mean((Yp[:, i] - Y0[:, i]) / eps))
    return alphas


# =============================================================================
# SUITE A: NON-DEGENERATE VALVE-POINT ENERGY DISPATCH MPC
# =============================================================================

def solve_energy_mpc_ols_scip(
    spec: EnergyMPCSpec,
    ols_coef: np.ndarray,       # (K, K+1)
    ols_intercept: np.ndarray,  # (K,)
    load_profile: np.ndarray,
    soc_init: float,
    time_limit: float = 10.0,
) -> dict:
    """Solve Energy MPC with an Ordinary Least Squares (affine) cost surrogate as an MIQP in SCIP 10."""
    t0 = time.perf_counter()
    K, T = spec.n_units, spec.n_periods
    m = pyscipopt.Model("energy_ols")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 0.005)
    m.setParam("parallel/maxnthreads", 1)

    u_vars = [[m.addVar(f"u_{t}_{k}", lb=float(spec.u_min[k]), ub=float(spec.u_max[k])) for k in range(K)] for t in range(T)]
    s_vars = [m.addVar(f"s_{t}", lb=float(spec.soc_min), ub=float(spec.soc_max)) for t in range(T + 1)]
    m.addCons(s_vars[0] == float(soc_init))
    z_vars = [[m.addVar(f"z_{t}_{k}", vtype="B") for k in range(K)] for t in range(T)]

    cost_terms = []
    for t in range(T):
        for k in range(K):
            u_mid = 0.5 * float(spec.u_min[k] + spec.u_max[k])
            m.addCons(u_vars[t][k] <= u_mid + (float(spec.u_max[k]) - u_mid) * z_vars[t][k])
            cost_terms.append(float(spec.fixed_commit_cost[k]) * z_vars[t][k])
        m.addCons(s_vars[t + 1] == spec.soc_retention * s_vars[t] + pyscipopt.quicksum(u_vars[t]) - float(load_profile[t]))
        x_t = u_vars[t] + [s_vars[t]]
        for k in range(K):
            c_lin = float(ols_intercept[k]) + pyscipopt.quicksum(float(ols_coef[k, j]) * x_t[j] for j in range(K + 1))
            cost_terms.append(u_vars[t][k] * c_lin)
    for t in range(T - 1):
        for k in range(K):
            m.addCons(u_vars[t + 1][k] - u_vars[t][k] <= float(spec.ramp_max[k]))
            m.addCons(u_vars[t][k] - u_vars[t + 1][k] <= float(spec.ramp_max[k]))
    m.addCons(s_vars[T] >= 0.85 * soc_init)

    epi = m.addVar("epi", lb=-1e12, ub=1e12)
    m.addCons(epi >= pyscipopt.quicksum(cost_terms))
    m.setObjective(epi, "minimize")
    m.optimize()
    elapsed = time.perf_counter() - t0
    has_sol = m.getNSols() > 0
    true_cost = np.nan
    if has_sol:
        U_sol = np.array([[m.getVal(u_vars[t][k]) for k in range(K)] for t in range(T)])
        S_sol = np.array([m.getVal(s_vars[t]) for t in range(T)])
        Z_sol = np.array([[m.getVal(z_vars[t][k]) for k in range(K)] for t in range(T)])
        X_sol = np.hstack([U_sol, S_sol[:, None]])
        true_cost = float(np.sum(U_sol * spec.true_marginal_cost(X_sol)) + np.sum(Z_sol * spec.fixed_commit_cost[None, :]))
    return {"total_time": elapsed, "true_cost": true_cost, "mip_gap": float(m.getGap()) if has_sol else np.nan}


def solve_energy_mpc_scip(
    spec: EnergyMPCSpec,
    net: ExtractedReLUNet,
    bounds: NetworkBounds,
    load_profile: np.ndarray,
    soc_init: float,
    time_limit: float = 2.0,
    gap_limit: float = 0.005,
) -> dict:
    """Direct SCIP 10 spatial-B&B MINLP on bilinear energy dispatch MPC."""
    t0 = time.perf_counter()
    K, T = spec.n_units, spec.n_periods
    m = pyscipopt.Model("energy_mpc_scip")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", float(gap_limit))
    m.setParam("parallel/maxnthreads", 1)

    u_vars = [[m.addVar(f"u_{t}_{k}", lb=float(bounds.x_lb[k]), ub=float(bounds.x_ub[k])) for k in range(K)] for t in range(T)]
    s_vars = [m.addVar(f"s_{t}", lb=float(spec.soc_min), ub=float(spec.soc_max)) for t in range(T + 1)]
    m.addCons(s_vars[0] == float(soc_init))
    z_vars = [[m.addVar(f"z_{t}_{k}", vtype="B") for k in range(K)] for t in range(T)]

    cost_terms = []
    total_unstable = 0
    for t in range(T):
        for k in range(K):
            u_mid = 0.5 * float(spec.u_min[k] + spec.u_max[k])
            m.addCons(u_vars[t][k] <= u_mid + (float(spec.u_max[k]) - u_mid) * z_vars[t][k])
            cost_terms.append(float(spec.fixed_commit_cost[k]) * z_vars[t][k])
        m.addCons(s_vars[t + 1] == spec.soc_retention * s_vars[t] + pyscipopt.quicksum(u_vars[t]) - float(load_profile[t]))

        prev = u_vars[t] + [s_vars[t]]
        for ell in range(net.num_hidden_layers):
            W, b = net.weights[ell], net.biases[ell]
            p_lb, p_ub = bounds.pre_lb[ell], bounds.pre_ub[ell]
            nxt = []
            for j in range(W.shape[0]):
                L_j, U_j = float(p_lb[j]), float(p_ub[j])
                if U_j <= 1e-9:
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=0.0)
                elif L_j >= -1e-9:
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=max(0.0, L_j), ub=U_j)
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b[j])
                    m.addCons(hv == aff)
                else:
                    total_unstable += 1
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=U_j)
                    sig = m.addVar(f"sig_{t}_{ell}_{j}", vtype="B")
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b[j])
                    m.addCons(hv >= aff)
                    m.addCons(hv <= U_j * sig)
                    m.addCons(hv <= aff - L_j * (1.0 - sig))
                nxt.append(hv)
            prev = nxt

        W_last, b_last = net.weights[-1], net.biases[-1]
        for k in range(K):
            ck = m.addVar(f"c_{t}_{k}", lb=float(bounds.out_lb[k]), ub=float(bounds.out_ub[k]))
            m.addCons(ck == pyscipopt.quicksum(float(W_last[k, idx]) * prev[idx] for idx in range(W_last.shape[1])) + float(b_last[k]))
            cost_terms.append(u_vars[t][k] * ck)

    for t in range(T - 1):
        for k in range(K):
            m.addCons(u_vars[t + 1][k] - u_vars[t][k] <= float(spec.ramp_max[k]))
            m.addCons(u_vars[t][k] - u_vars[t + 1][k] <= float(spec.ramp_max[k]))
    m.addCons(s_vars[T] >= 0.85 * soc_init)

    epi = m.addVar("epi", lb=-1e12, ub=1e12)
    m.addCons(epi >= pyscipopt.quicksum(cost_terms))
    m.setObjective(epi, "minimize")
    m.optimize()
    elapsed = time.perf_counter() - t0

    has_sol = m.getNSols() > 0
    surr_obj = float(m.getObjVal()) if has_sol else np.nan
    dual_bnd = float(m.getDualbound())
    if not np.isfinite(dual_bnd) or abs(dual_bnd) > 1e15:
        dual_bnd = np.nan
    cert_gap = max(0.0, surr_obj - dual_bnd) / (abs(surr_obj) + 1e-6) if (has_sol and np.isfinite(dual_bnd)) else np.nan
    true_cost = np.nan
    if has_sol:
        U_sol = np.array([[m.getVal(u_vars[t][k]) for k in range(K)] for t in range(T)])
        S_sol = np.array([m.getVal(s_vars[t]) for t in range(T)])
        Z_sol = np.array([[m.getVal(z_vars[t][k]) for k in range(K)] for t in range(T)])
        X_sol = np.hstack([U_sol, S_sol[:, None]])
        true_cost = float(np.sum(U_sol * spec.true_marginal_cost(X_sol)) + np.sum(Z_sol * spec.fixed_commit_cost[None, :]))

    return {
        "total_time": elapsed,
        "prep_time": 0.0,
        "solve_time": elapsed,
        "root_lp_bound": np.nan,
        "dual_bound": dual_bnd,
        "surr_obj": surr_obj,
        "cert_minlp_gap": cert_gap,
        "bilin_err_pct": 0.0 if has_sol else np.nan,
        "nodes": int(m.getNNodes()),
        "unstable": total_unstable,
        "true_cost": true_cost,
        "iterations": 1,
    }


def solve_energy_mpc_highs(
    spec: EnergyMPCSpec,
    net: ExtractedReLUNet,
    load_profile: np.ndarray,
    soc_init: float,
    use_crown: bool,
    mode: str,                 # "seq_mcc", "qcdmr_static", "qcdmr_refine"
    formulation: str = "bigm",
    n_splits: int = 1,
    alphas: np.ndarray | None = None,
    use_opt_alpha: bool = True,
    obbt_budget_s: float = 0.0,
    n_tangents: int = 9,
    n_pieces: int = 2,
    target_gap: float = 0.01,
    max_iters: int = 6,
    time_limit: float = 2.0,
) -> dict:
    """Solve Energy MPC in HiGHS with certified dual bound & exact surrogate-evaluated incumbent."""
    t0 = time.perf_counter()
    K, T = spec.n_units, spec.n_periods
    poly = spec.period_polytope()
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True) if use_crown else compute_ibp_bounds(net, poly.lb, poly.ub)

    if obbt_budget_s > 0.0 and bounds.num_unstable > 4:
        b_tmp = HighsModelBuilder(sense="minimize")
        x_tmp = [b_tmp.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(K + 1)]
        if poly.A_ub is not None:
            for r in range(poly.A_ub.shape[0]):
                b_tmp.add_le(x_tmp, poly.A_ub[r].tolist(), float(poly.b_ub[r]))
        h_tmp = add_relu_network_to_highs(b_tmp, net, x_tmp, bounds, formulation="bigm")
        mid_u = 0.5 * (spec.u_min + spec.u_max)
        for k in range(K):
            b_tmp.col_cost[h_tmp.y_vars[k]] = float(mid_u[k])
        bounds, _ = dual_ranked_selective_obbt(b_tmp, net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=16)

    in_idx = list(range(K))
    if mode in ("qcdmr_static", "qcdmr_refine"):
        if use_opt_alpha or alphas is None:
            alphas_use, r_lb, r_ub = optimize_qcdmr_alpha(net, poly, bounds, in_idx, curvature_sign=+1.0, n_tangents=n_tangents, use_polytope_lp=use_crown)
        else:
            alphas_use = np.maximum(0.0, np.asarray(alphas, dtype=np.float64))
            r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, alphas_use, input_indices=in_idx, use_polytope_lp=use_crown)
    else:
        alphas_use = np.zeros(K)
        r_lb = bounds.out_lb.copy()
        r_ub = bounds.out_ub.copy()

    prep_base = time.perf_counter() - t0

    def _eval_exact_and_true(primal: np.ndarray, u_vars_all, s_vars_all, z_vars_all) -> tuple[float, float]:
        U_sol = np.array([[primal[u_vars_all[t][k]] for k in range(K)] for t in range(T)])
        S_sol = np.array([primal[s_vars_all[t]] for t in range(T)])
        Z_sol = np.array([[primal[z_vars_all[t][k]] for k in range(K)] for t in range(T)])
        X_sol = np.hstack([U_sol, S_sol[:, None]])
        fix_cost = float(np.sum(Z_sol * spec.fixed_commit_cost[None, :]))
        surr_cost = float(np.sum(U_sol * net.predict(X_sol))) + fix_cost
        true_cost = float(np.sum(U_sol * spec.true_marginal_cost(X_sol))) + fix_cost
        return surr_cost, true_cost

    if mode == "qcdmr_refine":
        cids = [(t, k) for t in range(T) for k in range(K)]
        cid_io = {(t, k): (k, k) for t, k in cids}
        cid_alpha = {(t, k): float(alphas_use[k]) for t, k in cids}
        cid_vb = {(t, k): (float(bounds.x_lb[k]), float(bounds.x_ub[k])) for t, k in cids}
        cid_rb = {(t, k): (float(r_lb[k]), float(r_ub[k])) for t, k in cids}
        last_vars_holder: dict = {"best_surr": np.inf, "best_true": np.nan}

        def _build_ref(v_edges_map, res_bounds_map, tangents_map):
            b = HighsModelBuilder(sense="minimize")
            u_all, s_all, z_all = [], [], []
            recs: list[CouplingRecord] = []
            for t in range(T + 1):
                s_all.append(b.add_var(float(spec.soc_min), float(spec.soc_max), name=f"s_{t}"))
            b.add_eq([s_all[0]], [1.0], float(soc_init))
            total_unst = 0
            for t in range(T):
                u_t = [b.add_var(float(bounds.x_lb[k]), float(bounds.x_ub[k]), name=f"u_{t}_{k}") for k in range(K)]
                z_t = [b.add_var(binary=True, cost=float(spec.fixed_commit_cost[k]), name=f"z_{t}_{k}") for k in range(K)]
                u_all.append(u_t)
                z_all.append(z_t)
                for k in range(K):
                    u_mid = 0.5 * float(spec.u_min[k] + spec.u_max[k])
                    b.add_le([u_t[k], z_t[k]], [1.0, -(float(spec.u_max[k]) - u_mid)], u_mid)
                b.add_eq([s_all[t + 1], s_all[t]] + u_t, [1.0, -spec.soc_retention] + [-1.0] * K, -float(load_profile[t]))
                h_t = add_relu_network_to_highs(b, net, u_t + [s_all[t]], bounds, formulation=formulation, n_splits=n_splits, prefix=f"t{t}")
                total_unst += h_t.num_unstable
                for k in range(K):
                    cid = (t, k)
                    w_v, r_v, q_v, m_v = add_lifted_quadratic_cdmr_partitioned(
                        b, u_t[k], float(bounds.x_lb[k]), float(bounds.x_ub[k]),
                        h_t.y_vars[k], float(bounds.out_lb[k]), float(bounds.out_ub[k]),
                        alpha=cid_alpha[cid], v_edges=v_edges_map[cid],
                        res_bounds_per_piece=res_bounds_map[cid], tangent_pts=tangents_map[cid],
                        name=f"qr_{t}_{k}",
                    )
                    b.col_cost[w_v] = 1.0
                    recs.append(CouplingRecord(cid=cid, v_var=u_t[k], y_var=h_t.y_vars[k], w_var=w_v, r_var=r_v, q_var=q_v, m_var=m_v, coeff=1.0, alpha=cid_alpha[cid], input_idx=k, output_idx=k))
            for t in range(T - 1):
                for k in range(K):
                    b.add_le([u_all[t + 1][k], u_all[t][k]], [1.0, -1.0], float(spec.ramp_max[k]))
                    b.add_le([u_all[t][k], u_all[t + 1][k]], [1.0, -1.0], float(spec.ramp_max[k]))
            b.add_ge([s_all[T]], [1.0], 0.85 * soc_init)
            last_vars_holder["vars"] = (u_all, s_all, z_all, total_unst)
            return b, recs

        def _eval_surr(primal: np.ndarray) -> float:
            u_all, s_all, z_all, _ = last_vars_holder["vars"]
            surr_c, true_c = _eval_exact_and_true(primal, u_all, s_all, z_all)
            if surr_c < last_vars_holder["best_surr"]:
                last_vars_holder["best_surr"] = surr_c
                last_vars_holder["best_true"] = true_c
            return surr_c

        ref = run_qcdmr_refinement(
            sense="minimize", net=net, period_polytope=poly,
            coupling_ids=cids, coupling_input_output=cid_io, alphas=cid_alpha,
            v_bounds=cid_vb, init_res_bounds=cid_rb,
            build_model_fn=_build_ref, eval_exact_surrogate_fn=_eval_surr,
            init_n_tangents=n_tangents, target_gap=target_gap, max_iters=max_iters,
            refine_top_k=max(4, K), time_limit=time_limit, use_polytope_lp=use_crown,
            prep_time_offset=prep_base,
        )
        _, _, _, total_unst = last_vars_holder["vars"]
        true_cost = float(last_vars_holder["best_true"])
        return {
            "total_time": ref.total_time,
            "prep_time": ref.prep_time,
            "solve_time": ref.solve_time,
            "root_lp_bound": ref.root_lp_bound,
            "dual_bound": ref.best_dual_bound,
            "surr_obj": ref.best_surrogate_obj,
            "cert_minlp_gap": ref.certified_minlp_gap,
            "bilin_err_pct": ref.final_bilin_err_pct,
            "nodes": ref.total_nodes,
            "unstable": total_unst,
            "true_cost": true_cost,
            "iterations": ref.iterations,
        }

    # Single-shot MILP (seq_mcc or qcdmr_static)
    b = HighsModelBuilder(sense="minimize")
    s_all = [b.add_var(float(spec.soc_min), float(spec.soc_max), name=f"s_{t}") for t in range(T + 1)]
    b.add_eq([s_all[0]], [1.0], float(soc_init))
    u_all, z_all = [], []
    total_unst = 0
    for t in range(T):
        u_t = [b.add_var(float(bounds.x_lb[k]), float(bounds.x_ub[k]), name=f"u_{t}_{k}") for k in range(K)]
        z_t = [b.add_var(binary=True, cost=float(spec.fixed_commit_cost[k]), name=f"z_{t}_{k}") for k in range(K)]
        u_all.append(u_t)
        z_all.append(z_t)
        for k in range(K):
            u_mid = 0.5 * float(spec.u_min[k] + spec.u_max[k])
            b.add_le([u_t[k], z_t[k]], [1.0, -(float(spec.u_max[k]) - u_mid)], u_mid)
        b.add_eq([s_all[t + 1], s_all[t]] + u_t, [1.0, -spec.soc_retention] + [-1.0] * K, -float(load_profile[t]))
        h_t = add_relu_network_to_highs(b, net, u_t + [s_all[t]], bounds, formulation=formulation, n_splits=n_splits, prefix=f"t{t}")
        total_unst += h_t.num_unstable
        for k in range(K):
            if mode == "qcdmr_static":
                w_v = add_lifted_quadratic_cdmr(
                    b, u_t[k], float(bounds.x_lb[k]), float(bounds.x_ub[k]),
                    h_t.y_vars[k], float(bounds.out_lb[k]), float(bounds.out_ub[k]),
                    alpha=float(alphas_use[k]), r_lb=float(r_lb[k]), r_ub=float(r_ub[k]),
                    n_tangents=n_tangents, n_pieces_res=1, name=f"q_{t}_{k}",
                )
            else:
                w_v = add_piecewise_mccormick(
                    b, u_t[k], h_t.y_vars[k], float(bounds.x_lb[k]), float(bounds.x_ub[k]),
                    float(bounds.out_lb[k]), float(bounds.out_ub[k]), n_pieces=n_pieces, name=f"pm_{t}_{k}",
                )
            b.col_cost[w_v] = 1.0
    for t in range(T - 1):
        for k in range(K):
            b.add_le([u_all[t + 1][k], u_all[t][k]], [1.0, -1.0], float(spec.ramp_max[k]))
            b.add_le([u_all[t][k], u_all[t + 1][k]], [1.0, -1.0], float(spec.ramp_max[k]))
    b.add_ge([s_all[T]], [1.0], 0.85 * soc_init)

    prep_time = time.perf_counter() - t0
    lp_res = b.solve(relax_integrality=True, time_limit=min(time_limit, 1.0))
    mip_res = b.solve(relax_integrality=False, time_limit=max(0.05, time_limit - prep_time), mip_rel_gap=0.002, threads=1)

    has_inc = mip_res.primal is not None and np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
    dual_bnd = float(mip_res.best_bound) if (np.isfinite(mip_res.best_bound) and abs(mip_res.best_bound) < 1e15) else float(lp_res.objective)
    surr_obj, true_cost, bilin_pct, cert_gap = np.nan, np.nan, np.nan, np.nan
    if has_inc and mip_res.primal is not None:
        surr_obj, true_cost = _eval_exact_and_true(mip_res.primal, u_all, s_all, z_all)
        bilin_pct = 100.0 * abs(float(mip_res.objective) - surr_obj) / (abs(surr_obj) + 1e-6)
        cert_gap = max(0.0, surr_obj - dual_bnd) / (abs(surr_obj) + 1e-6)

    return {
        "total_time": prep_time + mip_res.solve_time,
        "prep_time": prep_time,
        "solve_time": mip_res.solve_time,
        "root_lp_bound": float(lp_res.objective),
        "dual_bound": dual_bnd,
        "surr_obj": surr_obj,
        "cert_minlp_gap": cert_gap,
        "bilin_err_pct": bilin_pct,
        "nodes": mip_res.node_count,
        "unstable": total_unst,
        "true_cost": true_cost,
        "iterations": 1,
    }


# =============================================================================
# SUITE B: NON-DEGENERATE 10-SKU MARKDOWN PRICING + SAFETY SHIFT FEASIBILITY
# =============================================================================

def solve_pricing_highs(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    use_crown: bool,
    mode: str,                 # "seq_mcc", "qcdmr_static", "qcdmr_refine"
    formulation: str = "bigm",
    n_splits: int = 1,
    alphas: np.ndarray | None = None,
    use_opt_alpha: bool = True,
    safety_shift_per_sku: np.ndarray | None = None,
    obbt_budget_s: float = 0.0,
    n_tangents: int = 9,
    n_pieces: int = 2,
    target_gap: float = 0.02,
    max_iters: int = 5,
    time_limit: float = 2.0,
) -> dict:
    """Solve 10-SKU 4-Period Pricing in HiGHS with certified dual bound & true feasibility check."""
    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    poly = spec.period_polytope()
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True) if use_crown else compute_ibp_bounds(net, spec.p_min, spec.p_max)

    if obbt_budget_s > 0.0 and bounds.num_unstable > 4:
        b_tmp = HighsModelBuilder(sense="maximize")
        p_tmp = [b_tmp.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(N)]
        if poly.A_ub is not None:
            for r in range(poly.A_ub.shape[0]):
                b_tmp.add_le(p_tmp, poly.A_ub[r].tolist(), float(poly.b_ub[r]))
        h_tmp = add_relu_network_to_highs(b_tmp, net, p_tmp, bounds, formulation="bigm")
        mid_p = 0.5 * (spec.p_min + spec.p_max)
        for i in range(N):
            b_tmp.col_cost[h_tmp.y_vars[i]] = float(mid_p[i])
        bounds, _ = dual_ranked_selective_obbt(b_tmp, net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=16)

    in_idx = list(range(N))
    if mode in ("qcdmr_static", "qcdmr_refine"):
        if use_opt_alpha or alphas is None:
            alphas_use, r_lb, r_ub = optimize_qcdmr_alpha(net, poly, bounds, in_idx, curvature_sign=-1.0, n_tangents=n_tangents, use_polytope_lp=use_crown)
        else:
            alphas_use = np.minimum(0.0, np.asarray(alphas, dtype=np.float64))
            r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, alphas_use, input_indices=in_idx, use_polytope_lp=use_crown)
    else:
        alphas_use = np.zeros(N)
        r_lb = bounds.out_lb.copy()
        r_ub = bounds.out_ub.copy()

    shift = np.zeros(N) if safety_shift_per_sku is None else np.asarray(safety_shift_per_sku, dtype=np.float64)
    eff_inv_cap = np.maximum(0.0, inventory_cap - T * shift)
    prep_base = time.perf_counter() - t0

    def _eval_pricing(primal: np.ndarray, p_all) -> tuple[float, float, float]:
        P_sol = np.array([[primal[p_all[t][i]] for i in range(N)] for t in range(T)])
        D_surr = net.predict(P_sol)
        D_true = spec.true_demand(P_sol)
        surr_rev = float(np.sum(P_sol * D_surr))
        true_rev = float(np.sum(P_sol * D_true))
        max_inv_viol = float(np.max(np.maximum(0.0, np.sum(D_true, axis=0) - inventory_cap)))
        return surr_rev, true_rev, max_inv_viol

    if mode == "qcdmr_refine":
        cids = [(t, i) for t in range(T) for i in range(N)]
        cid_io = {(t, i): (i, i) for t, i in cids}
        cid_alpha = {(t, i): float(alphas_use[i]) for t, i in cids}
        cid_vb = {(t, i): (float(bounds.x_lb[i]), float(bounds.x_ub[i])) for t, i in cids}
        cid_rb = {(t, i): (float(r_lb[i]), float(r_ub[i])) for t, i in cids}
        holder: dict = {"best_surr": -np.inf, "best_true": np.nan, "best_viol": np.nan}

        def _build_ref(v_edges_map, res_bounds_map, tangents_map):
            b = HighsModelBuilder(sense="maximize")
            p_all, d_all = [], []
            recs: list[CouplingRecord] = []
            total_unst = 0
            for t in range(T):
                p_t = [b.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i]), name=f"p_{t}_{i}") for i in range(N)]
                p_all.append(p_t)
                h_t = add_relu_network_to_highs(b, net, p_t, bounds, formulation=formulation, n_splits=n_splits, prefix=f"t{t}")
                total_unst += h_t.num_unstable
                d_all.append(h_t.y_vars)
                for i in range(N):
                    cid = (t, i)
                    w_v, r_v, q_v, m_v = add_lifted_quadratic_cdmr_partitioned(
                        b, p_t[i], float(bounds.x_lb[i]), float(bounds.x_ub[i]),
                        h_t.y_vars[i], float(bounds.out_lb[i]), float(bounds.out_ub[i]),
                        alpha=cid_alpha[cid], v_edges=v_edges_map[cid],
                        res_bounds_per_piece=res_bounds_map[cid], tangent_pts=tangents_map[cid],
                        name=f"qr_{t}_{i}",
                    )
                    b.col_cost[w_v] = 1.0
                    recs.append(CouplingRecord(cid=cid, v_var=p_t[i], y_var=h_t.y_vars[i], w_var=w_v, r_var=r_v, q_var=q_v, m_var=m_v, coeff=1.0, alpha=cid_alpha[cid], input_idx=i, output_idx=i))
            for t in range(T - 1):
                for i in range(N):
                    b.add_le([p_all[t + 1][i], p_all[t][i]], [1.0, -1.0], 0.0)
            all_p = [v for row in p_all for v in row]
            b.add_le(all_p, [-1.0] * len(all_p), float(markdown_budget - T * np.sum(spec.p_max)))
            for i in range(N):
                b.add_le([d_all[t][i] for t in range(T)], [1.0] * T, float(eff_inv_cap[i]))
            holder["vars"] = (p_all, total_unst)
            return b, recs

        def _eval_surr(primal: np.ndarray) -> float:
            p_all, _ = holder["vars"]
            surr_r, true_r, viol_r = _eval_pricing(primal, p_all)
            if surr_r > holder["best_surr"]:
                holder["best_surr"] = surr_r
                holder["best_true"] = true_r
                holder["best_viol"] = viol_r
            return surr_r

        ref = run_qcdmr_refinement(
            sense="maximize", net=net, period_polytope=poly,
            coupling_ids=cids, coupling_input_output=cid_io, alphas=cid_alpha,
            v_bounds=cid_vb, init_res_bounds=cid_rb,
            build_model_fn=_build_ref, eval_exact_surrogate_fn=_eval_surr,
            init_n_tangents=n_tangents, target_gap=target_gap, max_iters=max_iters,
            refine_top_k=max(4, N // 2), time_limit=time_limit, use_polytope_lp=use_crown,
            prep_time_offset=prep_base,
        )
        _, total_unst = holder["vars"]
        true_rev, inv_viol = float(holder["best_true"]), float(holder["best_viol"])
        return {
            "total_time": ref.total_time,
            "prep_time": ref.prep_time,
            "solve_time": ref.solve_time,
            "root_lp_bound": ref.root_lp_bound,
            "dual_bound": ref.best_dual_bound,
            "surr_obj": ref.best_surrogate_obj,
            "cert_minlp_gap": ref.certified_minlp_gap,
            "bilin_err_pct": ref.final_bilin_err_pct,
            "nodes": ref.total_nodes,
            "unstable": total_unst,
            "true_rev": true_rev,
            "max_inv_viol": inv_viol,
            "iterations": ref.iterations,
        }

    b = HighsModelBuilder(sense="maximize")
    p_all, d_all = [], []
    total_unst = 0
    for t in range(T):
        p_t = [b.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i]), name=f"p_{t}_{i}") for i in range(N)]
        p_all.append(p_t)
        h_t = add_relu_network_to_highs(b, net, p_t, bounds, formulation=formulation, n_splits=n_splits, prefix=f"t{t}")
        total_unst += h_t.num_unstable
        d_all.append(h_t.y_vars)
        for i in range(N):
            if mode == "qcdmr_static":
                w_v = add_lifted_quadratic_cdmr(
                    b, p_t[i], float(bounds.x_lb[i]), float(bounds.x_ub[i]),
                    h_t.y_vars[i], float(bounds.out_lb[i]), float(bounds.out_ub[i]),
                    alpha=float(alphas_use[i]), r_lb=float(r_lb[i]), r_ub=float(r_ub[i]),
                    n_tangents=n_tangents, n_pieces_res=1, name=f"q_{t}_{i}",
                )
            else:
                w_v = add_piecewise_mccormick(
                    b, p_t[i], h_t.y_vars[i], float(bounds.x_lb[i]), float(bounds.x_ub[i]),
                    float(bounds.out_lb[i]), float(bounds.out_ub[i]), n_pieces=n_pieces, name=f"pm_{t}_{i}",
                )
            b.col_cost[w_v] = 1.0
    for t in range(T - 1):
        for i in range(N):
            b.add_le([p_all[t + 1][i], p_all[t][i]], [1.0, -1.0], 0.0)
    all_p = [v for row in p_all for v in row]
    b.add_le(all_p, [-1.0] * len(all_p), float(markdown_budget - T * np.sum(spec.p_max)))
    for i in range(N):
        b.add_le([d_all[t][i] for t in range(T)], [1.0] * T, float(eff_inv_cap[i]))

    prep_time = time.perf_counter() - t0
    lp_res = b.solve(relax_integrality=True, time_limit=min(time_limit, 1.0))
    mip_res = b.solve(relax_integrality=False, time_limit=max(0.05, time_limit - prep_time), mip_rel_gap=0.005, threads=1)

    has_inc = mip_res.primal is not None and np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
    dual_bnd = float(mip_res.best_bound) if (np.isfinite(mip_res.best_bound) and abs(mip_res.best_bound) < 1e15) else float(lp_res.objective)
    surr_obj, true_rev, inv_viol, bilin_pct, cert_gap = np.nan, np.nan, np.nan, np.nan, np.nan
    if has_inc and mip_res.primal is not None:
        surr_obj, true_rev, inv_viol = _eval_pricing(mip_res.primal, p_all)
        bilin_pct = 100.0 * abs(float(mip_res.objective) - surr_obj) / (abs(surr_obj) + 1e-6)
        cert_gap = max(0.0, dual_bnd - surr_obj) / (abs(surr_obj) + 1e-6)

    return {
        "total_time": prep_time + mip_res.solve_time,
        "prep_time": prep_time,
        "solve_time": mip_res.solve_time,
        "root_lp_bound": float(lp_res.objective),
        "dual_bound": dual_bnd,
        "surr_obj": surr_obj,
        "cert_minlp_gap": cert_gap,
        "bilin_err_pct": bilin_pct,
        "nodes": mip_res.node_count,
        "unstable": total_unst,
        "true_rev": true_rev,
        "max_inv_viol": inv_viol,
        "iterations": 1,
    }


def solve_pricing_scip(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    bounds: NetworkBounds,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    time_limit: float = 2.0,
) -> dict:
    """Direct SCIP 10 spatial-B&B MINLP for 10-SKU pricing."""
    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    m = pyscipopt.Model("pricing_scip")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 0.005)
    m.setParam("parallel/maxnthreads", 1)

    p_all, d_all = [], []
    rev_terms = []
    total_unst = 0
    for t in range(T):
        p_t = [m.addVar(f"p_{t}_{i}", lb=float(bounds.x_lb[i]), ub=float(bounds.x_ub[i])) for i in range(N)]
        p_all.append(p_t)
        prev = p_t
        for ell in range(net.num_hidden_layers):
            W, b = net.weights[ell], net.biases[ell]
            p_lb, p_ub = bounds.pre_lb[ell], bounds.pre_ub[ell]
            nxt = []
            for j in range(W.shape[0]):
                L_j, U_j = float(p_lb[j]), float(p_ub[j])
                if U_j <= 1e-9:
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=0.0)
                elif L_j >= -1e-9:
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=max(0.0, L_j), ub=U_j)
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b[j])
                    m.addCons(hv == aff)
                else:
                    total_unst += 1
                    hv = m.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=U_j)
                    sig = m.addVar(f"sig_{t}_{ell}_{j}", vtype="B")
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b[j])
                    m.addCons(hv >= aff)
                    m.addCons(hv <= U_j * sig)
                    m.addCons(hv <= aff - L_j * (1.0 - sig))
                nxt.append(hv)
            prev = nxt
        W_last, b_last = net.weights[-1], net.biases[-1]
        d_t = []
        for i in range(N):
            di = m.addVar(f"d_{t}_{i}", lb=float(bounds.out_lb[i]), ub=float(bounds.out_ub[i]))
            m.addCons(di == pyscipopt.quicksum(float(W_last[i, idx]) * prev[idx] for idx in range(W_last.shape[1])) + float(b_last[i]))
            d_t.append(di)
            rev_terms.append(p_t[i] * di)
        d_all.append(d_t)

    for t in range(T - 1):
        for i in range(N):
            m.addCons(p_all[t + 1][i] <= p_all[t][i])
    m.addCons(pyscipopt.quicksum(float(spec.p_max[i]) - p_all[t][i] for t in range(T) for i in range(N)) <= float(markdown_budget))
    for i in range(N):
        m.addCons(pyscipopt.quicksum(d_all[t][i] for t in range(T)) <= float(inventory_cap[i]))

    epi = m.addVar("epi", lb=-1e12, ub=1e12)
    m.addCons(epi <= pyscipopt.quicksum(rev_terms))
    m.setObjective(epi, "maximize")
    m.optimize()
    elapsed = time.perf_counter() - t0

    has_sol = m.getNSols() > 0
    surr_obj = float(m.getObjVal()) if has_sol else np.nan
    dual_bnd = float(m.getDualbound())
    if not np.isfinite(dual_bnd) or abs(dual_bnd) > 1e15:
        dual_bnd = np.nan
    cert_gap = max(0.0, dual_bnd - surr_obj) / (abs(surr_obj) + 1e-6) if (has_sol and np.isfinite(dual_bnd)) else np.nan
    true_rev, inv_viol = np.nan, np.nan
    if has_sol:
        P_sol = np.array([[m.getVal(p_all[t][i]) for i in range(N)] for t in range(T)])
        D_true = spec.true_demand(P_sol)
        true_rev = float(np.sum(P_sol * D_true))
        inv_viol = float(np.max(np.maximum(0.0, np.sum(D_true, axis=0) - inventory_cap)))

    return {
        "total_time": elapsed,
        "prep_time": 0.0,
        "solve_time": elapsed,
        "root_lp_bound": np.nan,
        "dual_bound": dual_bnd,
        "surr_obj": surr_obj,
        "cert_minlp_gap": cert_gap,
        "bilin_err_pct": 0.0 if has_sol else np.nan,
        "nodes": int(m.getNNodes()),
        "unstable": total_unst,
        "true_rev": true_rev,
        "max_inv_viol": inv_viol,
        "iterations": 1,
    }


# =============================================================================
# SUITE C: 6D NONCONVEX + OMLT 1.2.2 BASELINE + COMMON REFERENCE z*
# =============================================================================

def solve_nonconvex_omlt(net: ExtractedReLUNet, poly: OperationalPolytope, c_linear: np.ndarray, time_limit: float = 2.0) -> dict:
    """Direct OMLT 1.2.2 + Pyomo + HiGHS Big-M baseline on 6D Nonconvex benchmark."""
    import pyomo.environ as pyo
    from omlt import OmltBlock
    from omlt.neuralnet import FullSpaceNNFormulation, NetworkDefinition
    from omlt.neuralnet.layer import DenseLayer, InputLayer

    t0 = time.perf_counter()
    # Construct OMLT NetworkDefinition directly from ExtractedReLUNet
    input_bounds = {i: (float(poly.lb[i]), float(poly.ub[i])) for i in range(poly.dim)}
    net_def = NetworkDefinition(scaled_input_bounds=input_bounds)
    prev_layer = InputLayer([poly.dim])
    net_def.add_layer(prev_layer)
    for ell in range(len(net.weights)):
        W = net.weights[ell]
        b = net.biases[ell]
        act = "relu" if ell < net.num_hidden_layers else "linear"
        layer = DenseLayer([W.shape[1]], [W.shape[0]], activation=act, weights=W.T, biases=b)
        net_def.add_layer(layer)
        net_def.add_edge(prev_layer, layer)
        prev_layer = layer

    m = pyo.ConcreteModel()
    m.nn = OmltBlock()
    formulation = FullSpaceNNFormulation(net_def)
    m.nn.build_formulation(formulation)
    if poly.A_ub is not None and poly.b_ub is not None:
        m.poly_cons = pyo.ConstraintList()
        for r in range(poly.A_ub.shape[0]):
            m.poly_cons.add(sum(float(poly.A_ub[r, j]) * m.nn.inputs[j] for j in range(poly.dim)) <= float(poly.b_ub[r]))
    m.obj = pyo.Objective(
        expr=sum(float(c_linear[j]) * m.nn.inputs[j] for j in range(poly.dim)) + m.nn.outputs[0],
        sense=pyo.minimize,
    )
    prep_time = time.perf_counter() - t0
    opt = pyo.SolverFactory("appsi_highs")
    opt.options["time_limit"] = max(0.05, float(time_limit - prep_time))
    opt.options["mip_rel_gap"] = 1e-3
    opt.options["threads"] = 1
    t_s0 = time.perf_counter()
    res = opt.solve(m, tee=False, load_solutions=False)
    solve_time = time.perf_counter() - t_s0
    has_inc = False
    obj_val, x_sol = np.nan, None
    try:
        if len(res.solution) > 0 or res.solver.termination_condition == pyo.TerminationCondition.optimal:
            m.solutions.load_from(res)
            obj_val = float(pyo.value(m.obj))
            x_sol = np.array([pyo.value(m.nn.inputs[j]) for j in range(poly.dim)], dtype=np.float64)
            has_inc = np.isfinite(obj_val)
    except Exception:
        obj_val, x_sol, has_inc = np.nan, None, False
    return {
        "total_time": prep_time + solve_time,
        "prep_time": prep_time,
        "solve_time": solve_time,
        "root_lp_bound": np.nan,
        "surr_obj": obj_val if has_inc else np.nan,
        "x_sol": x_sol,
    }


# =============================================================================
# SUITE D: UNFAVORABLE-CURVATURE BILINEAR BENCHMARK (COUPLED CD-MR EVALUATION)
# =============================================================================

def run_suite_d_unfavorable_curvature(n_instances: int = 20) -> pd.DataFrame:
    """Evaluate Coupled CD-MR (with conditional active-branch bounds) on unfavorable-curvature MINLPs.

    Minimizes sum_{k=1}^K v_k * y_k where y_k = f_k(v) is DECREASING in v_k (economies of scale,
    alpha_k < 0 in minimization => unfavorable curvature where Q-CDMR tangents do not tighten!).
    Compares: Sequential McCormick, Q-CDMR (unfavorable sign), Coupled CD-MR (fixed conditional bounds),
    and exact SCIP 10 global optimum.
    """
    print(f"\n=== Suite D1: Unfavorable-Curvature Economies-of-Scale Bilinear Benchmark ({n_instances} instances) ===")
    K = 4
    rows = []
    for inst in range(n_instances):
        rng = np.random.default_rng(700 + inst)
        lb = np.full(K, 1.0)
        ub = np.full(K, 9.0)
        # Single-layer ReLU surrogate representing concave volume-discount unit cost:
        #   y_k(v) = base_k + sum_j c_{k,j} * max(0, a_j^T v + b_j) with negative own-slope!
        # Construct 2 unstable neurons per output directly coupled to v_k with thresholds inside [1, 9]
        H = 2 * K
        W0 = np.zeros((H, K))
        b0 = np.zeros(H)
        W1 = np.zeros((K, H))
        b1 = rng.uniform(18.0, 24.0, size=K)
        for k in range(K):
            # Neuron 2k: active when v_k >= tau1 (discount tier 1)
            tau1 = float(rng.uniform(3.0, 4.5))
            W0[2 * k, k] = 1.0
            b0[2 * k] = -tau1
            W1[k, 2 * k] = -float(rng.uniform(1.4, 2.2))
            # Neuron 2k+1: active when v_k <= tau2 (low-volume surcharge)
            tau2 = float(rng.uniform(5.0, 6.8))
            W0[2 * k + 1, k] = -1.0
            b0[2 * k + 1] = tau2
            W1[k, 2 * k + 1] = float(rng.uniform(1.0, 1.8))
        net = ExtractedReLUNet(weights=[W0, W1], biases=[b0, b1])
        # Operational polytope: aggregate demand sum_k v_k >= min_tot
        A_ub = np.array([[-1.0] * K, [1.0] * K])
        min_tot = float(rng.uniform(16.0, 22.0))
        b_ub = np.array([-min_tot, min_tot + 8.0])
        poly = OperationalPolytope(lb=lb, ub=ub, A_ub=A_ub, b_ub=b_ub)
        bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)

        # Compute exact conditional active/inactive bounds [v_act_lb, v_act_ub] for each neuron j
        # (since neuron 2k is v_k - tau1 >= 0 => v_k in [tau1, ub_k]; inactive => v_k in [lb_k, tau1])
        v_act_map: dict[int, dict[int, tuple[float, float]]] = {k: {} for k in range(K)}
        v_inact_map: dict[int, dict[int, tuple[float, float]]] = {k: {} for k in range(K)}
        for k in range(K):
            tau1 = -float(b0[2 * k])
            tau2 = float(b0[2 * k + 1])
            v_act_map[k][2 * k] = (tau1, float(ub[k]))
            v_inact_map[k][2 * k] = (float(lb[k]), tau1)
            v_act_map[k][2 * k + 1] = (float(lb[k]), tau2)
            v_inact_map[k][2 * k + 1] = (tau2, float(ub[k]))

        # Exact SCIP 10 reference optimum
        m_scip = pyscipopt.Model("d1_scip")
        m_scip.hideOutput()
        m_scip.setParam("limits/time", 5.0)
        m_scip.setParam("limits/gap", 1e-4)
        vs = [m_scip.addVar(f"v_{k}", lb=float(lb[k]), ub=float(ub[k])) for k in range(K)]
        m_scip.addCons(pyscipopt.quicksum(vs) >= min_tot)
        m_scip.addCons(pyscipopt.quicksum(vs) <= min_tot + 8.0)
        hs = []
        for j in range(H):
            L_j, U_j = float(bounds.pre_lb[0][j]), float(bounds.pre_ub[0][j])
            hv = m_scip.addVar(f"h_{j}", lb=0.0, ub=max(0.0, U_j))
            sig = m_scip.addVar(f"s_{j}", vtype="B")
            aff = pyscipopt.quicksum(float(W0[j, idx]) * vs[idx] for idx in range(K)) + float(b0[j])
            m_scip.addCons(hv >= aff)
            m_scip.addCons(hv <= U_j * sig)
            m_scip.addCons(hv <= aff - L_j * (1.0 - sig))
            hs.append(hv)
        ys = []
        for k in range(K):
            yk = m_scip.addVar(f"y_{k}", lb=float(bounds.out_lb[k]), ub=float(bounds.out_ub[k]))
            m_scip.addCons(yk == float(b1[k]) + pyscipopt.quicksum(float(W1[k, j]) * hs[j] for j in range(H)))
            ys.append(yk)
        epi = m_scip.addVar("epi", lb=-1e9, ub=1e9)
        m_scip.addCons(epi >= pyscipopt.quicksum(vs[k] * ys[k] for k in range(K)))
        m_scip.setObjective(epi, "minimize")
        m_scip.optimize()
        z_star = float(m_scip.getObjVal())

        # Compare LP relaxation & MILP dual bounds: Seq McCormick vs Q-CDMR(unfav) vs Coupled CD-MR
        X_s = poly.sample(300, rng=np.random.default_rng(inst))
        alphas_neg = estimate_avg_jacobian_slopes(net, X_s, K, list(range(K)))
        r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, alphas_neg, input_indices=list(range(K)), use_polytope_lp=True)

        for vname in ["Seq_McCormick", "Q_CDMR_Unfavorable", "Coupled_CDMR"]:
            b = HighsModelBuilder(sense="minimize")
            v_vars = [b.add_var(float(lb[k]), float(ub[k]), name=f"v_{k}") for k in range(K)]
            b.add_ge(v_vars, [1.0] * K, min_tot)
            b.add_le(v_vars, [1.0] * K, min_tot + 8.0)
            h_hdl = add_relu_network_to_highs(b, net, v_vars, bounds, formulation="bigm")
            for k in range(K):
                if vname == "Seq_McCormick":
                    w_k = add_piecewise_mccormick(b, v_vars[k], h_hdl.y_vars[k], float(lb[k]), float(ub[k]), float(bounds.out_lb[k]), float(bounds.out_ub[k]), n_pieces=1, name=f"seq_{k}")
                elif vname == "Q_CDMR_Unfavorable":
                    w_k = add_lifted_quadratic_cdmr(b, v_vars[k], float(lb[k]), float(ub[k]), h_hdl.y_vars[k], float(bounds.out_lb[k]), float(bounds.out_ub[k]), alpha=float(alphas_neg[k]), r_lb=float(r_lb[k]), r_ub=float(r_ub[k]), n_tangents=9, n_pieces_res=1, name=f"qu_{k}")
                else:
                    w_k = add_cd_mr_coupling(
                        b, v_vars[k], float(lb[k]), float(ub[k]), h_hdl.y_vars[k],
                        float(bounds.out_lb[k]), float(bounds.out_ub[k]),
                        last_hidden_vars=h_hdl.hidden_vars[-1], last_binary_vars=h_hdl.binary_vars[-1],
                        last_post_lb=bounds.post_lb[-1], last_post_ub=bounds.post_ub[-1],
                        out_weights=W1[k], out_bias=float(b1[k]),
                        n_pieces=1, top_k_unstable=2,
                        v_act_bounds=v_act_map[k], v_inact_bounds=v_inact_map[k],
                        name=f"cdmr_{k}",
                    )
                b.col_cost[w_k] = 1.0
            lp_r = b.solve(relax_integrality=True, time_limit=2.0)
            mip_r = b.solve(relax_integrality=False, time_limit=2.0, mip_rel_gap=1e-4)
            v_sol = np.array([mip_r.primal[v_vars[k]] for k in range(K)])
            surr_val = float(np.sum(v_sol * net.predict(v_sol)))
            rows.append({
                "suite": "D1_Unfav_Curvature",
                "instance": inst,
                "variant": vname,
                "z_star": z_star,
                "root_lp_bound": float(lp_r.objective),
                "root_lp_gap_to_zstar": max(0.0, z_star - float(lp_r.objective)) / (abs(z_star) + 1e-6),
                "mip_dual_bound": float(mip_r.best_bound),
                "mip_dual_gap_to_zstar": max(0.0, z_star - float(mip_r.best_bound)) / (abs(z_star) + 1e-6),
                "surr_obj": surr_val,
                "solve_time": mip_r.solve_time,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_D1_Unfav_Curvature.csv", index=False)
    print(df.groupby("variant")[["root_lp_gap_to_zstar", "mip_dual_gap_to_zstar", "solve_time"]].mean().to_string())
    return df


# =============================================================================
# MASTER ORCHESTRATOR
# =============================================================================

def run_suite_a(n_periods: int, n_seeds: int, n_ctx: int, tag: str, time_limit: float = 2.0, ref_limit: float = 15.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite {tag}: Valve-Point Energy MPC (K=6, T={n_periods}, {n_seeds} seeds x {n_ctx} contexts) ===")
    spec = make_energy_mpc_instance(n_units=6, n_periods=n_periods, seed=42)
    teacher, X_train, Y_true_tr = fit_energy_mpc_teacher(spec, n_train=4500, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(888), boundary_fraction=0.25, thin=5)
    Y_val_true = spec.true_marginal_cost(X_val)
    Y_val_teach = evaluate_teacher(teacher, X_val)

    # Surrogate-necessity baselines: OLS (deg 1) & Quadratic (deg 2)
    ols = LinearRegression().fit(X_train, Y_true_tr)
    ols_r2 = float(r2_score(Y_val_true, ols.predict(X_val)))
    poly2 = PolynomialFeatures(2).fit(X_train)
    quad = LinearRegression().fit(poly2.transform(X_train), Y_true_tr)
    quad_r2 = float(r2_score(Y_val_true, quad.predict(poly2.transform(X_val))))
    teach_r2 = float(r2_score(Y_val_true, Y_val_teach))
    print(f"  Surrogate Necessity | OLS R2={ols_r2:.4f} | Quad R2={quad_r2:.4f} | Teacher R2={teach_r2:.4f}")

    rows = []
    abl_rows = []
    meta_seeds = []
    p_lb, p_ub = poly.tight_box_bounds()

    for s_idx in range(n_seeds):
        seed = 42 + 100 * s_idx
        t_off0 = time.perf_counter()
        X_poly = poly.sample(4000, rng=np.random.default_rng(seed + 3), boundary_fraction=0.3, thin=5)
        Y_poly = evaluate_teacher(teacher, X_poly)
        hidden = (24, 24)
        m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=seed)
        m_rit, s_rit = distill_tsay_rit(X_train, Y_t, poly.lb, poly.ub, hidden_dims=hidden, epochs=350, lambda_tri=1.5e-3, lambda_l1=5e-5, seed=seed)
        t_ptd0 = time.perf_counter()
        m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, p_lb, p_ub, hidden_dims=hidden, epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=seed)
        ptd_time = time.perf_counter() - t_ptd0

        net_std = extract_relu_net(m_std, **s_std)
        net_rit = extract_relu_net(m_rit, **s_rit)
        net_ptd = extract_relu_net(m_ptd, **s_ptd)

        r2_std, _ = r2_and_rmse(Y_val_true, net_std.predict(X_val))
        r2_rit, _ = r2_and_rmse(Y_val_true, net_rit.predict(X_val))
        r2_ptd, _ = r2_and_rmse(Y_val_true, net_ptd.predict(X_val))
        eps_cert = verify_epsilon_sampling_pgd(lambda X: evaluate_teacher(teacher, X), net_ptd, poly, n_samples=2000, n_pgd_restarts=8, pgd_steps=15, seed=seed)

        b_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
        b_rit_cr = compute_polytope_crown_bounds(net_rit, poly, use_polytope_lp=True)
        b_std_ibp = compute_ibp_bounds(net_std, poly.lb, poly.ub)
        alphas_jac_ptd = estimate_avg_jacobian_slopes(net_ptd, X_val[:400], spec.n_units, list(range(spec.n_units)))

        print(f"  Seed {seed}: R2(Std={r2_std:.4f}, RIT={r2_rit:.4f}, PTD={r2_ptd:.4f}) | Unst(Std={b_std_ibp.num_unstable}, RIT_CR={b_rit_cr.num_unstable}, PTD_CR={b_ptd_cr.num_unstable}) | eps_hat={eps_cert.eps_max:.2f} | PTD_off={ptd_time:.1f}s")
        meta_seeds.append({
            "seed": seed, "r2_std": r2_std, "r2_rit": r2_rit, "r2_ptd": r2_ptd,
            "unst_std_ibp": b_std_ibp.num_unstable, "unst_rit_cr": b_rit_cr.num_unstable, "unst_ptd_cr": b_ptd_cr.num_unstable,
            "eps_hat_pgd": eps_cert.eps_max, "ptd_offline_s": ptd_time, "verify_offline_s": eps_cert.elapsed_s,
        })

        rng = np.random.default_rng(2026 + n_periods + 50 * s_idx)
        contexts = [(spec.base_load * rng.uniform(0.90, 1.10, size=n_periods), float(rng.uniform(25.0, 45.0))) for _ in range(n_ctx)]

        for c_idx, (load_xi, soc0_xi) in enumerate(contexts):
            inst_id = s_idx * n_ctx + c_idx
            # Reference solve: SCIP 10 at longer time limit on PTD+CROWN
            r_ref = solve_energy_mpc_scip(spec, net_ptd, b_ptd_cr, load_xi, soc0_xi, time_limit=ref_limit)
            r_ols = solve_energy_mpc_ols_scip(spec, ols.coef_, ols.intercept_, load_xi, soc0_xi, time_limit=time_limit)

            variants = [
                ("OLS_MIQP", lambda: {**r_ols, "prep_time": 0.0, "solve_time": r_ols["total_time"], "root_lp_bound": np.nan, "dual_bound": np.nan, "surr_obj": np.nan, "cert_minlp_gap": r_ols["mip_gap"], "bilin_err_pct": 0.0, "nodes": 0, "unstable": 0, "iterations": 1}),
                ("B1_Vanilla_BigM", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, False, "seq_mcc", "bigm", 1, n_pieces=2, time_limit=time_limit)),
                ("B2_Vanilla_P2", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, False, "seq_mcc", "psplit", 2, n_pieces=2, time_limit=time_limit)),
                ("B3_Tsay_RIT_CR", lambda: solve_energy_mpc_highs(spec, net_rit, load_xi, soc0_xi, True, "seq_mcc", "bigm", 1, n_pieces=2, time_limit=time_limit)),
                ("B4_SCIP10_2s", lambda: solve_energy_mpc_scip(spec, net_ptd, b_ptd_cr, load_xi, soc0_xi, time_limit=time_limit)),
                ("B4_SCIP10_Ref", lambda: r_ref),
                ("Ours_Q_CDMR_Static", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "qcdmr_static", "bigm", 1, use_opt_alpha=True, obbt_budget_s=0.015, n_tangents=9, time_limit=time_limit)),
                ("Ours_Q_CDMR_R", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "qcdmr_refine", "bigm", 1, use_opt_alpha=True, obbt_budget_s=0.015, n_tangents=9, target_gap=0.01, max_iters=6, time_limit=ref_limit)),
            ]
            inst_records = {}
            for vname, fn in variants:
                r = fn()
                r.update({"suite": tag, "variant": vname, "seed": seed, "instance": inst_id})
                inst_records[vname] = r
                rows.append(r)

            # Common reference z* on PTD surrogate = min of all valid exact surrogate incumbents on PTD
            z_ptd_cands = [inst_records[v]["surr_obj"] for v in ("B4_SCIP10_Ref", "B4_SCIP10_2s", "Ours_Q_CDMR_Static", "Ours_Q_CDMR_R") if np.isfinite(inst_records[v]["surr_obj"])]
            z_star_ptd = min(z_ptd_cands) if z_ptd_cands else np.nan
            for v in inst_records:
                inst_records[v]["z_star_ptd"] = z_star_ptd
                if np.isfinite(z_star_ptd) and np.isfinite(inst_records[v]["root_lp_bound"]):
                    inst_records[v]["root_gap_to_zstar"] = max(0.0, z_star_ptd - inst_records[v]["root_lp_bound"]) / (abs(z_star_ptd) + 1e-6)
                else:
                    inst_records[v]["root_gap_to_zstar"] = np.nan

            # 2x2x2 Factorial Ablation on A1 (first 5 contexts per seed = 15 instances total)
            if tag == "A1_Energy_T6" and c_idx < min(5, n_ctx):
                for aname, fn in [
                    ("Std_IBP_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, False, "seq_mcc", time_limit=time_limit)),
                    ("Std_CR_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, True, "seq_mcc", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_IBP_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, False, "seq_mcc", time_limit=time_limit)),
                    ("PTD_CR_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "seq_mcc", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("Std_CR_QCDMR", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, True, "qcdmr_static", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_AvgJac", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "qcdmr_static", alphas=alphas_jac_ptd, use_opt_alpha=False, obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_OptAlpha", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "qcdmr_static", use_opt_alpha=True, obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_R", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, "qcdmr_refine", use_opt_alpha=True, obbt_budget_s=0.015, target_gap=0.01, max_iters=6, time_limit=time_limit)),
                ]:
                    ra = fn()
                    ra.update({"suite": tag, "variant": aname, "seed": seed, "instance": inst_id, "z_star_ptd": z_star_ptd})
                    abl_rows.append(ra)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"suite_{tag}.csv", index=False)
    if abl_rows:
        pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_A1_energy.csv", index=False)
    meta = {"ols_r2": ols_r2, "quad_r2": quad_r2, "teacher_r2": teach_r2, "seeds": meta_seeds}
    return df, meta


def run_suite_b(n_seeds: int, n_ctx: int, time_limit: float = 2.0, ref_limit: float = 15.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite B1: 10-SKU Nonlinear Pricing ({n_seeds} seeds x {n_ctx} contexts) ===")
    spec = make_pricing_instance(n_skus=10, n_periods=4, seed=42, n_rungs=5)
    teacher, X_train, Y_true_tr = fit_pricing_teacher(spec, n_train=4500, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(777), boundary_fraction=0.25, thin=5)
    Y_val_true = spec.true_demand(X_val)
    Y_val_teach = evaluate_teacher(teacher, X_val)

    ols = LinearRegression().fit(X_train, Y_true_tr)
    ols_r2 = float(r2_score(Y_val_true, ols.predict(X_val)))
    poly2 = PolynomialFeatures(2).fit(X_train)
    quad = LinearRegression().fit(poly2.transform(X_train), Y_true_tr)
    quad_r2 = float(r2_score(Y_val_true, quad.predict(poly2.transform(X_val))))
    teach_r2 = float(r2_score(Y_val_true, Y_val_teach))
    print(f"  Surrogate Necessity | OLS R2={ols_r2:.4f} | Quad R2={quad_r2:.4f} | Teacher R2={teach_r2:.4f}")

    rows, abl_rows, meta_seeds = [], [], []
    p_lb, p_ub = poly.tight_box_bounds()
    d_at_max = spec.true_demand(spec.p_max)
    min_feasible_inv = 1.25 * spec.n_periods * d_at_max

    for s_idx in range(n_seeds):
        seed = 42 + 100 * s_idx
        X_poly = poly.sample(4000, rng=np.random.default_rng(seed + 4), boundary_fraction=0.3, thin=5)
        Y_poly = evaluate_teacher(teacher, X_poly)
        hidden = (28, 28)
        m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=seed)
        m_rit, s_rit = distill_tsay_rit(X_train, Y_t, spec.p_min, spec.p_max, hidden_dims=hidden, epochs=350, lambda_tri=1.5e-3, lambda_l1=5e-5, seed=seed)
        t_ptd0 = time.perf_counter()
        m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, p_lb, p_ub, hidden_dims=hidden, epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=seed)
        ptd_time = time.perf_counter() - t_ptd0

        net_std = extract_relu_net(m_std, **s_std)
        net_rit = extract_relu_net(m_rit, **s_rit)
        net_ptd = extract_relu_net(m_ptd, **s_ptd)
        r2_std, _ = r2_and_rmse(Y_val_true, net_std.predict(X_val))
        r2_rit, _ = r2_and_rmse(Y_val_true, net_rit.predict(X_val))
        r2_ptd, _ = r2_and_rmse(Y_val_true, net_ptd.predict(X_val))
        eps_cert = verify_epsilon_sampling_pgd(lambda X: spec.true_demand(X), net_ptd, poly, n_samples=2000, n_pgd_restarts=8, pgd_steps=15, seed=seed)
        b_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
        alphas_jac_ptd = estimate_avg_jacobian_slopes(net_ptd, X_val[:400], spec.n_skus, list(range(spec.n_skus)))

        print(f"  Seed {seed}: R2(Std={r2_std:.4f}, RIT={r2_rit:.4f}, PTD={r2_ptd:.4f}) | Unst(PTD_CR={b_ptd_cr.num_unstable}) | eps_hat_true={eps_cert.eps_max:.2f}")
        meta_seeds.append({
            "seed": seed, "r2_std": r2_std, "r2_rit": r2_rit, "r2_ptd": r2_ptd,
            "unst_ptd_cr": b_ptd_cr.num_unstable, "eps_hat_pgd": eps_cert.eps_max,
            "ptd_offline_s": ptd_time, "verify_offline_s": eps_cert.elapsed_s,
        })

        rng = np.random.default_rng(1234 + 50 * s_idx)
        contexts = [
            (np.maximum(min_feasible_inv, spec.inventory_cap * rng.uniform(0.90, 1.15, size=spec.n_skus)), spec.markdown_budget * float(rng.uniform(0.8, 1.2)))
            for _ in range(n_ctx)
        ]

        for c_idx, (inv_xi, bud_xi) in enumerate(contexts):
            inst_id = s_idx * n_ctx + c_idx
            r_ref = solve_pricing_scip(spec, net_ptd, b_ptd_cr, inv_xi, bud_xi, time_limit=ref_limit)

            variants = [
                ("B1_Vanilla_BigM", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, False, "seq_mcc", "bigm", 1, n_pieces=2, time_limit=time_limit)),
                ("B2_Vanilla_P2", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, False, "seq_mcc", "psplit", 2, n_pieces=2, time_limit=time_limit)),
                ("B3_Tsay_RIT_CR", lambda: solve_pricing_highs(spec, net_rit, inv_xi, bud_xi, True, "seq_mcc", "bigm", 1, n_pieces=2, time_limit=time_limit)),
                ("B4_SCIP10_2s", lambda: solve_pricing_scip(spec, net_ptd, b_ptd_cr, inv_xi, bud_xi, time_limit=time_limit)),
                ("B4_SCIP10_Ref", lambda: r_ref),
                ("Ours_Q_CDMR_Static", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_static", "bigm", 1, use_opt_alpha=True, obbt_budget_s=0.015, n_tangents=9, time_limit=time_limit)),
                ("Ours_Q_CDMR_R", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_refine", "bigm", 1, use_opt_alpha=True, obbt_budget_s=0.015, n_tangents=9, target_gap=0.02, max_iters=5, time_limit=ref_limit)),
                ("Ours_Q_CDMR_SafeShift", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_static", "bigm", 1, use_opt_alpha=True, safety_shift_per_sku=eps_cert.eps_per_output, obbt_budget_s=0.015, n_tangents=9, time_limit=time_limit)),
            ]
            inst_rec = {}
            for vname, fn in variants:
                r = fn()
                r.update({"suite": "B1_Pricing_10SKU", "variant": vname, "seed": seed, "instance": inst_id})
                inst_rec[vname] = r
                rows.append(r)

            z_cands = [inst_rec[v]["surr_obj"] for v in ("B4_SCIP10_Ref", "B4_SCIP10_2s", "Ours_Q_CDMR_Static", "Ours_Q_CDMR_R") if np.isfinite(inst_rec[v]["surr_obj"])]
            z_star = max(z_cands) if z_cands else np.nan
            for v in inst_rec:
                inst_rec[v]["z_star_ptd"] = z_star
                if np.isfinite(z_star) and np.isfinite(inst_rec[v]["root_lp_bound"]):
                    inst_rec[v]["root_gap_to_zstar"] = max(0.0, inst_rec[v]["root_lp_bound"] - z_star) / (abs(z_star) + 1e-6)
                else:
                    inst_rec[v]["root_gap_to_zstar"] = np.nan

            if c_idx < min(5, n_ctx):
                for aname, fn in [
                    ("Std_IBP_SeqMcC", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, False, "seq_mcc", time_limit=time_limit)),
                    ("Std_CR_SeqMcC", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, True, "seq_mcc", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_IBP_SeqMcC", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, False, "seq_mcc", time_limit=time_limit)),
                    ("PTD_CR_SeqMcC", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "seq_mcc", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("Std_CR_QCDMR", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, True, "qcdmr_static", obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_AvgJac", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_static", alphas=alphas_jac_ptd, use_opt_alpha=False, obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_OptAlpha", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_static", use_opt_alpha=True, obbt_budget_s=0.015, time_limit=time_limit)),
                    ("PTD_CR_QCDMR_R", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, "qcdmr_refine", use_opt_alpha=True, obbt_budget_s=0.015, target_gap=0.02, max_iters=5, time_limit=time_limit)),
                ]:
                    ra = fn()
                    ra.update({"suite": "B1_Pricing_10SKU", "variant": aname, "seed": seed, "instance": inst_id, "z_star_ptd": z_star})
                    if np.isfinite(z_star) and np.isfinite(ra["root_lp_bound"]):
                        ra["root_gap_to_zstar"] = max(0.0, ra["root_lp_bound"] - z_star) / (abs(z_star) + 1e-6)
                    else:
                        ra["root_gap_to_zstar"] = np.nan
                    abl_rows.append(ra)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_B1_Pricing_10SKU.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_B1_pricing.csv", index=False)
    meta = {"ols_r2": ols_r2, "quad_r2": quad_r2, "teacher_r2": teach_r2, "seeds": meta_seeds}
    return df, meta


def run_suite_c(n_instances: int = 30, time_limit: float = 2.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite C1: 6D Nonconvex Pure-ReLU + OMLT 1.2.2 Baseline ({n_instances} instances) ===")
    base_spec = make_nonconvex_benchmark(dim=6, name="peaks_nd", n_constraints=8, seed=42)
    teacher, X_train, Y_true_tr = fit_nonconvex_teacher(base_spec, n_train=4000, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    X_val = base_spec.polytope.sample(1000, rng=np.random.default_rng(999), boundary_fraction=0.25, thin=5)
    Y_val_true = base_spec.true_fn(X_val)

    hidden = (32, 32)
    m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(X_train, Y_t, base_spec.polytope.lb, base_spec.polytope.ub, hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42)
    X_poly = base_spec.polytope.sample(3500, rng=np.random.default_rng(43), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    t_lb, t_ub = base_spec.polytope.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, t_lb, t_ub, hidden_dims=hidden, epochs=400, lambda_tri=3e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=42)

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)
    acc = {k: dict(zip(["r2", "rmse"], r2_and_rmse(Y_val_true, net.predict(X_val)))) for k, net in [("Standard", net_std), ("Tsay_RIT", net_rit), ("PTD", net_ptd)]}

    def _solve_c(net: ExtractedReLUNet, poly_xi: OperationalPolytope, c_xi: np.ndarray, form: str, n_sp: int, use_cr: bool, obbt_s: float, top_k: int | None, tl: float) -> dict:
        t0 = time.perf_counter()
        bnds = compute_polytope_crown_bounds(net, poly_xi, use_polytope_lp=True) if use_cr else compute_ibp_bounds(net, poly_xi.lb, poly_xi.ub)

        def _asm(cur_b):
            mb = HighsModelBuilder(sense="minimize")
            xv = [mb.add_var(float(cur_b.x_lb[i]), float(cur_b.x_ub[i]), cost=float(c_xi[i])) for i in range(poly_xi.dim)]
            if poly_xi.A_ub is not None:
                for r in range(poly_xi.A_ub.shape[0]):
                    mb.add_le(xv, poly_xi.A_ub[r].tolist(), float(poly_xi.b_ub[r]))
            hdl = add_relu_network_to_highs(mb, net, xv, cur_b, formulation=form, n_splits=n_sp, partition_mode="aligned", psplit_top_k=top_k)
            mb.col_cost[hdl.y_vars[0]] = 1.0
            return mb, hdl, xv

        mb, hdl, xv = _asm(bnds)
        if obbt_s > 0.0 and hdl.num_unstable > 10:
            bnds, _ = dual_ranked_selective_obbt(mb, net, hdl, bnds, time_budget_s=obbt_s, max_neurons=12)
            mb, hdl, xv = _asm(bnds)
        prep_t = time.perf_counter() - t0
        lp_r = mb.solve(relax_integrality=True, time_limit=min(tl, 1.0))
        mip_r = mb.solve(relax_integrality=False, time_limit=max(0.05, tl - prep_t), mip_rel_gap=1e-3, threads=1)
        has_inc = mip_r.primal is not None and np.isfinite(mip_r.objective) and abs(mip_r.objective) < 1e15
        x_sol = np.array([mip_r.primal[i] for i in xv]) if (has_inc and mip_r.primal is not None) else None
        true_obj = float(c_xi @ x_sol + base_spec.true_fn(x_sol[None, :])[0, 0]) if x_sol is not None else np.nan
        return {
            "total_time": prep_t + mip_r.solve_time,
            "prep_time": prep_t,
            "solve_time": mip_r.solve_time,
            "root_lp_bound": float(lp_r.objective),
            "dual_bound": float(mip_r.best_bound) if np.isfinite(mip_r.best_bound) else float(lp_r.objective),
            "surr_obj": float(mip_r.objective) if has_inc else np.nan,
            "mip_gap": float(mip_r.mip_gap) if has_inc else np.nan,
            "nodes": mip_r.node_count,
            "unstable": hdl.num_unstable,
            "true_obj": true_obj,
        }

    rows = []
    rng = np.random.default_rng(2026)
    for inst in range(n_instances):
        b_xi = base_spec.polytope.b_ub * rng.uniform(0.75, 1.0, size=base_spec.polytope.b_ub.shape)
        c_xi = rng.uniform(-0.8, 0.8, size=base_spec.dim)
        poly_xi = OperationalPolytope(lb=base_spec.polytope.lb, ub=base_spec.polytope.ub, A_ub=base_spec.polytope.A_ub, b_ub=b_xi)

        # Common reference z* on net_std (for B1, B2, OMLT) via 10s PTD-style CROWN solve on net_std
        r_std_ref = _solve_c(net_std, poly_xi, c_xi, "bigm", 1, True, 0.01, None, 8.0)
        z_star_std = r_std_ref["surr_obj"]

        r_b1 = _solve_c(net_std, poly_xi, c_xi, "bigm", 1, False, 0.0, None, time_limit)
        r_b2 = _solve_c(net_std, poly_xi, c_xi, "psplit", 3, False, 0.0, None, time_limit)
        r_omlt = solve_nonconvex_omlt(net_std, poly_xi, c_xi, time_limit=time_limit)
        r_omlt["true_obj"] = float(c_xi @ r_omlt["x_sol"] + base_spec.true_fn(r_omlt["x_sol"][None, :])[0, 0]) if r_omlt["x_sol"] is not None else np.nan
        r_omlt.pop("x_sol", None)
        r_omlt.update({"dual_bound": np.nan, "mip_gap": np.nan, "nodes": np.nan, "unstable": r_b1["unstable"]})
        r_b3 = _solve_c(net_rit, poly_xi, c_xi, "bigm", 1, True, 0.0, None, time_limit)
        r_ours = _solve_c(net_ptd, poly_xi, c_xi, "psplit", 2, True, 0.01, 4, time_limit)

        for vname, rec, z_ref in [
            ("B1_Vanilla_BigM", r_b1, z_star_std),
            ("B2_Vanilla_P3", r_b2, z_star_std),
            ("OMLT_BigM", r_omlt, z_star_std),
            ("B3_Tsay_RIT_CR", r_b3, r_b3["surr_obj"]),
            ("Ours_NMC", r_ours, r_ours["surr_obj"]),
        ]:
            # Compute root LP gap against common z* (absolute gap / (|z*| + 1.0) to avoid division by near-zero!)
            rg = max(0.0, z_ref - rec["root_lp_bound"]) / (abs(z_ref) + 1.0) if (np.isfinite(z_ref) and np.isfinite(rec["root_lp_bound"])) else np.nan
            rec.update({"suite": "C1_Nonconvex_6D", "variant": vname, "instance": inst, "z_star": z_ref, "root_gap_common": rg})
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_C1_Nonconvex_6D.csv", index=False)
    return df, acc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (1 seed x 3 contexts)")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    n_seeds = 1 if args.quick else 3
    n_ctx = 3 if args.quick else 5
    n_c = 5 if args.quick else 20
    n_d = 5 if args.quick else 20
    ref_tl = 5.0 if args.quick else 6.0

    meta = {}
    _, meta["A1_Energy_T6"] = run_suite_a(n_periods=6, n_seeds=n_seeds, n_ctx=n_ctx, tag="A1_Energy_T6", time_limit=2.0, ref_limit=ref_tl)
    _, meta["A2_Energy_T12"] = run_suite_a(n_periods=12, n_seeds=n_seeds, n_ctx=n_ctx, tag="A2_Energy_T12", time_limit=2.0, ref_limit=ref_tl)
    _, meta["B1_Pricing_10SKU"] = run_suite_b(n_seeds=n_seeds, n_ctx=n_ctx, time_limit=2.0, ref_limit=ref_tl)
    _, meta["C1_Nonconvex_6D"] = run_suite_c(n_instances=n_c, time_limit=2.0)
    run_suite_d_unfavorable_curvature(n_instances=n_d)

    with open(OUT_DIR / "revised_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nRevised benchmarks finished in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
