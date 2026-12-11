"""Suite A Benchmark: Grid-Scale Microgrid & Battery Energy Dispatch MPC (15 Online Contexts).

Compares:
  - B1_Vanilla_BigM_SeqMcC : Standard distilled student + Big-M + Box IBP + Piecewise McCormick (n=2)
  - B3_Tsay_RIT_SeqMcC     : Tsay (2026) RIT student + Big-M + Box IBP + Piecewise McCormick (n=2)
  - B4_SCIP_MINLP_RIT      : Direct SCIP spatial-B&B MINLP on B3 RIT student
  - Ours_NMC_QuadCDMR      : PTD-v2 + Polytope-CROWN + Lifted Quadratic + Residual-CROWN (0 piecewise binaries!)
  - Ours_NMC_SCIP          : Direct SCIP spatial-B&B MINLP on PTD-v2 + Polytope-CROWN bounds
"""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyscipopt

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.distill.baselines import distill_standard, distill_tsay_rit
from nmc.distill.ptd import distill_ptd
from nmc.symbolic.convexify import add_lifted_quadratic_cdmr, add_piecewise_mccormick
from nmc.teachers.energy_mpc import EnergyMPCSpec, fit_energy_mpc_teacher, make_energy_mpc_instance
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.teachers.pricing import evaluate_teacher
from nmc.tighten.fast_bounds import (
    NetworkBounds,
    compute_ibp_bounds,
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
)
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt


def shifted_geomean(values: list[float], shift: float = 0.01) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0)) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - ss_res / (ss_tot + 1e-12), rmse


def estimate_own_cost_slopes(net: ExtractedReLUNet, X_sample: np.ndarray, n_units: int) -> np.ndarray:
    """Offline estimation of own-loading marginal cost slopes alpha_k = d(c_hat_k)/d(u_k)."""
    eps = 1e-3
    Y0 = net.predict(X_sample)
    alphas = np.zeros(n_units, dtype=np.float64)
    for k in range(n_units):
        Xp = X_sample.copy()
        Xp[:, k] += eps
        Yp = net.predict(Xp)
        alphas[k] = float(np.mean((Yp[:, k] - Y0[:, k]) / eps))
    return alphas


def solve_energy_mpc_highs(
    spec: EnergyMPCSpec,
    net: ExtractedReLUNet,
    load_profile: np.ndarray,
    soc_init: float,
    use_crown: bool,
    use_quad_cdmr: bool,
    alphas: np.ndarray | None = None,
    obbt_budget_s: float = 0.0,
    n_pieces: int = 2,
    time_limit: float = 3.0,
) -> dict:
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
        bounds, _ = dual_ranked_selective_obbt(b_tmp, net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=12)

    r_lb, r_ub = None, None
    if use_quad_cdmr:
        assert alphas is not None
        r_lb, r_ub = compute_residual_crown_bounds(
            net, poly, bounds, alphas, input_indices=list(range(K)), use_polytope_lp=True
        )

    builder = HighsModelBuilder(sense="minimize")
    u_vars_all: list[list[int]] = []
    s_vars: list[int] = [builder.add_var(soc_init, soc_init, name="s_0")]
    for t in range(1, T + 1):
        s_vars.append(builder.add_var(spec.soc_min, spec.soc_max, name=f"s_{t}"))

    total_unstable = 0
    for t in range(T):
        u_t = [builder.add_var(float(bounds.x_lb[k]), float(bounds.x_ub[k]), name=f"u_{t}_{k}") for k in range(K)]
        u_vars_all.append(u_t)

        # Discrete high-output staging binary z_{k,t} for half the units (adds realistic MILP switching)
        for k in range(K // 2):
            u_mid = 0.5 * (spec.u_min[k] + spec.u_max[k])
            z_kt = builder.add_var(binary=True, cost=float(spec.fixed_commit_cost[k]), name=f"z_{t}_{k}")
            # u_{k,t} <= u_mid + (u_max - u_mid) * z_{k,t}
            builder.add_le([u_t[k], z_kt], [1.0, -(float(spec.u_max[k]) - u_mid)], float(u_mid))

        # Battery SoC dynamics: s_{t+1} = gamma * s_t + sum_k u_{k,t} - load_t
        builder.add_eq(
            [s_vars[t + 1], s_vars[t]] + u_t,
            [1.0, -spec.soc_retention] + [-1.0] * K,
            -float(load_profile[t]),
            name=f"soc_dyn_{t}",
        )

        # Compile neural marginal cost network c_hat(u_t, s_t)
        handle_t = add_relu_network_to_highs(builder, net, u_t + [s_vars[t]], bounds, formulation="bigm", prefix=f"t{t}")
        total_unstable += handle_t.num_unstable

        # Bilinear dispatch cost: sum_k u_{k,t} * c_hat_{k,t}
        for k in range(K):
            if use_quad_cdmr:
                assert alphas is not None and r_lb is not None and r_ub is not None
                w_kt = add_lifted_quadratic_cdmr(
                    builder,
                    v_var=u_t[k], v_lb=float(bounds.x_lb[k]), v_ub=float(bounds.x_ub[k]),
                    y_var=handle_t.y_vars[k], y_lb=float(bounds.out_lb[k]), y_ub=float(bounds.out_ub[k]),
                    alpha=float(alphas[k]), r_lb=float(r_lb[k]), r_ub=float(r_ub[k]),
                    n_tangents=9, n_pieces_res=1, name=f"qcd_{t}_{k}",
                )
            else:
                w_kt = add_piecewise_mccormick(
                    builder, v_var=u_t[k], y_var=handle_t.y_vars[k],
                    v_lb=float(bounds.x_lb[k]), v_ub=float(bounds.x_ub[k]),
                    y_lb=float(bounds.out_lb[k]), y_ub=float(bounds.out_ub[k]),
                    n_pieces=n_pieces, name=f"pmcc_{t}_{k}",
                )
            builder.col_cost[w_kt] = 1.0

    # Ramp-rate constraints: -ramp_k <= u_{k,t+1} - u_{k,t} <= ramp_k
    for t in range(T - 1):
        for k in range(K):
            builder.add_le([u_vars_all[t + 1][k], u_vars_all[t][k]], [1.0, -1.0], float(spec.ramp_max[k]))
            builder.add_le([u_vars_all[t][k], u_vars_all[t + 1][k]], [1.0, -1.0], float(spec.ramp_max[k]))

    # Terminal SoC target: s_T >= 0.85 * soc_init (prevent battery depletion gaming)
    builder.add_ge([s_vars[T]], [1.0], 0.85 * soc_init)

    prep_time = time.perf_counter() - t0
    lp_res = builder.solve(relax_integrality=True, time_limit=time_limit)
    mip_res = builder.solve(relax_integrality=False, time_limit=time_limit, mip_rel_gap=0.005, threads=1)

    total_time = prep_time + mip_res.solve_time
    has_inc = np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
    root_gap = abs(mip_res.objective - lp_res.objective) / (abs(mip_res.objective) + 1e-6) if has_inc else np.nan

    true_cost = np.nan
    bilin_err_pct = np.nan
    if has_inc and mip_res.primal is not None:
        U_sol = np.array([[mip_res.primal[u_vars_all[t][k]] for k in range(K)] for t in range(T)])
        S_sol = np.array([mip_res.primal[s_vars[t]] for t in range(T)])
        X_sol = np.hstack([U_sol, S_sol[:, None]])
        C_true = spec.true_marginal_cost(X_sol)
        C_net = net.predict(X_sol)
        # Include exact fixed commitment cost for high-output mode
        fix_cost = 0.0
        for t in range(T):
            for k in range(K // 2):
                u_mid = 0.5 * (spec.u_min[k] + spec.u_max[k])
                if U_sol[t, k] > u_mid + 1e-5:
                    fix_cost += float(spec.fixed_commit_cost[k])
        net_cost = float(np.sum(U_sol * C_net)) + fix_cost
        true_cost = float(np.sum(U_sol * C_true)) + fix_cost
        bilin_err_pct = 100.0 * abs(mip_res.objective - net_cost) / (abs(net_cost) + 1e-6)

    return {
        "total_time": total_time,
        "prep_time": prep_time,
        "root_lp_gap": root_gap,
        "mip_gap": mip_res.mip_gap if has_inc else np.nan,
        "bilin_err_pct": bilin_err_pct,
        "nodes": mip_res.node_count,
        "unstable": total_unstable,
        "obj": mip_res.objective if has_inc else np.nan,
        "true_cost": true_cost,
        "solved_1s": total_time <= 1.0 and has_inc and mip_res.mip_gap <= 0.01,
    }


def solve_energy_mpc_scip(
    spec: EnergyMPCSpec,
    net: ExtractedReLUNet,
    bounds: NetworkBounds,
    load_profile: np.ndarray,
    soc_init: float,
    time_limit: float = 3.0,
) -> dict:
    """Direct SCIP spatial-B&B MINLP on bilinear energy dispatch MPC."""
    t0 = time.perf_counter()
    K, T = spec.n_units, spec.n_periods
    m = pyscipopt.Model("energy_mpc_scip")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 0.005)

    u_vars = [[m.addVar(f"u_{t}_{k}", lb=float(bounds.x_lb[k]), ub=float(bounds.x_ub[k])) for k in range(K)] for t in range(T)]
    s_vars = [m.addVar("s_0", lb=soc_init, ub=soc_init)] + [m.addVar(f"s_{t}", lb=spec.soc_min, ub=spec.soc_max) for t in range(1, T + 1)]
    cost_terms = []
    total_unstable = 0

    for t in range(T):
        for k in range(K // 2):
            u_mid = 0.5 * (spec.u_min[k] + spec.u_max[k])
            z_kt = m.addVar(f"z_{t}_{k}", vtype="B")
            m.addCons(u_vars[t][k] <= u_mid + (float(spec.u_max[k]) - u_mid) * z_kt)
            cost_terms.append(float(spec.fixed_commit_cost[k]) * z_kt)

        m.addCons(s_vars[t + 1] == spec.soc_retention * s_vars[t] + pyscipopt.quicksum(u_vars[t]) - float(load_profile[t]))

        prev = u_vars[t] + [s_vars[t]]
        for ell in range(net.num_hidden_layers):
            W, b = net.weights[ell], net.biases[ell]
            p_lb, p_ub = bounds.pre_lb[ell], bounds.pre_ub[ell]
            layer_h = []
            for j in range(W.shape[0]):
                L_j, U_j = float(p_lb[j]), float(p_ub[j])
                aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b[j])
                if U_j <= 1e-9:
                    hv = m.addVar(lb=0.0, ub=0.0)
                elif L_j >= -1e-9:
                    hv = m.addVar(lb=max(0.0, L_j), ub=U_j)
                    m.addCons(hv == aff)
                else:
                    total_unstable += 1
                    hv = m.addVar(lb=0.0, ub=U_j)
                    sig = m.addVar(vtype="B")
                    m.addCons(hv >= aff)
                    m.addCons(hv <= U_j * sig)
                    m.addCons(hv <= aff - L_j * (1.0 - sig))
                layer_h.append(hv)
            prev = layer_h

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

    epi = m.addVar("epi", lb=-1e9, ub=1e9)
    m.addCons(epi >= pyscipopt.quicksum(cost_terms))
    m.setObjective(epi, "minimize")
    m.optimize()

    elapsed = time.perf_counter() - t0
    has_sol = m.getNSols() > 0
    obj = float(m.getObjVal()) if has_sol else np.nan
    gap = float(m.getGap()) if has_sol else np.nan
    true_cost = np.nan
    if has_sol:
        U_sol = np.array([[m.getVal(u_vars[t][k]) for k in range(K)] for t in range(T)])
        S_sol = np.array([m.getVal(s_vars[t]) for t in range(T)])
        X_sol = np.hstack([U_sol, S_sol[:, None]])
        C_true = spec.true_marginal_cost(X_sol)
        fix_cost = sum(
            float(spec.fixed_commit_cost[k])
            for t in range(T) for k in range(K // 2)
            if U_sol[t, k] > 0.5 * (spec.u_min[k] + spec.u_max[k]) + 1e-5
        )
        true_cost = float(np.sum(U_sol * C_true)) + fix_cost

    return {
        "total_time": elapsed,
        "prep_time": 0.0,
        "root_lp_gap": np.nan,
        "mip_gap": gap,
        "bilin_err_pct": 0.0 if has_sol else np.nan,
        "nodes": m.getNNodes(),
        "unstable": total_unstable,
        "obj": obj,
        "true_cost": true_cost,
        "solved_1s": elapsed <= 1.0 and has_sol and gap <= 0.01,
    }


def main() -> None:
    print("=== Suite A: Grid-Scale Microgrid & Battery Energy Dispatch MPC (6 Units, 6 Periods) ===")
    spec = make_energy_mpc_instance(n_units=6, n_periods=6, seed=42)
    teacher, X_train, _ = fit_energy_mpc_teacher(spec, n_train=4000, epochs=300, seed=42)
    Y_teacher = evaluate_teacher(teacher, X_train)

    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(888), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (20, 20)
    m_std, s_std = distill_standard(X_train, Y_teacher, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(
        X_train, Y_teacher, poly.lb, poly.ub,
        hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42
    )
    X_poly = poly.sample(3500, rng=np.random.default_rng(45), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    p_lb, p_ub = poly.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(
        X_poly, Y_poly, p_lb, p_ub,
        hidden_dims=hidden, n_splits=2, epochs=400,
        lambda_tri=4e-3, lambda_palign=3e-4, lambda_l1=1.5e-4, seed=42
    )

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    for label, net in [("Standard (B1)", net_std), ("Tsay RIT (B3)", net_rit), ("PTD-v2 (Ours)", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        b_cr = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)
        print(f"  {label:16s} | Holdout R2 = {r2:.5f} | RMSE = {rmse:.5f} | Unstable/period(CROWN) = {b_cr.num_unstable}")

    alphas_ptd = estimate_own_cost_slopes(net_ptd, X_val[:500], spec.n_units)
    bounds_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
    bounds_rit_ibp = compute_ibp_bounds(net_rit, poly.lb, poly.ub)
    r_lb, r_ub = compute_residual_crown_bounds(
        net_ptd, poly, bounds_ptd_cr, alphas_ptd, input_indices=list(range(spec.n_units)), use_polytope_lp=True
    )
    print(f"  Mean cost box width: {np.mean(bounds_ptd_cr.out_ub - bounds_ptd_cr.out_lb):.2f} -> Mean residual box width: {np.mean(r_ub - r_lb):.2f} ({np.mean(bounds_ptd_cr.out_ub - bounds_ptd_cr.out_lb)/np.mean(r_ub - r_lb):.2f}x tighter!)")

    rng = np.random.default_rng(2026)
    n_instances = 15
    contexts = [
        (
            spec.base_load * rng.uniform(0.90, 1.10, size=spec.n_periods),
            float(rng.uniform(28.0, 42.0)),
        )
        for _ in range(n_instances)
    ]

    rows = []
    for inst, (load_xi, soc0_xi) in enumerate(contexts):
        r1 = solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, use_crown=False, use_quad_cdmr=False, n_pieces=2, time_limit=3.0)
        r1.update({"variant": "B1_Vanilla_BigM_SeqMcC", "instance": inst})
        rows.append(r1)

        r3 = solve_energy_mpc_highs(spec, net_rit, load_xi, soc0_xi, use_crown=False, use_quad_cdmr=False, n_pieces=2, time_limit=3.0)
        r3.update({"variant": "B3_Tsay_RIT_SeqMcC", "instance": inst})
        rows.append(r3)

        r4 = solve_energy_mpc_scip(spec, net_rit, bounds_rit_ibp, load_xi, soc0_xi, time_limit=3.0)
        r4.update({"variant": "B4_SCIP_MINLP_RIT", "instance": inst})
        rows.append(r4)

        r_ours = solve_energy_mpc_highs(
            spec, net_ptd, load_xi, soc0_xi, use_crown=True, use_quad_cdmr=True,
            alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=3.0
        )
        r_ours.update({"variant": "Ours_NMC_QuadCDMR", "instance": inst})
        rows.append(r_ours)

        r_scip = solve_energy_mpc_scip(spec, net_ptd, bounds_ptd_cr, load_xi, soc0_xi, time_limit=3.0)
        r_scip.update({"variant": "Ours_NMC_SCIP", "instance": inst})
        rows.append(r_scip)

    df = pd.DataFrame(rows)
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "suite_a_energy_mpc.csv", index=False)

    print("\n--- Summary: Suite A Grid-Scale Energy Dispatch MPC (15 instances, Lower TrueCost is Better) ---")
    sum_rows = []
    for vname, grp in df.groupby("variant", sort=False):
        s_geo = shifted_geomean(grp["total_time"].tolist(), shift=0.01)
        sum_rows.append(
            {
                "Variant": vname,
                "ShiftedGeoTime(s)": round(s_geo, 4),
                "MedianTime(s)": round(float(grp["total_time"].median()), 4),
                "Solved<=1s(%)": round(100.0 * float(grp["solved_1s"].mean()), 1),
                "RootLPGap(%)": round(100.0 * float(grp["root_lp_gap"].mean()), 2),
                "MIPGap(%)": round(100.0 * float(grp["mip_gap"].mean()), 2),
                "BilinErr(%)": round(float(grp["bilin_err_pct"].mean()), 2),
                "TrueCost($)": round(float(grp["true_cost"].mean()), 1),
                "Unstable": round(float(grp["unstable"].mean()), 1),
            }
        )
    sum_df = pd.DataFrame(sum_rows)
    print(sum_df.to_string(index=False))

    times = {r["Variant"]: r["ShiftedGeoTime(s)"] for r in sum_rows}
    for ours_key in ["Ours_NMC_QuadCDMR", "Ours_NMC_SCIP"]:
        ot = times[ours_key]
        print(f"\n  Speedups of {ours_key} (shifted geo-mean time = {ot:.4f}s):")
        for k, t in times.items():
            if k != ours_key:
                print(f"    vs {k:24s}: {t / max(ot, 1e-6):.2f}x")


if __name__ == "__main__":
    main()
