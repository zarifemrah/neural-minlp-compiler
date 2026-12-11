"""Week 2 Targeted Verification: Lifted Own-Variable Quadratic + Residual-CROWN CD-MR on 10-SKU Pricing.

Compares on 15 random context instances (10 SKUs, 4 Periods, Continuous Bilinear p * d(p)):
  - B1_Vanilla_BigM_SeqMcC : Standard distilled student + Big-M + Box IBP + Piecewise McCormick (n=2)
  - B3_Tsay_RIT_SeqMcC     : Tsay (2026) RIT student + Big-M + Box IBP + Piecewise McCormick (n=2)
  - B4_SCIP_MINLP_RIT      : Direct SCIP spatial-B&B MINLP on B3 RIT student
  - Ours_NMC_QuadCDMR      : PTD-v2 (R^2 >= 0.995) + Polytope-CROWN + Lifted Quadratic + Residual-CROWN (0 piecewise binaries!)
  - Ours_NMC_SCIP          : Direct SCIP spatial-B&B MINLP on PTD-v2 + Polytope-CROWN bounds
"""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyscipopt

from nmc.compile.nlp_baseline import solve_pricing_scip_minlp
from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.distill.baselines import distill_standard, distill_tsay_rit
from nmc.distill.ptd import distill_ptd
from nmc.symbolic.convexify import add_lifted_quadratic_cdmr, add_piecewise_mccormick
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.teachers.pricing import PricingProblemSpec, evaluate_teacher, fit_pricing_teacher, make_pricing_instance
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


def estimate_own_slopes(net: ExtractedReLUNet, X_sample: np.ndarray) -> np.ndarray:
    """Offline estimation of average own-price slope alpha_i = d(hat_d_i)/d(p_i) via finite differences."""
    N = net.in_dim
    eps = 1e-3
    Y0 = net.predict(X_sample)
    alphas = np.zeros(N, dtype=np.float64)
    for i in range(N):
        Xp = X_sample.copy()
        Xp[:, i] += eps
        Yp = net.predict(Xp)
        alphas[i] = float(np.mean((Yp[:, i] - Y0[:, i]) / eps))
    return alphas


def solve_pricing_highs(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    use_crown: bool,
    use_quad_cdmr: bool,
    alphas: np.ndarray | None = None,
    obbt_budget_s: float = 0.0,
    n_pieces: int = 2,
    time_limit: float = 3.0,
) -> dict:
    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    period_poly = spec.period_polytope()
    bounds = compute_polytope_crown_bounds(net, period_poly, use_polytope_lp=True) if use_crown else compute_ibp_bounds(net, spec.p_min, spec.p_max)

    if obbt_budget_s > 0.0 and bounds.num_unstable > 6:
        b_tmp = HighsModelBuilder(sense="maximize")
        p_tmp = [b_tmp.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(N)]
        if period_poly.A_ub is not None:
            for r in range(period_poly.A_ub.shape[0]):
                b_tmp.add_le(p_tmp, period_poly.A_ub[r].tolist(), float(period_poly.b_ub[r]))
        h_tmp = add_relu_network_to_highs(b_tmp, net, p_tmp, bounds, formulation="bigm")
        mid_p = 0.5 * (spec.p_min + spec.p_max)
        for i in range(N):
            b_tmp.col_cost[h_tmp.y_vars[i]] = float(mid_p[i])
        bounds, _ = dual_ranked_selective_obbt(b_tmp, net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=12)

    r_lb, r_ub = None, None
    if use_quad_cdmr:
        assert alphas is not None
        r_lb, r_ub = compute_residual_crown_bounds(
            net, period_poly, bounds, alphas, input_indices=list(range(N)), use_polytope_lp=True
        )

    builder = HighsModelBuilder(sense="maximize")
    p_vars_all: list[list[int]] = []
    d_vars_all: list[list[int]] = []
    total_unstable = 0

    for t in range(T):
        p_t = [builder.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i]), name=f"p_{t}_{i}") for i in range(N)]
        p_vars_all.append(p_t)
        handle_t = add_relu_network_to_highs(builder, net, p_t, bounds, formulation="bigm", prefix=f"t{t}")
        total_unstable += handle_t.num_unstable
        d_vars_all.append(handle_t.y_vars)

        for i in range(N):
            if use_quad_cdmr:
                assert alphas is not None and r_lb is not None and r_ub is not None
                w_it = add_lifted_quadratic_cdmr(
                    builder,
                    v_var=p_t[i], v_lb=float(bounds.x_lb[i]), v_ub=float(bounds.x_ub[i]),
                    y_var=handle_t.y_vars[i], y_lb=float(bounds.out_lb[i]), y_ub=float(bounds.out_ub[i]),
                    alpha=float(alphas[i]), r_lb=float(r_lb[i]), r_ub=float(r_ub[i]),
                    n_tangents=9, n_pieces_res=1, name=f"qcd_{t}_{i}",
                )
            else:
                w_it = add_piecewise_mccormick(
                    builder, v_var=p_t[i], y_var=handle_t.y_vars[i],
                    v_lb=float(bounds.x_lb[i]), v_ub=float(bounds.x_ub[i]),
                    y_lb=float(bounds.out_lb[i]), y_ub=float(bounds.out_ub[i]),
                    n_pieces=n_pieces, name=f"pmcc_{t}_{i}",
                )
            builder.col_cost[w_it] = 1.0

    for t in range(T - 1):
        for i in range(N):
            builder.add_le([p_vars_all[t + 1][i], p_vars_all[t][i]], [1.0, -1.0], 0.0)
    all_p = [p_vars_all[t][i] for t in range(T) for i in range(N)]
    builder.add_le(all_p, [-1.0] * (N * T), float(markdown_budget - T * np.sum(spec.p_max)))
    for i in range(N):
        builder.add_le([d_vars_all[t][i] for t in range(T)], [1.0] * T, float(inventory_cap[i]))

    prep_time = time.perf_counter() - t0
    lp_res = builder.solve(relax_integrality=True, time_limit=time_limit)
    mip_res = builder.solve(relax_integrality=False, time_limit=time_limit, mip_rel_gap=0.005, threads=1)

    total_time = prep_time + mip_res.solve_time
    has_inc = np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
    root_gap = abs(lp_res.objective - mip_res.objective) / (abs(mip_res.objective) + 1e-6) if has_inc else np.nan
    true_rev = np.nan
    bilin_err_pct = np.nan
    if has_inc and mip_res.primal is not None:
        P_sol = np.array([[mip_res.primal[p_vars_all[t][i]] for i in range(N)] for t in range(T)])
        D_net = net.predict(P_sol)
        net_rev = float(np.sum(P_sol * D_net))
        bilin_err_pct = 100.0 * abs(mip_res.objective - net_rev) / (abs(net_rev) + 1e-6)
        true_rev = float(np.sum(P_sol * spec.true_demand(P_sol)))

    return {
        "total_time": total_time,
        "prep_time": prep_time,
        "root_lp_gap": root_gap,
        "mip_gap": mip_res.mip_gap if has_inc else np.nan,
        "bilin_err_pct": bilin_err_pct,
        "nodes": mip_res.node_count,
        "unstable": total_unstable,
        "obj": mip_res.objective if has_inc else np.nan,
        "true_rev": true_rev,
        "solved_1s": total_time <= 1.0 and has_inc and mip_res.mip_gap <= 0.01,
    }


def solve_pricing_scip_with_bounds(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    bounds: NetworkBounds,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    time_limit: float = 3.0,
) -> dict:
    """SCIP spatial-B&B MINLP using our tight Polytope-CROWN bounds."""
    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    m = pyscipopt.Model("nmc_scip")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 0.005)

    p_vars = [[m.addVar(f"p_{t}_{i}", lb=float(bounds.x_lb[i]), ub=float(bounds.x_ub[i])) for i in range(N)] for t in range(T)]
    d_vars = []
    rev_terms = []
    total_unstable = 0

    for t in range(T):
        prev = p_vars[t]
        for ell in range(net.num_hidden_layers):
            W = net.weights[ell]
            b = net.biases[ell]
            p_lb = bounds.pre_lb[ell]
            p_ub = bounds.pre_ub[ell]
            layer_h = []
            for j in range(W.shape[0]):
                L_j, U_j = float(p_lb[j]), float(p_ub[j])
                aff = pyscipopt.quicksum(float(W[j, k]) * prev[k] for k in range(W.shape[1])) + float(b[j])
                if U_j <= 1e-9:
                    h_v = m.addVar(lb=0.0, ub=0.0)
                elif L_j >= -1e-9:
                    h_v = m.addVar(lb=max(0.0, L_j), ub=U_j)
                    m.addCons(h_v == aff)
                else:
                    total_unstable += 1
                    h_v = m.addVar(lb=0.0, ub=U_j)
                    sig = m.addVar(vtype="B")
                    m.addCons(h_v >= aff)
                    m.addCons(h_v <= U_j * sig)
                    m.addCons(h_v <= aff - L_j * (1.0 - sig))
                layer_h.append(h_v)
            prev = layer_h

        d_t = []
        W_last = net.weights[-1]
        b_last = net.biases[-1]
        for i in range(N):
            d_i = m.addVar(f"d_{t}_{i}", lb=float(bounds.out_lb[i]), ub=float(bounds.out_ub[i]))
            m.addCons(d_i == pyscipopt.quicksum(float(W_last[i, k]) * prev[k] for k in range(W_last.shape[1])) + float(b_last[i]))
            d_t.append(d_i)
            rev_terms.append(p_vars[t][i] * d_i)
        d_vars.append(d_t)

    for t in range(T - 1):
        for i in range(N):
            m.addCons(p_vars[t + 1][i] <= p_vars[t][i])
    m.addCons(pyscipopt.quicksum(float(spec.p_max[i]) - p_vars[t][i] for t in range(T) for i in range(N)) <= float(markdown_budget))
    for i in range(N):
        m.addCons(pyscipopt.quicksum(d_vars[t][i] for t in range(T)) <= float(inventory_cap[i]))

    w_tot = m.addVar("w_tot", lb=-1e9, ub=1e9)
    m.addCons(w_tot <= pyscipopt.quicksum(rev_terms))
    m.setObjective(w_tot, "maximize")
    m.optimize()

    elapsed = time.perf_counter() - t0
    has_sol = m.getNSols() > 0
    obj = float(m.getObjVal()) if has_sol else np.nan
    gap = float(m.getGap()) if has_sol else np.nan
    true_rev = np.nan
    if has_sol:
        P_sol = np.array([[m.getVal(p_vars[t][i]) for i in range(N)] for t in range(T)])
        true_rev = float(np.sum(P_sol * spec.true_demand(P_sol)))

    return {
        "total_time": elapsed,
        "prep_time": 0.0,
        "root_lp_gap": np.nan,
        "mip_gap": gap,
        "bilin_err_pct": 0.0 if has_sol else np.nan,
        "nodes": m.getNNodes(),
        "unstable": total_unstable,
        "obj": obj,
        "true_rev": true_rev,
        "solved_1s": elapsed <= 1.0 and has_sol and gap <= 0.01,
    }


def main() -> None:
    print("=== Week 2 GO-Gate Verification: 10-SKU, 4-Period Continuous Bilinear Pricing ===")
    spec = make_pricing_instance(n_skus=10, n_periods=4, seed=42, n_rungs=5)
    teacher_p, X_p, _ = fit_pricing_teacher(spec, n_train=4000, epochs=300, seed=42)
    Y_p_t = evaluate_teacher(teacher_p, X_p)

    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(777), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher_p, X_val)

    hidden_p = (20, 20)
    m_std, s_std = distill_standard(X_p, Y_p_t, hidden_dims=hidden_p, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(
        X_p, Y_p_t, spec.p_min, spec.p_max,
        hidden_dims=hidden_p, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42
    )
    X_poly = poly.sample(3500, rng=np.random.default_rng(44), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher_p, X_poly)
    p_lb, p_ub = poly.tight_box_bounds()
    # Balanced PTD-v2 targeting R^2 >= 0.995 with <= 8 unstable neurons/period
    m_ptd, s_ptd = distill_ptd(
        X_poly, Y_poly, p_lb, p_ub,
        hidden_dims=hidden_p, n_splits=2, epochs=400,
        lambda_tri=4e-3, lambda_palign=3e-4, lambda_l1=1.5e-4, seed=42
    )

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    for label, net in [("Standard (B1)", net_std), ("Tsay RIT (B3)", net_rit), ("PTD-v2 (Ours)", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        b_cr = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)
        print(f"  {label:16s} | Holdout R2 = {r2:.5f} | RMSE = {rmse:.5f} | Unstable/period(CROWN) = {b_cr.num_unstable}")

    alphas_ptd = estimate_own_slopes(net_ptd, X_val[:500])
    bounds_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
    r_lb, r_ub = compute_residual_crown_bounds(net_ptd, poly, bounds_ptd_cr, alphas_ptd, use_polytope_lp=True)
    print(f"  Mean demand box width: {np.mean(bounds_ptd_cr.out_ub - bounds_ptd_cr.out_lb):.2f} -> Mean residual box width: {np.mean(r_ub - r_lb):.2f} ({np.mean(bounds_ptd_cr.out_ub - bounds_ptd_cr.out_lb)/np.mean(r_ub - r_lb):.2f}x tighter!)")

    d_at_max = spec.true_demand(spec.p_max)
    min_feasible_inv = 1.2 * spec.n_periods * d_at_max
    rng = np.random.default_rng(1234)
    n_instances = 15
    contexts = [
        (
            np.maximum(min_feasible_inv, spec.inventory_cap * rng.uniform(0.9, 1.15, size=spec.n_skus)),
            spec.markdown_budget * float(rng.uniform(0.8, 1.2)),
        )
        for _ in range(n_instances)
    ]

    rows = []
    for inst, (inv_xi, bud_xi) in enumerate(contexts):
        r1 = solve_pricing_highs(spec, net_std, inv_xi, bud_xi, use_crown=False, use_quad_cdmr=False, n_pieces=2, time_limit=3.0)
        r1.update({"variant": "B1_Vanilla_BigM_SeqMcC", "instance": inst})
        rows.append(r1)

        r3 = solve_pricing_highs(spec, net_rit, inv_xi, bud_xi, use_crown=False, use_quad_cdmr=False, n_pieces=2, time_limit=3.0)
        r3.update({"variant": "B3_Tsay_RIT_SeqMcC", "instance": inst})
        rows.append(r3)

        r4 = solve_pricing_scip_minlp(spec, net_rit, inv_xi, bud_xi, time_limit=3.0)
        r4.update({"variant": "B4_SCIP_MINLP_RIT", "instance": inst, "prep_time": 0.0, "root_lp_gap": np.nan, "bilin_err_pct": 0.0, "nodes": np.nan, "unstable": np.nan})
        rows.append(r4)

        r_ours = solve_pricing_highs(
            spec, net_ptd, inv_xi, bud_xi, use_crown=True, use_quad_cdmr=True,
            alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=3.0
        )
        r_ours.update({"variant": "Ours_NMC_QuadCDMR", "instance": inst})
        rows.append(r_ours)

        r_scip = solve_pricing_scip_with_bounds(spec, net_ptd, bounds_ptd_cr, inv_xi, bud_xi, time_limit=3.0)
        r_scip.update({"variant": "Ours_NMC_SCIP", "instance": inst})
        rows.append(r_scip)

    df = pd.DataFrame(rows)
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "spike_week2_quad_pricing.csv", index=False)

    print("\n--- Summary: 10-SKU, 4-Period Continuous Bilinear Pricing (15 instances) ---")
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
                "TrueRev": round(float(grp["true_rev"].mean()), 1),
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
