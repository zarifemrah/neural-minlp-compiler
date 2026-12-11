"""Week 1 Decisive Kill-or-Proceed Feasibility Spike (Section 8 of RESEARCH_PLAN.md).

Evaluates:
  - Test Problem 1A: 10-SKU, 4-Period Coupled Nonlinear Pricing (Discrete Price Ladder + Glover Exact MILP)
  - Test Problem 1B: 10-SKU, 4-Period Coupled Nonlinear Pricing (Continuous Bilinear p * d(p): Seq McCormick vs CD-MR)
  - Test Problem 2:  6D Nonconvex Surrogate Benchmark + Operational Polytope (Direct B1/B2/B3 vs Ours)

Compares four variants on Apple M6 HiGHS:
  - B1: Vanilla distilled student + Big-M + Box IBP (FBBT)
  - B2: Vanilla distilled student + P-split (P=3, sequential) + Box IBP (FBBT)
  - B3: Tsay (2026) RIT student + Big-M + Box IBP (FBBT)
  - Ours (NMC): PTD student (polytope + P-aligned) + P-split (P=3, aligned) + Polytope-CROWN + 20ms Selective OBBT (+ CD-MR)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.distill.baselines import distill_standard, distill_tsay_rit
from nmc.distill.ptd import distill_ptd
from nmc.polytope import OperationalPolytope
from nmc.symbolic.convexify import (
    add_cd_mr_coupling,
    add_glover_discrete_coupling,
    add_piecewise_mccormick,
)
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.teachers.nonconvex import fit_nonconvex_teacher, make_nonconvex_benchmark
from nmc.teachers.pricing import PricingProblemSpec, evaluate_teacher, fit_pricing_teacher, make_pricing_instance
from nmc.tighten.fast_bounds import compute_ibp_bounds, compute_polytope_crown_bounds
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt


def shifted_geomean(values: list[float], shift: float = 0.01) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr + shift))) - shift)


def r2_and_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0)) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    return r2, rmse


# ---------------------------------------------------------------------------
# Test Problem 2: 6D Nonconvex Surrogate + Operational Polytope
# ---------------------------------------------------------------------------
def build_nonconvex_milp(
    net: ExtractedReLUNet,
    poly: OperationalPolytope,
    c_linear: np.ndarray,
    formulation: str,
    n_splits: int,
    partition_mode: str,
    use_crown: bool,
    obbt_budget_s: float,
    psplit_top_k: int | None = None,
    time_limit: float = 3.0,
) -> dict:
    t_online_start = time.perf_counter()

    if use_crown:
        bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)
    else:
        bounds = compute_ibp_bounds(net, poly.lb, poly.ub)

    def _assemble(cur_bounds):
        b = HighsModelBuilder(sense="minimize")
        x_vars = [b.add_var(float(cur_bounds.x_lb[i]), float(cur_bounds.x_ub[i]), cost=float(c_linear[i])) for i in range(poly.dim)]
        if poly.A_ub is not None and poly.b_ub is not None:
            for r in range(poly.A_ub.shape[0]):
                b.add_le(x_vars, poly.A_ub[r].tolist(), float(poly.b_ub[r]))
        handle = add_relu_network_to_highs(
            b, net, x_vars, cur_bounds, formulation=formulation, n_splits=n_splits,
            partition_mode=partition_mode, psplit_top_k=psplit_top_k
        )
        b.col_cost[handle.y_vars[0]] = 1.0
        return b, handle

    builder, handle = _assemble(bounds)

    obbt_time = 0.0
    if obbt_budget_s > 0.0 and handle.num_unstable > 12:
        bounds, obbt_stats = dual_ranked_selective_obbt(
            builder, net, handle, bounds, time_budget_s=obbt_budget_s, max_neurons=16
        )
        obbt_time = obbt_stats.elapsed_s
        builder, handle = _assemble(bounds)

    prep_time = time.perf_counter() - t_online_start

    lp_res = builder.solve(relax_integrality=True, time_limit=time_limit)
    mip_res = builder.solve(relax_integrality=False, time_limit=time_limit, mip_rel_gap=1e-3, threads=1)

    total_online_time = prep_time + mip_res.solve_time
    # Use best_bound if mip timed out without incumbent, else objective
    ref_obj = mip_res.objective if np.isfinite(mip_res.objective) else mip_res.best_bound
    root_gap = abs(ref_obj - lp_res.objective) / (abs(ref_obj) + 1e-6)

    return {
        "total_time": total_online_time,
        "prep_time": prep_time,
        "obbt_time": obbt_time,
        "solve_time": mip_res.solve_time,
        "root_lp_gap": root_gap,
        "mip_gap": mip_res.mip_gap,
        "nodes": mip_res.node_count,
        "unstable": handle.num_unstable,
        "obj": mip_res.objective,
        "lp_obj": lp_res.objective,
        "solved_1s": total_online_time <= 1.0 and mip_res.mip_gap <= 0.01,
    }


def run_nonconvex_spike(n_instances: int = 10) -> pd.DataFrame:
    print("\n=== Test Problem 2: 6D Nonconvex Surrogate Benchmark + Operational Polytope ===")
    base_spec = make_nonconvex_benchmark(dim=6, name="peaks_nd", n_constraints=8, seed=42)
    teacher, X_train, Y_true = fit_nonconvex_teacher(base_spec, n_train=4000, epochs=300, seed=42)
    Y_teacher = evaluate_teacher(teacher, X_train)

    rng_val = np.random.default_rng(999)
    X_val = base_spec.polytope.sample(1000, rng=rng_val, boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (32, 32)
    print("Distilling students (Standard, Tsay RIT, PTD)...")
    m_std, s_std = distill_standard(X_train, Y_teacher, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(
        X_train, Y_teacher, base_spec.polytope.lb, base_spec.polytope.ub,
        hidden_dims=hidden, epochs=350, lambda_tri=2.5e-3, lambda_l1=5e-5, seed=42
    )
    X_poly = base_spec.polytope.sample(3500, rng=np.random.default_rng(43), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    tight_lb, tight_ub = base_spec.polytope.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(
        X_poly, Y_poly, tight_lb, tight_ub,
        hidden_dims=hidden, n_splits=2, epochs=350,
        lambda_tri=3.5e-3, lambda_palign=8e-4, lambda_stab=2e-3, seed=42
    )

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    for label, net in [("Standard (B1/B2)", net_std), ("Tsay RIT (B3)", net_rit), ("PTD (Ours)", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        print(f"  {label:18s} | Holdout R2 = {r2:.5f} | RMSE = {rmse:.5f}")

    variants = [
        ("B1_Vanilla_BigM", net_std, "bigm", 1, "sequential", False, 0.0, None),
        ("B2_Vanilla_P3", net_std, "psplit", 3, "sequential", False, 0.0, None),
        ("B3_Tsay_RIT", net_rit, "bigm", 1, "sequential", False, 0.0, None),
        ("Ours_NMC", net_ptd, "psplit", 2, "aligned", True, 0.015, 8),
    ]

    rows = []
    rng = np.random.default_rng(2026)
    for inst in range(n_instances):
        b_xi = base_spec.polytope.b_ub * rng.uniform(0.75, 1.0, size=base_spec.polytope.b_ub.shape)
        c_xi = rng.uniform(-0.8, 0.8, size=base_spec.dim)
        poly_xi = OperationalPolytope(
            lb=base_spec.polytope.lb, ub=base_spec.polytope.ub, A_ub=base_spec.polytope.A_ub, b_ub=b_xi
        )
        for vname, net, form, n_sp, p_mode, use_cr, obbt_s, top_k in variants:
            res = build_nonconvex_milp(
                net, poly_xi, c_xi, form, n_sp, p_mode, use_cr, obbt_s, psplit_top_k=top_k, time_limit=3.0
            )
            res["variant"] = vname
            res["instance"] = inst
            rows.append(res)

    df = pd.DataFrame(rows)
    _print_summary("6D Nonconvex Benchmark", df)
    return df


# ---------------------------------------------------------------------------
# Test Problem 1: 10-SKU, 4-Period Coupled Nonlinear Markdown Pricing
# ---------------------------------------------------------------------------
def build_pricing_milp(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    mode: str,               # "discrete_glover" or "continuous_bilinear"
    formulation: str,
    n_splits: int,
    partition_mode: str,
    use_crown: bool,
    use_cdmr: bool,
    obbt_budget_s: float,
    psplit_top_k: int | None = None,
    n_pieces: int = 2,
    time_limit: float = 3.0,
) -> dict:
    t_online_start = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    period_poly = spec.period_polytope()

    if use_crown:
        bounds = compute_polytope_crown_bounds(net, period_poly, use_polytope_lp=True)
    else:
        bounds = compute_ibp_bounds(net, spec.p_min, spec.p_max)

    obbt_time = 0.0
    if obbt_budget_s > 0.0 and bounds.num_unstable > 10:
        b_tmp = HighsModelBuilder(sense="maximize")
        p_tmp = [b_tmp.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(N)]
        if period_poly.A_ub is not None:
            for r in range(period_poly.A_ub.shape[0]):
                b_tmp.add_le(p_tmp, period_poly.A_ub[r].tolist(), float(period_poly.b_ub[r]))
        h_tmp = add_relu_network_to_highs(
            b_tmp, net, p_tmp, bounds, formulation=formulation, n_splits=n_splits,
            partition_mode=partition_mode, psplit_top_k=psplit_top_k
        )
        mid_p = 0.5 * (spec.p_min + spec.p_max)
        for i in range(N):
            b_tmp.col_cost[h_tmp.y_vars[i]] = float(mid_p[i])
        bounds, obbt_stats = dual_ranked_selective_obbt(
            b_tmp, net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=16
        )
        obbt_time = obbt_stats.elapsed_s

    builder = HighsModelBuilder(sense="maximize")
    p_vars_all: list[list[int]] = []
    d_vars_all: list[list[int]] = []
    total_unstable = 0

    for t in range(T):
        p_t = [builder.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i]), name=f"p_{t}_{i}") for i in range(N)]
        p_vars_all.append(p_t)

        delta_t: list[list[int]] = []
        if mode == "discrete_glover":
            assert spec.price_ladder is not None
            R = spec.price_ladder.shape[1]
            for i in range(N):
                d_i = [builder.add_var(binary=True, name=f"del_{t}_{i}_{r}") for r in range(R)]
                builder.add_eq(d_i, [1.0] * R, 1.0)
                builder.add_eq([p_t[i]] + d_i, [1.0] + (-spec.price_ladder[i]).tolist(), 0.0)
                delta_t.append(d_i)

        handle_t = add_relu_network_to_highs(
            builder,
            net,
            p_t,
            bounds,
            formulation=formulation,
            n_splits=n_splits,
            partition_mode=partition_mode,
            psplit_top_k=psplit_top_k,
            prefix=f"t{t}",
        )
        total_unstable += handle_t.num_unstable
        d_vars_all.append(handle_t.y_vars)

        disagg_cache: dict[tuple[int, int], int] = {}
        for i in range(N):
            if mode == "discrete_glover":
                w_it = add_glover_discrete_coupling(
                    builder,
                    spec.price_ladder[i],
                    delta_t[i],
                    handle_t.y_vars[i],
                    float(bounds.out_lb[i]),
                    float(bounds.out_ub[i]),
                    name=f"rev_{t}_{i}",
                )
            elif use_cdmr:
                w_it = add_cd_mr_coupling(
                    builder,
                    v_var=p_t[i],
                    v_lb=float(bounds.x_lb[i]),
                    v_ub=float(bounds.x_ub[i]),
                    y_var=handle_t.y_vars[i],
                    y_lb=float(bounds.out_lb[i]),
                    y_ub=float(bounds.out_ub[i]),
                    last_hidden_vars=handle_t.hidden_vars[-1],
                    last_binary_vars=handle_t.binary_vars[-1],
                    last_post_lb=bounds.post_lb[-1],
                    last_post_ub=bounds.post_ub[-1],
                    out_weights=net.weights[-1][i],
                    out_bias=float(net.biases[-1][i]),
                    n_pieces=n_pieces,
                    disagg_v_cache=disagg_cache,
                    name=f"cdmr_{t}_{i}",
                )
            else:
                w_it = add_piecewise_mccormick(
                    builder,
                    v_var=p_t[i],
                    y_var=handle_t.y_vars[i],
                    v_lb=float(bounds.x_lb[i]),
                    v_ub=float(bounds.x_ub[i]),
                    y_lb=float(bounds.out_lb[i]),
                    y_ub=float(bounds.out_ub[i]),
                    n_pieces=n_pieces,
                    name=f"pmcc_{t}_{i}",
                )
            builder.col_cost[w_it] = 1.0

    for t in range(T - 1):
        for i in range(N):
            builder.add_le([p_vars_all[t + 1][i], p_vars_all[t][i]], [1.0, -1.0], 0.0)

    all_p = [p_vars_all[t][i] for t in range(T) for i in range(N)]
    builder.add_le(all_p, [-1.0] * (N * T), float(markdown_budget - T * np.sum(spec.p_max)))

    for i in range(N):
        builder.add_le([d_vars_all[t][i] for t in range(T)], [1.0] * T, float(inventory_cap[i]))

    prep_time = time.perf_counter() - t_online_start

    lp_res = builder.solve(relax_integrality=True, time_limit=time_limit)
    mip_res = builder.solve(relax_integrality=False, time_limit=time_limit, mip_rel_gap=0.005, threads=1)

    total_online_time = prep_time + mip_res.solve_time
    has_incumbent = np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
    root_gap = (
        abs(lp_res.objective - mip_res.objective) / (abs(mip_res.objective) + 1e-6)
        if has_incumbent
        else np.nan
    )

    true_rev = np.nan
    if mip_res.primal is not None and np.isfinite(mip_res.objective):
        P_sol = np.array([[mip_res.primal[p_vars_all[t][i]] for i in range(N)] for t in range(T)])
        D_true = spec.true_demand(P_sol)
        true_rev = float(np.sum(P_sol * D_true))

    return {
        "total_time": total_online_time,
        "prep_time": prep_time,
        "obbt_time": obbt_time,
        "solve_time": mip_res.solve_time,
        "root_lp_gap": root_gap,
        "mip_gap": mip_res.mip_gap,
        "nodes": mip_res.node_count,
        "unstable": total_unstable,
        "obj": mip_res.objective,
        "lp_obj": lp_res.objective,
        "true_rev": true_rev,
        "solved_1s": total_online_time <= 1.0 and mip_res.mip_gap <= 0.01,
    }


def run_pricing_spike(n_instances: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n=== Test Problem 1: 10-SKU, 4-Period Coupled Nonlinear Markdown Pricing ===")
    spec = make_pricing_instance(n_skus=10, n_periods=4, seed=42, n_rungs=5)
    teacher, X_train, _ = fit_pricing_teacher(spec, n_train=4000, epochs=300, seed=42)
    Y_teacher = evaluate_teacher(teacher, X_train)

    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(777), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (24, 24)
    print("Distilling pricing demand students (Standard, Tsay RIT, PTD)...")
    m_std, s_std = distill_standard(X_train, Y_teacher, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(
        X_train, Y_teacher, spec.p_min, spec.p_max,
        hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42
    )
    X_poly = poly.sample(3500, rng=np.random.default_rng(44), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    tight_lb, tight_ub = poly.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(
        X_poly, Y_poly, tight_lb, tight_ub,
        hidden_dims=hidden, n_splits=2, epochs=350,
        lambda_tri=6e-3, lambda_palign=1.5e-3, lambda_stab=4e-3, seed=42
    )

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    for label, net in [("Standard (B1/B2)", net_std), ("Tsay RIT (B3)", net_rit), ("PTD (Ours)", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        print(f"  {label:18s} | Holdout R2 = {r2:.5f} | RMSE = {rmse:.5f}")

    # Guarantee feasibility at p_max across all contexts
    d_at_max = spec.true_demand(spec.p_max)
    min_feasible_inv = 1.2 * spec.n_periods * d_at_max

    rng = np.random.default_rng(1234)
    contexts = [
        (
            np.maximum(min_feasible_inv, spec.inventory_cap * rng.uniform(0.9, 1.15, size=spec.n_skus)),
            spec.markdown_budget * float(rng.uniform(0.8, 1.2)),
        )
        for _ in range(n_instances)
    ]

    # 1A: Discrete Price Ladder (Exact Glover MILP)
    variants_disc = [
        ("B1_Vanilla_BigM", net_std, "bigm", 1, "sequential", False, False, 0.0, None),
        ("B2_Vanilla_P3", net_std, "psplit", 3, "sequential", False, False, 0.0, None),
        ("B3_Tsay_RIT", net_rit, "bigm", 1, "sequential", False, False, 0.0, None),
        ("Ours_NMC", net_ptd, "psplit", 2, "aligned", True, False, 0.015, 6),
    ]
    rows_disc = []
    for inst, (inv_xi, bud_xi) in enumerate(contexts):
        for vname, net, form, n_sp, p_mode, use_cr, use_cd, obbt_s, top_k in variants_disc:
            res = build_pricing_milp(
                spec, net, inv_xi, bud_xi, "discrete_glover",
                form, n_sp, p_mode, use_cr, use_cd, obbt_s, psplit_top_k=top_k, time_limit=3.0
            )
            res["variant"] = vname
            res["instance"] = inst
            rows_disc.append(res)
    df_disc = pd.DataFrame(rows_disc)
    _print_summary("10-SKU Pricing (Discrete Ladder + Exact Glover)", df_disc)

    # 1B: Continuous Pricing (Bilinear p * d(p): Seq Piecewise-McCormick vs CD-MR)
    variants_cont = [
        ("B1_Vanilla_BigM_SeqMcC", net_std, "bigm", 1, "sequential", False, False, 0.0, None),
        ("B2_Vanilla_P3_SeqMcC", net_std, "psplit", 3, "sequential", False, False, 0.0, None),
        ("B3_Tsay_RIT_SeqMcC", net_rit, "bigm", 1, "sequential", False, False, 0.0, None),
        ("Ours_NMC_CDMR", net_ptd, "psplit", 2, "aligned", True, True, 0.015, 6),
    ]
    rows_cont = []
    for inst, (inv_xi, bud_xi) in enumerate(contexts):
        for vname, net, form, n_sp, p_mode, use_cr, use_cd, obbt_s, top_k in variants_cont:
            res = build_pricing_milp(
                spec, net, inv_xi, bud_xi, "continuous_bilinear",
                form, n_sp, p_mode, use_cr, use_cd, obbt_s, psplit_top_k=top_k, n_pieces=2, time_limit=3.0
            )
            res["variant"] = vname
            res["instance"] = inst
            rows_cont.append(res)
    df_cont = pd.DataFrame(rows_cont)
    _print_summary("10-SKU Pricing (Continuous Bilinear p*d(p): Seq McC vs CD-MR)", df_cont)

    return df_disc, df_cont


def _print_summary(title: str, df: pd.DataFrame) -> None:
    print(f"\n--- Summary: {title} ---")
    summary_rows = []
    for vname, grp in df.groupby("variant", sort=False):
        s_geo = shifted_geomean(grp["total_time"].tolist(), shift=0.01)
        summary_rows.append(
            {
                "Variant": vname,
                "ShiftedGeoTime(s)": round(s_geo, 4),
                "MedianTime(s)": round(float(grp["total_time"].median()), 4),
                "Solved<=1s(%)": round(100.0 * float(grp["solved_1s"].mean()), 1),
                "RootLPGap(%)": round(100.0 * float(grp["root_lp_gap"].mean()), 2),
                "Unstable": round(float(grp["unstable"].mean()), 1),
                "MeanNodes": round(float(grp["nodes"].mean()), 1),
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.to_string(index=False))

    # Print speedup ratios vs B1, B2, B3
    times = {r["Variant"]: r["ShiftedGeoTime(s)"] for r in summary_rows}
    ours_key = [k for k in times if k.startswith("Ours")][0]
    ours_t = times[ours_key]
    print(f"  Speedups of {ours_key} (shifted geo-mean time = {ours_t:.4f}s):")
    for k, t in times.items():
        if k != ours_key:
            print(f"    vs {k:24s}: {t / max(ours_t, 1e-6):.2f}x")


def main() -> None:
    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    df_nc = run_nonconvex_spike(n_instances=10)
    df_disc, df_cont = run_pricing_spike(n_instances=10)

    df_nc.to_csv(out_dir / "spike_week1_nonconvex.csv", index=False)
    df_disc.to_csv(out_dir / "spike_week1_pricing_discrete.csv", index=False)
    df_cont.to_csv(out_dir / "spike_week1_pricing_continuous.csv", index=False)
    print(f"\nSaved raw spike results to {out_dir}/")


if __name__ == "__main__":
    main()
