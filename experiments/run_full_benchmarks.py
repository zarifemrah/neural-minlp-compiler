"""Weeks 7-8 Full-Scale 30-Instance Benchmark Suites (A, B, C) & Component Ablations.

Saves all raw per-instance CSV logs to `experiments/results/full/` for Dolan-More performance
profiles, statistical tables, and publication figures (`experiments/analyze_profiles.py`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.run_energy_mpc_spike import (
    estimate_own_cost_slopes,
    r2_and_rmse,
    solve_energy_mpc_highs,
    solve_energy_mpc_scip,
)
from experiments.spike_week2 import build_nonconvex_milp
from experiments.spike_week2_quad import (
    estimate_own_slopes,
    solve_pricing_highs,
    solve_pricing_scip_with_bounds,
)
from nmc.distill.baselines import distill_standard, distill_tsay_rit
from nmc.distill.ptd import distill_ptd
from nmc.polytope import OperationalPolytope
from nmc.teachers.energy_mpc import fit_energy_mpc_teacher, make_energy_mpc_instance
from nmc.teachers.models import extract_relu_net
from nmc.teachers.nonconvex import fit_nonconvex_teacher, make_nonconvex_benchmark
from nmc.teachers.pricing import evaluate_teacher, fit_pricing_teacher, make_pricing_instance
from nmc.tighten.fast_bounds import compute_ibp_bounds, compute_polytope_crown_bounds

OUT_DIR = Path("experiments/results/full")


def run_suite_a_energy(n_periods: int, n_instances: int, tag: str, time_limit: float = 2.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite {tag}: Grid-Scale Energy Dispatch MPC (K=6, T={n_periods}, {n_instances} instances) ===")
    spec = make_energy_mpc_instance(n_units=6, n_periods=n_periods, seed=42)
    teacher, X_train, _ = fit_energy_mpc_teacher(spec, n_train=4000, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(888), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (20, 20)
    m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(X_train, Y_t, poly.lb, poly.ub, hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42)
    X_poly = poly.sample(3500, rng=np.random.default_rng(45), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    p_lb, p_ub = poly.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, p_lb, p_ub, hidden_dims=hidden, n_splits=2, epochs=400, lambda_tri=4e-3, lambda_palign=3e-4, lambda_l1=1.5e-4, seed=42)

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    acc = {}
    for k, net in [("Standard", net_std), ("Tsay_RIT", net_rit), ("PTD_v2", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        acc[k] = {"r2": r2, "rmse": rmse}
        print(f"  {k:10s} | R2 = {r2:.5f} | RMSE = {rmse:.5f}")

    alphas_ptd = estimate_own_cost_slopes(net_ptd, X_val[:500], spec.n_units)
    alphas_std = estimate_own_cost_slopes(net_std, X_val[:500], spec.n_units)
    b_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
    b_rit_ibp = compute_ibp_bounds(net_rit, poly.lb, poly.ub)

    rng = np.random.default_rng(2026 + n_periods)
    contexts = [(spec.base_load * rng.uniform(0.90, 1.10, size=n_periods), float(rng.uniform(28.0, 42.0))) for _ in range(n_instances)]

    rows = []
    for inst, (load_xi, soc0_xi) in enumerate(contexts):
        for vname, fn in [
            ("B1_Vanilla_BigM", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("B3_Tsay_RIT", lambda: solve_energy_mpc_highs(spec, net_rit, load_xi, soc0_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("B4_SCIP_MINLP", lambda: solve_energy_mpc_scip(spec, net_rit, b_rit_ibp, load_xi, soc0_xi, time_limit=time_limit)),
            ("Ours_NMC_QuadCDMR", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, True, alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=time_limit)),
            ("Ours_NMC_SCIP", lambda: solve_energy_mpc_scip(spec, net_ptd, b_ptd_cr, load_xi, soc0_xi, time_limit=time_limit)),
        ]:
            r = fn()
            r.update({"suite": tag, "variant": vname, "instance": inst})
            rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"suite_{tag}.csv", index=False)

    # Component ablation on A1 (first 15 instances)
    if tag == "A1_Energy_T6":
        print("  Running 5-way component ablation on A1_Energy_T6 (15 instances)...")
        abl_rows = []
        for inst, (load_xi, soc0_xi) in enumerate(contexts[:15]):
            for aname, fn in [
                ("1_Vanilla_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, False, False, n_pieces=2, time_limit=time_limit)),
                ("2_PTD_Only_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, False, False, n_pieces=2, time_limit=time_limit)),
                ("3_PTD_CROWN_SeqMcC", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, False, obbt_budget_s=0.01, n_pieces=2, time_limit=time_limit)),
                ("4_Vanilla_QuadCDMR", lambda: solve_energy_mpc_highs(spec, net_std, load_xi, soc0_xi, True, True, alphas=alphas_std, obbt_budget_s=0.01, time_limit=time_limit)),
                ("5_Full_NMC_QuadCDMR", lambda: solve_energy_mpc_highs(spec, net_ptd, load_xi, soc0_xi, True, True, alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=time_limit)),
            ]:
                r = fn()
                r.update({"suite": tag, "variant": aname, "instance": inst})
                abl_rows.append(r)
        pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_A1_energy.csv", index=False)

    return df, acc


def run_suite_b_pricing(n_instances: int = 30, time_limit: float = 2.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite B1: 10-SKU, 4-Period Continuous Bilinear Pricing ({n_instances} instances) ===")
    spec = make_pricing_instance(n_skus=10, n_periods=4, seed=42, n_rungs=5)
    teacher, X_train, _ = fit_pricing_teacher(spec, n_train=4000, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    poly = spec.period_polytope()
    X_val = poly.sample(1000, rng=np.random.default_rng(777), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (20, 20)
    m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(X_train, Y_t, spec.p_min, spec.p_max, hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42)
    X_poly = poly.sample(3500, rng=np.random.default_rng(44), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    p_lb, p_ub = poly.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, p_lb, p_ub, hidden_dims=hidden, n_splits=2, epochs=400, lambda_tri=4e-3, lambda_palign=3e-4, lambda_l1=1.5e-4, seed=42)

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    acc = {}
    for k, net in [("Standard", net_std), ("Tsay_RIT", net_rit), ("PTD_v2", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        acc[k] = {"r2": r2, "rmse": rmse}
        print(f"  {k:10s} | R2 = {r2:.5f} | RMSE = {rmse:.5f}")

    alphas_ptd = estimate_own_slopes(net_ptd, X_val[:500])
    alphas_std = estimate_own_slopes(net_std, X_val[:500])
    b_ptd_cr = compute_polytope_crown_bounds(net_ptd, poly, use_polytope_lp=True)
    b_rit_ibp = compute_ibp_bounds(net_rit, spec.p_min, spec.p_max)

    d_at_max = spec.true_demand(spec.p_max)
    min_feasible_inv = 1.2 * spec.n_periods * d_at_max
    rng = np.random.default_rng(1234)
    contexts = [
        (np.maximum(min_feasible_inv, spec.inventory_cap * rng.uniform(0.9, 1.15, size=spec.n_skus)), spec.markdown_budget * float(rng.uniform(0.8, 1.2)))
        for _ in range(n_instances)
    ]

    rows = []
    for inst, (inv_xi, bud_xi) in enumerate(contexts):
        for vname, fn in [
            ("B1_Vanilla_BigM", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("B3_Tsay_RIT", lambda: solve_pricing_highs(spec, net_rit, inv_xi, bud_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("B4_SCIP_MINLP", lambda: solve_pricing_scip_with_bounds(spec, net_rit, b_rit_ibp, inv_xi, bud_xi, time_limit=time_limit)),
            ("Ours_NMC_QuadCDMR", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, True, alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=time_limit)),
            ("Ours_NMC_SCIP", lambda: solve_pricing_scip_with_bounds(spec, net_ptd, b_ptd_cr, inv_xi, bud_xi, time_limit=time_limit)),
        ]:
            r = fn()
            r.update({"suite": "B1_Pricing_10SKU", "variant": vname, "instance": inst})
            rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_B1_Pricing_10SKU.csv", index=False)

    # 5-way ablation on B1 (first 15 instances)
    print("  Running 5-way component ablation on B1_Pricing_10SKU (15 instances)...")
    abl_rows = []
    for inst, (inv_xi, bud_xi) in enumerate(contexts[:15]):
        for aname, fn in [
            ("1_Vanilla_SeqMcC", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("2_PTD_Only_SeqMcC", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, False, False, n_pieces=2, time_limit=time_limit)),
            ("3_PTD_CROWN_SeqMcC", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, False, obbt_budget_s=0.01, n_pieces=2, time_limit=time_limit)),
            ("4_Vanilla_QuadCDMR", lambda: solve_pricing_highs(spec, net_std, inv_xi, bud_xi, True, True, alphas=alphas_std, obbt_budget_s=0.01, time_limit=time_limit)),
            ("5_Full_NMC_QuadCDMR", lambda: solve_pricing_highs(spec, net_ptd, inv_xi, bud_xi, True, True, alphas=alphas_ptd, obbt_budget_s=0.01, time_limit=time_limit)),
        ]:
            r = fn()
            r.update({"suite": "B1_Pricing_10SKU", "variant": aname, "instance": inst})
            abl_rows.append(r)
    pd.DataFrame(abl_rows).to_csv(OUT_DIR / "ablation_B1_pricing.csv", index=False)

    return df, acc


def run_suite_c_nonconvex(n_instances: int = 30, time_limit: float = 2.0) -> tuple[pd.DataFrame, dict]:
    print(f"\n=== Suite C1: 6D Nonconvex Surrogate + Operational Polytope ({n_instances} instances) ===")
    base_spec = make_nonconvex_benchmark(dim=6, name="peaks_nd", n_constraints=8, seed=42)
    teacher, X_train, _ = fit_nonconvex_teacher(base_spec, n_train=4000, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    X_val = base_spec.polytope.sample(1000, rng=np.random.default_rng(999), boundary_fraction=0.25, thin=5)
    Y_val = evaluate_teacher(teacher, X_val)

    hidden = (32, 32)
    m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=42)
    m_rit, s_rit = distill_tsay_rit(X_train, Y_t, base_spec.polytope.lb, base_spec.polytope.ub, hidden_dims=hidden, epochs=350, lambda_tri=3e-3, lambda_l1=5e-5, seed=42)
    X_poly = base_spec.polytope.sample(3500, rng=np.random.default_rng(43), boundary_fraction=0.3, thin=5)
    Y_poly = evaluate_teacher(teacher, X_poly)
    t_lb, t_ub = base_spec.polytope.tight_box_bounds()
    m_ptd, s_ptd = distill_ptd(X_poly, Y_poly, t_lb, t_ub, hidden_dims=hidden, n_splits=2, epochs=400, lambda_tri=4e-3, lambda_palign=5e-4, lambda_l1=1e-4, seed=42)

    net_std = extract_relu_net(m_std, **s_std)
    net_rit = extract_relu_net(m_rit, **s_rit)
    net_ptd = extract_relu_net(m_ptd, **s_ptd)

    acc = {}
    for k, net in [("Standard", net_std), ("Tsay_RIT", net_rit), ("PTD_v2", net_ptd)]:
        r2, rmse = r2_and_rmse(Y_val, net.predict(X_val))
        acc[k] = {"r2": r2, "rmse": rmse}
        print(f"  {k:10s} | R2 = {r2:.5f} | RMSE = {rmse:.5f}")

    variants = [
        ("B1_Vanilla_BigM", net_std, "bigm", 1, "sequential", False, 0.0, None),
        ("B2_Vanilla_P3", net_std, "psplit", 3, "sequential", False, 0.0, None),
        ("B3_Tsay_RIT", net_rit, "bigm", 1, "sequential", False, 0.0, None),
        ("Ours_NMC", net_ptd, "psplit", 2, "aligned", True, 0.01, 4),
    ]
    rows = []
    rng = np.random.default_rng(2026)
    for inst in range(n_instances):
        b_xi = base_spec.polytope.b_ub * rng.uniform(0.75, 1.0, size=base_spec.polytope.b_ub.shape)
        c_xi = rng.uniform(-0.8, 0.8, size=base_spec.dim)
        poly_xi = OperationalPolytope(lb=base_spec.polytope.lb, ub=base_spec.polytope.ub, A_ub=base_spec.polytope.A_ub, b_ub=b_xi)
        for vname, net, form, n_sp, p_mode, use_cr, obbt_s, top_k in variants:
            r = build_nonconvex_milp(net, poly_xi, c_xi, form, n_sp, p_mode, use_cr, obbt_s, psplit_top_k=top_k, time_limit=time_limit)
            r.update({"suite": "C1_Nonconvex_6D", "variant": vname, "instance": inst})
            rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_C1_Nonconvex_6D.csv", index=False)
    return df, acc


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = {}
    _, meta["A1_Energy_T6"] = run_suite_a_energy(n_periods=6, n_instances=30, tag="A1_Energy_T6", time_limit=2.0)
    _, meta["A2_Energy_T12"] = run_suite_a_energy(n_periods=12, n_instances=30, tag="A2_Energy_T12", time_limit=2.0)
    _, meta["B1_Pricing_10SKU"] = run_suite_b_pricing(n_instances=30, time_limit=2.0)
    _, meta["C1_Nonconvex_6D"] = run_suite_c_nonconvex(n_instances=30, time_limit=2.0)

    with open(OUT_DIR / "distillation_accuracy.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nAll 30-instance benchmark suites & ablations finished in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
