"""Round 2 Targeted Experiments for IJOC Acceptance:
  1. Suite C1 (20 inst.) with complete OMLT 1.2 Root LP Gap and MIP/Dual Gap
  2. Suite D2 (15 inst.): 2-hidden-layer unfavorable-curvature neural surrogate using general
     multi-layer CROWN conditional bounds `compute_conditional_v_bounds`
  3. 60-Second Convergence Study (`Q-CDMR-R` vs `SCIP 10.0`) on 5 instances each of A1 and B1
  4. Empirical eps_hat vs 10,000-sample max |f_true - f_hat| audit for Appendix B
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyscipopt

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
from nmc.teachers.energy_mpc import make_energy_mpc_instance, fit_energy_mpc_teacher
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.teachers.nonconvex import fit_nonconvex_teacher, make_nonconvex_benchmark
from nmc.teachers.pricing import evaluate_teacher, fit_pricing_teacher, make_pricing_instance
from nmc.tighten.fast_bounds import (
    compute_conditional_v_bounds,
    compute_ibp_bounds,
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
    optimize_qcdmr_alpha,
)
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt

OUT_DIR = Path("experiments/results/revised")


# =============================================================================
# 1. COMPLETE OMLT 1.2 BASELINE ON SUITE C1 (20 INSTANCES)
# =============================================================================

def solve_nonconvex_omlt_complete(net: ExtractedReLUNet, poly: OperationalPolytope, c_linear: np.ndarray, time_limit: float = 2.0) -> dict:
    """OMLT 1.2.2 + Pyomo + HiGHS Big-M baseline extracting BOTH Root LP bound and MIP dual bound."""
    import pyomo.environ as pyo
    from omlt import OmltBlock
    from omlt.neuralnet import FullSpaceNNFormulation, NetworkDefinition
    from omlt.neuralnet.layer import DenseLayer, InputLayer

    t0 = time.perf_counter()
    input_bounds = {i: (float(poly.lb[i]), float(poly.ub[i])) for i in range(poly.dim)}
    net_def = NetworkDefinition(scaled_input_bounds=input_bounds)
    prev_layer = InputLayer([poly.dim])
    net_def.add_layer(prev_layer)
    for ell in range(len(net.weights)):
        W, b = net.weights[ell], net.biases[ell]
        act = "relu" if ell < net.num_hidden_layers else "linear"
        layer = DenseLayer([W.shape[1]], [W.shape[0]], activation=act, weights=W.T, biases=b)
        net_def.add_layer(layer)
        net_def.add_edge(prev_layer, layer)
        prev_layer = layer

    def _make_model():
        m = pyo.ConcreteModel()
        m.nn = OmltBlock()
        m.nn.build_formulation(FullSpaceNNFormulation(net_def))
        if poly.A_ub is not None and poly.b_ub is not None:
            m.poly_cons = pyo.ConstraintList()
            for r in range(poly.A_ub.shape[0]):
                m.poly_cons.add(sum(float(poly.A_ub[r, j]) * m.nn.inputs[j] for j in range(poly.dim)) <= float(poly.b_ub[r]))
        m.obj = pyo.Objective(
            expr=sum(float(c_linear[j]) * m.nn.inputs[j] for j in range(poly.dim)) + m.nn.outputs[0],
            sense=pyo.minimize,
        )
        return m

    # Root LP relaxation
    m_lp = _make_model()
    pyo.TransformationFactory("core.relax_integer_vars").apply_to(m_lp)
    opt_lp = pyo.SolverFactory("appsi_highs")
    opt_lp.options["time_limit"] = 1.0
    opt_lp.options["threads"] = 1
    res_lp = opt_lp.solve(m_lp, tee=False, load_solutions=False)
    try:
        m_lp.solutions.load_from(res_lp)
        root_lp_bound = float(pyo.value(m_lp.obj))
    except Exception:
        root_lp_bound = np.nan

    # MILP solve
    m = _make_model()
    prep_time = time.perf_counter() - t0
    opt = pyo.SolverFactory("appsi_highs")
    opt.options["time_limit"] = max(0.05, float(time_limit - prep_time))
    opt.options["mip_rel_gap"] = 1e-3
    opt.options["threads"] = 1
    t_s0 = time.perf_counter()
    res = opt.solve(m, tee=False, load_solutions=False)
    solve_time = time.perf_counter() - t_s0

    dual_bound = np.nan
    try:
        lb_val = float(res.problem.lower_bound)
        if np.isfinite(lb_val) and abs(lb_val) < 1e15:
            dual_bound = lb_val
    except Exception:
        pass

    obj_val, x_sol, mip_gap = np.nan, None, np.nan
    try:
        if len(res.solution) > 0 or res.solver.termination_condition == pyo.TerminationCondition.optimal:
            m.solutions.load_from(res)
            obj_val = float(pyo.value(m.obj))
            x_sol = np.array([pyo.value(m.nn.inputs[j]) for j in range(poly.dim)], dtype=np.float64)
            if np.isfinite(obj_val) and np.isfinite(dual_bound):
                mip_gap = max(0.0, obj_val - dual_bound) / (abs(obj_val) + 1e-6)
    except Exception:
        pass

    return {
        "total_time": prep_time + solve_time,
        "prep_time": prep_time,
        "solve_time": solve_time,
        "root_lp_bound": root_lp_bound,
        "dual_bound": dual_bound,
        "surr_obj": obj_val,
        "mip_gap": mip_gap,
        "x_sol": x_sol,
    }


def rerun_suite_c_with_complete_omlt(n_instances: int = 20, time_limit: float = 2.0) -> None:
    print(f"\n=== Re-running Suite C1 with Complete OMLT 1.2 Metrics ({n_instances} instances) ===")
    base_spec = make_nonconvex_benchmark(dim=6, name="peaks_nd", n_constraints=8, seed=42)
    teacher, X_train, _ = fit_nonconvex_teacher(base_spec, n_train=4000, epochs=300, seed=42)
    Y_t = evaluate_teacher(teacher, X_train)
    hidden = (32, 32)
    m_std, s_std = distill_standard(X_train, Y_t, hidden_dims=hidden, epochs=350, seed=42)
    net_std = extract_relu_net(m_std, **s_std)

    df = pd.read_csv(OUT_DIR / "suite_C1_Nonconvex_6D.csv")
    rng = np.random.default_rng(2026)
    for inst in range(n_instances):
        b_xi = base_spec.polytope.b_ub * rng.uniform(0.75, 1.0, size=base_spec.polytope.b_ub.shape)
        c_xi = rng.uniform(-0.8, 0.8, size=base_spec.dim)
        poly_xi = OperationalPolytope(lb=base_spec.polytope.lb, ub=base_spec.polytope.ub, A_ub=base_spec.polytope.A_ub, b_ub=b_xi)

        r_omlt = solve_nonconvex_omlt_complete(net_std, poly_xi, c_xi, time_limit=time_limit)
        mask = (df["variant"] == "OMLT_BigM") & (df["instance"] == inst)
        z_ref = float(df.loc[mask, "z_star"].iloc[0])
        rg = max(0.0, z_ref - r_omlt["root_lp_bound"]) / (abs(z_ref) + 1.0) if (np.isfinite(z_ref) and np.isfinite(r_omlt["root_lp_bound"])) else np.nan
        true_obj = float(c_xi @ r_omlt["x_sol"] + base_spec.true_fn(r_omlt["x_sol"][None, :])[0, 0]) if r_omlt["x_sol"] is not None else np.nan
        df.loc[mask, "total_time"] = r_omlt["total_time"]
        df.loc[mask, "prep_time"] = r_omlt["prep_time"]
        df.loc[mask, "solve_time"] = r_omlt["solve_time"]
        df.loc[mask, "root_lp_bound"] = r_omlt["root_lp_bound"]
        df.loc[mask, "dual_bound"] = r_omlt["dual_bound"]
        df.loc[mask, "surr_obj"] = r_omlt["surr_obj"]
        df.loc[mask, "mip_gap"] = r_omlt["mip_gap"]
        df.loc[mask, "root_gap_common"] = rg
        df.loc[mask, "true_obj"] = true_obj

    df.to_csv(OUT_DIR / "suite_C1_Nonconvex_6D.csv", index=False)
    print(df[df["variant"] == "OMLT_BigM"][["total_time", "root_gap_common", "mip_gap", "true_obj"]].mean().to_string())


# =============================================================================
# 2. SUITE D2: MULTI-LAYER (2-HIDDEN-LAYER) UNFAVORABLE-CURVATURE CD-MR
# =============================================================================

def run_suite_d2_multilayer_cdmr(n_instances: int = 15) -> pd.DataFrame:
    """Evaluate general multi-layer CROWN-conditional CD-MR on 2-hidden-layer unfavorable-curvature nets."""
    print(f"\n=== Suite D2: Multi-Layer (2-Hidden-Layer) Unfavorable-Curvature CD-MR ({n_instances} instances) ===")
    K = 4
    rows = []
    for inst in range(n_instances):
        rng = np.random.default_rng(900 + inst)
        lb, ub = np.full(K, 1.0), np.full(K, 9.0)
        # 2-hidden-layer ReLU net (8 -> 8 -> 4) with volume-discount decreasing own-slopes + cross coupling
        H1, H2 = 2 * K, 2 * K
        W0 = np.zeros((H1, K))
        b0 = np.zeros(H1)
        W1 = np.zeros((H2, H1))
        b1 = np.zeros(H2)
        W2 = np.zeros((K, H2))
        b2 = rng.uniform(22.0, 28.0, size=K)
        for k in range(K):
            # Layer 0: extracts own-load features + mild cross-unit coupling
            W0[2 * k, k] = 1.0
            W0[2 * k, (k + 1) % K] = float(rng.uniform(-0.08, 0.08))
            b0[2 * k] = -float(rng.uniform(1.8, 2.6))
            W0[2 * k + 1, k] = -1.0
            W0[2 * k + 1, (k - 1) % K] = float(rng.uniform(-0.08, 0.08))
            b0[2 * k + 1] = float(rng.uniform(7.2, 8.2))
            # Layer 1: second-stage thresholds creating genuine 2-layer composition
            W1[2 * k, 2 * k] = 1.0
            b1[2 * k] = -float(rng.uniform(1.6, 2.6))
            W1[2 * k + 1, 2 * k + 1] = 1.0
            b1[2 * k + 1] = -float(rng.uniform(1.2, 2.2))
            # Output: negative slope wrt high-volume tier, positive wrt low-volume tier
            W2[k, 2 * k] = -float(rng.uniform(1.6, 2.4))
            W2[k, 2 * k + 1] = float(rng.uniform(1.1, 1.9))

        net = ExtractedReLUNet(weights=[W0, W1, W2], biases=[b0, b1, b2])
        min_tot = float(rng.uniform(16.0, 22.0))
        poly = OperationalPolytope(lb=lb, ub=ub, A_ub=np.array([[-1.0] * K, [1.0] * K]), b_ub=np.array([-min_tot, min_tot + 8.0]))
        bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)

        # Compute general multi-layer CROWN conditional bounds (timed!)
        t_cb0 = time.perf_counter()
        v_act_map, v_inact_map = {}, {}
        for k in range(K):
            v_act_map[k], v_inact_map[k] = compute_conditional_v_bounds(
                net, poly, bounds, v_idx=k, neuron_indices=[2 * k, 2 * k + 1], use_polytope_lp=True
            )
        cb_time = time.perf_counter() - t_cb0

        # Exact SCIP 10 global optimum
        m_scip = pyscipopt.Model("d2_scip")
        m_scip.hideOutput()
        m_scip.setParam("limits/time", 5.0)
        m_scip.setParam("limits/gap", 1e-4)
        vs = [m_scip.addVar(f"v_{k}", lb=float(lb[k]), ub=float(ub[k])) for k in range(K)]
        m_scip.addCons(pyscipopt.quicksum(vs) >= min_tot)
        m_scip.addCons(pyscipopt.quicksum(vs) <= min_tot + 8.0)
        prev = vs
        for ell in range(2):
            W, b_vec = net.weights[ell], net.biases[ell]
            nxt = []
            for j in range(W.shape[0]):
                L_j, U_j = float(bounds.pre_lb[ell][j]), float(bounds.pre_ub[ell][j])
                aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(b_vec[j])
                if U_j <= 1e-9:
                    hv = m_scip.addVar(f"h_{ell}_{j}", lb=0.0, ub=0.0)
                elif L_j >= -1e-9:
                    hv = m_scip.addVar(f"h_{ell}_{j}", lb=max(0.0, L_j), ub=U_j)
                    m_scip.addCons(hv == aff)
                else:
                    hv = m_scip.addVar(f"h_{ell}_{j}", lb=0.0, ub=U_j)
                    sig = m_scip.addVar(f"s_{ell}_{j}", vtype="B")
                    m_scip.addCons(hv >= aff)
                    m_scip.addCons(hv <= U_j * sig)
                    m_scip.addCons(hv <= aff - L_j * (1.0 - sig))
                nxt.append(hv)
            prev = nxt
        ys = []
        for k in range(K):
            yk = m_scip.addVar(f"y_{k}", lb=float(bounds.out_lb[k]), ub=float(bounds.out_ub[k]))
            m_scip.addCons(yk == float(b2[k]) + pyscipopt.quicksum(float(W2[k, j]) * prev[j] for j in range(H2)))
            ys.append(yk)
        epi = m_scip.addVar("epi", lb=-1e9, ub=1e9)
        m_scip.addCons(epi >= pyscipopt.quicksum(vs[k] * ys[k] for k in range(K)))
        m_scip.setObjective(epi, "minimize")
        m_scip.optimize()
        z_star = float(m_scip.getObjVal())

        X_s = poly.sample(300, rng=np.random.default_rng(inst))
        Y0 = net.predict(X_s)
        alphas_neg = np.array([float(np.mean((net.predict(X_s + np.eye(K)[k] * 1e-3)[:, k] - Y0[:, k]) / 1e-3)) for k in range(K)])
        r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, alphas_neg, input_indices=list(range(K)), use_polytope_lp=True)

        for vname in ["Seq_McCormick", "Q_CDMR_Unfavorable", "Coupled_CDMR"]:
            b = HighsModelBuilder(sense="minimize")
            v_vars = [b.add_var(float(lb[k]), float(ub[k]), name=f"v_{k}") for k in range(K)]
            b.add_ge(v_vars, [1.0] * K, min_tot)
            b.add_le(v_vars, [1.0] * K, min_tot + 8.0)
            h_hdl = add_relu_network_to_highs(b, net, v_vars, bounds, formulation="bigm")
            for k in range(K):
                if vname == "Seq_McCormick":
                    w_k = add_piecewise_mccormick(b, v_vars[k], h_hdl.y_vars[k], float(lb[k]), float(ub[k]), float(bounds.out_lb[k]), float(bounds.out_ub[k]), n_pieces=1)
                elif vname == "Q_CDMR_Unfavorable":
                    w_k = add_lifted_quadratic_cdmr(b, v_vars[k], float(lb[k]), float(ub[k]), h_hdl.y_vars[k], float(bounds.out_lb[k]), float(bounds.out_ub[k]), alpha=float(alphas_neg[k]), r_lb=float(r_lb[k]), r_ub=float(r_ub[k]), n_tangents=9, n_pieces_res=1)
                else:
                    w_k = add_cd_mr_coupling(
                        b, v_vars[k], float(lb[k]), float(ub[k]), h_hdl.y_vars[k],
                        float(bounds.out_lb[k]), float(bounds.out_ub[k]),
                        last_hidden_vars=h_hdl.hidden_vars[-1], last_binary_vars=h_hdl.binary_vars[-1],
                        last_post_lb=bounds.post_lb[-1], last_post_ub=bounds.post_ub[-1],
                        out_weights=W2[k], out_bias=float(b2[k]),
                        n_pieces=1, top_k_unstable=2,
                        v_act_bounds=v_act_map[k], v_inact_bounds=v_inact_map[k],
                    )
                b.col_cost[w_k] = 1.0
            lp_r = b.solve(relax_integrality=True, time_limit=2.0)
            mip_r = b.solve(relax_integrality=False, time_limit=2.0, mip_rel_gap=1e-4)
            v_sol = np.array([mip_r.primal[v_vars[k]] for k in range(K)])
            surr_val = float(np.sum(v_sol * net.predict(v_sol)))
            rows.append({
                "suite": "D2_MultiLayer_Unfav",
                "instance": inst,
                "variant": vname,
                "z_star": z_star,
                "root_lp_gap_to_zstar": max(0.0, z_star - float(lp_r.objective)) / (abs(z_star) + 1e-6),
                "mip_dual_gap_to_zstar": max(0.0, z_star - float(mip_r.best_bound)) / (abs(z_star) + 1e-6),
                "surr_obj": surr_val,
                "unstable": h_hdl.num_unstable,
                "cond_bound_time_ms": 1000.0 * cb_time if vname == "Coupled_CDMR" else 0.0,
                "solve_time": mip_r.solve_time + (cb_time if vname == "Coupled_CDMR" else 0.0),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "suite_D2_MultiLayer_Unfav.csv", index=False)
    print(df.groupby("variant")[["root_lp_gap_to_zstar", "mip_dual_gap_to_zstar", "surr_obj", "cond_bound_time_ms", "solve_time"]].mean().to_string())
    return df


# =============================================================================
# 3. 60-SECOND CONVERGENCE STUDY (Q-CDMR-R vs SCIP 10.0) ON A1 & B1
# =============================================================================

class _ScipTrajectoryRecorder(pyscipopt.Eventhdlr):
    """Records SCIP 10 primal/dual bounds at wall-clock checkpoints without re-running."""

    def __init__(self, checkpoints: list[float], t0: float, is_min: bool):
        super().__init__()
        self.checkpoints = sorted(checkpoints)
        self.t0 = t0
        self.is_min = is_min
        self.records: dict[float, tuple[float, float]] = {}
        self.next_idx = 0

    def eventinit(self):
        self.model.catchEvent(pyscipopt.SCIP_EVENTTYPE.NODESOLVED, self)
        self.model.catchEvent(pyscipopt.SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexit(self):
        self.model.dropEvent(pyscipopt.SCIP_EVENTTYPE.NODESOLVED, self)
        self.model.dropEvent(pyscipopt.SCIP_EVENTTYPE.BESTSOLFOUND, self)

    def eventexec(self, event):
        elapsed = time.perf_counter() - self.t0
        while self.next_idx < len(self.checkpoints) and elapsed >= self.checkpoints[self.next_idx]:
            cp = self.checkpoints[self.next_idx]
            has_sol = self.model.getNSols() > 0
            p_val = float(self.model.getPrimalbound()) if has_sol else np.nan
            if not np.isfinite(p_val) or abs(p_val) > 1e15:
                p_val = np.nan
            d_val = float(self.model.getDualbound())
            if not np.isfinite(d_val) or abs(d_val) > 1e15:
                d_val = np.nan
            self.records[cp] = (p_val, d_val)
            self.next_idx += 1


def run_60s_convergence_study(n_inst: int = 5, max_tl: float = 60.0) -> pd.DataFrame:
    """Track certified MINLP gap & bilinear error trajectories over 60 s for Q-CDMR-R vs SCIP 10.0."""
    print(f"\n=== 60-Second Convergence Study: Q-CDMR-R vs SCIP 10.0 ({n_inst} inst. each on A1 & B1) ===")
    checkpoints = [2.0, 5.0, 10.0, 20.0, 30.0, 60.0]
    rows: list[dict] = []

    # --- Suite A1 (Energy MPC, T=6) ---
    spec_a = make_energy_mpc_instance(n_units=6, n_periods=6, seed=42)
    t_a, X_tr_a, _ = fit_energy_mpc_teacher(spec_a, n_train=4500, epochs=300, seed=42)
    poly_a = spec_a.period_polytope()
    X_pa = poly_a.sample(4000, rng=np.random.default_rng(45), boundary_fraction=0.3, thin=5)
    lb_a, ub_a = poly_a.tight_box_bounds()
    m_a, s_a = distill_ptd(X_pa, evaluate_teacher(t_a, X_pa), lb_a, ub_a, hidden_dims=(24, 24), epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=42)
    net_a = extract_relu_net(m_a, **s_a)
    b_a = compute_polytope_crown_bounds(net_a, poly_a, use_polytope_lp=True)
    alphas_a, r_lb_a, r_ub_a = optimize_qcdmr_alpha(net_a, poly_a, b_a, list(range(6)), curvature_sign=+1.0, n_tangents=9, use_polytope_lp=True)

    rng_a = np.random.default_rng(2032)
    for inst in range(n_inst):
        load_xi = spec_a.base_load * rng_a.uniform(0.90, 1.10, size=6)
        soc0_xi = float(rng_a.uniform(25.0, 45.0))

        # 1. Q-CDMR-R 60s
        K, T = 6, 6
        cids = [(t, k) for t in range(T) for k in range(K)]
        cid_io = {(t, k): (k, k) for t, k in cids}
        cid_al = {(t, k): float(alphas_a[k]) for t, k in cids}
        cid_vb = {(t, k): (float(b_a.x_lb[k]), float(b_a.x_ub[k])) for t, k in cids}
        cid_rb = {(t, k): (float(r_lb_a[k]), float(r_ub_a[k])) for t, k in cids}
        holder_a: dict = {}

        def _build_a(ve, rb, tg):
            b = HighsModelBuilder(sense="minimize")
            s_all = [b.add_var(float(spec_a.soc_min), float(spec_a.soc_max)) for _ in range(T + 1)]
            b.add_eq([s_all[0]], [1.0], soc0_xi)
            u_all, z_all, recs = [], [], []
            for t in range(T):
                u_t = [b.add_var(float(b_a.x_lb[k]), float(b_a.x_ub[k])) for k in range(K)]
                z_t = [b.add_var(binary=True, cost=float(spec_a.fixed_commit_cost[k])) for k in range(K)]
                u_all.append(u_t)
                z_all.append(z_t)
                for k in range(K):
                    um = 0.5 * float(spec_a.u_min[k] + spec_a.u_max[k])
                    b.add_le([u_t[k], z_t[k]], [1.0, -(float(spec_a.u_max[k]) - um)], um)
                b.add_eq([s_all[t + 1], s_all[t]] + u_t, [1.0, -spec_a.soc_retention] + [-1.0] * K, -float(load_xi[t]))
                h_t = add_relu_network_to_highs(b, net_a, u_t + [s_all[t]], b_a, formulation="bigm", prefix=f"t{t}")
                for k in range(K):
                    cid = (t, k)
                    w, r, q, m = add_lifted_quadratic_cdmr_partitioned(
                        b, u_t[k], float(b_a.x_lb[k]), float(b_a.x_ub[k]),
                        h_t.y_vars[k], float(b_a.out_lb[k]), float(b_a.out_ub[k]),
                        alpha=cid_al[cid], v_edges=ve[cid], res_bounds_per_piece=rb[cid], tangent_pts=tg[cid],
                    )
                    b.col_cost[w] = 1.0
                    recs.append(CouplingRecord(cid=cid, v_var=u_t[k], y_var=h_t.y_vars[k], w_var=w, r_var=r, q_var=q, m_var=m, coeff=1.0, alpha=cid_al[cid], input_idx=k, output_idx=k))
            for t in range(T - 1):
                for k in range(K):
                    b.add_le([u_all[t + 1][k], u_all[t][k]], [1.0, -1.0], float(spec_a.ramp_max[k]))
                    b.add_le([u_all[t][k], u_all[t + 1][k]], [1.0, -1.0], float(spec_a.ramp_max[k]))
            b.add_ge([s_all[T]], [1.0], 0.85 * soc0_xi)
            holder_a["vars"] = (u_all, s_all, z_all)
            return b, recs

        def _eval_a(primal: np.ndarray) -> float:
            u_all, s_all, z_all = holder_a["vars"]
            U = np.array([[primal[u_all[t][k]] for k in range(K)] for t in range(T)])
            S = np.array([primal[s_all[t]] for t in range(T)])
            Z = np.array([[primal[z_all[t][k]] for k in range(K)] for t in range(T)])
            return float(np.sum(U * net_a.predict(np.hstack([U, S[:, None]]))) + np.sum(Z * spec_a.fixed_commit_cost[None, :]))

        ref_a = run_qcdmr_refinement(
            sense="minimize", net=net_a, period_polytope=poly_a,
            coupling_ids=cids, coupling_input_output=cid_io, alphas=cid_al,
            v_bounds=cid_vb, init_res_bounds=cid_rb,
            build_model_fn=_build_a, eval_exact_surrogate_fn=_eval_a,
            init_n_tangents=9, target_gap=0.01, max_iters=12, refine_top_k=10, time_limit=max_tl,
        )
        for cp in checkpoints:
            valid = [h for h in ref_a.history if h.get("elapsed_s", 1e9) <= cp + 0.5]
            rec = valid[-1] if valid else (ref_a.history[0] if ref_a.history else {})
            rows.append({
                "suite": "A1_Energy_T6", "instance": inst, "method": "Q_CDMR_R", "checkpoint_s": cp,
                "cert_gap": rec.get("cert_gap", np.nan), "bilin_err_pct": rec.get("bilin_err_pct", np.nan),
                "dual_bound": rec.get("dual_bound", np.nan), "surr_obj": rec.get("surr_obj", np.nan),
                "iters": len(valid),
            })

        # 2. SCIP 10.0 60s with live trajectory recorder
        t0_s = time.perf_counter()
        m_s = pyscipopt.Model("conv_a1_scip")
        m_s.hideOutput()
        m_s.setParam("limits/time", max_tl)
        m_s.setParam("limits/gap", 0.005)
        m_s.setParam("parallel/maxnthreads", 1)
        eh = _ScipTrajectoryRecorder(checkpoints, t0_s, is_min=True)
        m_s.includeEventhdlr(eh, "traj", "record trajectory")
        u_s = [[m_s.addVar(f"u_{t}_{k}", lb=float(b_a.x_lb[k]), ub=float(b_a.x_ub[k])) for k in range(K)] for t in range(T)]
        s_s = [m_s.addVar(f"s_{t}", lb=float(spec_a.soc_min), ub=float(spec_a.soc_max)) for t in range(T + 1)]
        m_s.addCons(s_s[0] == soc0_xi)
        z_s = [[m_s.addVar(f"z_{t}_{k}", vtype="B") for k in range(K)] for t in range(T)]
        cterms = []
        for t in range(T):
            for k in range(K):
                um = 0.5 * float(spec_a.u_min[k] + spec_a.u_max[k])
                m_s.addCons(u_s[t][k] <= um + (float(spec_a.u_max[k]) - um) * z_s[t][k])
                cterms.append(float(spec_a.fixed_commit_cost[k]) * z_s[t][k])
            m_s.addCons(s_s[t + 1] == spec_a.soc_retention * s_s[t] + pyscipopt.quicksum(u_s[t]) - float(load_xi[t]))
            prev = u_s[t] + [s_s[t]]
            for ell in range(net_a.num_hidden_layers):
                W, bv = net_a.weights[ell], net_a.biases[ell]
                pl, pu = b_a.pre_lb[ell], b_a.pre_ub[ell]
                nxt = []
                for j in range(W.shape[0]):
                    L_j, U_j = float(pl[j]), float(pu[j])
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(bv[j])
                    if U_j <= 1e-9:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=0.0)
                    elif L_j >= -1e-9:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=max(0.0, L_j), ub=U_j)
                        m_s.addCons(hv == aff)
                    else:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=U_j)
                        sig = m_s.addVar(f"sg_{t}_{ell}_{j}", vtype="B")
                        m_s.addCons(hv >= aff)
                        m_s.addCons(hv <= U_j * sig)
                        m_s.addCons(hv <= aff - L_j * (1.0 - sig))
                    nxt.append(hv)
                prev = nxt
            Wl, bl = net_a.weights[-1], net_a.biases[-1]
            for k in range(K):
                ck = m_s.addVar(f"c_{t}_{k}", lb=float(b_a.out_lb[k]), ub=float(b_a.out_ub[k]))
                m_s.addCons(ck == pyscipopt.quicksum(float(Wl[k, idx]) * prev[idx] for idx in range(Wl.shape[1])) + float(bl[k]))
                cterms.append(u_s[t][k] * ck)
        for t in range(T - 1):
            for k in range(K):
                m_s.addCons(u_s[t + 1][k] - u_s[t][k] <= float(spec_a.ramp_max[k]))
                m_s.addCons(u_s[t][k] - u_s[t + 1][k] <= float(spec_a.ramp_max[k]))
        m_s.addCons(s_s[T] >= 0.85 * soc0_xi)
        epi = m_s.addVar("epi", lb=-1e12, ub=1e12)
        m_s.addCons(epi >= pyscipopt.quicksum(cterms))
        m_s.setObjective(epi, "minimize")
        m_s.optimize()
        fin_p = float(m_s.getObjVal()) if m_s.getNSols() > 0 else np.nan
        fin_d = float(m_s.getDualbound()) if abs(m_s.getDualbound()) < 1e15 else np.nan
        for cp in checkpoints:
            p_v, d_v = eh.records.get(cp, (fin_p, fin_d))
            cg = max(0.0, p_v - d_v) / (abs(p_v) + 1e-6) if (np.isfinite(p_v) and np.isfinite(d_v)) else np.nan
            rows.append({
                "suite": "A1_Energy_T6", "instance": inst, "method": "SCIP10", "checkpoint_s": cp,
                "cert_gap": cg, "bilin_err_pct": 0.0, "dual_bound": d_v, "surr_obj": p_v, "iters": 1,
            })

    # --- Suite B1 (10-SKU Pricing, T=4) ---
    spec_b = make_pricing_instance(n_skus=10, n_periods=4, seed=42, n_rungs=5)
    t_b, X_tr_b, _ = fit_pricing_teacher(spec_b, n_train=4500, epochs=300, seed=42)
    poly_b = spec_b.period_polytope()
    X_pb = poly_b.sample(4000, rng=np.random.default_rng(46), boundary_fraction=0.3, thin=5)
    lb_b, ub_b = poly_b.tight_box_bounds()
    m_b, s_b = distill_ptd(X_pb, evaluate_teacher(t_b, X_pb), lb_b, ub_b, hidden_dims=(28, 28), epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=42)
    net_b = extract_relu_net(m_b, **s_b)
    b_b = compute_polytope_crown_bounds(net_b, poly_b, use_polytope_lp=True)
    alphas_b, r_lb_b, r_ub_b = optimize_qcdmr_alpha(net_b, poly_b, b_b, list(range(10)), curvature_sign=-1.0, n_tangents=9, use_polytope_lp=True)

    d_max = spec_b.true_demand(spec_b.p_max)
    min_inv = 1.25 * 4 * d_max
    rng_b = np.random.default_rng(1234)
    for inst in range(n_inst):
        inv_xi = np.maximum(min_inv, spec_b.inventory_cap * rng_b.uniform(0.90, 1.15, size=10))
        bud_xi = spec_b.markdown_budget * float(rng_b.uniform(0.8, 1.2))
        N, T = 10, 4
        cids = [(t, i) for t in range(T) for i in range(N)]
        cid_io = {(t, i): (i, i) for t, i in cids}
        cid_al = {(t, i): float(alphas_b[i]) for t, i in cids}
        cid_vb = {(t, i): (float(b_b.x_lb[i]), float(b_b.x_ub[i])) for t, i in cids}
        cid_rb = {(t, i): (float(r_lb_b[i]), float(r_ub_b[i])) for t, i in cids}
        holder_b: dict = {}

        def _build_b(ve, rb, tg):
            b = HighsModelBuilder(sense="maximize")
            p_all, d_all, recs = [], [], []
            for t in range(T):
                p_t = [b.add_var(float(b_b.x_lb[i]), float(b_b.x_ub[i])) for i in range(N)]
                p_all.append(p_t)
                h_t = add_relu_network_to_highs(b, net_b, p_t, b_b, formulation="bigm", prefix=f"t{t}")
                d_all.append(h_t.y_vars)
                for i in range(N):
                    cid = (t, i)
                    w, r, q, m = add_lifted_quadratic_cdmr_partitioned(
                        b, p_t[i], float(b_b.x_lb[i]), float(b_b.x_ub[i]),
                        h_t.y_vars[i], float(b_b.out_lb[i]), float(b_b.out_ub[i]),
                        alpha=cid_al[cid], v_edges=ve[cid], res_bounds_per_piece=rb[cid], tangent_pts=tg[cid],
                    )
                    b.col_cost[w] = 1.0
                    recs.append(CouplingRecord(cid=cid, v_var=p_t[i], y_var=h_t.y_vars[i], w_var=w, r_var=r, q_var=q, m_var=m, coeff=1.0, alpha=cid_al[cid], input_idx=i, output_idx=i))
            for t in range(T - 1):
                for i in range(N):
                    b.add_le([p_all[t + 1][i], p_all[t][i]], [1.0, -1.0], 0.0)
            all_p = [v for row in p_all for v in row]
            b.add_le(all_p, [-1.0] * len(all_p), float(bud_xi - T * np.sum(spec_b.p_max)))
            for i in range(N):
                b.add_le([d_all[t][i] for t in range(T)], [1.0] * T, float(inv_xi[i]))
            holder_b["vars"] = p_all
            return b, recs

        def _eval_b(primal: np.ndarray) -> float:
            p_all = holder_b["vars"]
            P = np.array([[primal[p_all[t][i]] for i in range(N)] for t in range(T)])
            return float(np.sum(P * net_b.predict(P)))

        ref_b = run_qcdmr_refinement(
            sense="maximize", net=net_b, period_polytope=poly_b,
            coupling_ids=cids, coupling_input_output=cid_io, alphas=cid_al,
            v_bounds=cid_vb, init_res_bounds=cid_rb,
            build_model_fn=_build_b, eval_exact_surrogate_fn=_eval_b,
            init_n_tangents=9, target_gap=0.01, max_iters=14, refine_top_k=12, time_limit=max_tl,
        )
        for cp in checkpoints:
            valid = [h for h in ref_b.history if h.get("elapsed_s", 1e9) <= cp + 0.5]
            rec = valid[-1] if valid else (ref_b.history[0] if ref_b.history else {})
            rows.append({
                "suite": "B1_Pricing_10SKU", "instance": inst, "method": "Q_CDMR_R", "checkpoint_s": cp,
                "cert_gap": rec.get("cert_gap", np.nan), "bilin_err_pct": rec.get("bilin_err_pct", np.nan),
                "dual_bound": rec.get("dual_bound", np.nan), "surr_obj": rec.get("surr_obj", np.nan),
                "iters": len(valid),
            })

        # SCIP 10.0 60s
        t0_s = time.perf_counter()
        m_s = pyscipopt.Model("conv_b1_scip")
        m_s.hideOutput()
        m_s.setParam("limits/time", max_tl)
        m_s.setParam("limits/gap", 0.005)
        m_s.setParam("parallel/maxnthreads", 1)
        eh = _ScipTrajectoryRecorder(checkpoints, t0_s, is_min=False)
        m_s.includeEventhdlr(eh, "traj", "record trajectory")
        p_s, d_s, rterms = [], [], []
        for t in range(T):
            p_t = [m_s.addVar(f"p_{t}_{i}", lb=float(b_b.x_lb[i]), ub=float(b_b.x_ub[i])) for i in range(N)]
            p_s.append(p_t)
            prev = p_t
            for ell in range(net_b.num_hidden_layers):
                W, bv = net_b.weights[ell], net_b.biases[ell]
                pl, pu = b_b.pre_lb[ell], b_b.pre_ub[ell]
                nxt = []
                for j in range(W.shape[0]):
                    L_j, U_j = float(pl[j]), float(pu[j])
                    aff = pyscipopt.quicksum(float(W[j, idx]) * prev[idx] for idx in range(W.shape[1])) + float(bv[j])
                    if U_j <= 1e-9:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=0.0)
                    elif L_j >= -1e-9:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=max(0.0, L_j), ub=U_j)
                        m_s.addCons(hv == aff)
                    else:
                        hv = m_s.addVar(f"h_{t}_{ell}_{j}", lb=0.0, ub=U_j)
                        sig = m_s.addVar(f"sg_{t}_{ell}_{j}", vtype="B")
                        m_s.addCons(hv >= aff)
                        m_s.addCons(hv <= U_j * sig)
                        m_s.addCons(hv <= aff - L_j * (1.0 - sig))
                    nxt.append(hv)
                prev = nxt
            Wl, bl = net_b.weights[-1], net_b.biases[-1]
            d_t = []
            for i in range(N):
                di = m_s.addVar(f"d_{t}_{i}", lb=float(b_b.out_lb[i]), ub=float(b_b.out_ub[i]))
                m_s.addCons(di == pyscipopt.quicksum(float(Wl[i, idx]) * prev[idx] for idx in range(Wl.shape[1])) + float(bl[i]))
                d_t.append(di)
                rterms.append(p_t[i] * di)
            d_s.append(d_t)
        for t in range(T - 1):
            for i in range(N):
                m_s.addCons(p_s[t + 1][i] <= p_s[t][i])
        m_s.addCons(pyscipopt.quicksum(float(spec_b.p_max[i]) - p_s[t][i] for t in range(T) for i in range(N)) <= float(bud_xi))
        for i in range(N):
            m_s.addCons(pyscipopt.quicksum(d_s[t][i] for t in range(T)) <= float(inv_xi[i]))
        epi = m_s.addVar("epi", lb=-1e12, ub=1e12)
        m_s.addCons(epi <= pyscipopt.quicksum(rterms))
        m_s.setObjective(epi, "maximize")
        m_s.optimize()
        fin_p = float(m_s.getObjVal()) if m_s.getNSols() > 0 else np.nan
        fin_d = float(m_s.getDualbound()) if abs(m_s.getDualbound()) < 1e15 else np.nan
        for cp in checkpoints:
            p_v, d_v = eh.records.get(cp, (fin_p, fin_d))
            cg = max(0.0, d_v - p_v) / (abs(p_v) + 1e-6) if (np.isfinite(p_v) and np.isfinite(d_v)) else np.nan
            rows.append({
                "suite": "B1_Pricing_10SKU", "instance": inst, "method": "SCIP10", "checkpoint_s": cp,
                "cert_gap": cg, "bilin_err_pct": 0.0, "dual_bound": d_v, "surr_obj": p_v, "iters": 1,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "convergence_60s.csv", index=False)
    print(df.groupby(["suite", "method", "checkpoint_s"])[["cert_gap", "bilin_err_pct", "iters"]].mean().to_string())
    return df


# =============================================================================
# 4. EMPIRICAL EPS_HAT VS 10,000-SAMPLE MAX ERROR AUDIT
# =============================================================================

def run_eps_audit() -> None:
    print("\n=== Empirical eps_hat vs 10,000-Sample Max Discrepancy Audit ===")
    audit = {}
    # Suite A1 (Seed 42)
    spec_a = make_energy_mpc_instance(6, 6, 42)
    t_a, _, _ = fit_energy_mpc_teacher(spec_a, n_train=4500, epochs=300, seed=42)
    poly_a = spec_a.period_polytope()
    X_pa = poly_a.sample(4000, rng=np.random.default_rng(45), boundary_fraction=0.3, thin=5)
    lb_a, ub_a = poly_a.tight_box_bounds()
    m_a, s_a = distill_ptd(X_pa, evaluate_teacher(t_a, X_pa), lb_a, ub_a, hidden_dims=(24, 24), epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=42)
    net_a = extract_relu_net(m_a, **s_a)
    cert_a = verify_epsilon_sampling_pgd(lambda X: spec_a.true_marginal_cost(X), net_a, poly_a, n_samples=2000, n_pgd_restarts=8, pgd_steps=15, seed=42)
    X10_a = poly_a.sample(10000, rng=np.random.default_rng(999), boundary_fraction=0.35, thin=4)
    emp_a = float(np.max(np.abs(spec_a.true_marginal_cost(X10_a) - net_a.predict(X10_a))))
    audit["A1_Energy_T6"] = {"eps_hat_pgd": cert_a.eps_max, "emp_10k_linf": emp_a, "rmse_10k": float(np.sqrt(np.mean((spec_a.true_marginal_cost(X10_a) - net_a.predict(X10_a)) ** 2)))}

    # Suite B1 (Seed 42)
    spec_b = make_pricing_instance(10, 4, 42, 5)
    t_b, _, _ = fit_pricing_teacher(spec_b, n_train=4500, epochs=300, seed=42)
    poly_b = spec_b.period_polytope()
    X_pb = poly_b.sample(4000, rng=np.random.default_rng(46), boundary_fraction=0.3, thin=5)
    lb_b, ub_b = poly_b.tight_box_bounds()
    m_b, s_b = distill_ptd(X_pb, evaluate_teacher(t_b, X_pb), lb_b, ub_b, hidden_dims=(28, 28), epochs=400, lambda_tri=1.5e-3, lambda_palign=0.0, lambda_l1=1e-4, seed=42)
    net_b = extract_relu_net(m_b, **s_b)
    cert_b = verify_epsilon_sampling_pgd(lambda X: spec_b.true_demand(X), net_b, poly_b, n_samples=2000, n_pgd_restarts=8, pgd_steps=15, seed=42)
    X10_b = poly_b.sample(10000, rng=np.random.default_rng(999), boundary_fraction=0.35, thin=4)
    emp_b = float(np.max(np.abs(spec_b.true_demand(X10_b) - net_b.predict(X10_b))))
    audit["B1_Pricing_10SKU"] = {
        "eps_hat_pgd": cert_b.eps_max,
        "eps_per_sku_mean": float(np.mean(cert_b.eps_per_output)),
        "eps_per_sku_min": float(np.min(cert_b.eps_per_output)),
        "eps_per_sku_max": float(np.max(cert_b.eps_per_output)),
        "emp_10k_linf": emp_b,
        "rmse_10k": float(np.sqrt(np.mean((spec_b.true_demand(X10_b) - net_b.predict(X10_b)) ** 2))),
    }
    (OUT_DIR / "eps_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


def main() -> None:
    t0 = time.perf_counter()
    rerun_suite_c_with_complete_omlt(n_instances=20, time_limit=2.0)
    run_suite_d2_multilayer_cdmr(n_instances=15)
    run_eps_audit()
    run_60s_convergence_study(n_inst=5, max_tl=60.0)
    print(f"\nAll Round 2 targeted experiments finished in {time.perf_counter() - t0:.1f}s!")


if __name__ == "__main__":
    main()
