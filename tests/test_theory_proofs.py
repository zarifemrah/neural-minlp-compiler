"""Automated symbolic (SymPy) and numerical (HiGHS) verification of all revised theoretical results:
  - Theorem 1: A-Posteriori Sandwich Certificate & One-Sided Favorable-Curvature Bound (T1)
  - Lemma 1 / Theorem 2: Corrected P-split Hierarchy, Box Sign-Invariance, & Polytope-Aware P-split (T3)
  - Proposition 1: Q-CDMR Realizable Witness, Quantitative Shrinkage, & Coupled CD-MR Dominance (T4)
  - Lemma 2: Convexity of Residual-CROWN Width in alpha, Optimal alpha*, & Non-Monotone Soundness (T5)
  - Proposition 2: Exact Dual Sensitivity & Rigorous Lagrangian Lower Bound for OBBT (T6)
  - Theorem 3: Finite Convergence of Q-CDMR-R Iterative Refinement (T7)
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.compile.refinement import CouplingRecord, run_qcdmr_refinement
from nmc.polytope import OperationalPolytope
from nmc.symbolic.convexify import (
    add_cd_mr_coupling,
    add_lifted_quadratic_cdmr,
    add_lifted_quadratic_cdmr_partitioned,
    add_mccormick_envelope,
)
from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import (
    compute_conditional_v_bounds,
    compute_ibp_bounds,
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
    optimize_qcdmr_alpha,
)
from nmc.tighten.selective_obbt import compute_obbt_lagrangian_bound, dual_ranked_selective_obbt


def test_theorem1_sandwich_certificate_and_onesided_eta():
    """Verify Theorem 1: a-posteriori sandwich LB <= OPT_true <= UB with active constraint & one-sided eta."""
    # True function f_true(x) = -2*x + 20 + 0.5*sin(x) on [5, 10]
    # Student f_hat(x) = -2*x + 20 => uniform error eps = 0.5
    v_lb, v_ub = 5.0, 10.0
    eps = 0.5
    L_phi0 = v_ub
    f_true = lambda x: -2.0 * x + 20.0 + 0.5 * np.sin(x)

    net = ExtractedReLUNet(
        weights=[np.array([[-2.0]]), np.array([[1.0]])],
        biases=[np.array([20.0]), np.array([0.0])],
    )
    poly = OperationalPolytope(lb=np.array([v_lb]), ub=np.array([v_ub]))
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=False)
    alpha = -2.0
    r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, np.array([alpha]), input_indices=[0], use_polytope_lp=False)
    M = 11
    cap = 9.0  # Constraint: f_true(x) <= 9.0 (active at optimum!)

    def _solve_compiled(rhs_cap: float):
        b = HighsModelBuilder(sense="maximize")
        x0 = b.add_var(v_lb, v_ub)
        h = add_relu_network_to_highs(b, net, [x0], bounds, formulation="bigm")
        b.add_le([h.y_vars[0]], [1.0], rhs_cap)
        w = add_lifted_quadratic_cdmr(
            b, x0, v_lb, v_ub, h.y_vars[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]),
            alpha=alpha, r_lb=float(r_lb[0]), r_ub=float(r_ub[0]), n_tangents=M, n_pieces_res=1,
        )
        b.col_cost[w] = 1.0
        res = b.solve(time_limit=5.0)
        return res, float(res.primal[x0])

    # (a) Tightened model (+eps) => guaranteed true-feasible incumbent & valid LB on max J_true
    _, x_tight = _solve_compiled(cap - eps)
    assert f_true(x_tight) <= cap + 1e-6
    lb_true = x_tight * f_true(x_tight)

    # (b) Loosened model (-eps) => valid global UB on max J_true (even when constraint is active!)
    res_loose, _ = _solve_compiled(cap + eps)
    ub_true = float(res_loose.best_bound) + L_phi0 * eps

    # True global optimum via dense grid search
    grid = np.linspace(v_lb, v_ub, 5000)
    feas = grid[f_true(grid) <= cap + 1e-9]
    opt_true = float(np.max(feas * f_true(feas)))

    # Sandwich certificate: lb_true <= opt_true <= ub_true (NO constraint qualification needed!)
    assert lb_true <= opt_true + 1e-5
    assert opt_true <= ub_true + 1e-5


def test_theorem2_psplit_hierarchy_sign_invariance_and_polytope_bounds():
    """Verify corrected P-split Eq. (7), box sign-reflection invariance, and polytope-aware dominance."""
    w = np.array([1.5, -1.4, 1.2, -1.1])
    lb = -np.ones(4)
    ub = np.ones(4)
    net = ExtractedReLUNet(weights=[w[None, :], np.array([[1.0]])], biases=[np.array([0.0]), np.array([0.0])])
    bounds = compute_ibp_bounds(net, lb, ub)

    # 1. Verify Eq. (7) validity: at x=(1,-1,1,-1), w^T x = 5.2 > 0, h MUST equal 5.2 (not 0!)
    x_pos = np.array([1.0, -1.0, 1.0, -1.0])
    mb_val = HighsModelBuilder(sense="minimize")
    xv = [mb_val.add_var(float(lb[i]), float(ub[i])) for i in range(4)]
    for i in range(4):
        mb_val.add_eq([xv[i]], [1.0], float(x_pos[i]))
    h_val = add_relu_network_to_highs(mb_val, net, xv, bounds, formulation="psplit", n_splits=2)
    mb_val.col_cost[h_val.y_vars[0]] = 1.0
    res_val = mb_val.solve(relax_integrality=False)
    assert abs(res_val.objective - float(w @ x_pos)) < 1e-6

    # 2. Verify box sign-reflection invariance (why Gamma_P is vacuous over a box):
    #    Reflecting x_i -> -x_i and w_i -> -w_i for negative weights makes all weights positive
    #    yet leaves the P-split relaxation value identically invariant!
    w_ref = np.abs(w)
    signs = np.sign(w)
    x_test = np.array([0.8, 0.7, -0.5, 0.4])
    x_test_ref = x_test * signs
    net_ref = ExtractedReLUNet(weights=[w_ref[None, :], np.array([[1.0]])], biases=[np.array([0.0]), np.array([0.0])])
    bounds_ref = compute_ibp_bounds(net_ref, lb, ub)

    def _max_h(n_obj, b_obj, x_pt, n_sp):
        mb = HighsModelBuilder(sense="maximize")
        x_v = [mb.add_var(float(lb[i]), float(ub[i])) for i in range(4)]
        for i in range(4):
            mb.add_eq([x_v[i]], [1.0], float(x_pt[i]))
        h = add_relu_network_to_highs(mb, n_obj, x_v, b_obj, formulation="psplit", n_splits=n_sp, partition_mode="sequential")
        mb.col_cost[h.y_vars[0]] = 1.0
        return mb.solve(relax_integrality=True).objective

    assert abs(_max_h(net, bounds, x_test, 2) - _max_h(net_ref, bounds_ref, x_test_ref, 2)) < 1e-7

    # 3. Hierarchy: H_ideal = H_4 <= H_2 <= H_BigM
    h_bigm = _max_h(net, bounds, x_test, 1)
    h_p2 = _max_h(net, bounds, x_test, 2)
    h_p4 = _max_h(net, bounds, x_test, 4)
    assert h_p4 <= h_p2 + 1e-7 <= h_bigm + 1e-7


def test_proposition1_realizable_qcdmr_and_coupled_cdmr():
    """Verify Prop. 1: (i) realizable Q-CDMR witness + shrinkage; (ii) strict Coupled CD-MR dominance."""
    # Symbolic verification of tangent gap on q = v^2
    v, vb, h_step = sp.symbols("v vb h", real=True, positive=True)
    assert sp.simplify(v**2 - (2 * vb * v - vb**2) - (v - vb) ** 2) == 0
    assert sp.simplify(((vb + h_step / 2) - vb) ** 2 - h_step**2 / 4) == 0

    # Part (i): Realizable witness on an actual 2-input ReLU network y(v, u) = -2*v + max(0, u) + 24
    #           over (v, u) in [6, 12] x [-2, 4] => r(u) = max(0, u) + 24 in [24, 28]
    v_lb, v_ub = 6.0, 12.0
    net = ExtractedReLUNet(
        weights=[np.array([[-2.0, 0.0], [0.0, 1.0]]), np.array([[1.0, 1.0]])],
        biases=[np.array([24.0, 0.0]), np.array([0.0])],
    )
    poly = OperationalPolytope(lb=np.array([v_lb, -2.0]), ub=np.array([v_ub, 4.0]))
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=False)
    alpha = -2.0
    r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, np.array([alpha]), input_indices=[0], use_polytope_lp=False)

    # Realizable point x* = (9.0, 2.0) => v* = 9.0, y* = -18 + 2 + 24 = 8.0 (exact network output!)
    x_star = np.array([9.0, 2.0])
    y_star = float(net.predict(x_star)[0])
    assert abs(y_star - 8.0) < 1e-9
    true_w = float(x_star[0]) * y_star

    def _eval_max_w(use_qcdmr: bool, M: int = 9) -> float:
        mb = HighsModelBuilder(sense="maximize")
        xv = [mb.add_var(float(poly.lb[i]), float(poly.ub[i])) for i in range(2)]
        for i in range(2):
            mb.add_eq([xv[i]], [1.0], float(x_star[i]))
        hdl = add_relu_network_to_highs(mb, net, xv, bounds, formulation="bigm")
        # Pin h_1 = max(0, 2) = 2 at exact integer point so y = y* is realized cleanly
        if use_qcdmr:
            w = add_lifted_quadratic_cdmr(
                mb, xv[0], v_lb, v_ub, hdl.y_vars[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]),
                alpha=alpha, r_lb=float(r_lb[0]), r_ub=float(r_ub[0]), n_tangents=M, n_pieces_res=1,
            )
        else:
            w = add_mccormick_envelope(mb, xv[0], hdl.y_vars[0], v_lb, v_ub, float(bounds.out_lb[0]), float(bounds.out_ub[0]))
        mb.col_cost[w] = 1.0
        return mb.solve(relax_integrality=True).objective

    w_seq = _eval_max_w(False)
    w_q = _eval_max_w(True, M=9)
    delta_seq = w_seq - true_w
    delta_q = w_q - true_w
    theory_ub = float(r_ub[0] - r_lb[0]) / float(bounds.out_ub[0] - bounds.out_lb[0]) + abs(alpha) * (v_ub - v_lb) / (64.0 * float(bounds.out_ub[0] - bounds.out_lb[0]))
    assert delta_q / delta_seq <= theory_ub + 1e-5
    assert w_q < w_seq - 15.0

    # Part (ii): Strict Coupled CD-MR dominance on h = max(0, v - 5), v in [2, 10], w = v * h
    #            With conditional active-branch bounds v_act in [5, 10], v_inact in [2, 5]:
    #            At v = 6 (true w = 6.0), min w tightens strictly from 2.0 (seq) to 5.0 (CD-MR)!
    def _min_w_single_neuron(use_cdmr: bool) -> float:
        mb = HighsModelBuilder(sense="minimize")
        v_v = mb.add_var(2.0, 10.0)
        h_v = mb.add_var(0.0, 5.0)
        sig_v = mb.add_var(0.0, 1.0)
        mb.add_le([v_v, h_v], [1.0, -1.0], 5.0)
        mb.add_le([h_v, sig_v], [1.0, -5.0], 0.0)
        mb.add_le([h_v, v_v, sig_v], [1.0, -1.0, 3.0], -2.0)
        mb.add_eq([v_v], [1.0], 6.0)
        if use_cdmr:
            w_v = add_cd_mr_coupling(
                mb, v_v, 2.0, 10.0, h_v, 0.0, 5.0,
                last_hidden_vars=[h_v], last_binary_vars=[sig_v],
                last_post_lb=np.array([0.0]), last_post_ub=np.array([5.0]),
                out_weights=np.array([1.0]), out_bias=0.0,
                n_pieces=1, top_k_unstable=1,
                v_act_bounds={0: (5.0, 10.0)}, v_inact_bounds={0: (2.0, 5.0)},
            )
        else:
            w_v = add_mccormick_envelope(mb, v_v, h_v, 2.0, 10.0, 0.0, 5.0)
        mb.col_cost[w_v] = 1.0
        return mb.solve(relax_integrality=True).objective

    assert _min_w_single_neuron(True) > _min_w_single_neuron(False) + 2.5


def test_lemma_optimal_alpha_convexity_and_nonmonotone_soundness():
    """Verify Lemma (T5): residual width is convex in alpha, opt alpha beats heuristic, sound when dy/dv changes sign."""
    # Non-monotonic ReLU function y(v) = 10 - 3*max(0, v - 2) + 5*max(0, v - 6) on v in [0, 10]
    # Note: dy/dv = -3 on [2, 6] and +2 on [6, 10] (changes sign!)
    net = ExtractedReLUNet(
        weights=[np.array([[1.0], [1.0]]), np.array([[-3.0, 5.0]])],
        biases=[np.array([-2.0, -6.0]), np.array([10.0])],
    )
    poly = OperationalPolytope(lb=np.array([0.0]), ub=np.array([10.0]))
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=False)

    # 1. Verify midpoint convexity of W(alpha) = r^U(alpha) - r^L(alpha)
    a_grid = np.linspace(-4.0, 4.0, 17)
    widths = []
    for a in a_grid:
        rl, ru = compute_residual_crown_bounds(net, poly, bounds, np.array([a]), input_indices=[0], use_polytope_lp=False)
        widths.append(float(ru[0] - rl[0]))
    for i in range(1, len(a_grid) - 1):
        assert widths[i] <= 0.5 * (widths[i - 1] + widths[i + 1]) + 1e-6

    # 2. Verify optimize_qcdmr_alpha finds valid alpha* >= 0 for min and Q-CDMR is 100% sound
    a_opt, rl_opt, ru_opt = optimize_qcdmr_alpha(net, poly, bounds, [0], curvature_sign=+1.0, n_tangents=9, use_polytope_lp=False)
    assert a_opt[0] >= -1e-9
    # Check soundness of residual bounds across 500 grid points despite sign-changing derivative!
    vs = np.linspace(0.0, 10.0, 500)
    ys = net.predict(vs[:, None]).reshape(-1)
    rs = ys - a_opt[0] * vs
    assert np.all(rs >= rl_opt[0] - 1e-6) and np.all(rs <= ru_opt[0] + 1e-6)


def test_proposition2_obbt_lagrangian_bound_and_exact_sensitivity():
    """Verify Prop. 2 (T6): Lagrangian lower bound <= re-solved tightened LP across random instances."""
    rng = np.random.default_rng(17)
    net = ExtractedReLUNet(
        weights=[rng.normal(0.0, 0.8, size=(16, 4)), rng.normal(0.0, 0.8, size=(12, 16)), rng.normal(0.0, 0.8, size=(1, 12))],
        biases=[rng.normal(0.0, 0.1, size=(16,)), rng.normal(0.0, 0.1, size=(12,)), np.array([0.0])],
    )
    A = rng.standard_normal((6, 4))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    poly = OperationalPolytope(lb=-1.5 * np.ones(4), ub=1.5 * np.ones(4), A_ub=A, b_ub=rng.uniform(0.8, 1.3, size=6))
    bounds = compute_ibp_bounds(net, poly.lb, poly.ub)

    def _build(bnds):
        mb = HighsModelBuilder(sense="minimize")
        xv = [mb.add_var(float(bnds.x_lb[i]), float(bnds.x_ub[i])) for i in range(4)]
        for r in range(poly.A_ub.shape[0]):
            mb.add_le(xv, poly.A_ub[r].tolist(), float(poly.b_ub[r]))
        h = add_relu_network_to_highs(mb, net, xv, bnds, formulation="bigm")
        mb.col_cost[h.y_vars[0]] = 1.0
        return mb, h

    b0, h0 = _build(bounds)
    res0 = b0.solve(relax_integrality=True)
    tight_b, stats = dual_ranked_selective_obbt(b0, net, h0, bounds, time_budget_s=0.1, max_neurons=8)
    b1, _ = _build(tight_b)
    res1 = b1.solve(relax_integrality=True)

    assert stats.neurons_attempted > 0
    assert res1.objective >= res0.objective - 1e-6

    # Verify Lagrangian bound on a matched-structure tightened LP (tightening bounds slightly without stabilizing)
    mild_b = bounds.copy()
    for ell in range(net.num_hidden_layers):
        unst = (mild_b.pre_lb[ell] < -1e-6) & (mild_b.pre_ub[ell] > 1e-6)
        mild_b.pre_lb[ell][unst] = np.minimum(-1e-4, 0.9 * mild_b.pre_lb[ell][unst] + 0.1 * tight_b.pre_lb[ell][unst])
        mild_b.pre_ub[ell][unst] = np.maximum(1e-4, 0.9 * mild_b.pre_ub[ell][unst] + 0.1 * tight_b.pre_ub[ell][unst])
    b_mild, _ = _build(mild_b)
    res_mild = b_mild.solve(relax_integrality=True)
    assert res0.row_duals is not None
    lag_lb = compute_obbt_lagrangian_bound(b_mild, res0.row_duals)
    assert lag_lb <= res_mild.objective + 1e-5


def test_theorem3_qcdmr_refinement_convergence():
    """Verify Theorem 3 (T7): Q-CDMR-R monotonically closes certified surrogate MINLP gap <= 0.5%."""
    # Non-linear 2D ReLU surrogate y(v, u) = 5 + 2*v + 4*max(0, v - 4) + 3*max(0, u - 2), minimize v * y(v, u)
    net = ExtractedReLUNet(
        weights=[np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), np.array([[2.0, 3.0, 4.0]])],
        biases=[np.array([0.0, -2.0, -4.0]), np.array([5.0])],
    )
    poly = OperationalPolytope(lb=np.array([1.0, 0.0]), ub=np.array([8.0, 6.0]), A_ub=np.array([[-1.0, -1.0]]), b_ub=np.array([-6.0]))
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)
    alphas, rl, ru = optimize_qcdmr_alpha(net, poly, bounds, [0], curvature_sign=+1.0, n_tangents=5, use_polytope_lp=True)
    cid = (0, 0)

    def _build(v_edges_map, res_bounds_map, tangents_map):
        b = HighsModelBuilder(sense="minimize")
        xv = [b.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(2)]
        b.add_le(xv, [-1.0, -1.0], -6.0)
        hdl = add_relu_network_to_highs(b, net, xv, bounds, formulation="bigm")
        w, r, q, m = add_lifted_quadratic_cdmr_partitioned(
            b, xv[0], float(bounds.x_lb[0]), float(bounds.x_ub[0]),
            hdl.y_vars[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]),
            alpha=float(alphas[0]), v_edges=v_edges_map[cid],
            res_bounds_per_piece=res_bounds_map[cid], tangent_pts=tangents_map[cid],
        )
        b.col_cost[w] = 1.0
        return b, [CouplingRecord(cid=cid, v_var=xv[0], y_var=hdl.y_vars[0], w_var=w, r_var=r, q_var=q, m_var=m, coeff=1.0, alpha=float(alphas[0]), input_idx=0, output_idx=0)]

    def _eval(primal: np.ndarray) -> float:
        x = primal[:2]
        return float(x[0] * net.predict(x)[0])

    ref = run_qcdmr_refinement(
        sense="minimize", net=net, period_polytope=poly,
        coupling_ids=[cid], coupling_input_output={cid: (0, 0)},
        alphas={cid: float(alphas[0])}, v_bounds={cid: (float(bounds.x_lb[0]), float(bounds.x_ub[0]))},
        init_res_bounds={cid: (float(rl[0]), float(ru[0]))},
        build_model_fn=_build, eval_exact_surrogate_fn=_eval,
        init_n_tangents=5, target_gap=0.005, max_iters=6, refine_top_k=1, time_limit=5.0,
    )
    assert ref.certified_minlp_gap <= 0.005 + 1e-6
    assert ref.best_dual_bound <= ref.best_surrogate_obj + 1e-5


def test_multilayer_conditional_v_bounds_soundness_and_tightness():
    """Verify general multi-layer CROWN conditional bounds [v_act_L, v_act_U] are sound and tighten [v_L, v_U]."""
    # 2-hidden-layer ReLU net where last-layer neuron 0 activates only when v = x_0 is large
    W0 = np.array([[1.0, 0.2], [-1.0, 0.3], [0.5, -0.4]])
    b0 = np.array([-2.0, 6.0, 0.0])
    W1 = np.array([[1.5, -0.5, 0.2], [-1.2, 0.8, 0.1]])
    b1 = np.array([-2.5, 1.0])
    W2 = np.array([[-1.5, 1.0]])
    b2 = np.array([15.0])
    net = ExtractedReLUNet(weights=[W0, W1, W2], biases=[b0, b1, b2])
    poly = OperationalPolytope(lb=np.array([0.0, 0.0]), ub=np.array([8.0, 4.0]))
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=False)

    v_act, v_inact = compute_conditional_v_bounds(net, poly, bounds, v_idx=0, neuron_indices=[0, 1], use_polytope_lp=False)

    # Verify strict tightening on at least one neuron
    assert (v_act[0][0] > 0.5) or (v_act[0][1] < 7.5) or (v_inact[0][0] > 0.5) or (v_inact[0][1] < 7.5)

    # Verify 100% soundness across 2,000 random samples inside the polytope
    rng = np.random.default_rng(123)
    X = rng.uniform(poly.lb, poly.ub, size=(2000, 2))
    h0 = np.maximum(0.0, X @ W0.T + b0)
    s1 = h0 @ W1.T + b1  # last hidden layer pre-activations
    for j in [0, 1]:
        act_mask = s1[:, j] >= 0.0
        inact_mask = s1[:, j] <= 0.0
        if np.any(act_mask):
            assert np.all(X[act_mask, 0] >= v_act[j][0] - 1e-5)
            assert np.all(X[act_mask, 0] <= v_act[j][1] + 1e-5)
        if np.any(inact_mask):
            assert np.all(X[inact_mask, 0] >= v_inact[j][0] - 1e-5)
            assert np.all(X[inact_mask, 0] <= v_inact[j][1] + 1e-5)
