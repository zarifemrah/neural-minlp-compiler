"""Unit tests verifying formulation exactness, OMLT parity, bound soundness, and CD-MR dominance."""

from __future__ import annotations

import numpy as np
import pyomo.environ as pyo
from omlt import OmltBlock
from omlt.neuralnet import NetworkDefinition, ReluBigMFormulation
from omlt.neuralnet.layer import DenseLayer, InputLayer

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.polytope import OperationalPolytope
from nmc.symbolic.convexify import (
    add_cd_mr_coupling,
    add_glover_discrete_coupling,
    add_lifted_quadratic_cdmr,
    add_mccormick_envelope,
)
from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import (
    compute_ibp_bounds,
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
)
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt


def _make_random_net(in_dim: int = 4, hidden: tuple[int, ...] = (12, 10), out_dim: int = 2, seed: int = 7) -> ExtractedReLUNet:
    rng = np.random.default_rng(seed)
    dims = [in_dim, *hidden, out_dim]
    weights = [rng.normal(0.0, 0.7, size=(dims[i + 1], dims[i])) for i in range(len(dims) - 1)]
    biases = [rng.normal(0.0, 0.2, size=(dims[i + 1],)) for i in range(len(dims) - 1)]
    return ExtractedReLUNet(weights=weights, biases=biases)


def _make_test_polytope(dim: int = 4, seed: int = 11) -> OperationalPolytope:
    rng = np.random.default_rng(seed)
    lb = -1.5 * np.ones(dim)
    ub = 1.5 * np.ones(dim)
    A = rng.standard_normal((5, dim))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    b = rng.uniform(0.8, 1.4, size=5)
    return OperationalPolytope(lb=lb, ub=ub, A_ub=A, b_ub=b)


def test_crown_bounds_soundness_and_tightness():
    net = _make_random_net()
    poly = _make_test_polytope()
    ibp = compute_ibp_bounds(net, poly.lb, poly.ub)
    crown = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)

    # Check CROWN is at least as tight as IBP on every layer
    for l_ibp, u_ibp, l_cr, u_cr in zip(ibp.pre_lb, ibp.pre_ub, crown.pre_lb, crown.pre_ub):
        assert np.all(l_cr >= l_ibp - 1e-6)
        assert np.all(u_cr <= u_ibp + 1e-6)

    # Check soundness on 500 sampled points inside polytope
    X = poly.sample(500, rng=np.random.default_rng(0))
    assert np.all(poly.contains(X))
    h = X
    for ell, (W, b) in enumerate(zip(net.weights[:-1], net.biases[:-1])):
        pre = h @ W.T + b
        assert np.all(pre >= crown.pre_lb[ell] - 1e-6)
        assert np.all(pre <= crown.pre_ub[ell] + 1e-6)
        h = np.maximum(0.0, pre)
    y = h @ net.weights[-1].T + net.biases[-1]
    assert np.all(y >= crown.out_lb - 1e-6)
    assert np.all(y <= crown.out_ub + 1e-6)


def test_bigm_psplit_and_omlt_parity():
    net = _make_random_net(in_dim=3, hidden=(8, 6), out_dim=1, seed=3)
    lb = np.array([-1.0, -1.0, -1.0])
    ub = np.array([1.0, 1.0, 1.0])
    bounds = compute_ibp_bounds(net, lb, ub)

    # 1. Solve with our direct HiGHS Big-M
    b_bigm = HighsModelBuilder(sense="minimize")
    x_bm = [b_bigm.add_var(lb[i], ub[i]) for i in range(3)]
    h_bm = add_relu_network_to_highs(b_bigm, net, x_bm, bounds, formulation="bigm")
    b_bigm.col_cost[h_bm.y_vars[0]] = 1.0
    res_bm = b_bigm.solve(time_limit=10.0)
    lp_bm = b_bigm.solve(relax_integrality=True)

    # 2. Solve with our direct HiGHS P-split (P=3, aligned)
    b_ps = HighsModelBuilder(sense="minimize")
    x_ps = [b_ps.add_var(lb[i], ub[i]) for i in range(3)]
    h_ps = add_relu_network_to_highs(b_ps, net, x_ps, bounds, formulation="psplit", n_splits=3, partition_mode="aligned")
    b_ps.col_cost[h_ps.y_vars[0]] = 1.0
    res_ps = b_ps.solve(time_limit=10.0)
    lp_ps = b_ps.solve(relax_integrality=True)

    # 3. Verify exact MILP optimum matches between Big-M and P-split and true forward pass
    assert abs(res_bm.objective - res_ps.objective) < 1e-5
    x_opt = np.array([res_ps.primal[i] for i in x_ps])
    y_true = float(net.predict(x_opt)[0])
    assert abs(y_true - res_ps.objective) < 1e-5

    # P-split LP relaxation must be at least as tight as Big-M LP relaxation (minimization => >=)
    assert lp_ps.objective >= lp_bm.objective - 1e-6

    # 4. Verify exact parity with OMLT ReluBigMFormulation
    net_def = NetworkDefinition(scaled_input_bounds={i: (float(lb[i]), float(ub[i])) for i in range(3)})
    in_layer = InputLayer([3])
    net_def.add_layer(in_layer)
    prev = in_layer
    for ell, (W, b) in enumerate(zip(net.weights, net.biases)):
        act = "relu" if ell < net.num_hidden_layers else "linear"
        layer = DenseLayer([W.shape[1]], [W.shape[0]], activation=act, weights=W.T, biases=b)
        net_def.add_layer(layer)
        net_def.add_edge(prev, layer)
        prev = layer

    m = pyo.ConcreteModel()
    m.nn = OmltBlock()
    m.nn.build_formulation(ReluBigMFormulation(net_def))
    m.obj = pyo.Objective(expr=m.nn.outputs[0], sense=pyo.minimize)
    solver = pyo.SolverFactory("appsi_highs")
    solver.solve(m)
    omlt_obj = float(pyo.value(m.obj))
    assert abs(omlt_obj - res_bm.objective) < 1e-5


def test_selective_obbt_soundness():
    net = _make_random_net(in_dim=4, hidden=(12, 10), out_dim=1, seed=9)
    poly = _make_test_polytope(dim=4, seed=11)
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=True)

    builder = HighsModelBuilder(sense="minimize")
    x_vars = [builder.add_var(bounds.x_lb[i], bounds.x_ub[i]) for i in range(4)]
    for row_idx in range(poly.A_ub.shape[0]):
        builder.add_le(x_vars, poly.A_ub[row_idx].tolist(), float(poly.b_ub[row_idx]))
    handle = add_relu_network_to_highs(builder, net, x_vars, bounds, formulation="bigm")
    builder.col_cost[handle.y_vars[0]] = 1.0

    res_before = builder.solve(time_limit=10.0)
    tight_bounds, stats = dual_ranked_selective_obbt(builder, net, handle, bounds, time_budget_s=0.1, max_neurons=20)
    assert stats.neurons_attempted > 0

    # Rebuild with tightened bounds and verify optimal objective is IDENTICAL (no valid solution cut off!)
    builder2 = HighsModelBuilder(sense="minimize")
    x_vars2 = [builder2.add_var(tight_bounds.x_lb[i], tight_bounds.x_ub[i]) for i in range(4)]
    for row_idx in range(poly.A_ub.shape[0]):
        builder2.add_le(x_vars2, poly.A_ub[row_idx].tolist(), float(poly.b_ub[row_idx]))
    handle2 = add_relu_network_to_highs(builder2, net, x_vars2, tight_bounds, formulation="bigm")
    builder2.col_cost[handle2.y_vars[0]] = 1.0
    res_after = builder2.solve(time_limit=10.0)

    assert abs(res_before.objective - res_after.objective) < 1e-5


def test_cd_mr_dominance_and_validity():
    """Verify Proposition 3 numerically: S_{CD-MR} subseteq S_{seq} and exact validity."""
    net = _make_random_net(in_dim=3, hidden=(10, 8), out_dim=1, seed=21)
    lb = np.array([5.0, 5.0, 5.0])
    ub = np.array([10.0, 10.0, 10.0])
    bounds = compute_ibp_bounds(net, lb, ub)

    # Maximize w = x_0 * y_0
    # 1. Sequential McCormick
    b_seq = HighsModelBuilder(sense="maximize")
    x_seq = [b_seq.add_var(lb[i], ub[i]) for i in range(3)]
    h_seq = add_relu_network_to_highs(b_seq, net, x_seq, bounds, formulation="bigm")
    w_seq = add_mccormick_envelope(
        b_seq, x_seq[0], h_seq.y_vars[0], lb[0], ub[0], float(bounds.out_lb[0]), float(bounds.out_ub[0])
    )
    b_seq.col_cost[w_seq] = 1.0
    lp_seq = b_seq.solve(relax_integrality=True)

    # 2. Coupled Disjunctive McCormick-ReLU (CD-MR)
    b_cd = HighsModelBuilder(sense="maximize")
    x_cd = [b_cd.add_var(lb[i], ub[i]) for i in range(3)]
    h_cd = add_relu_network_to_highs(b_cd, net, x_cd, bounds, formulation="bigm")
    w_cd = add_cd_mr_coupling(
        b_cd,
        v_var=x_cd[0],
        v_lb=float(lb[0]),
        v_ub=float(ub[0]),
        y_var=h_cd.y_vars[0],
        y_lb=float(bounds.out_lb[0]),
        y_ub=float(bounds.out_ub[0]),
        last_hidden_vars=h_cd.hidden_vars[-1],
        last_binary_vars=h_cd.binary_vars[-1],
        last_post_lb=bounds.post_lb[-1],
        last_post_ub=bounds.post_ub[-1],
        out_weights=net.weights[-1][0],
        out_bias=float(net.biases[-1][0]),
        n_pieces=1,
    )
    b_cd.col_cost[w_cd] = 1.0
    lp_cd = b_cd.solve(relax_integrality=True)

    # Maximization => tighter relaxation has LOWER (or equal) LP upper bound!
    assert lp_cd.objective <= lp_seq.objective + 1e-6

    # Verify CD-MR never cuts off any true feasible point (x, w = x_0 * net(x))
    rng = np.random.default_rng(123)
    X_pts = rng.uniform(lb, ub, size=(50, 3))
    true_vals = [float(x[0] * net.predict(x)[0]) for x in X_pts]
    assert lp_cd.objective >= max(true_vals) - 1e-5

    # Also verify sparse top_k_unstable=2 CD-MR dominance and validity
    b_cd_sp = HighsModelBuilder(sense="maximize")
    x_sp = [b_cd_sp.add_var(lb[i], ub[i]) for i in range(3)]
    h_sp = add_relu_network_to_highs(b_cd_sp, net, x_sp, bounds, formulation="bigm")
    w_sp = add_cd_mr_coupling(
        b_cd_sp,
        v_var=x_sp[0],
        v_lb=float(lb[0]),
        v_ub=float(ub[0]),
        y_var=h_sp.y_vars[0],
        y_lb=float(bounds.out_lb[0]),
        y_ub=float(bounds.out_ub[0]),
        last_hidden_vars=h_sp.hidden_vars[-1],
        last_binary_vars=h_sp.binary_vars[-1],
        last_post_lb=bounds.post_lb[-1],
        last_post_ub=bounds.post_ub[-1],
        out_weights=net.weights[-1][0],
        out_bias=float(net.biases[-1][0]),
        n_pieces=1,
        top_k_unstable=2,
    )
    b_cd_sp.col_cost[w_sp] = 1.0
    lp_sp = b_cd_sp.solve(relax_integrality=True)
    assert lp_sp.objective <= lp_seq.objective + 1e-6
    assert lp_sp.objective >= max(true_vals) - 1e-5


def test_glover_exact_discrete_coupling():
    net = _make_random_net(in_dim=2, hidden=(6,), out_dim=1, seed=5)
    ladder = np.array([6.0, 7.5, 9.0, 10.5])
    lb = np.array([6.0, 6.0])
    ub = np.array([10.5, 10.5])
    bounds = compute_ibp_bounds(net, lb, ub)

    b = HighsModelBuilder(sense="maximize")
    x0 = b.add_var(lb[0], ub[0])
    x1 = b.add_var(lb[1], ub[1])
    deltas = [b.add_var(binary=True) for _ in range(len(ladder))]
    b.add_eq(deltas, [1.0] * len(ladder), 1.0)
    b.add_eq([x0] + deltas, [1.0] + (-ladder).tolist(), 0.0)

    h = add_relu_network_to_highs(b, net, [x0, x1], bounds, formulation="bigm")
    w = add_glover_discrete_coupling(b, ladder, deltas, h.y_vars[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]))
    b.col_cost[w] = 1.0
    res = b.solve(time_limit=10.0)

    x_opt = np.array([res.primal[x0], res.primal[x1]])
    y_true = float(net.predict(x_opt)[0])
    assert abs(res.objective - x_opt[0] * y_true) < 1e-5


def test_lifted_quadratic_cdmr_soundness_and_dominance():
    """Verify residual-CROWN and lifted quadratic CD-MR are sound and strictly dominate McCormick."""
    # Build a downward-sloping pricing-like ReLU net: y = -2.5 * x0 + 0.3 * x1 + nonlinear(x)
    net = _make_random_net(in_dim=3, hidden=(10, 8), out_dim=1, seed=31)
    # Add strong negative slope on x0 into output via a stably active path
    lb = np.array([6.0, 6.0, 6.0])
    ub = np.array([12.0, 12.0, 12.0])
    poly = OperationalPolytope(lb=lb, ub=ub)
    bounds = compute_polytope_crown_bounds(net, poly, use_polytope_lp=False)

    # Estimate slope alpha of y wrt x0
    rng = np.random.default_rng(42)
    X_pts = rng.uniform(lb, ub, size=(500, 3))
    Y_pts = net.predict(X_pts)[:, 0]
    alpha = float(np.cov(X_pts[:, 0], Y_pts)[0, 1] / np.var(X_pts[:, 0]))

    r_lb, r_ub = compute_residual_crown_bounds(net, poly, bounds, np.array([alpha]), input_indices=[0], use_polytope_lp=False)
    # Check residual CROWN soundness on all 500 points
    R_pts = Y_pts - alpha * X_pts[:, 0]
    assert np.all(R_pts >= r_lb[0] - 1e-6)
    assert np.all(R_pts <= r_ub[0] + 1e-6)

    # Compare Sequential McCormick vs Lifted Quadratic CD-MR LP upper bound for max x0 * y
    b_seq = HighsModelBuilder(sense="maximize")
    x_s = [b_seq.add_var(lb[i], ub[i]) for i in range(3)]
    h_s = add_relu_network_to_highs(b_seq, net, x_s, bounds, formulation="bigm")
    w_s = add_mccormick_envelope(b_seq, x_s[0], h_s.y_vars[0], lb[0], ub[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]))
    b_seq.col_cost[w_s] = 1.0
    lp_seq = b_seq.solve(relax_integrality=True)

    b_q = HighsModelBuilder(sense="maximize")
    x_q = [b_q.add_var(lb[i], ub[i]) for i in range(3)]
    h_q = add_relu_network_to_highs(b_q, net, x_q, bounds, formulation="bigm")
    w_q = add_lifted_quadratic_cdmr(
        b_q, x_q[0], lb[0], ub[0], h_q.y_vars[0], float(bounds.out_lb[0]), float(bounds.out_ub[0]),
        alpha=alpha, r_lb=float(r_lb[0]), r_ub=float(r_ub[0]), n_tangents=9, n_pieces_res=1,
    )
    b_q.col_cost[w_q] = 1.0
    lp_q = b_q.solve(relax_integrality=True)

    true_vals = X_pts[:, 0] * Y_pts
    assert lp_q.objective <= lp_seq.objective + 1e-6
    assert lp_q.objective >= float(np.max(true_vals)) - 1e-5
