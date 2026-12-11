"""End-to-end integration tests for SymPy graph pass, epsilon verifier, and NeuralMINLPCompiler API."""

from __future__ import annotations

import numpy as np
import sympy as sp

from nmc import NeuralMINLPCompiler, OperationalPolytope
from nmc.distill.verifier import verify_epsilon_exact_milp, verify_epsilon_sampling_pgd
from nmc.symbolic.graph_pass import analyze_symbolic_expression
from nmc.teachers.energy_mpc import make_energy_mpc_instance
from nmc.teachers.models import ExtractedReLUNet
from nmc.teachers.pricing import make_pricing_instance


def test_sympy_graph_pass_routing_and_rml():
    """Verify automatic coupling classification (Glover, Q-CDMR, Sparse CD-MR, RML) & SymPy equivalence."""
    v0, v1, v2, y0, y1, y2 = sp.symbols("v0 v1 v2 y0 y1 y2")
    expr = 5.0 + 2.0 * v0 + v0 * y0 + v1 * y1 + v2 * y2 + 0.5 * v0 * v1 * y0

    plan = analyze_symbolic_expression(
        expr,
        input_var_names=["v0", "v1", "v2"],
        output_var_names=["y0", "y1", "y2"],
        discrete_var_names={"v2"},
        sense="minimize",
        own_slopes={("v0", "y0"): 2.5, ("v1", "y1"): -1.5},  # v0 favorable (+), v1 unfavorable (-)
    )
    assert plan.verified_equivalent
    assert abs(plan.constant - 5.0) < 1e-12
    assert len(plan.linear_terms) == 1
    assert len(plan.rml_steps) == 2  # trilinear v0*v1*y0 -> 2 binary RML steps

    by_pair = {(bc.v_name, bc.y_name): bc.coupling_type for bc in plan.bilinear_couplings}
    assert by_pair[("v0", "y0")] == "lifted_quad_cdmr"
    assert by_pair[("v1", "y1")] == "sparse_cdmr"
    assert by_pair[("v2", "y2")] == "glover_discrete"


def test_epsilon_verifier_exact_milp_and_pgd():
    """Verify exact MILP verifier certifies >= sampling/PGD discrepancy on two ReLU nets."""
    rng = np.random.default_rng(7)
    W0 = rng.normal(0.0, 0.5, size=(6, 3))
    b0 = rng.normal(0.0, 0.1, size=(6,))
    W1 = rng.normal(0.0, 0.5, size=(2, 6))
    b1 = np.zeros(2)
    ref_net = ExtractedReLUNet([W0, W1], [b0, b1])
    stu_net = ExtractedReLUNet([W0 + 0.03 * rng.standard_normal(W0.shape), W1], [b0, b1])

    poly = OperationalPolytope(lb=-np.ones(3), ub=np.ones(3))
    cert_pgd = verify_epsilon_sampling_pgd(ref_net.predict, stu_net, poly, n_samples=400, n_pgd_restarts=6, pgd_steps=10)
    cert_milp = verify_epsilon_exact_milp(ref_net, stu_net, poly, time_limit_per_output=5.0)

    assert cert_milp.eps_max >= cert_pgd.eps_max - 1e-4
    assert cert_milp.eps_max > 0.0


def test_end_to_end_compile_offline_and_solve_online_energy():
    """End-to-end compile_offline() -> solve_online() on 4-unit Grid-Scale Energy Dispatch."""
    spec = make_energy_mpc_instance(n_units=4, n_periods=4, seed=11)
    poly = spec.period_polytope()

    in_names = [f"u{k}" for k in range(4)] + ["s"]
    out_names = [f"c{k}" for k in range(4)]
    syms = {nm: sp.Symbol(nm) for nm in in_names + out_names}
    obj_expr = sum(syms[f"u{k}"] * syms[f"c{k}"] for k in range(4))

    compiler = NeuralMINLPCompiler(hidden_dims=(24, 24), epochs=300, lambda_tri=1.5e-3, lambda_palign=0.0, seed=42)
    artifact = compiler.compile_offline(
        teacher_fn=spec.true_marginal_cost,
        polytope=poly,
        obj_expr=obj_expr,
        input_names=in_names,
        output_names=out_names,
        sense="minimize",
        n_distill_samples=2500,
        verify_eps=True,
    )

    assert artifact.plan.verified_equivalent
    assert all(bc.coupling_type == "lifted_quad_cdmr" for bc in artifact.plan.bilinear_couplings)
    assert artifact.epsilon_cert is not None and artifact.epsilon_cert.r2 >= 0.985

    report = artifact.solve_online(poly, obbt_budget_s=0.01, time_limit=2.0)
    assert report.x_opt is not None and report.y_opt is not None
    assert report.total_time_s < 0.5
    assert poly.contains(report.x_opt)[0]


def test_end_to_end_compile_offline_and_solve_online_pricing_glover():
    """End-to-end compile_offline() -> solve_online() with exact discrete Glover routing."""
    spec = make_pricing_instance(n_skus=4, n_periods=2, seed=13, n_rungs=4)
    poly = spec.period_polytope()

    in_names = [f"p{i}" for i in range(4)]
    out_names = [f"d{i}" for i in range(4)]
    syms = {nm: sp.Symbol(nm) for nm in in_names + out_names}
    obj_expr = sum(syms[f"p{i}"] * syms[f"d{i}"] for i in range(4))

    compiler = NeuralMINLPCompiler(hidden_dims=(16, 16), epochs=200, lambda_tri=4e-3, seed=42)
    artifact = compiler.compile_offline(
        teacher_fn=spec.true_demand,
        polytope=poly,
        obj_expr=obj_expr,
        input_names=in_names,
        output_names=out_names,
        sense="maximize",
        discrete_var_names=set(in_names),
        n_distill_samples=1500,
        verify_eps=True,
    )

    assert all(bc.coupling_type == "glover_discrete" for bc in artifact.plan.bilinear_couplings)
    ladders = {f"p{i}": spec.price_ladder[i] for i in range(4)}
    report = artifact.solve_online(poly, discrete_ladders=ladders, obbt_budget_s=0.01, time_limit=2.0)

    assert report.x_opt is not None
    # Verify exact bilinear equality at integer discrete ladder solution
    exact_net_rev = float(np.sum(report.x_opt * artifact.student_net.predict(report.x_opt)))
    assert abs(report.objective - exact_net_rev) < 1e-4
