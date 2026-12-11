"""Unified end-to-end offline/online Neural-to-MINLP Compiler API (Section 2.2 & 3.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import time
import numpy as np
import sympy as sp

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.distill.ptd import distill_ptd
from nmc.distill.verifier import EpsilonCertificate, verify_epsilon_sampling_pgd
from nmc.polytope import OperationalPolytope
from nmc.symbolic.convexify import (
    add_cd_mr_coupling,
    add_glover_discrete_coupling,
    add_lifted_quadratic_cdmr,
    add_mccormick_envelope,
)
from nmc.symbolic.graph_pass import SymbolicCompilationPlan, analyze_symbolic_expression
from nmc.teachers.models import ExtractedReLUNet, extract_relu_net
from nmc.tighten.fast_bounds import (
    compute_polytope_crown_bounds,
    compute_residual_crown_bounds,
)
from nmc.tighten.selective_obbt import dual_ranked_selective_obbt


@dataclass
class OnlineSolveReport:
    """Result of an online millisecond-to-second compiled MILP solve."""

    status: str
    objective: float
    lp_objective: float
    root_lp_gap: float
    mip_gap: float
    prep_time_s: float
    solve_time_s: float
    total_time_s: float
    num_unstable: int
    node_count: int
    x_opt: np.ndarray | None
    y_opt: np.ndarray | None
    epsilon_cert: EpsilonCertificate | None = None


@dataclass
class CompiledSurrogateArtifact:
    """Reusable offline-compiled artifact for real-time online solves over varying X(xi)."""

    student_net: ExtractedReLUNet
    input_names: list[str]
    output_names: list[str]
    sense: str
    plan: SymbolicCompilationPlan
    own_slopes: dict[tuple[str, str], float]
    epsilon_cert: EpsilonCertificate | None
    formulation: str = "bigm"
    n_splits: int = 2
    psplit_top_k: int | None = 4
    n_tangents: int = 9
    cdmr_top_k: int = 3
    offline_time_s: float = 0.0

    def solve_online(
        self,
        polytope_xi: OperationalPolytope,
        discrete_ladders: dict[str, np.ndarray] | None = None,
        obbt_budget_s: float = 0.015,
        time_limit: float = 1.0,
        mip_rel_gap: float = 0.005,
        threads: int = 1,
    ) -> OnlineSolveReport:
        """Compile and solve for live online context X(xi) using the offline artifact."""
        t0 = time.perf_counter()
        ladders = discrete_ladders or {}
        d = self.student_net.in_dim
        m = self.student_net.out_dim
        assert polytope_xi.dim == d

        # 1. Fast polytope-seeded CROWN bound propagation
        bounds = compute_polytope_crown_bounds(self.student_net, polytope_xi, use_polytope_lp=True)

        # 2. Optional budgeted dual-ranked selective OBBT
        if obbt_budget_s > 0.0 and bounds.num_unstable > 6:
            b_tmp = HighsModelBuilder(sense=self.sense)
            x_tmp = [b_tmp.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i in range(d)]
            if polytope_xi.A_ub is not None and polytope_xi.b_ub is not None:
                for r in range(polytope_xi.A_ub.shape[0]):
                    b_tmp.add_le(x_tmp, polytope_xi.A_ub[r].tolist(), float(polytope_xi.b_ub[r]))
            h_tmp = add_relu_network_to_highs(
                b_tmp, self.student_net, x_tmp, bounds,
                formulation=self.formulation, n_splits=self.n_splits, psplit_top_k=self.psplit_top_k
            )
            # Proxy linear objective from plan linear terms + midpoint bilinear weights
            mid_x = 0.5 * (bounds.x_lb + bounds.x_ub)
            in_map = {nm: idx for idx, nm in enumerate(self.input_names)}
            out_map = {nm: idx for idx, nm in enumerate(self.output_names)}
            for lt in self.plan.linear_terms:
                if lt.var_name in in_map:
                    b_tmp.col_cost[x_tmp[in_map[lt.var_name]]] += lt.coeff
                elif lt.var_name in out_map:
                    b_tmp.col_cost[h_tmp.y_vars[out_map[lt.var_name]]] += lt.coeff
            for bc in self.plan.bilinear_couplings:
                if bc.v_input_idx is not None and bc.y_output_idx is not None:
                    b_tmp.col_cost[h_tmp.y_vars[bc.y_output_idx]] += bc.coeff * float(mid_x[bc.v_input_idx])
            bounds, _ = dual_ranked_selective_obbt(
                b_tmp, self.student_net, h_tmp, bounds, time_budget_s=obbt_budget_s, max_neurons=12
            )

        # 3. Precompute Residual-CROWN bounds for any lifted_quad_cdmr couplings
        quad_couplings = [bc for bc in self.plan.bilinear_couplings if bc.coupling_type == "lifted_quad_cdmr"]
        res_bounds_map: dict[tuple[int, int], tuple[float, float]] = {}
        if quad_couplings:
            # Group by unique (y_out_idx, v_in_idx)
            for bc in quad_couplings:
                assert bc.v_input_idx is not None and bc.y_output_idx is not None
                alpha_val = self.own_slopes[(bc.v_name, bc.y_name)]
                # Compute residual CROWN for all outputs simultaneously if 1-to-1, else per pair
                alpha_vec = np.zeros(m, dtype=np.float64)
                in_idx_vec = [0] * m
                alpha_vec[bc.y_output_idx] = alpha_val
                in_idx_vec[bc.y_output_idx] = bc.v_input_idx
                rl, ru = compute_residual_crown_bounds(
                    self.student_net, polytope_xi, bounds, alpha_vec, input_indices=in_idx_vec, use_polytope_lp=True
                )
                res_bounds_map[(bc.v_input_idx, bc.y_output_idx)] = (float(rl[bc.y_output_idx]), float(ru[bc.y_output_idx]))

        # 4. Assemble HiGHS MILP from SymbolicCompilationPlan
        builder = HighsModelBuilder(sense=self.sense)
        x_vars = [
            builder.add_var(float(bounds.x_lb[i]), float(bounds.x_ub[i]), name=self.input_names[i])
            for i in range(d)
        ]
        if polytope_xi.A_ub is not None and polytope_xi.b_ub is not None:
            for r in range(polytope_xi.A_ub.shape[0]):
                builder.add_le(x_vars, polytope_xi.A_ub[r].tolist(), float(polytope_xi.b_ub[r]))

        # Discrete ladder variables if provided
        delta_map: dict[str, list[int]] = {}
        for v_name, rungs in ladders.items():
            idx = self.input_names.index(v_name)
            R = len(rungs)
            d_vars = [builder.add_var(binary=True, name=f"del_{v_name}_{r}") for r in range(R)]
            builder.add_eq(d_vars, [1.0] * R, 1.0)
            builder.add_eq([x_vars[idx]] + d_vars, [1.0] + (-np.asarray(rungs, dtype=np.float64)).tolist(), 0.0)
            delta_map[v_name] = d_vars

        handle = add_relu_network_to_highs(
            builder, self.student_net, x_vars, bounds,
            formulation=self.formulation, n_splits=self.n_splits, psplit_top_k=self.psplit_top_k
        )

        # Map all named variables + bounds for linear, bilinear, and RML terms
        var_map: dict[str, int] = {nm: x_vars[i] for i, nm in enumerate(self.input_names)}
        var_bounds: dict[str, tuple[float, float]] = {
            nm: (float(bounds.x_lb[i]), float(bounds.x_ub[i])) for i, nm in enumerate(self.input_names)
        }
        for j, nm in enumerate(self.output_names):
            var_map[nm] = handle.y_vars[j]
            var_bounds[nm] = (float(bounds.out_lb[j]), float(bounds.out_ub[j]))

        for lt in self.plan.linear_terms:
            builder.col_cost[var_map[lt.var_name]] += lt.coeff

        disagg_cache: dict[tuple[int, int], int] = {}
        for idx_bc, bc in enumerate(self.plan.bilinear_couplings):
            v_id = var_map[bc.v_name]
            y_id = var_map[bc.y_name]
            v_lb, v_ub = var_bounds[bc.v_name]
            y_lb, y_ub = var_bounds[bc.y_name]

            if bc.coupling_type == "glover_discrete" and bc.v_name in delta_map:
                w_id = add_glover_discrete_coupling(
                    builder, ladders[bc.v_name], delta_map[bc.v_name], y_id, y_lb, y_ub, name=f"glov_{idx_bc}"
                )
            elif bc.coupling_type == "lifted_quad_cdmr" and bc.v_input_idx is not None and bc.y_output_idx is not None:
                rl, ru = res_bounds_map[(bc.v_input_idx, bc.y_output_idx)]
                w_id = add_lifted_quadratic_cdmr(
                    builder, v_id, v_lb, v_ub, y_id, y_lb, y_ub,
                    alpha=self.own_slopes[(bc.v_name, bc.y_name)], r_lb=rl, r_ub=ru,
                    n_tangents=self.n_tangents, n_pieces_res=1, name=f"qcd_{idx_bc}"
                )
            else:
                assert bc.y_output_idx is not None
                w_id = add_cd_mr_coupling(
                    builder, v_id, v_lb, v_ub, y_id, y_lb, y_ub,
                    last_hidden_vars=handle.hidden_vars[-1],
                    last_binary_vars=handle.binary_vars[-1],
                    last_post_lb=bounds.post_lb[-1],
                    last_post_ub=bounds.post_ub[-1],
                    out_weights=self.student_net.weights[-1][bc.y_output_idx],
                    out_bias=float(self.student_net.biases[-1][bc.y_output_idx]),
                    n_pieces=1,
                    top_k_unstable=self.cdmr_top_k,
                    disagg_v_cache=disagg_cache,
                    name=f"cdmr_{idx_bc}",
                )
            builder.col_cost[w_id] += bc.coeff

        # Recursive McCormick DAG steps for higher-order multilinear terms
        for step in self.plan.rml_steps:
            l_id, r_id = var_map[step.left], var_map[step.right]
            l_lb, l_ub = var_bounds[step.left]
            r_lb, r_ub = var_bounds[step.right]
            aux_id = add_mccormick_envelope(builder, l_id, r_id, l_lb, l_ub, r_lb, r_ub, name=step.aux_name)
            corners = [l_lb * r_lb, l_lb * r_ub, l_ub * r_lb, l_ub * r_ub]
            var_map[step.aux_name] = aux_id
            var_bounds[step.aux_name] = (min(corners), max(corners))
        for rt in self.plan.rml_top_coeffs:
            builder.col_cost[var_map[rt.var_name]] += rt.coeff

        prep_time = time.perf_counter() - t0
        lp_res = builder.solve(relax_integrality=True, time_limit=time_limit)
        mip_res = builder.solve(relax_integrality=False, time_limit=time_limit, mip_rel_gap=mip_rel_gap, threads=threads)

        has_inc = np.isfinite(mip_res.objective) and abs(mip_res.objective) < 1e15
        obj_val = float(mip_res.objective + self.plan.constant) if has_inc else np.nan
        lp_val = float(lp_res.objective + self.plan.constant)
        root_gap = abs(obj_val - lp_val) / (abs(obj_val) + 1e-6) if has_inc else np.nan
        x_opt = np.array([mip_res.primal[i] for i in x_vars], dtype=np.float64) if (has_inc and mip_res.primal is not None) else None
        y_opt = np.array([mip_res.primal[i] for i in handle.y_vars], dtype=np.float64) if (has_inc and mip_res.primal is not None) else None

        return OnlineSolveReport(
            status=mip_res.status,
            objective=obj_val,
            lp_objective=lp_val,
            root_lp_gap=root_gap,
            mip_gap=mip_res.mip_gap if has_inc else np.nan,
            prep_time_s=prep_time,
            solve_time_s=mip_res.solve_time,
            total_time_s=prep_time + mip_res.solve_time,
            num_unstable=handle.num_unstable,
            node_count=mip_res.node_count,
            x_opt=x_opt,
            y_opt=y_opt,
            epsilon_cert=self.epsilon_cert,
        )


class NeuralMINLPCompiler:
    """Offline/online compiler turning black-box AI surrogates + SymPy couplings into tight MILPs."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (20, 20),
        n_splits: int = 2,
        lambda_tri: float = 4e-3,
        lambda_palign: float = 3e-4,
        lambda_l1: float = 1.5e-4,
        epochs: int = 350,
        seed: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.n_splits = n_splits
        self.lambda_tri = lambda_tri
        self.lambda_palign = lambda_palign
        self.lambda_l1 = lambda_l1
        self.epochs = epochs
        self.seed = seed

    def compile_offline(
        self,
        teacher_fn: Callable[[np.ndarray], np.ndarray],
        polytope: OperationalPolytope,
        obj_expr: sp.Expr,
        input_names: list[str],
        output_names: list[str],
        sense: str = "minimize",
        discrete_var_names: set[str] | None = None,
        n_distill_samples: int = 3000,
        verify_eps: bool = True,
        student_net: ExtractedReLUNet | None = None,
    ) -> CompiledSurrogateArtifact:
        """Offline compilation pass: PTD distillation + slope estimation + SymPy DAG pass + eps verification."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        if student_net is None:
            X_poly = polytope.sample(n_distill_samples, rng=rng, boundary_fraction=0.3, thin=5)
            Y_poly = np.atleast_2d(teacher_fn(X_poly))
            if Y_poly.shape[0] != len(X_poly):
                Y_poly = Y_poly.reshape(len(X_poly), -1)
            t_lb, t_ub = polytope.tight_box_bounds()
            model, stats = distill_ptd(
                X_poly, Y_poly, t_lb, t_ub,
                hidden_dims=self.hidden_dims, n_splits=self.n_splits, epochs=self.epochs,
                lambda_tri=self.lambda_tri, lambda_palign=self.lambda_palign, lambda_l1=self.lambda_l1,
                seed=self.seed,
            )
            student_net = extract_relu_net(model, **stats)

        # Estimate own-variable slopes alpha_{i,k} = d(y_i) / d(x_k) over X
        X_probe = polytope.sample(400, rng=np.random.default_rng(self.seed + 1), boundary_fraction=0.2, thin=4)
        Y0 = student_net.predict(X_probe)
        if Y0.ndim == 1:
            Y0 = Y0[:, None]
        own_slopes: dict[tuple[str, str], float] = {}
        eps_fd = 1e-3
        for k, v_name in enumerate(input_names):
            Xp = X_probe.copy()
            Xp[:, k] += eps_fd
            Yp = student_net.predict(Xp)
            if Yp.ndim == 1:
                Yp = Yp[:, None]
            for i, y_name in enumerate(output_names):
                own_slopes[(v_name, y_name)] = float(np.mean((Yp[:, i] - Y0[:, i]) / eps_fd))

        plan = analyze_symbolic_expression(
            obj_expr,
            input_var_names=input_names,
            output_var_names=output_names,
            discrete_var_names=discrete_var_names,
            sense=sense,
            own_slopes=own_slopes,
        )

        eps_cert = (
            verify_epsilon_sampling_pgd(teacher_fn, student_net, polytope, n_samples=1500, n_pgd_restarts=8, pgd_steps=15, seed=self.seed + 2)
            if verify_eps
            else None
        )

        return CompiledSurrogateArtifact(
            student_net=student_net,
            input_names=list(input_names),
            output_names=list(output_names),
            sense=sense,
            plan=plan,
            own_slopes=own_slopes,
            epsilon_cert=eps_cert,
            offline_time_s=time.perf_counter() - t0,
        )
