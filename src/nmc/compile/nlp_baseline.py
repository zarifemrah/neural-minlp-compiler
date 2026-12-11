"""Multi-start smooth-teacher NLP (SLSQP with autograd) and SCIP spatial-B&B reference baselines."""

from __future__ import annotations

import time
import numpy as np
import torch
from scipy.optimize import minimize

from nmc.teachers.models import ExtractedReLUNet, SmoothTeacherMLP
from nmc.teachers.pricing import PricingProblemSpec, evaluate_teacher
from nmc.tighten.fast_bounds import compute_ibp_bounds


def solve_pricing_multistart_nlp(
    spec: PricingProblemSpec,
    teacher: SmoothTeacherMLP,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    n_starts: int = 5,
    time_limit: float = 1.0,
    seed: int = 42,
) -> dict:
    """Multi-start SLSQP directly on the smooth SiLU teacher (no global optimality certificate)."""
    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    rng = np.random.default_rng(seed)

    lb = np.tile(spec.p_min, T)
    ub = np.tile(spec.p_max, T)
    bounds = list(zip(lb.tolist(), ub.tolist()))

    def _teacher_val_and_jac(p_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_t = torch.tensor(p_flat.reshape(T, N), dtype=torch.float32, requires_grad=True)
        if hasattr(teacher, "x_mean"):
            x_n = (p_t - teacher.x_mean) / teacher.x_std
            d_t = teacher(x_n) * teacher.y_std + teacher.y_mean
        else:
            d_t = teacher(p_t)
        rev = (p_t * d_t).sum()
        rev.backward()
        return (
            d_t.detach().numpy().astype(np.float64),
            p_t.grad.detach().numpy().astype(np.float64).reshape(-1),
        )

    def obj_and_grad(p_flat: np.ndarray) -> tuple[float, np.ndarray]:
        d, g = _teacher_val_and_jac(p_flat)
        rev = float(np.sum(p_flat.reshape(T, N) * d))
        return -rev, -g

    # Linear constraints: monotonicity + markdown budget
    lin_rows = []
    lin_rhs = []
    for t in range(T - 1):
        for i in range(N):
            row = np.zeros(N * T)
            row[(t + 1) * N + i] = 1.0
            row[t * N + i] = -1.0
            lin_rows.append(row)
            lin_rhs.append(0.0)
    lin_rows.append(-np.ones(N * T))
    lin_rhs.append(float(markdown_budget - T * np.sum(spec.p_max)))
    A_lin = np.array(lin_rows, dtype=np.float64)
    b_lin = np.array(lin_rhs, dtype=np.float64)

    constraints = [
        {"type": "ineq", "fun": lambda x: b_lin - A_lin @ x, "jac": lambda x: -A_lin},
        {
            "type": "ineq",
            "fun": lambda x: inventory_cap - np.sum(evaluate_teacher(teacher, x.reshape(T, N)), axis=0),
        },
    ]

    best_rev = -np.inf
    best_p = None
    starts_done = 0
    for s in range(n_starts):
        if time.perf_counter() - t0 >= time_limit:
            break
        if s == 0:
            x0 = np.tile(spec.p_max, T)
        else:
            p0 = rng.uniform(spec.p_min, spec.p_max, size=(T, N))
            # Enforce monotonicity on initial guess
            p0 = np.sort(p0, axis=0)[::-1].copy()
            x0 = p0.reshape(-1)
        res = minimize(
            obj_and_grad,
            x0,
            method="SLSQP",
            jac=True,
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 60, "ftol": 1e-4},
        )
        starts_done += 1
        # Check feasibility of returned point
        p_cand = np.clip(res.x, lb, ub)
        d_cand = evaluate_teacher(teacher, p_cand.reshape(T, N))
        inv_viol = float(np.max(np.sum(d_cand, axis=0) - inventory_cap))
        lin_viol = float(np.max(A_lin @ p_cand - b_lin))
        if inv_viol <= 1e-2 and lin_viol <= 1e-2:
            rev = float(np.sum(p_cand.reshape(T, N) * d_cand))
            if rev > best_rev:
                best_rev = rev
                best_p = p_cand

    elapsed = time.perf_counter() - t0
    true_rev = np.nan
    if best_p is not None:
        P_sol = best_p.reshape(T, N)
        true_rev = float(np.sum(P_sol * spec.true_demand(P_sol)))

    return {
        "total_time": elapsed,
        "obj": best_rev if best_p is not None else np.nan,
        "true_rev": true_rev,
        "starts_done": starts_done,
        "has_global_cert": False,
    }


def solve_pricing_scip_minlp(
    spec: PricingProblemSpec,
    net: ExtractedReLUNet,
    inventory_cap: np.ndarray,
    markdown_budget: float,
    time_limit: float = 3.0,
) -> dict:
    """Direct SCIP spatial-B&B MINLP on continuous bilinear p * d_net(p) (Big-M + native quadratic)."""
    import pyscipopt

    t0 = time.perf_counter()
    N, T = spec.n_skus, spec.n_periods
    bounds = compute_ibp_bounds(net, spec.p_min, spec.p_max)

    m = pyscipopt.Model("pricing_minlp")
    m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    m.setParam("limits/gap", 0.005)

    p_vars = [[m.addVar(f"p_{t}_{i}", lb=float(spec.p_min[i]), ub=float(spec.p_max[i])) for i in range(N)] for t in range(T)]
    d_vars = []
    rev_terms = []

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

    # Linear objective via epigraph variable w_tot <= sum p_it * d_it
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
        "obj": obj,
        "mip_gap": gap,
        "true_rev": true_rev,
        "solved_1s": elapsed <= 1.0 and has_sol and gap <= 0.01,
    }
