"""Offline epsilon-discrepancy verifier for Theorem 1 global optimality certificates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import time
import numpy as np

from nmc.compile.psplit import HighsModelBuilder, add_relu_network_to_highs
from nmc.polytope import OperationalPolytope
from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import compute_polytope_crown_bounds


@dataclass
class EpsilonCertificate:
    """Offline discrepancy certificate sup_{x in X} ||f_teacher(x) - f_hat(x)||_inf."""

    eps_max: float                # Worst-case L_inf discrepancy found / certified
    eps_per_output: np.ndarray    # Per-output worst-case |f_teacher_i - f_hat_i|
    rmse: float                   # Holdout RMSE over X
    r2: float                     # Holdout R^2 over X
    worst_point: np.ndarray       # Input x in X achieving eps_max
    method: str                   # "sampling_pgd" or "exact_milp"
    elapsed_s: float


def verify_epsilon_sampling_pgd(
    teacher_fn: Callable[[np.ndarray], np.ndarray],
    student: ExtractedReLUNet,
    polytope: OperationalPolytope,
    n_samples: int = 4000,
    n_pgd_restarts: int = 16,
    pgd_steps: int = 25,
    seed: int = 42,
) -> EpsilonCertificate:
    """Estimate tight worst-case discrepancy sup_{x in X} ||f_teacher(x) - f_hat(x)||_inf.

    Stage 1: Dense Hit-and-Run sampling (interior + boundary) inside X.
    Stage 2: Multi-start finite-difference projected gradient ascent (PGD) from the
             highest-error candidates, projected onto X via box clipping + halfspace projection.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    X = polytope.sample(n_samples, rng=rng, boundary_fraction=0.35, thin=5)
    Y_t = np.atleast_2d(teacher_fn(X))
    if Y_t.shape[0] != len(X):
        Y_t = Y_t.reshape(len(X), -1)
    Y_s = student.predict(X)
    if Y_s.ndim == 1:
        Y_s = Y_s[:, None]

    abs_err = np.abs(Y_t - Y_s)
    point_linf = np.max(abs_err, axis=1)

    mse = float(np.mean((Y_t - Y_s) ** 2))
    rmse = float(np.sqrt(mse))
    ss_tot = float(np.sum((Y_t - np.mean(Y_t, axis=0)) ** 2))
    r2 = 1.0 - float(np.sum((Y_t - Y_s) ** 2)) / (ss_tot + 1e-12)

    eps_per_out = np.max(abs_err, axis=0).copy()
    best_idx = int(np.argmax(point_linf))
    worst_x = X[best_idx].copy()
    eps_max = float(point_linf[best_idx])

    # Stage 2: Projected gradient ascent from top-k error points inside X
    top_indices = np.argsort(point_linf)[-n_pgd_restarts:]
    step_scale = 0.05 * (polytope.ub - polytope.lb)
    fd_eps = 1e-4 * (polytope.ub - polytope.lb)

    def _project(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, polytope.lb, polytope.ub)
        if polytope.A_ub is not None and polytope.b_ub is not None:
            for _ in range(5):
                viol = polytope.A_ub @ xc - polytope.b_ub
                worst_c = int(np.argmax(viol))
                if viol[worst_c] <= 1e-9:
                    break
                a = polytope.A_ub[worst_c]
                xc = xc - (viol[worst_c] / (float(np.dot(a, a)) + 1e-12)) * a
                xc = np.clip(xc, polytope.lb, polytope.ub)
        return xc

    for idx in top_indices:
        x = X[idx].copy()
        for step in range(pgd_steps):
            y_t = np.asarray(teacher_fn(x[None, :]), dtype=np.float64).reshape(-1)
            y_s = student.predict(x).reshape(-1)
            diff = y_t - y_s
            k_out = int(np.argmax(np.abs(diff)))
            cur_err = abs(float(diff[k_out]))
            if cur_err > eps_per_out[k_out] and polytope.contains(x)[0]:
                eps_per_out[k_out] = cur_err
            if cur_err > eps_max and polytope.contains(x)[0]:
                eps_max = cur_err
                worst_x = x.copy()

            # Finite-difference gradient of |diff[k_out]|
            grad = np.zeros_like(x)
            sign = 1.0 if diff[k_out] >= 0.0 else -1.0
            for d in range(polytope.dim):
                xp = x.copy()
                xp[d] = min(polytope.ub[d], x[d] + fd_eps[d])
                dx = xp[d] - x[d]
                if dx < 1e-12:
                    continue
                yt_p = np.asarray(teacher_fn(xp[None, :]), dtype=np.float64).reshape(-1)[k_out]
                ys_p = student.predict(xp).reshape(-1)[k_out]
                grad[d] = sign * ((yt_p - ys_p) - diff[k_out]) / dx

            gnorm = float(np.linalg.norm(grad))
            if gnorm < 1e-12:
                break
            lr = step_scale / (1.0 + 0.15 * step)
            x = _project(x + lr * (grad / gnorm))

    return EpsilonCertificate(
        eps_max=eps_max,
        eps_per_output=eps_per_out,
        rmse=rmse,
        r2=r2,
        worst_point=worst_x,
        method="sampling_pgd",
        elapsed_s=time.perf_counter() - t0,
    )


def verify_epsilon_exact_milp(
    ref_net: ExtractedReLUNet,
    student: ExtractedReLUNet,
    polytope: OperationalPolytope,
    time_limit_per_output: float = 5.0,
) -> EpsilonCertificate:
    """Exact MILP certification of sup_{x in X} ||ref_net(x) - student(x)||_inf for ReLU reference nets."""
    t0 = time.perf_counter()
    assert ref_net.in_dim == student.in_dim and ref_net.out_dim == student.out_dim

    b_ref = compute_polytope_crown_bounds(ref_net, polytope, use_polytope_lp=True)
    b_stu = compute_polytope_crown_bounds(student, polytope, use_polytope_lp=True)

    eps_per_out = np.zeros(student.out_dim, dtype=np.float64)
    worst_x = polytope.chebyshev_center()
    eps_max = 0.0

    for k in range(student.out_dim):
        for sign in (1.0, -1.0):
            mb = HighsModelBuilder(sense="maximize")
            x_vars = [mb.add_var(float(b_ref.x_lb[i]), float(b_ref.x_ub[i])) for i in range(polytope.dim)]
            if polytope.A_ub is not None and polytope.b_ub is not None:
                for r in range(polytope.A_ub.shape[0]):
                    mb.add_le(x_vars, polytope.A_ub[r].tolist(), float(polytope.b_ub[r]))
            h_ref = add_relu_network_to_highs(mb, ref_net, x_vars, b_ref, formulation="bigm", prefix="ref")
            h_stu = add_relu_network_to_highs(mb, student, x_vars, b_stu, formulation="bigm", prefix="stu")
            mb.col_cost[h_ref.y_vars[k]] = sign
            mb.col_cost[h_stu.y_vars[k]] = -sign
            res = mb.solve(time_limit=time_limit_per_output, mip_rel_gap=1e-4)
            # Use dual bound (valid certified upper bound even if time limit hit!)
            cert_val = float(res.best_bound) if np.isfinite(res.best_bound) else float(res.objective)
            if cert_val > eps_per_out[k]:
                eps_per_out[k] = cert_val
            if cert_val > eps_max and res.primal is not None:
                eps_max = cert_val
                worst_x = np.array([res.primal[i] for i in x_vars], dtype=np.float64)

    # Also compute sample RMSE/R2 for summary reporting
    X_s = polytope.sample(500, rng=np.random.default_rng(0))
    Yr, Ys = ref_net.predict(X_s), student.predict(X_s)
    rmse = float(np.sqrt(np.mean((Yr - Ys) ** 2)))
    r2 = 1.0 - float(np.sum((Yr - Ys) ** 2)) / (float(np.sum((Yr - np.mean(Yr, axis=0)) ** 2)) + 1e-12)

    return EpsilonCertificate(
        eps_max=eps_max,
        eps_per_output=eps_per_out,
        rmse=rmse,
        r2=r2,
        worst_point=worst_x,
        method="exact_milp",
        elapsed_s=time.perf_counter() - t0,
    )
