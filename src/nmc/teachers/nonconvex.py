"""Test Problem 2: Standard Nonconvex 4D/6D Surrogate Benchmark + Linear Constraints."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from nmc.polytope import OperationalPolytope
from nmc.teachers.models import SmoothTeacherMLP, train_smooth_teacher


@dataclass
class NonconvexBenchmarkSpec:
    """Nonconvex test function f(x) minimized over operational polytope X."""

    dim: int
    name: str
    polytope: OperationalPolytope
    c_linear: np.ndarray  # linear cost term c^T x + f(x)

    def true_fn(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.name == "peaks_nd":
            # Smooth multi-modal generalization of Peaks / Ackley-like surface
            r2 = np.sum(X ** 2, axis=1)
            val = (
                3.0 * np.exp(-0.5 * r2) * np.cos(1.5 * X[:, 0] - 0.8 * X[:, 1])
                - 2.0 * np.exp(-0.4 * np.sum((X - 0.7) ** 2, axis=1))
                + 0.4 * np.sum(np.sin(1.8 * X), axis=1)
                + 0.25 * r2
            )
            return val[:, None]
        elif self.name == "rosenbrock_nd":
            val = np.sum(
                1.5 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + 0.5 * (1.0 - X[:, :-1]) ** 2,
                axis=1,
            )
            # Scale down to O(1-10)
            return (0.2 * val)[:, None]
        else:
            raise ValueError(f"Unknown benchmark name: {self.name}")


def make_nonconvex_benchmark(
    dim: int = 4,
    name: str = "peaks_nd",
    n_constraints: int = 6,
    seed: int = 42,
) -> NonconvexBenchmarkSpec:
    """Create a 4D/6D nonconvex surrogate optimization benchmark with coupled linear constraints."""
    rng = np.random.default_rng(seed)
    lb = -2.0 * np.ones(dim, dtype=np.float64)
    ub = 2.0 * np.ones(dim, dtype=np.float64)

    # Generate coupled linear constraints containing origin so polytope is non-empty and tight
    A_ub = rng.standard_normal((n_constraints, dim))
    A_ub /= np.linalg.norm(A_ub, axis=1, keepdims=True)
    # Random RHS between 0.9 and 1.8 so constraints cut off corners of [-2, 2]^d
    b_ub = rng.uniform(0.9, 1.8, size=n_constraints)
    polytope = OperationalPolytope(lb=lb, ub=ub, A_ub=A_ub, b_ub=b_ub)
    c_linear = rng.uniform(-0.5, 0.5, size=dim)

    return NonconvexBenchmarkSpec(dim=dim, name=name, polytope=polytope, c_linear=c_linear)


def fit_nonconvex_teacher(
    spec: NonconvexBenchmarkSpec,
    n_train: int = 4000,
    epochs: int = 350,
    seed: int = 42,
) -> tuple[SmoothTeacherMLP, np.ndarray, np.ndarray]:
    """Train a smooth 3x64 SiLU teacher over the benchmark polytope."""
    rng = np.random.default_rng(seed)
    X_poly = spec.polytope.sample(int(0.8 * n_train), rng=rng, boundary_fraction=0.25, thin=6)
    X_box = rng.uniform(spec.polytope.lb, spec.polytope.ub, size=(n_train - len(X_poly), spec.dim))
    X = np.vstack([X_poly, X_box])
    Y = spec.true_fn(X)
    teacher = train_smooth_teacher(
        X, Y, hidden_dims=(64, 64, 64), epochs=epochs, lr=3e-3, batch_size=256, seed=seed
    )
    return teacher, X, Y
