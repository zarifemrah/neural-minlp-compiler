"""Test Problem 1: Coupled Nonlinear Multi-Product Markdown Pricing (10 SKUs, 4 Periods)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from nmc.polytope import OperationalPolytope
from nmc.teachers.models import SmoothTeacherMLP, train_smooth_teacher


@dataclass
class PricingProblemSpec:
    """Specification of a multi-product, multi-period nonlinear markdown pricing instance."""

    n_skus: int
    n_periods: int
    p_min: np.ndarray            # shape (n_skus,)
    p_max: np.ndarray            # shape (n_skus,)
    base_demand: np.ndarray      # shape (n_skus,)
    own_elasticity: np.ndarray   # shape (n_skus,) negative
    cross_matrix: np.ndarray     # shape (n_skus, n_skus) zero diagonal, positive cannibalization
    inventory_cap: np.ndarray    # shape (n_skus,)
    markdown_budget: float       # upper bound on total markdown sum_{i,t} (p_max_i - p_{i,t})
    price_ladder: np.ndarray | None = None  # optional shape (n_skus, n_rungs)

    def true_demand(self, p: np.ndarray) -> np.ndarray:
        """Ground-truth nonlinear demand d(p) with psychological price-threshold cliffs,
        nested-logit cross-SKU cannibalization, and saturation.

        Args:
            p: prices of shape (..., n_skus).
        Returns:
            demand of shape (..., n_skus), strictly positive.
        """
        p = np.asarray(p, dtype=np.float64)
        p_ref = 0.5 * (self.p_min + self.p_max)
        p_norm = (p - self.p_min) / (self.p_max - self.p_min + 1e-9)  # in [0, 1]
        log_ratio = np.log(np.clip(p, 0.1, None) / p_ref)

        # 1. Own-price elasticity + multi-tier psychological price-ending cliffs inside the active
        #    operational range + non-monotonic quality-signaling / promotional threshold kinks
        cliff1 = 1.0 / (1.0 + np.exp(16.0 * (p_norm - 0.35)))
        cliff2 = 1.0 / (1.0 + np.exp(16.0 * (p_norm - 0.72)))
        # Non-linear own-price ripple (e.g., odd-ending / promotional bundle kinks)
        promo_bump = 0.45 * np.maximum(0.0, 0.20 - np.abs(p_norm - 0.52)) / 0.20
        own_base = 0.20 + 0.25 * (1.0 - p_norm) + 0.70 * cliff1 + 0.70 * cliff2 + promo_bump

        # 2. Sharp comparison-shopping cross-SKU switching: shoppers jump when rival SKU j undercuts SKU i
        diff_mat = p_norm[..., :, None] - p_norm[..., None, :]  # (..., N, N): p_i - p_j
        switch_loss = np.sum(self.cross_matrix * np.maximum(0.0, diff_mat - 0.05), axis=-1)
        switch_gain = np.sum(self.cross_matrix * np.maximum(0.0, -diff_mat - 0.05), axis=-1)
        cross_mult = np.clip(1.0 - 0.95 * switch_loss + 0.55 * switch_gain, 0.30, 1.75)

        # Strictly positive, strongly non-quadratic demand
        d = self.base_demand * np.maximum(0.15, own_base * cross_mult)
        return d

    def period_polytope(self) -> OperationalPolytope:
        """Operational polytope for a single period's price vector p_t."""
        # Single-period markdown budget: average per-period markdown <= 1.25 * (budget / T)
        A_ub = np.array([-np.ones(self.n_skus, dtype=np.float64)])
        min_price_sum = float(np.sum(self.p_max) - min(self.markdown_budget, 0.85 * np.sum(self.p_max - self.p_min)))
        b_ub = np.array([-min_price_sum], dtype=np.float64)
        return OperationalPolytope(lb=self.p_min.copy(), ub=self.p_max.copy(), A_ub=A_ub, b_ub=b_ub)

    def full_horizon_polytope(self) -> OperationalPolytope:
        """Operational polytope over p = [p_{:,0}, ..., p_{:,T-1}] in R^{N*T}."""
        N, T = self.n_skus, self.n_periods
        lb = np.tile(self.p_min, T)
        ub = np.tile(self.p_max, T)

        rows = []
        rhs = []
        # 1. Price monotonicity: p_{i,t+1} - p_{i,t} <= 0
        for t in range(T - 1):
            for i in range(N):
                row = np.zeros(N * T, dtype=np.float64)
                row[(t + 1) * N + i] = 1.0
                row[t * N + i] = -1.0
                rows.append(row)
                rhs.append(0.0)

        # 2. Markdown budget: sum_{i,t} (p_max_i - p_{i,t}) <= markdown_budget
        #    => -sum_{i,t} p_{i,t} <= markdown_budget - T * sum_i p_max_i
        row_md = -np.ones(N * T, dtype=np.float64)
        rows.append(row_md)
        rhs.append(self.markdown_budget - T * float(np.sum(self.p_max)))

        return OperationalPolytope(
            lb=lb, ub=ub, A_ub=np.array(rows, dtype=np.float64), b_ub=np.array(rhs, dtype=np.float64)
        )


def make_pricing_instance(
    n_skus: int = 10,
    n_periods: int = 4,
    seed: int = 42,
    n_rungs: int = 5,
) -> PricingProblemSpec:
    """Generate a realistic coupled nonlinear markdown pricing instance."""
    rng = np.random.default_rng(seed)
    p_max = rng.uniform(8.0, 16.0, size=n_skus)
    p_min = p_max * rng.uniform(0.55, 0.70, size=n_skus)
    base_demand = rng.uniform(10.0, 25.0, size=n_skus)
    own_elasticity = -rng.uniform(1.4, 2.4, size=n_skus)

    # Sparse block-structured cross-SKU cannibalization (substitute groups)
    cross = np.zeros((n_skus, n_skus), dtype=np.float64)
    for i in range(n_skus):
        for j in range(n_skus):
            if i != j and (i // 3 == j // 3 or rng.random() < 0.2):
                cross[i, j] = rng.uniform(0.15, 0.45)

    # Inventory cap tight enough to bind on ~40-60% of SKUs
    mid_p = 0.5 * (p_min + p_max)
    # Approximate mid-price demand
    tmp_spec = PricingProblemSpec(
        n_skus=n_skus,
        n_periods=n_periods,
        p_min=p_min,
        p_max=p_max,
        base_demand=base_demand,
        own_elasticity=own_elasticity,
        cross_matrix=cross,
        inventory_cap=np.ones(n_skus),
        markdown_budget=1.0,
    )
    mid_d = tmp_spec.true_demand(mid_p)
    inventory_cap = n_periods * mid_d * rng.uniform(0.85, 1.15, size=n_skus)

    max_total_md = n_periods * float(np.sum(p_max - p_min))
    markdown_budget = max_total_md * rng.uniform(0.45, 0.65)

    price_ladder = np.linspace(0.0, 1.0, n_rungs)[None, :] * (p_max - p_min)[:, None] + p_min[:, None]

    return PricingProblemSpec(
        n_skus=n_skus,
        n_periods=n_periods,
        p_min=p_min,
        p_max=p_max,
        base_demand=base_demand,
        own_elasticity=own_elasticity,
        cross_matrix=cross,
        inventory_cap=inventory_cap,
        markdown_budget=markdown_budget,
        price_ladder=price_ladder,
    )


def fit_pricing_teacher(
    spec: PricingProblemSpec,
    n_train: int = 4000,
    epochs: int = 350,
    seed: int = 42,
) -> tuple[SmoothTeacherMLP, np.ndarray, np.ndarray]:
    """Train a 3x64 SiLU teacher demand network over the operational polytope + box."""
    rng = np.random.default_rng(seed)
    poly = spec.period_polytope()
    n_poly = int(0.75 * n_train)
    n_box = n_train - n_poly
    X_poly = poly.sample(n_poly, rng=rng, boundary_fraction=0.25, thin=5)
    X_box = rng.uniform(spec.p_min, spec.p_max, size=(n_box, spec.n_skus))
    X = np.vstack([X_poly, X_box])
    Y = spec.true_demand(X)

    teacher = train_smooth_teacher(
        X, Y, hidden_dims=(64, 64, 64), epochs=epochs, lr=3e-3, batch_size=256, seed=seed
    )
    return teacher, X, Y


def evaluate_teacher(teacher: SmoothTeacherMLP, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32)
        if hasattr(teacher, "x_mean"):
            x_t = (x_t - teacher.x_mean) / teacher.x_std
            y_t = teacher(x_t) * teacher.y_std + teacher.y_mean
        else:
            y_t = teacher(x_t)
        return y_t.numpy().astype(np.float64)
