"""Suite A: Grid-Scale Microgrid & Battery/Thermal Energy Dispatch (MPC).

Receding-horizon optimal dispatch over K controllable DER/thermal/storage units and T periods:
  - Continuous power dispatch u_{k,t} in [u_min_k, u_max_k] (MW)
  - Battery state-of-charge s_t in [s_min, s_max] (MWh) with linear retention/efficiency dynamics
  - Discrete unit-commitment / high-power staging binaries z_{k,t} in {0, 1}
  - Ramp-rate limits |u_{k,t+1} - u_{k,t}| <= ramp_k and net-load balance
  - Learned nonlinear marginal cost / inverter-loss / degradation surrogate c_hat(u_t, s_t)
    coupled bilinearily in the dispatch cost objective: sum_{t,k} u_{k,t} * c_hat_k(u_t, s_t).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from nmc.polytope import OperationalPolytope
from nmc.teachers.models import SmoothTeacherMLP, train_smooth_teacher


@dataclass
class EnergyMPCSpec:
    """Specification of a multi-period microgrid & battery energy dispatch MPC problem."""

    n_units: int
    n_periods: int
    u_min: np.ndarray          # shape (K,)
    u_max: np.ndarray          # shape (K,)
    ramp_max: np.ndarray       # shape (K,)
    base_cost: np.ndarray      # shape (K,) $/MWh at nominal loading
    slope_cost: np.ndarray     # shape (K,) positive marginal cost slope wrt own loading
    congestion_mat: np.ndarray # shape (K, K) cross-unit transformer/grid congestion coupling
    fixed_commit_cost: np.ndarray  # shape (K,) $/period when unit is in high-output mode
    soc_min: float
    soc_max: float
    soc_init: float
    soc_retention: float       # gamma in (0.95, 1.0)
    base_load: np.ndarray      # shape (T,) MW net demand forecast

    def true_marginal_cost(self, x: np.ndarray) -> np.ndarray:
        """Ground-truth nonlinear marginal operating/degradation cost c(u, s) in $/MWh.

        Models non-smooth valve-point loading effects (Walters & Sheble, 1993),
        piecewise-kinked transformer/feeder congestion thresholds, and depth-of-discharge
        battery degradation cliffs so that neither linear nor quadratic regression can
        accurately fit the cost surface (requiring nonlinear ReLU surrogates).

        Args:
            x: concatenated [u_0..u_{K-1}, s] of shape (..., K + 1).
        Returns:
            marginal costs of shape (..., K), strictly positive.
        """
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        u = x[:, : self.n_units]
        s = x[:, self.n_units]  # shape (B,)

        u_norm = (u - self.u_min) / (self.u_max - self.u_min + 1e-9)  # in [0, 1]
        s_norm = (s - self.soc_min) / (self.soc_max - self.soc_min + 1e-9)  # in [0, 1]

        # 1. Rising heat-rate + piecewise-kinked valve-point loading & efficiency regime shifts
        #    (strong non-quadratic kinks that ReLU networks capture accurately while OLS/quad fail)
        valve_ripple = 0.45 * np.abs(np.sin(1.35 * np.pi * u_norm))
        high_load_kink = 0.95 * np.maximum(0.0, u_norm - 0.58)
        mid_load_kink = 0.55 * np.maximum(0.0, 0.30 - u_norm)
        own_nl = self.slope_cost * (0.85 * u_norm + valve_ripple + high_load_kink + mid_load_kink)

        # 2. Nonlinear thresholded feeder congestion (sharp thermal overload penalty above threshold)
        cong_raw = u_norm @ self.congestion_mat.T
        cong = 0.25 * cong_raw + 5.5 * np.maximum(0.0, cong_raw - 2.6)

        # 3. Asymmetric kinked battery DoD degradation (steep cliff below 35% or above 75% SoC)
        low_soc = np.maximum(0.0, 0.38 - s_norm)
        high_soc = np.maximum(0.0, s_norm - 0.72)
        soc_stress = (42.0 * low_soc + 34.0 * high_soc)[:, None]

        cost = self.base_cost + own_nl + cong + soc_stress
        return cost[0] if x.shape[0] == 1 else cost

    def period_polytope(self) -> OperationalPolytope:
        """Single-period operational polytope over [u_0..u_{K-1}, s] in R^{K+1}."""
        lb = np.concatenate([self.u_min, [self.soc_min]])
        ub = np.concatenate([self.u_max, [self.soc_max]])
        # Aggregate dispatch operating band: sum_k u_k in [0.65 * min_load, 1.35 * max_load]
        min_sum = float(max(np.sum(self.u_min), 0.70 * np.min(self.base_load)))
        max_sum = float(min(np.sum(self.u_max), 1.35 * np.max(self.base_load)))
        A_ub = np.zeros((2, self.n_units + 1), dtype=np.float64)
        A_ub[0, : self.n_units] = -1.0
        A_ub[1, : self.n_units] = 1.0
        b_ub = np.array([-min_sum, max_sum], dtype=np.float64)
        return OperationalPolytope(lb=lb, ub=ub, A_ub=A_ub, b_ub=b_ub)


def make_energy_mpc_instance(
    n_units: int = 6,
    n_periods: int = 6,
    seed: int = 42,
) -> EnergyMPCSpec:
    """Generate a realistic microgrid & battery energy dispatch MPC benchmark instance."""
    rng = np.random.default_rng(seed)
    u_min = rng.uniform(1.0, 3.0, size=n_units)
    u_max = u_min + rng.uniform(6.0, 12.0, size=n_units)
    ramp_max = 0.45 * (u_max - u_min)

    base_cost = rng.uniform(25.0, 48.0, size=n_units)
    slope_cost = rng.uniform(14.0, 28.0, size=n_units)

    # Sparse transformer / feeder congestion matrix (positive coupling)
    cong = np.zeros((n_units, n_units), dtype=np.float64)
    for i in range(n_units):
        for j in range(n_units):
            if i != j and (i // 2 == j // 2 or rng.random() < 0.25):
                cong[i, j] = rng.uniform(2.0, 6.0)

    fixed_commit_cost = rng.uniform(15.0, 40.0, size=n_units)

    soc_min = 10.0
    soc_max = 60.0
    soc_init = 35.0
    soc_retention = 0.98

    # Diurnal load curve feasible within aggregate dispatch + battery flexibility
    mid_cap = float(np.sum(0.5 * (u_min + u_max)))
    t_grid = np.linspace(0.0, np.pi, n_periods)
    base_load = mid_cap * (0.85 + 0.25 * np.sin(t_grid))

    return EnergyMPCSpec(
        n_units=n_units,
        n_periods=n_periods,
        u_min=u_min,
        u_max=u_max,
        ramp_max=ramp_max,
        base_cost=base_cost,
        slope_cost=slope_cost,
        congestion_mat=cong,
        fixed_commit_cost=fixed_commit_cost,
        soc_min=soc_min,
        soc_max=soc_max,
        soc_init=soc_init,
        soc_retention=soc_retention,
        base_load=base_load,
    )


def fit_energy_mpc_teacher(
    spec: EnergyMPCSpec,
    n_train: int = 4000,
    epochs: int = 300,
    seed: int = 42,
) -> tuple[SmoothTeacherMLP, np.ndarray, np.ndarray]:
    """Train a smooth 3x64 SiLU marginal-cost & degradation teacher over the MPC polytope."""
    rng = np.random.default_rng(seed)
    poly = spec.period_polytope()
    n_poly = int(0.75 * n_train)
    n_box = n_train - n_poly
    X_poly = poly.sample(n_poly, rng=rng, boundary_fraction=0.25, thin=5)
    X_box = rng.uniform(poly.lb, poly.ub, size=(n_box, poly.dim))
    X = np.vstack([X_poly, X_box])
    Y = spec.true_marginal_cost(X)

    teacher = train_smooth_teacher(
        X, Y, hidden_dims=(64, 64, 64), epochs=epochs, lr=3e-3, batch_size=256, seed=seed
    )
    return teacher, X, Y
