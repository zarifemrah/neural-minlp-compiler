"""Operational polytope X(xi), sampling, and polytope-seeded bound propagation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog


@dataclass
class OperationalPolytope:
    """Polytope X = {x in R^d : lb <= x <= ub, A_ub @ x <= b_ub}."""

    lb: np.ndarray
    ub: np.ndarray
    A_ub: np.ndarray | None = None
    b_ub: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.lb = np.asarray(self.lb, dtype=np.float64)
        self.ub = np.asarray(self.ub, dtype=np.float64)
        assert self.lb.ndim == 1 and self.lb.shape == self.ub.shape
        assert np.all(self.lb <= self.ub + 1e-12), "Invalid box bounds: lb > ub"
        if self.A_ub is not None:
            self.A_ub = np.asarray(self.A_ub, dtype=np.float64)
            self.b_ub = np.asarray(self.b_ub, dtype=np.float64)
            assert self.A_ub.ndim == 2 and self.A_ub.shape[1] == self.dim
            assert self.b_ub.shape == (self.A_ub.shape[0],)

    @property
    def dim(self) -> int:
        return int(self.lb.shape[0])

    def contains(self, X: np.ndarray, tol: float = 1e-7) -> np.ndarray:
        """Return boolean mask of points in X."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        ok = np.all((X >= self.lb - tol) & (X <= self.ub + tol), axis=1)
        if self.A_ub is not None and self.b_ub is not None:
            ok &= np.all(X @ self.A_ub.T <= self.b_ub + tol, axis=1)
        return ok

    def chebyshev_center(self) -> np.ndarray:
        """Compute Chebyshev center of the polytope for hit-and-run initialization."""
        d = self.dim
        # Variables: [x (d), r (1)] maximizing r => minimize -r
        c = np.zeros(d + 1, dtype=np.float64)
        c[-1] = -1.0

        rows = []
        rhs = []
        # Box constraints: x_i + r <= ub_i and -x_i + r <= -lb_i
        for i in range(d):
            row_u = np.zeros(d + 1)
            row_u[i] = 1.0
            row_u[-1] = 1.0
            rows.append(row_u)
            rhs.append(self.ub[i])

            row_l = np.zeros(d + 1)
            row_l[i] = -1.0
            row_l[-1] = 1.0
            rows.append(row_l)
            rhs.append(-self.lb[i])

        if self.A_ub is not None and self.b_ub is not None:
            norms = np.linalg.norm(self.A_ub, axis=1)
            for a, b, nrm in zip(self.A_ub, self.b_ub, norms):
                if nrm < 1e-12:
                    continue
                row = np.zeros(d + 1)
                row[:d] = a
                row[-1] = nrm
                rows.append(row)
                rhs.append(b)

        bounds = [(float(self.lb[i]), float(self.ub[i])) for i in range(d)] + [(0.0, None)]
        res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=bounds, method="highs")
        if res.success:
            return res.x[:d]
        return 0.5 * (self.lb + self.ub)

    def sample(
        self,
        n_samples: int,
        rng: np.random.Generator | None = None,
        boundary_fraction: float = 0.25,
        thin: int = 10,
    ) -> np.ndarray:
        """Sample interior and boundary points from X using Hit-and-Run MCMC."""
        if rng is None:
            rng = np.random.default_rng(42)
        d = self.dim
        if self.A_ub is None or self.A_ub.shape[0] == 0:
            pts = rng.uniform(self.lb, self.ub, size=(n_samples, d))
            return pts

        # Build unified H-representation: H @ x <= h
        I_d = np.eye(d, dtype=np.float64)
        H = np.vstack([I_d, -I_d, self.A_ub])
        h = np.concatenate([self.ub, -self.lb, self.b_ub])

        x = self.chebyshev_center()
        n_burn = 50 * d
        n_boundary = int(n_samples * boundary_fraction)
        n_interior = n_samples - n_boundary
        samples = np.empty((n_samples, d), dtype=np.float64)

        total_steps = n_burn + n_samples * thin
        out_idx = 0
        for step in range(total_steps):
            direction = rng.standard_normal(d)
            nrm = np.linalg.norm(direction)
            if nrm < 1e-12:
                continue
            direction /= nrm

            # Solve H (x + t * direction) <= h  =>  (H d) t <= h - H x
            slack = h - H @ x
            denom = H @ direction

            pos = denom > 1e-12
            neg = denom < -1e-12
            t_max = float(np.min(slack[pos] / denom[pos])) if np.any(pos) else 0.0
            t_min = float(np.max(slack[neg] / denom[neg])) if np.any(neg) else 0.0
            if t_max < t_min:
                continue

            if step >= n_burn and (step - n_burn) % thin == 0:
                if out_idx < n_interior:
                    t = rng.uniform(t_min, t_max)
                    x = x + t * direction
                    samples[out_idx] = x
                else:
                    # Push near boundary along chord
                    edge = t_max if rng.random() < 0.5 else t_min
                    alpha = rng.uniform(0.95, 1.0)
                    t_b = alpha * edge
                    samples[out_idx] = x + t_b * direction
                    # Move chain to interior point so it doesn't stick
                    x = x + rng.uniform(t_min, t_max) * direction
                out_idx += 1
                if out_idx >= n_samples:
                    break
            else:
                x = x + rng.uniform(t_min, t_max) * direction

        return samples

    def linear_bounds(self, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute exact min and max of W @ x + b over X using HiGHS LP.

        Falls back to interval arithmetic if A_ub is None.
        """
        W = np.asarray(W, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if self.A_ub is None or self.A_ub.shape[0] == 0:
            W_pos = np.maximum(W, 0.0)
            W_neg = np.minimum(W, 0.0)
            lb = W_pos @ self.lb + W_neg @ self.ub + b
            ub = W_pos @ self.ub + W_neg @ self.lb + b
            return lb, ub

        import highspy

        m, d = W.shape
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)

        # Add variables with box bounds
        inf = highspy.kHighsInf
        for i in range(d):
            h.addVar(float(self.lb[i]), float(self.ub[i]))

        # Add polytope rows A_ub @ x <= b_ub
        for row_idx in range(self.A_ub.shape[0]):
            nz = np.nonzero(np.abs(self.A_ub[row_idx]) > 1e-15)[0]
            if len(nz) > 0:
                h.addRow(
                    -inf,
                    float(self.b_ub[row_idx]),
                    len(nz),
                    nz.astype(np.int32),
                    self.A_ub[row_idx, nz].astype(np.float64),
                )

        lbs = np.empty(m, dtype=np.float64)
        ubs = np.empty(m, dtype=np.float64)

        for j in range(m):
            # Minimize W[j] @ x
            for i in range(d):
                h.changeColCost(i, float(W[j, i]))
            h.changeObjectiveSense(highspy.ObjSense.kMinimize)
            h.run()
            lbs[j] = h.getObjectiveValue() + b[j]

            # Maximize W[j] @ x
            h.changeObjectiveSense(highspy.ObjSense.kMaximize)
            h.run()
            ubs[j] = h.getObjectiveValue() + b[j]

        return lbs, ubs

    def tight_box_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Tighten [lb, ub] to the smallest enclosing box of X."""
        if self.A_ub is None or self.A_ub.shape[0] == 0:
            return self.lb.copy(), self.ub.copy()
        return self.linear_bounds(np.eye(self.dim), np.zeros(self.dim))
