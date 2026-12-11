"""Fast interval (IBP) and polytope-seeded CROWN linear bound propagation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from nmc.polytope import OperationalPolytope
from nmc.teachers.models import ExtractedReLUNet


@dataclass
class NetworkBounds:
    """Pre-activation, post-activation, and output bounds for a ReLU MLP."""

    x_lb: np.ndarray
    x_ub: np.ndarray
    pre_lb: list[np.ndarray]   # len = L (hidden layers)
    pre_ub: list[np.ndarray]   # len = L
    post_lb: list[np.ndarray]  # len = L
    post_ub: list[np.ndarray]  # len = L
    out_lb: np.ndarray
    out_ub: np.ndarray

    @property
    def num_unstable(self) -> int:
        return int(sum(int(np.sum((l < -1e-9) & (u > 1e-9))) for l, u in zip(self.pre_lb, self.pre_ub)))

    @property
    def total_neurons(self) -> int:
        return int(sum(len(l) for l in self.pre_lb))

    def copy(self) -> NetworkBounds:
        return NetworkBounds(
            x_lb=self.x_lb.copy(),
            x_ub=self.x_ub.copy(),
            pre_lb=[a.copy() for a in self.pre_lb],
            pre_ub=[a.copy() for a in self.pre_ub],
            post_lb=[a.copy() for a in self.post_lb],
            post_ub=[a.copy() for a in self.post_ub],
            out_lb=self.out_lb.copy(),
            out_ub=self.out_ub.copy(),
        )


def _ibp_linear(W: np.ndarray, b: np.ndarray, lb: np.ndarray, ub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W_pos = np.maximum(W, 0.0)
    W_neg = np.minimum(W, 0.0)
    out_lb = W_pos @ lb + W_neg @ ub + b
    out_ub = W_pos @ ub + W_neg @ lb + b
    return out_lb, out_ub


def compute_ibp_bounds(
    net: ExtractedReLUNet,
    x_lb: np.ndarray,
    x_ub: np.ndarray,
    eps: float = 1e-9,
) -> NetworkBounds:
    """Standard box Interval Bound Propagation (FBBT baseline)."""
    lb = np.asarray(x_lb, dtype=np.float64).copy()
    ub = np.asarray(x_ub, dtype=np.float64).copy()

    pre_lb_list: list[np.ndarray] = []
    pre_ub_list: list[np.ndarray] = []
    post_lb_list: list[np.ndarray] = []
    post_ub_list: list[np.ndarray] = []

    cur_lb, cur_ub = lb, ub
    for W, b in zip(net.weights[:-1], net.biases[:-1]):
        p_lb, p_ub = _ibp_linear(W, b, cur_lb, cur_ub)
        p_lb -= eps
        p_ub += eps
        pre_lb_list.append(p_lb)
        pre_ub_list.append(p_ub)
        cur_lb = np.maximum(0.0, p_lb)
        cur_ub = np.maximum(0.0, p_ub)
        post_lb_list.append(cur_lb)
        post_ub_list.append(cur_ub)

    out_lb, out_ub = _ibp_linear(net.weights[-1], net.biases[-1], cur_lb, cur_ub)
    return NetworkBounds(
        x_lb=lb,
        x_ub=ub,
        pre_lb=pre_lb_list,
        pre_ub=pre_ub_list,
        post_lb=post_lb_list,
        post_ub=post_ub_list,
        out_lb=out_lb - eps,
        out_ub=out_ub + eps,
    )


def compute_polytope_crown_bounds(
    net: ExtractedReLUNet,
    polytope: OperationalPolytope,
    use_polytope_lp: bool = True,
    eps: float = 1e-8,
) -> NetworkBounds:
    """Polytope-seeded CROWN linear bound propagation.

    Computes exact linear bounds over X(xi) for layer 1, and backward CROWN linear
    relaxations back to x (evaluated over X(xi)) for deeper layers and outputs.
    Always intersected with IBP so it is strictly at least as tight as IBP.
    """
    x_lb, x_ub = polytope.tight_box_bounds() if use_polytope_lp else (polytope.lb.copy(), polytope.ub.copy())
    L = net.num_hidden_layers

    pre_lb_list: list[np.ndarray] = []
    pre_ub_list: list[np.ndarray] = []
    post_lb_list: list[np.ndarray] = []
    post_ub_list: list[np.ndarray] = []

    def _eval_linear_over_domain(A_low: np.ndarray, c_low: np.ndarray, A_up: np.ndarray, c_up: np.ndarray):
        if use_polytope_lp and polytope.A_ub is not None and polytope.A_ub.shape[0] > 0:
            lb_val, _ = polytope.linear_bounds(A_low, c_low)
            _, ub_val = polytope.linear_bounds(A_up, c_up)
            return lb_val, ub_val
        lb_val, _ = _ibp_linear(A_low, c_low, x_lb, x_ub)
        _, ub_val = _ibp_linear(A_up, c_up, x_lb, x_ub)
        return lb_val, ub_val

    def _crown_backward(layer_idx: int, W_target: np.ndarray, b_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Back-propagate linear bounds for W_target @ h^{(layer_idx)} + b_target to input x."""
        A_low = W_target.copy()
        A_up = W_target.copy()
        c_low = b_target.copy()
        c_up = b_target.copy()

        for k in range(layer_idx - 1, -1, -1):
            l_k = pre_lb_list[k]
            u_k = pre_ub_list[k]

            # Triangle relaxation for ReLU(s) on [l, u]:
            # Upper bound: alpha_u * s + beta_u
            # Lower bound: alpha_l * s (adaptive: 1 if u > -l else 0)
            alpha_u = np.zeros_like(l_k)
            beta_u = np.zeros_like(l_k)
            alpha_l = np.zeros_like(l_k)

            active = l_k >= 0.0
            unstable = (l_k < 0.0) & (u_k > 0.0)

            alpha_u[active] = 1.0
            alpha_l[active] = 1.0

            if np.any(unstable):
                lu = l_k[unstable]
                uu = u_k[unstable]
                slope = uu / (uu - lu)
                alpha_u[unstable] = slope
                beta_u[unstable] = -slope * lu
                alpha_l[unstable] = np.where(uu >= -lu, 1.0, 0.0)

            # Propagate through ReLU
            A_low_pos = np.maximum(A_low, 0.0)
            A_low_neg = np.minimum(A_low, 0.0)
            c_low = c_low + A_low_neg @ beta_u
            A_low_pre = A_low_pos * alpha_l[None, :] + A_low_neg * alpha_u[None, :]

            A_up_pos = np.maximum(A_up, 0.0)
            A_up_neg = np.minimum(A_up, 0.0)
            c_up = c_up + A_up_pos @ beta_u
            A_up_pre = A_up_pos * alpha_u[None, :] + A_up_neg * alpha_l[None, :]

            # Propagate through linear layer k: s^{(k)} = W^{(k)} h^{(k-1)} + b^{(k)}
            W_k = net.weights[k]
            b_k = net.biases[k]
            c_low = c_low + A_low_pre @ b_k
            c_up = c_up + A_up_pre @ b_k
            A_low = A_low_pre @ W_k
            A_up = A_up_pre @ W_k

        return _eval_linear_over_domain(A_low, c_low, A_up, c_up)

    cur_lb, cur_ub = x_lb, x_ub
    for ell in range(L):
        W = net.weights[ell]
        b = net.biases[ell]
        ibp_l, ibp_u = _ibp_linear(W, b, cur_lb, cur_ub)
        if ell == 0:
            cr_l, cr_u = _eval_linear_over_domain(W, b, W, b)
        else:
            cr_l, cr_u = _crown_backward(ell, W, b)
        p_lb = np.maximum(ibp_l, cr_l) - eps
        p_ub = np.minimum(ibp_u, cr_u) + eps
        # Guard against numerical inversion
        mid = 0.5 * (p_lb + p_ub)
        inv = p_lb > p_ub
        p_lb[inv] = mid[inv] - eps
        p_ub[inv] = mid[inv] + eps

        pre_lb_list.append(p_lb)
        pre_ub_list.append(p_ub)
        cur_lb = np.maximum(0.0, p_lb)
        cur_ub = np.maximum(0.0, p_ub)
        post_lb_list.append(cur_lb)
        post_ub_list.append(cur_ub)

    # Output layer bounds
    ibp_ol, ibp_ou = _ibp_linear(net.weights[-1], net.biases[-1], cur_lb, cur_ub)
    cr_ol, cr_ou = _crown_backward(L, net.weights[-1], net.biases[-1])
    out_lb = np.maximum(ibp_ol, cr_ol) - eps
    out_ub = np.minimum(ibp_ou, cr_ou) + eps

    return NetworkBounds(
        x_lb=x_lb,
        x_ub=x_ub,
        pre_lb=pre_lb_list,
        pre_ub=pre_ub_list,
        post_lb=post_lb_list,
        post_ub=post_ub_list,
        out_lb=out_lb,
        out_ub=out_ub,
    )


def crown_output_linear_maps(
    net: ExtractedReLUNet,
    bounds: NetworkBounds,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Back-propagate CROWN linear lower/upper maps (A_low, c_low, A_up, c_up) for all outputs."""
    A_low = net.weights[-1].copy()
    A_up = net.weights[-1].copy()
    c_low = net.biases[-1].copy()
    c_up = net.biases[-1].copy()

    for k in range(net.num_hidden_layers - 1, -1, -1):
        l_k = bounds.pre_lb[k]
        u_k = bounds.pre_ub[k]

        alpha_u = np.zeros_like(l_k)
        beta_u = np.zeros_like(l_k)
        alpha_l = np.zeros_like(l_k)

        active = l_k >= 0.0
        unstable = (l_k < 0.0) & (u_k > 0.0)
        alpha_u[active] = 1.0
        alpha_l[active] = 1.0
        if np.any(unstable):
            lu = l_k[unstable]
            uu = u_k[unstable]
            slope = uu / (uu - lu)
            alpha_u[unstable] = slope
            beta_u[unstable] = -slope * lu
            alpha_l[unstable] = np.where(uu >= -lu, 1.0, 0.0)

        A_low_pos = np.maximum(A_low, 0.0)
        A_low_neg = np.minimum(A_low, 0.0)
        c_low = c_low + A_low_neg @ beta_u
        A_low_pre = A_low_pos * alpha_l[None, :] + A_low_neg * alpha_u[None, :]

        A_up_pos = np.maximum(A_up, 0.0)
        A_up_neg = np.minimum(A_up, 0.0)
        c_up = c_up + A_up_pos @ beta_u
        A_up_pre = A_up_pos * alpha_u[None, :] + A_up_neg * alpha_l[None, :]

        W_k = net.weights[k]
        b_k = net.biases[k]
        c_low = c_low + A_low_pre @ b_k
        c_up = c_up + A_up_pre @ b_k
        A_low = A_low_pre @ W_k
        A_up = A_up_pre @ W_k

    return A_low, c_low, A_up, c_up


def compute_residual_crown_bounds(
    net: ExtractedReLUNet,
    polytope: OperationalPolytope,
    bounds: NetworkBounds,
    alpha_diag: np.ndarray,
    input_indices: list[int] | None = None,
    use_polytope_lp: bool = True,
    eps: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sound CROWN bounds [r_lb, r_ub] on r_i(x) = f_i(x) - alpha_i * x_{k_i} over X(xi).

    Because -alpha_i * x_{k_i} cancels the dominant linear own-variable slope inside the
    CROWN backward linear map A_low, A_up BEFORE evaluating over X(xi), the resulting
    residual bounds [r_lb, r_ub] are dramatically tighter than [out_lb, out_ub].
    """
    m = net.out_dim
    d = net.in_dim
    if input_indices is None:
        assert m == d
        input_indices = list(range(m))
    alpha_diag = np.asarray(alpha_diag, dtype=np.float64)

    A_low, c_low, A_up, c_up = crown_output_linear_maps(net, bounds)

    # Subtract alpha_i * e_{k_i}^T from BOTH linear maps before evaluating over X(xi)!
    for i, k_idx in enumerate(input_indices):
        A_low[i, k_idx] -= alpha_diag[i]
        A_up[i, k_idx] -= alpha_diag[i]

    if use_polytope_lp and polytope.A_ub is not None and polytope.A_ub.shape[0] > 0:
        r_lb, _ = polytope.linear_bounds(A_low, c_low)
        _, r_ub = polytope.linear_bounds(A_up, c_up)
    else:
        r_lb, _ = _ibp_linear(A_low, c_low, bounds.x_lb, bounds.x_ub)
        _, r_ub = _ibp_linear(A_up, c_up, bounds.x_lb, bounds.x_ub)

    return r_lb - eps, r_ub + eps


def optimize_qcdmr_alpha(
    net: ExtractedReLUNet,
    polytope: OperationalPolytope,
    bounds: NetworkBounds,
    input_indices: list[int],
    curvature_sign: float,
    n_tangents: int = 9,
    use_polytope_lp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve the 1-D convex optimization problem for optimal Q-CDMR slope alpha_i* (Lemma 1).

    For each output i paired with input k = input_indices[i], minimizes the exact Q-CDMR
    favorable-direction relaxation error bound over sign-constrained alpha_i (alpha_i * curvature_sign >= 0):
        Phi_i(alpha) = |alpha| * (v_U - v_L)^2 / (4 * (M - 1)^2) + (v_U - v_L) * (r_U(alpha) - r_L(alpha)) / 4.
    Since r_U(alpha) is convex and r_L(alpha) is concave in alpha (fixed CROWN slopes), Phi_i(alpha)
    is convex in alpha and globally minimized via 1-D bounded Brent search.

    Args:
        curvature_sign: +1.0 for minimization (requires alpha >= 0), -1.0 for maximization (alpha <= 0).
    Returns:
        (alphas_opt, r_lb_opt, r_ub_opt) of shape (len(input_indices),).
    """
    from scipy.optimize import minimize_scalar

    A_low, c_low, A_up, c_up = crown_output_linear_maps(net, bounds)
    has_poly = use_polytope_lp and polytope.A_ub is not None and polytope.A_ub.shape[0] > 0
    m = len(input_indices)
    M = max(3, int(n_tangents))

    alphas_opt = np.zeros(m, dtype=np.float64)
    r_lb_opt = np.zeros(m, dtype=np.float64)
    r_ub_opt = np.zeros(m, dtype=np.float64)

    for i, k_idx in enumerate(input_indices):
        dv = float(bounds.x_ub[k_idx] - bounds.x_lb[k_idx])
        if dv <= 1e-12:
            continue
        a_l0 = A_low[i].copy()
        a_u0 = A_up[i].copy()
        cl0 = np.array([c_low[i]], dtype=np.float64)
        cu0 = np.array([c_up[i]], dtype=np.float64)

        # Natural search range around the CROWN linear map coefficients A_low[i, k], A_up[i, k]
        ref_scale = max(abs(float(a_l0[k_idx])), abs(float(a_u0[k_idx])), 1.0)
        max_mag = 3.0 * ref_scale

        def _eval_r_bounds(a_val: float) -> tuple[float, float]:
            al = a_l0.copy()
            au = a_u0.copy()
            al[k_idx] -= a_val
            au[k_idx] -= a_val
            if has_poly:
                rl, _ = polytope.linear_bounds(al[None, :], cl0)
                _, ru = polytope.linear_bounds(au[None, :], cu0)
                return float(rl[0]), float(ru[0])
            rl, _ = _ibp_linear(al[None, :], cl0, bounds.x_lb, bounds.x_ub)
            _, ru = _ibp_linear(au[None, :], cu0, bounds.x_lb, bounds.x_ub)
            return float(rl[0]), float(ru[0])

        def _obj(a_val: float) -> float:
            rl, ru = _eval_r_bounds(a_val)
            quad_err = abs(a_val) * (dv ** 2) / (4.0 * ((M - 1) ** 2))
            res_err = 0.25 * dv * max(0.0, ru - rl)
            return quad_err + res_err

        lo_a, hi_a = (0.0, max_mag) if curvature_sign >= 0.0 else (-max_mag, 0.0)
        res = minimize_scalar(_obj, bounds=(lo_a, hi_a), method="bounded", options={"xatol": 1e-4, "maxiter": 40})
        a_best = float(res.x)
        # Also compare against exact 0.0 boundary
        if _obj(0.0) < _obj(a_best):
            a_best = 0.0
        rl_b, ru_b = _eval_r_bounds(a_best)
        alphas_opt[i] = a_best
        r_lb_opt[i] = rl_b - 1e-7
        r_ub_opt[i] = ru_b + 1e-7

    return alphas_opt, r_lb_opt, r_ub_opt


def compute_partitioned_residual_crown_bounds(
    net: ExtractedReLUNet,
    polytope: OperationalPolytope,
    output_idx: int,
    input_idx: int,
    alpha_val: float,
    v_edges: np.ndarray,
    use_polytope_lp: bool = True,
    eps: float = 1e-7,
) -> list[tuple[float, float]]:
    """Compute per-partition Residual-CROWN bounds [r_lb^(p), r_ub^(p)] over X(xi) cap {x_k in [v_p, v_{p+1}]}.

    Re-running CROWN on each restricted sub-polytope tightens both neuron bounds and the
    residual box [r_lb^(p), r_ub^(p)], accelerating convergence of iterative Q-CDMR-R refinement.
    """
    edges = np.asarray(v_edges, dtype=np.float64)
    results: list[tuple[float, float]] = []
    alpha_vec = np.zeros(net.out_dim, dtype=np.float64)
    alpha_vec[output_idx] = float(alpha_val)
    in_indices = [0] * net.out_dim
    in_indices[output_idx] = int(input_idx)

    for p in range(len(edges) - 1):
        lb_p = polytope.lb.copy()
        ub_p = polytope.ub.copy()
        lb_p[input_idx] = max(lb_p[input_idx], float(edges[p]))
        ub_p[input_idx] = min(ub_p[input_idx], float(edges[p + 1]))
        if lb_p[input_idx] > ub_p[input_idx] + 1e-9:
            results.append((0.0, 0.0))
            continue
        sub_poly = OperationalPolytope(lb=lb_p, ub=ub_p, A_ub=polytope.A_ub, b_ub=polytope.b_ub)
        sub_bounds = compute_polytope_crown_bounds(net, sub_poly, use_polytope_lp=use_polytope_lp)
        rl, ru = compute_residual_crown_bounds(
            net, sub_poly, sub_bounds, alpha_vec, input_indices=in_indices, use_polytope_lp=use_polytope_lp, eps=eps
        )
        results.append((float(rl[output_idx]), float(ru[output_idx])))
    return results


def compute_conditional_v_bounds(
    net: ExtractedReLUNet,
    polytope: OperationalPolytope,
    bounds: NetworkBounds,
    v_idx: int,
    neuron_indices: list[int],
    use_polytope_lp: bool = True,
    eps: float = 1e-7,
) -> tuple[dict[int, tuple[float, float]], dict[int, tuple[float, float]]]:
    """Compute sound conditional active/inactive bounds [v_act_L, v_act_U] and [v_inact_L, v_inact_U]
    on input v = x_{v_idx} for last-layer unstable neurons j in `neuron_indices`.

    Algorithm (works for arbitrary L-layer ReLU networks):
      1. Back-propagate CROWN linear maps from the last hidden layer's pre-activations s^{(L-1)}(x)
         back to input x, yielding sound affine inequalities:
             a_low_j^T x + c_low_j <= s_j(x) <= a_up_j^T x + c_up_j   for all x in X(xi).
      2. If neuron j is active (s_j(x) >= 0), x must satisfy a_up_j^T x + c_up_j >= 0;
         if inactive (s_j(x) <= 0), x must satisfy a_low_j^T x + c_low_j <= 0.
      3. Tighten [v_L, v_U] subject to X(xi) intersected with each halfspace via tiny d-variable LPs
         (or O(d) closed-form interval bound tightening when A_ub is empty).
    """
    L = net.num_hidden_layers
    assert L >= 1
    W_last_h = net.weights[L - 1]
    b_last_h = net.biases[L - 1]

    # Back-propagate CROWN maps from last hidden layer's pre-activation s^{(L-1)} to input x
    A_low = W_last_h.copy()
    A_up = W_last_h.copy()
    c_low = b_last_h.copy()
    c_up = b_last_h.copy()

    for k in range(L - 2, -1, -1):
        l_k = bounds.pre_lb[k]
        u_k = bounds.pre_ub[k]
        alpha_u = np.zeros_like(l_k)
        beta_u = np.zeros_like(l_k)
        alpha_l = np.zeros_like(l_k)
        active = l_k >= 0.0
        unstable = (l_k < 0.0) & (u_k > 0.0)
        alpha_u[active] = 1.0
        alpha_l[active] = 1.0
        if np.any(unstable):
            lu = l_k[unstable]
            uu = u_k[unstable]
            slope = uu / (uu - lu)
            alpha_u[unstable] = slope
            beta_u[unstable] = -slope * lu
            alpha_l[unstable] = np.where(uu >= -lu, 1.0, 0.0)

        A_low_pos = np.maximum(A_low, 0.0)
        A_low_neg = np.minimum(A_low, 0.0)
        c_low = c_low + A_low_neg @ beta_u
        A_low_pre = A_low_pos * alpha_l[None, :] + A_low_neg * alpha_u[None, :]

        A_up_pos = np.maximum(A_up, 0.0)
        A_up_neg = np.minimum(A_up, 0.0)
        c_up = c_up + A_up_pos @ beta_u
        A_up_pre = A_up_pos * alpha_u[None, :] + A_up_neg * alpha_l[None, :]

        W_k = net.weights[k]
        b_k = net.biases[k]
        c_low = c_low + A_low_pre @ b_k
        c_up = c_up + A_up_pre @ b_k
        A_low = A_low_pre @ W_k
        A_up = A_up_pre @ W_k

    v_lb0 = float(bounds.x_lb[v_idx])
    v_ub0 = float(bounds.x_ub[v_idx])
    has_poly = use_polytope_lp and polytope.A_ub is not None and polytope.A_ub.shape[0] > 0
    e_v = np.zeros((1, polytope.dim), dtype=np.float64)
    e_v[0, v_idx] = 1.0

    def _tighten_with_halfspace(a_le: np.ndarray, b_le: float) -> tuple[float, float]:
        """Tighten x_{v_idx} over X(xi) cap {a_le^T x <= b_le}."""
        # Fast O(d) closed-form box propagation first
        ak = float(a_le[v_idx])
        vl, vu = v_lb0, v_ub0
        if abs(ak) > 1e-12:
            # Min of sum_{i != v_idx} a_i x_i over box
            a_other = a_le.copy()
            a_other[v_idx] = 0.0
            min_other = float(np.sum(np.maximum(a_other, 0.0) * bounds.x_lb + np.minimum(a_other, 0.0) * bounds.x_ub))
            rhs_k = b_le - min_other
            if ak > 0.0:
                vu = min(vu, rhs_k / ak + eps)
            else:
                vl = max(vl, rhs_k / ak - eps)

        if has_poly:
            A_aug = np.vstack([polytope.A_ub, a_le[None, :]])
            b_aug = np.concatenate([polytope.b_ub, [b_le]])
            aug_poly = OperationalPolytope(lb=bounds.x_lb, ub=bounds.x_ub, A_ub=A_aug, b_ub=b_aug)
            try:
                lo_arr, hi_arr = aug_poly.linear_bounds(e_v, np.zeros(1))
                if np.isfinite(lo_arr[0]) and np.isfinite(hi_arr[0]) and lo_arr[0] <= hi_arr[0] + 1e-6:
                    vl = max(vl, float(lo_arr[0]) - eps)
                    vu = min(vu, float(hi_arr[0]) + eps)
            except Exception:
                pass

        if vl > vu:
            return v_lb0, v_ub0
        return max(v_lb0, vl), min(v_ub0, vu)

    v_act_bounds: dict[int, tuple[float, float]] = {}
    v_inact_bounds: dict[int, tuple[float, float]] = {}
    for j in neuron_indices:
        # Active: s_j >= 0 => a_up_j^T x + c_up_j >= 0 => -a_up_j^T x <= c_up_j
        v_act_bounds[j] = _tighten_with_halfspace(-A_up[j], float(c_up[j]))
        # Inactive: s_j <= 0 => a_low_j^T x + c_low_j <= 0 => a_low_j^T x <= -c_low_j
        v_inact_bounds[j] = _tighten_with_halfspace(A_low[j], -float(c_low[j]))

    return v_act_bounds, v_inact_bounds
