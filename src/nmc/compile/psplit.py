"""Direct HiGHS and OMLT-verified Big-M / P-split ReLU network compilers."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
import highspy

from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import NetworkBounds


@dataclass
class SolveResult:
    """Standardized result from HiGHS LP or MILP solve."""

    status: str
    objective: float
    best_bound: float
    mip_gap: float
    solve_time: float
    node_count: int
    primal: np.ndarray | None = None
    row_duals: np.ndarray | None = None
    col_duals: np.ndarray | None = None


class HighsModelBuilder:
    """Lightweight, zero-overhead HiGHS MILP/LP builder with LP-relaxation & warm-start support."""

    def __init__(self, sense: str = "minimize"):
        self.sense = sense
        self.col_lb: list[float] = []
        self.col_ub: list[float] = []
        self.col_cost: list[float] = []
        self.col_is_binary: list[bool] = []
        self.col_names: list[str] = []

        self.row_lb: list[float] = []
        self.row_ub: list[float] = []
        self.row_indices: list[np.ndarray] = []
        self.row_values: list[np.ndarray] = []
        self.row_names: list[str] = []

    @property
    def num_vars(self) -> int:
        return len(self.col_lb)

    @property
    def num_rows(self) -> int:
        return len(self.row_lb)

    def add_var(
        self,
        lb: float = -1e20,
        ub: float = 1e20,
        cost: float = 0.0,
        binary: bool = False,
        name: str = "",
    ) -> int:
        idx = len(self.col_lb)
        if binary:
            lb, ub = 0.0, 1.0
        self.col_lb.append(float(lb))
        self.col_ub.append(float(ub))
        self.col_cost.append(float(cost))
        self.col_is_binary.append(bool(binary))
        self.col_names.append(name or f"v{idx}")
        return idx

    def add_row(
        self,
        indices: list[int] | np.ndarray,
        values: list[float] | np.ndarray,
        lb: float = -1e20,
        ub: float = 1e20,
        name: str = "",
    ) -> int:
        idx_arr = np.asarray(indices, dtype=np.int32)
        val_arr = np.asarray(values, dtype=np.float64)
        # Merge duplicate indices if any
        if len(idx_arr) > 1 and len(np.unique(idx_arr)) < len(idx_arr):
            accum: dict[int, float] = {}
            for i, v in zip(idx_arr.tolist(), val_arr.tolist()):
                accum[i] = accum.get(i, 0.0) + v
            idx_arr = np.array(list(accum.keys()), dtype=np.int32)
            val_arr = np.array(list(accum.values()), dtype=np.float64)
        mask = np.abs(val_arr) > 1e-15
        idx_arr = idx_arr[mask]
        val_arr = val_arr[mask]

        r_idx = len(self.row_lb)
        self.row_indices.append(idx_arr)
        self.row_values.append(val_arr)
        self.row_lb.append(float(lb))
        self.row_ub.append(float(ub))
        self.row_names.append(name or f"r{r_idx}")
        return r_idx

    def add_le(self, indices, values, rhs: float, name: str = "") -> int:
        return self.add_row(indices, values, lb=-highspy.kHighsInf, ub=float(rhs), name=name)

    def add_ge(self, indices, values, rhs: float, name: str = "") -> int:
        return self.add_row(indices, values, lb=float(rhs), ub=highspy.kHighsInf, name=name)

    def add_eq(self, indices, values, rhs: float, name: str = "") -> int:
        return self.add_row(indices, values, lb=float(rhs), ub=float(rhs), name=name)

    def build_highs(
        self,
        relax_integrality: bool = False,
        time_limit: float = 10.0,
        mip_rel_gap: float = 1e-4,
        threads: int = 1,
        presolve: str = "on",
    ) -> highspy.Highs:
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
        h.setOptionValue("threads", int(threads))
        h.setOptionValue("presolve", presolve)

        inf = highspy.kHighsInf
        n = self.num_vars
        lb = np.clip(np.array(self.col_lb, dtype=np.float64), -inf, inf)
        ub = np.clip(np.array(self.col_ub, dtype=np.float64), -inf, inf)
        cost = np.array(self.col_cost, dtype=np.float64)

        h.addVars(n, lb, ub)
        h.changeColsCost(n, np.arange(n, dtype=np.int32), cost)

        if not relax_integrality:
            bin_idx = [i for i, b in enumerate(self.col_is_binary) if b]
            if bin_idx:
                h.changeColsIntegrality(
                    len(bin_idx),
                    np.array(bin_idx, dtype=np.int32),
                    np.full(len(bin_idx), highspy.HighsVarType.kInteger),
                )

        if self.sense == "maximize":
            h.changeObjectiveSense(highspy.ObjSense.kMaximize)
        else:
            h.changeObjectiveSense(highspy.ObjSense.kMinimize)

        m = self.num_rows
        if m > 0:
            starts = np.zeros(m, dtype=np.int32)
            total_nz = 0
            for r in range(m):
                starts[r] = total_nz
                total_nz += len(self.row_indices[r])
            all_idx = np.concatenate(self.row_indices) if total_nz > 0 else np.empty(0, dtype=np.int32)
            all_val = np.concatenate(self.row_values) if total_nz > 0 else np.empty(0, dtype=np.float64)
            r_lb = np.clip(np.array(self.row_lb, dtype=np.float64), -inf, inf)
            r_ub = np.clip(np.array(self.row_ub, dtype=np.float64), -inf, inf)
            h.addRows(m, r_lb, r_ub, total_nz, starts, all_idx, all_val)

        return h

    def solve(
        self,
        relax_integrality: bool = False,
        time_limit: float = 10.0,
        mip_rel_gap: float = 1e-4,
        threads: int = 1,
    ) -> SolveResult:
        h = self.build_highs(
            relax_integrality=relax_integrality,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            threads=threads,
        )
        t0 = time.perf_counter()
        h.run()
        elapsed = time.perf_counter() - t0

        status = str(h.getModelStatus())
        info = h.getInfo()
        sol = h.getSolution()

        obj = float(info.objective_function_value)
        best_bound = float(info.mip_dual_bound) if not relax_integrality else obj
        mip_gap = float(info.mip_gap) if not relax_integrality else 0.0
        node_count = int(info.mip_node_count) if not relax_integrality else 0

        primal = np.array(sol.col_value, dtype=np.float64) if len(sol.col_value) == self.num_vars else None
        row_duals = np.array(sol.row_dual, dtype=np.float64) if len(sol.row_dual) == self.num_rows else None
        col_duals = np.array(sol.col_dual, dtype=np.float64) if len(sol.col_dual) == self.num_vars else None

        return SolveResult(
            status=status,
            objective=obj,
            best_bound=best_bound,
            mip_gap=mip_gap,
            solve_time=elapsed,
            node_count=node_count,
            primal=primal,
            row_duals=row_duals,
            col_duals=col_duals,
        )


@dataclass
class CompiledNetworkHandle:
    """Variable indices and metadata for a compiled ReLU network inside a HighsModelBuilder."""

    x_vars: list[int]
    y_vars: list[int]
    hidden_vars: list[list[int]]
    binary_vars: list[list[int | None]]
    pre_lb: list[np.ndarray]
    pre_ub: list[np.ndarray]
    num_unstable: int
    # Row indices of the upper triangle / Big-M constraints for dual sensitivity extraction
    neuron_row_ids: dict[tuple[int, int], list[int]] = field(default_factory=dict)
    # Exact (row_U, row_L) indices for h <= U*sigma and h - w^T x - L*sigma <= b - L
    neuron_bound_rows: dict[tuple[int, int], tuple[int, int]] = field(default_factory=dict)


def choose_psplit_partitions(
    w: np.ndarray,
    prev_lb: np.ndarray,
    prev_ub: np.ndarray,
    n_splits: int,
    mode: str = "aligned",
) -> list[np.ndarray]:
    """Partition input indices [0..n-1] into n_splits non-empty blocks.

    - 'sequential': contiguous chunks (vanilla OMLT/Kronqvist baseline).
    - 'aligned': sign- and contribution-aligned partition minimizing cancellation residual Gamma_P.
    """
    n = len(w)
    P = min(max(1, n_splits), n)
    if P == 1:
        return [np.arange(n, dtype=np.int32)]

    if mode == "sequential":
        chunks = np.array_split(np.arange(n, dtype=np.int32), P)
        return [c for c in chunks if len(c) > 0]

    # Aligned mode: sort by signed contribution w_i * (ub_i - lb_i), grouping positive weights
    # together and negative weights together so partial sums have minimal opposing-sign cancellation!
    contrib = w * (prev_ub - prev_lb)
    order = np.argsort(contrib)  # negative contributions first, then near-zero, then positive
    # Split into P balanced-magnitude groups along the sorted order
    chunks = np.array_split(order.astype(np.int32), P)
    return [c for c in chunks if len(c) > 0]


def add_relu_network_to_highs(
    builder: HighsModelBuilder,
    net: ExtractedReLUNet,
    x_vars: list[int],
    bounds: NetworkBounds,
    formulation: str = "bigm",
    n_splits: int = 1,
    partition_mode: str = "aligned",
    psplit_top_k: int | None = None,
    prefix: str = "nn",
) -> CompiledNetworkHandle:
    """Compile an ExtractedReLUNet into a HighsModelBuilder using Big-M or (Selective) P-split."""
    assert len(x_vars) == net.in_dim
    assert formulation in ("bigm", "psplit")
    P_target = 1 if formulation == "bigm" else max(1, int(n_splits))

    # If selective psplit_top_k is set, pick the top-k highest triangle-height unstable neurons
    selected_psplit: set[tuple[int, int]] | None = None
    if P_target > 1 and psplit_top_k is not None:
        tri_scores: list[tuple[float, int, int]] = []
        for ell in range(net.num_hidden_layers):
            p_lb = bounds.pre_lb[ell]
            p_ub = bounds.pre_ub[ell]
            out_scale = np.sum(np.abs(net.weights[ell + 1]), axis=0)
            for j in range(len(p_lb)):
                if p_lb[j] < -1e-9 and p_ub[j] > 1e-9:
                    th = (-p_lb[j] * p_ub[j]) / (p_ub[j] - p_lb[j] + 1e-12)
                    tri_scores.append((float(th * out_scale[j]), ell, j))
        tri_scores.sort(key=lambda t: t[0], reverse=True)
        selected_psplit = {(ell, j) for _, ell, j in tri_scores[:psplit_top_k]}

    prev_vars = list(x_vars)
    prev_lb = bounds.x_lb
    prev_ub = bounds.x_ub

    hidden_vars_all: list[list[int]] = []
    binary_vars_all: list[list[int | None]] = []
    neuron_row_ids: dict[tuple[int, int], list[int]] = {}
    neuron_bound_rows: dict[tuple[int, int], tuple[int, int]] = {}
    num_unstable = 0

    for ell in range(net.num_hidden_layers):
        W = net.weights[ell]
        b = net.biases[ell]
        p_lb = bounds.pre_lb[ell]
        p_ub = bounds.pre_ub[ell]
        n_out, n_in = W.shape

        layer_h: list[int] = []
        layer_sig: list[int | None] = []

        for j in range(n_out):
            L_j = float(p_lb[j])
            U_j = float(p_ub[j])
            w_j = W[j]
            b_j = float(b[j])

            if U_j <= 1e-9:
                # Stably inactive: h = 0
                h_var = builder.add_var(lb=0.0, ub=0.0, name=f"{prefix}_h_{ell}_{j}")
                layer_h.append(h_var)
                layer_sig.append(None)
                continue

            if L_j >= -1e-9:
                # Stably active: h = w^T h_prev + b
                h_var = builder.add_var(lb=max(0.0, L_j), ub=U_j, name=f"{prefix}_h_{ell}_{j}")
                idx = list(prev_vars) + [h_var]
                val = w_j.tolist() + [-1.0]
                builder.add_eq(idx, val, -b_j, name=f"{prefix}_act_{ell}_{j}")
                layer_h.append(h_var)
                layer_sig.append(None)
                continue

            # Unstable neuron: L_j < 0 < U_j
            num_unstable += 1
            h_var = builder.add_var(lb=0.0, ub=U_j, name=f"{prefix}_h_{ell}_{j}")
            sig_var = builder.add_var(binary=True, name=f"{prefix}_s_{ell}_{j}")
            layer_h.append(h_var)
            layer_sig.append(sig_var)

            rows_j: list[int] = []
            use_psplit_j = P_target > 1 and n_in > 1 and (selected_psplit is None or (ell, j) in selected_psplit)
            if not use_psplit_j:
                # Standard tight Big-M:
                # 1) h >= w^T h_prev + b  =>  w^T h_prev - h <= -b
                r1 = builder.add_le(
                    list(prev_vars) + [h_var],
                    w_j.tolist() + [-1.0],
                    -b_j,
                    name=f"{prefix}_bm1_{ell}_{j}",
                )
                # 2) h <= U_j * sigma  =>  h - U_j * sigma <= 0
                r2 = builder.add_le(
                    [h_var, sig_var],
                    [1.0, -U_j],
                    0.0,
                    name=f"{prefix}_bm2_{ell}_{j}",
                )
                # 3) h <= w^T h_prev + b - L_j * (1 - sigma)
                #    => h - w^T h_prev - L_j * sigma <= b - L_j
                r3 = builder.add_le(
                    [h_var] + list(prev_vars) + [sig_var],
                    [1.0] + (-w_j).tolist() + [-L_j],
                    b_j - L_j,
                    name=f"{prefix}_bm3_{ell}_{j}",
                )
                rows_j.extend([r1, r2, r3])
                neuron_bound_rows[(ell, j)] = (r2, r3)
            else:
                # Exact Balas Disjunctive P-split formulation (Kronqvist et al., 2025)
                parts = choose_psplit_partitions(w_j, prev_lb, prev_ub, P_target, mode=partition_mode)
                z_hat_vars: list[int] = []
                for p_idx, part in enumerate(parts):
                    w_p = w_j[part]
                    l_p_arr = prev_lb[part]
                    u_p_arr = prev_ub[part]
                    z_lb = float(np.sum(np.maximum(w_p, 0.0) * l_p_arr + np.minimum(w_p, 0.0) * u_p_arr))
                    z_ub = float(np.sum(np.maximum(w_p, 0.0) * u_p_arr + np.minimum(w_p, 0.0) * l_p_arr))

                    zh = builder.add_var(
                        lb=min(0.0, z_lb),
                        ub=max(0.0, z_ub),
                        name=f"{prefix}_zh_{ell}_{j}_{p_idx}",
                    )
                    z_hat_vars.append(zh)

                    # z_lb * sigma <= zh <= z_ub * sigma
                    rows_j.append(builder.add_le([zh, sig_var], [-1.0, z_lb], 0.0))
                    rows_j.append(builder.add_le([zh, sig_var], [1.0, -z_ub], 0.0))

                    # z_lb * (1 - sigma) <= w_p^T h_p - zh <= z_ub * (1 - sigma)
                    p_vars = [prev_vars[i] for i in part]
                    # w_p^T h_p - zh + z_lb * sigma >= z_lb
                    rows_j.append(
                        builder.add_ge(
                            p_vars + [zh, sig_var],
                            w_p.tolist() + [-1.0, z_lb],
                            z_lb,
                        )
                    )
                    # w_p^T h_p - zh + z_ub * sigma <= z_ub
                    rows_j.append(
                        builder.add_le(
                            p_vars + [zh, sig_var],
                            w_p.tolist() + [-1.0, z_ub],
                            z_ub,
                        )
                    )

                # h = sum_p zh_p + b_j * sigma
                rows_j.append(
                    builder.add_eq(
                        [h_var] + z_hat_vars + [sig_var],
                        [1.0] + [-1.0] * len(z_hat_vars) + [-b_j],
                        0.0,
                        name=f"{prefix}_ps_eq_{ell}_{j}",
                    )
                )
                # Also keep h <= U_j * sigma and w^T h_prev - h <= -b_j (redundant at integer, tightens LP with global L_j/U_j!)
                r_u = builder.add_le([h_var, sig_var], [1.0, -U_j], 0.0)
                rows_j.append(r_u)
                rows_j.append(
                    builder.add_le(
                        list(prev_vars) + [h_var],
                        w_j.tolist() + [-1.0],
                        -b_j,
                    )
                )
                # And h - w^T h_prev - L_j * sigma <= b_j - L_j (global pre-activation lower bound cut)
                r_l = builder.add_le(
                    [h_var] + list(prev_vars) + [sig_var],
                    [1.0] + (-w_j).tolist() + [-L_j],
                    b_j - L_j,
                )
                rows_j.append(r_l)
                neuron_bound_rows[(ell, j)] = (r_u, r_l)

            neuron_row_ids[(ell, j)] = rows_j

        hidden_vars_all.append(layer_h)
        binary_vars_all.append(layer_sig)
        prev_vars = layer_h
        prev_lb = bounds.post_lb[ell]
        prev_ub = bounds.post_ub[ell]

    # Output linear layer: y = W_last @ h_last + b_last
    W_last = net.weights[-1]
    b_last = net.biases[-1]
    y_vars: list[int] = []
    for k in range(net.out_dim):
        y_var = builder.add_var(
            lb=float(bounds.out_lb[k]),
            ub=float(bounds.out_ub[k]),
            name=f"{prefix}_y_{k}",
        )
        builder.add_eq(
            list(prev_vars) + [y_var],
            W_last[k].tolist() + [-1.0],
            -float(b_last[k]),
            name=f"{prefix}_out_{k}",
        )
        y_vars.append(y_var)

    return CompiledNetworkHandle(
        x_vars=list(x_vars),
        y_vars=y_vars,
        hidden_vars=hidden_vars_all,
        binary_vars=binary_vars_all,
        pre_lb=[a.copy() for a in bounds.pre_lb],
        pre_ub=[a.copy() for a in bounds.pre_ub],
        num_unstable=num_unstable,
        neuron_row_ids=neuron_row_ids,
        neuron_bound_rows=neuron_bound_rows,
    )
