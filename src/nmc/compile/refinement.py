"""Convergent Q-CDMR-R Iterative Refinement Engine (Kelley Cuts + Partition-Wise Residual-CROWN)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import time
import numpy as np

from nmc.compile.psplit import HighsModelBuilder, SolveResult
from nmc.polytope import OperationalPolytope
from nmc.teachers.models import ExtractedReLUNet
from nmc.tighten.fast_bounds import compute_partitioned_residual_crown_bounds


@dataclass
class CouplingRecord:
    """Metadata for a single Q-CDMR bilinear coupling w = v * y inside a refinement iteration."""

    cid: tuple[int, int]   # e.g., (period, unit_or_sku)
    v_var: int
    y_var: int
    w_var: int
    r_var: int
    q_var: int
    m_var: int
    coeff: float           # objective weight on w
    alpha: float
    input_idx: int
    output_idx: int


@dataclass
class RefinementResult:
    """Certified global optimization result from Q-CDMR-R iterative refinement."""

    status: str
    sense: str
    best_surrogate_obj: float      # Best incumbent evaluated on exact surrogate MINLP J_phi(x, z)
    best_dual_bound: float         # Valid global dual bound on surrogate MINLP
    certified_minlp_gap: float     # |UB - LB| / (|UB_or_LB| + 1e-6)
    root_lp_bound: float           # Iteration-0 root LP relaxation bound
    initial_milp_obj: float        # Iteration-0 relaxed MILP objective
    initial_bilin_err_pct: float   # Iteration-0 realized bilinear error %
    final_bilin_err_pct: float     # Final incumbent realized bilinear error %
    iterations: int
    total_time: float
    prep_time: float
    solve_time: float
    total_nodes: int
    best_primal: np.ndarray | None
    history: list[dict] = field(default_factory=list)


def run_qcdmr_refinement(
    sense: str,
    net: ExtractedReLUNet,
    period_polytope: OperationalPolytope,
    coupling_ids: list[tuple[int, int]],
    coupling_input_output: dict[tuple[int, int], tuple[int, int]],
    alphas: dict[tuple[int, int], float],
    v_bounds: dict[tuple[int, int], tuple[float, float]],
    init_res_bounds: dict[tuple[int, int], tuple[float, float]],
    build_model_fn: Callable[
        [
            dict[tuple[int, int], np.ndarray],
            dict[tuple[int, int], list[tuple[float, float]]],
            dict[tuple[int, int], np.ndarray],
        ],
        tuple[HighsModelBuilder, list[CouplingRecord]],
    ],
    eval_exact_surrogate_fn: Callable[[np.ndarray], float],
    init_n_tangents: int = 9,
    target_gap: float = 0.01,
    max_iters: int = 8,
    refine_top_k: int = 6,
    time_limit: float = 10.0,
    mip_rel_gap: float = 0.002,
    use_polytope_lp: bool = True,
    prep_time_offset: float = 0.0,
) -> RefinementResult:
    """Iteratively refine Q-CDMR relaxation via Kelley tangents and partition-wise Residual-CROWN.

    Guarantees valid global dual bounds on the surrogate MINLP at every iteration and finite
    epsilon-convergence as tangent cuts and adaptive v-partitions shrink both quadratic and
    residual McCormick errors to zero.
    """
    t_start = time.perf_counter()
    is_min = sense == "minimize"

    v_edges_map: dict[tuple[int, int], np.ndarray] = {
        cid: np.array([v_bounds[cid][0], v_bounds[cid][1]], dtype=np.float64)
        for cid in coupling_ids
    }
    res_bounds_map: dict[tuple[int, int], list[tuple[float, float]]] = {
        cid: [init_res_bounds[cid]]
        for cid in coupling_ids
    }
    tangents_map: dict[tuple[int, int], np.ndarray] = {
        cid: np.linspace(v_bounds[cid][0], v_bounds[cid][1], max(3, int(init_n_tangents)))
        for cid in coupling_ids
    }
    # Cache per-(output_idx, input_idx, v_lo_round, v_hi_round) Residual-CROWN bounds across periods
    rc_cache: dict[tuple[int, int, float, float], tuple[float, float]] = {}

    best_surr = np.inf if is_min else -np.inf
    best_dual = -np.inf if is_min else np.inf
    best_primal: np.ndarray | None = None
    root_lp_bound = np.nan
    init_milp_obj = np.nan
    init_bilin_pct = np.nan
    final_bilin_pct = np.nan
    total_nodes = 0
    total_solve_time = 0.0
    prep_extra = 0.0
    history: list[dict] = []
    last_status = "Unknown"

    for it in range(max_iters):
        elapsed = prep_time_offset + (time.perf_counter() - t_start)
        rem_time = time_limit - elapsed
        if rem_time <= 0.02:
            break

        t_build0 = time.perf_counter()
        builder, records = build_model_fn(v_edges_map, res_bounds_map, tangents_map)
        prep_extra += time.perf_counter() - t_build0

        if it == 0:
            lp_res = builder.solve(relax_integrality=True, time_limit=min(rem_time, 1.0), threads=1)
            root_lp_bound = float(lp_res.objective)

        # Progressive per-iteration time allocation and adaptive early MIP gap so Iter 0
        # does not burn 60% of the budget proving 0.2% gap on the unrefined coarse relaxation
        base_share = time_limit / max(2.5, float(max_iters) * 0.65)
        iter_cap = max(0.30, base_share * (1.25 ** min(it, 6)))
        iter_tl = rem_time if it == max_iters - 1 else min(rem_time, iter_cap)
        iter_mip_gap = max(mip_rel_gap, 0.015 if it == 0 else (0.008 if it == 1 else mip_rel_gap))
        mip_res: SolveResult = builder.solve(
            relax_integrality=False,
            time_limit=iter_tl,
            mip_rel_gap=iter_mip_gap,
            threads=1,
        )
        total_solve_time += mip_res.solve_time
        total_nodes += mip_res.node_count
        last_status = mip_res.status

        # Update valid global dual bound (only when finite)
        if np.isfinite(mip_res.best_bound) and abs(mip_res.best_bound) < 1e15:
            if is_min:
                best_dual = max(best_dual, float(mip_res.best_bound))
            else:
                best_dual = min(best_dual, float(mip_res.best_bound))

        has_inc = (
            mip_res.primal is not None
            and np.isfinite(mip_res.objective)
            and abs(mip_res.objective) < 1e15
        )
        if not has_inc:
            history.append({"iter": it, "dual_bound": best_dual, "surr_obj": best_surr, "gap": np.nan})
            break

        if it == 0:
            init_milp_obj = float(mip_res.objective)

        assert mip_res.primal is not None
        exact_obj = float(eval_exact_surrogate_fn(mip_res.primal))
        bilin_pct = 100.0 * abs(float(mip_res.objective) - exact_obj) / (abs(exact_obj) + 1e-6)
        if it == 0:
            init_bilin_pct = bilin_pct

        improved = (exact_obj < best_surr) if is_min else (exact_obj > best_surr)
        if improved:
            best_surr = exact_obj
            best_primal = mip_res.primal.copy()
            final_bilin_pct = bilin_pct

        if np.isfinite(best_surr) and np.isfinite(best_dual):
            if is_min:
                cert_gap = max(0.0, best_surr - best_dual) / (abs(best_surr) + 1e-6)
            else:
                cert_gap = max(0.0, best_dual - best_surr) / (abs(best_surr) + 1e-6)
        else:
            cert_gap = np.nan

        history.append({
            "iter": it,
            "elapsed_s": prep_time_offset + (time.perf_counter() - t_start),
            "dual_bound": best_dual,
            "surr_obj": best_surr,
            "cert_gap": cert_gap,
            "bilin_err_pct": bilin_pct,
            "nodes": mip_res.node_count,
            "solve_s": mip_res.solve_time,
        })

        if np.isfinite(cert_gap) and cert_gap <= target_gap:
            break
        if it == max_iters - 1:
            break

        # Refine: Kelley tangents + adaptive partitioning on top-k residual McCormick errors
        t_ref0 = time.perf_counter()
        res_errors: list[tuple[float, CouplingRecord, float]] = []
        primal = mip_res.primal
        for rec in records:
            v_hat = float(primal[rec.v_var])
            r_hat = float(primal[rec.r_var])
            q_hat = float(primal[rec.q_var])
            m_hat = float(primal[rec.m_var])

            # 1. Kelley cut on q = v^2 whenever quadratic gap is non-trivial
            q_err = abs(rec.coeff * rec.alpha) * abs(v_hat * v_hat - q_hat)
            if q_err > 1e-4:
                cur_t = tangents_map[rec.cid]
                if np.min(np.abs(cur_t - v_hat)) > 1e-4 * (v_bounds[rec.cid][1] - v_bounds[rec.cid][0]):
                    tangents_map[rec.cid] = np.sort(np.append(cur_t, v_hat))

            # 2. Score residual McCormick error |coeff| * |m_hat - v_hat * r_hat|
            m_err = abs(rec.coeff) * abs(m_hat - v_hat * r_hat)
            if m_err > 1e-4:
                res_errors.append((m_err, rec, v_hat))

        res_errors.sort(key=lambda t: t[0], reverse=True)
        n_split_done = 0
        for _, rec, v_hat in res_errors[:refine_top_k]:
            edges = v_edges_map[rec.cid]
            # Locate active interval containing v_hat
            idx = int(np.searchsorted(edges, v_hat, side="right")) - 1
            idx = max(0, min(len(edges) - 2, idx))
            vl, vu = float(edges[idx]), float(edges[idx + 1])
            width = vu - vl
            if width <= 1e-3 * (v_bounds[rec.cid][1] - v_bounds[rec.cid][0]):
                continue
            # Clamp split point inside [vl + 0.15*width, vu - 0.15*width] to guarantee shrinking mesh
            split_pt = float(np.clip(v_hat, vl + 0.15 * width, vu - 0.15 * width))
            new_edges = np.insert(edges, idx + 1, split_pt)
            v_edges_map[rec.cid] = new_edges

            # Recompute Residual-CROWN ONLY on the two new sub-intervals (using cache across periods)
            in_idx, out_idx = coupling_input_output[rec.cid]
            alpha_val = alphas[rec.cid]
            sub_pairs = [(vl, split_pt), (split_pt, vu)]
            new_sub_bounds: list[tuple[float, float]] = []
            for s_lo, s_hi in sub_pairs:
                ckey = (out_idx, in_idx, round(s_lo, 5), round(s_hi, 5))
                if ckey not in rc_cache:
                    rc_cache[ckey] = compute_partitioned_residual_crown_bounds(
                        net, period_polytope, out_idx, in_idx, alpha_val,
                        np.array([s_lo, s_hi], dtype=np.float64),
                        use_polytope_lp=use_polytope_lp,
                    )[0]
                new_sub_bounds.append(rc_cache[ckey])

            old_rb = res_bounds_map[rec.cid]
            res_bounds_map[rec.cid] = old_rb[:idx] + new_sub_bounds + old_rb[idx + 1 :]
            n_split_done += 1

        prep_extra += time.perf_counter() - t_ref0
        if n_split_done == 0 and not res_errors:
            break

    total_time = prep_time_offset + (time.perf_counter() - t_start)
    if np.isfinite(best_surr) and np.isfinite(best_dual):
        final_gap = max(0.0, (best_surr - best_dual) if is_min else (best_dual - best_surr)) / (abs(best_surr) + 1e-6)
    else:
        final_gap = np.nan

    return RefinementResult(
        status=last_status,
        sense=sense,
        best_surrogate_obj=best_surr,
        best_dual_bound=best_dual,
        certified_minlp_gap=final_gap,
        root_lp_bound=root_lp_bound,
        initial_milp_obj=init_milp_obj,
        initial_bilin_err_pct=init_bilin_pct,
        final_bilin_err_pct=final_bilin_pct,
        iterations=len(history),
        total_time=total_time,
        prep_time=prep_time_offset + prep_extra,
        solve_time=total_solve_time,
        total_nodes=total_nodes,
        best_primal=best_primal,
        history=history,
    )
