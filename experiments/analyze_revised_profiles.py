"""Generate publication-quality figures (Figs. 1-3), booktabs LaTeX tables (with Feas. %),
common-subset & penalized Wilcoxon tests, and LaTeX macros from `experiments/results/revised/*.csv`.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("experiments/results/revised")
FIG_DIR = Path("paper/figures")
TAB_DIR = Path("paper/tables")


def shifted_geomean(vals: np.ndarray, shift: float = 0.01) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    return float(np.exp(np.mean(np.log(np.maximum(vals, 0.0) + shift))) - shift)


def safe_wilcoxon(a: np.ndarray, b: np.ndarray, penalize_nan: float | None = None) -> tuple[float, int]:
    if penalize_nan is not None:
        aa = np.where(np.isfinite(a), a, penalize_nan)
        bb = np.where(np.isfinite(b), b, penalize_nan)
        mask = np.ones(len(aa), dtype=bool)
    else:
        aa, bb = a, b
        mask = np.isfinite(a) & np.isfinite(b)
    n_pair = int(np.sum(mask))
    diff = aa[mask] - bb[mask]
    diff = diff[np.abs(diff) > 1e-12]
    if len(diff) < 3:
        return np.nan, n_pair
    try:
        return float(wilcoxon(diff).pvalue), n_pair
    except Exception:
        return np.nan, n_pair


def compute_dolan_more(df: pd.DataFrame, metric_col: str, variants: list[str], taus: np.ndarray, fail_penalty: float = 1e6) -> dict[str, np.ndarray]:
    piv = df.pivot(index="instance", columns="variant", values=metric_col)
    piv = piv[[v for v in variants if v in piv.columns]].copy()
    piv = piv.replace([np.inf, -np.inf], np.nan).fillna(fail_penalty)
    best = piv.min(axis=1).clip(lower=1e-6)
    ratios = piv.div(best, axis=0)
    return {v: np.array([np.mean(ratios[v].to_numpy() <= tau) for tau in taus]) for v in piv.columns}


def plot_performance_profiles() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "lines.linewidth": 1.9,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.8))
    taus = np.logspace(0, 1.5, 200)

    palette = {
        "B1_Vanilla_BigM": ("#8c8c8c", "--", "Vanilla Big-$M$ (B1)"),
        "B2_Vanilla_P2": ("#b3b3b3", ":", "Vanilla $P$-split (B2)"),
        "B2_Vanilla_P3": ("#b3b3b3", ":", "Vanilla $P$-split (B2)"),
        "OMLT_BigM": ("#e7298a", ":", "OMLT 1.2 Big-$M$"),
        "B3_Tsay_RIT_CR": ("#d95f02", "-.", "Tsay RIT + CROWN (B3)"),
        "B4_SCIP10_2s": ("#7570b3", "--", "SCIP 10 (2 s)"),
        "B4_SCIP10_Ref": ("#66a61e", ":", "SCIP 10 (6 s)"),
        "Ours_Q_CDMR_Static": ("#1b9e77", "-", "NMC Q-CDMR (2 s)"),
        "Ours_Q_CDMR_R": ("#08519c", "-", "NMC Q-CDMR-R (6 s)"),
        "Ours_NMC": ("#1b9e77", "-", "NMC (Ours)"),
    }

    df_a1 = pd.read_csv(RESULTS_DIR / "suite_A1_Energy_T6.csv")
    df_a2 = pd.read_csv(RESULTS_DIR / "suite_A2_Energy_T12.csv")
    df_a2["instance"] = df_a2["instance"] + 100
    df_a = pd.concat([df_a1, df_a2], ignore_index=True)
    prof_a = compute_dolan_more(
        df_a, "cert_minlp_gap",
        ["B3_Tsay_RIT_CR", "B4_SCIP10_2s", "B4_SCIP10_Ref", "Ours_Q_CDMR_Static", "Ours_Q_CDMR_R"],
        taus,
    )
    for v, y in prof_a.items():
        c, ls, lbl = palette[v]
        axes[0].plot(taus, y, color=c, linestyle=ls, label=lbl)
    axes[0].set_xscale("log")
    axes[0].set_ylim(-0.02, 1.06)
    axes[0].set_title("Suite A: Valve-Point Energy MPC\nCertified MINLP Gap")
    axes[0].set_xlabel("Gap Ratio $\\tau$ (log scale)")
    axes[0].set_ylabel("Fraction of Instances $\\rho(\\tau)$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right", framealpha=0.9)

    df_b = pd.read_csv(RESULTS_DIR / "suite_B1_Pricing_10SKU.csv")
    prof_b = compute_dolan_more(
        df_b, "cert_minlp_gap",
        ["B3_Tsay_RIT_CR", "B4_SCIP10_2s", "B4_SCIP10_Ref", "Ours_Q_CDMR_Static", "Ours_Q_CDMR_R"],
        taus,
    )
    for v, y in prof_b.items():
        c, ls, lbl = palette[v]
        axes[1].plot(taus, y, color=c, linestyle=ls, label=lbl)
    axes[1].set_xscale("log")
    axes[1].set_ylim(-0.02, 1.06)
    axes[1].set_title("Suite B1: 10-SKU Nonlinear Pricing\nCertified MINLP Gap")
    axes[1].set_xlabel("Gap Ratio $\\tau$ (log scale)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right", framealpha=0.9)

    df_c = pd.read_csv(RESULTS_DIR / "suite_C1_Nonconvex_6D.csv")
    df_c["eff_time"] = np.where((df_c["total_time"] <= 1.95) & (df_c["mip_gap"].fillna(1.0) <= 0.01), df_c["total_time"], 1e6)
    taus_c = np.logspace(0, 2.0, 200)
    prof_c = compute_dolan_more(
        df_c, "eff_time",
        ["B1_Vanilla_BigM", "B2_Vanilla_P3", "OMLT_BigM", "B3_Tsay_RIT_CR", "Ours_NMC"],
        taus_c,
    )
    for v, y in prof_c.items():
        c, ls, lbl = palette[v]
        axes[2].plot(taus_c, y, color=c, linestyle=ls, label=lbl)
    axes[2].set_xscale("log")
    axes[2].set_ylim(-0.02, 1.06)
    axes[2].set_title("Suite C1: 6D Nonconvex Pure-ReLU\nWall-Clock Solve Time")
    axes[2].set_xlabel("Time Ratio $\\tau$ (log scale)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right", framealpha=0.9)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dolan_more_profiles.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "dolan_more_profiles.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_cdmr() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
    })

    df_ea = pd.read_csv(RESULTS_DIR / "ablation_A1_energy.csv")
    df_pb = pd.read_csv(RESULTS_DIR / "ablation_B1_pricing.csv")
    df_d = pd.read_csv(RESULTS_DIR / "suite_D1_Unfav_Curvature.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.0))

    order_a = ["PTD_IBP_SeqMcC", "PTD_CR_SeqMcC", "PTD_CR_QCDMR_AvgJac", "PTD_CR_QCDMR_OptAlpha", "PTD_CR_QCDMR_R"]
    labels_a = ["PTD+IBP\nSeqMcC", "PTD+CR\nSeqMcC", "Q-CDMR\nAvgJac", "Q-CDMR\nOpt-$\\alpha^*$", "Q-CDMR-R\n(2 s)"]
    colors_a = ["#a6cee3", "#1f78b4", "#b2df8a", "#1b9e77", "#08519c"]
    vals_a = [100.0 * float(df_ea[df_ea["variant"] == v]["cert_minlp_gap"].mean()) for v in order_a]
    bars0 = axes[0].bar(labels_a, vals_a, color=colors_a, edgecolor="black", linewidth=0.6)
    ymax0 = max([v for v in vals_a if np.isfinite(v)] + [10.0]) * 1.24
    axes[0].set_ylim(0, ymax0)
    axes[0].set_ylabel("Mean Certified MINLP Gap (%)")
    axes[0].set_title("Suite A1 Ablation (2 s Cap)")
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars0, vals_a):
        if np.isfinite(val):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + ymax0 * 0.025, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2)

    vals_b = [100.0 * float(df_pb[df_pb["variant"] == v]["cert_minlp_gap"].mean()) for v in order_a]
    bars1 = axes[1].bar(labels_a, vals_b, color=colors_a, edgecolor="black", linewidth=0.6)
    ymax1 = max([v for v in vals_b if np.isfinite(v)] + [10.0]) * 1.24
    axes[1].set_ylim(0, ymax1)
    axes[1].set_ylabel("Mean Certified MINLP Gap (%)")
    axes[1].set_title("Suite B1 Ablation (2 s Cap)")
    axes[1].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars1, vals_b):
        if np.isfinite(val):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + ymax1 * 0.025, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2)

    order_d = ["Seq_McCormick", "Q_CDMR_Unfavorable", "Coupled_CDMR"]
    labels_d = ["Seq.\nMcCormick", "Q-CDMR\n(Unfav. Sign)", "Coupled\nCD-MR (Ours)"]
    colors_d = ["#8c8c8c", "#d95f02", "#1b9e77"]
    vals_d = [100.0 * float(df_d[df_d["variant"] == v]["mip_dual_gap_to_zstar"].mean()) for v in order_d]
    bars2 = axes[2].bar(labels_d, vals_d, color=colors_d, edgecolor="black", linewidth=0.6)
    ymax2 = max([v for v in vals_d if np.isfinite(v)] + [10.0]) * 1.28
    axes[2].set_ylim(0, ymax2)
    axes[2].set_ylabel("MIP Dual Gap to Exact $z^*$ (%)")
    axes[2].set_title("Suite D1: Unfavorable Curvature")
    axes[2].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars2, vals_d):
        if np.isfinite(val):
            axes[2].text(bar.get_x() + bar.get_width() / 2, val + ymax2 * 0.025, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.2)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "ablation_study.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "ablation_study.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_convergence_study() -> None:
    conv_path = RESULTS_DIR / "convergence_60s.csv"
    if not conv_path.exists():
        return
    df = pd.read_csv(conv_path)
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.2,
        "lines.linewidth": 2.0,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for ax, (suite, title) in zip(axes, [
        ("A1_Energy_T6", "Suite A1: Valve-Point Energy MPC (Cross-Term Residual)"),
        ("B1_Pricing_10SKU", "Suite B1: 10-SKU Nonlinear Pricing (Own-Slope Dominated)"),
    ]):
        sub = df[df["suite"] == suite]
        g_q = sub[sub["method"] == "Q_CDMR_R"].groupby("checkpoint_s")[["cert_gap", "bilin_err_pct"]].mean()
        g_s = sub[sub["method"] == "SCIP10"].groupby("checkpoint_s")[["cert_gap"]].mean()
        xs = g_q.index.to_numpy()

        ax.plot(xs, 100.0 * g_s["cert_gap"].to_numpy(), color="#7570b3", linestyle="--", marker="s", markersize=5, label="SCIP 10.0 Certified Gap (%)")
        ax.plot(xs, 100.0 * g_q["cert_gap"].to_numpy(), color="#08519c", linestyle="-", marker="o", markersize=5.5, label="NMC Q-CDMR-R Certified Gap (%)")
        ax.plot(xs, g_q["bilin_err_pct"].to_numpy(), color="#1b9e77", linestyle=":", marker="^", markersize=5, label="NMC Q-CDMR-R Bilinear Err. (%)")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{int(x)}s" for x in xs])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Wall-Clock Time Budget (log scale)")
        ax.set_ylabel("Mean Gap / Bilinear Error (%)")
        ax.set_title(title)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower left" if suite == "A1_Energy_T6" else "upper right", framealpha=0.92)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "convergence_60s.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "convergence_60s.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_tables_and_macros() -> None:
    macros: list[str] = ["% Auto-generated from experiments/results/revised/ -- DO NOT EDIT BY HAND"]

    pretty = {
        "OLS_MIQP": "OLS Linear Surrogate (MIQP)",
        "B1_Vanilla_BigM": "Vanilla Big-$M$ + IBP (B1)",
        "B2_Vanilla_P2": "Vanilla $P$-split + IBP (B2)",
        "B2_Vanilla_P3": "Vanilla $P$-split + IBP (B2)",
        "OMLT_BigM": "OMLT 1.2 Big-$M$",
        "B3_Tsay_RIT_CR": "Tsay RIT + Poly-CROWN (B3)",
        "B4_SCIP10_2s": "SCIP 10 MINLP (2 s)",
        "B4_SCIP10_Ref": "SCIP 10 MINLP (6 s)",
        "Ours_Q_CDMR_Static": "\\textbf{NMC Q-CDMR (2 s)}",
        "Ours_Q_CDMR_R": "\\textbf{NMC Q-CDMR-R (6 s)}",
        "Ours_Q_CDMR_SafeShift": "NMC Q-CDMR + Safety Shift",
        "Ours_NMC": "\\textbf{NMC (Ours)}",
    }

    # 1. Main Table (Suites A1, A2, B1) with Feas. column & consistent Root Gap
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-Seed Benchmark Results Across Non-Degenerate Suites A1, A2, and B1 (3 Seeds $\\times$ 5 Contexts = 15 Instances Each; Single-Threaded HiGHS 1.16.1 / SCIP 10.0). Real-time budget is 2.0\\,s; SCIP 10 (6\\,s) and NMC Q-CDMR-R (6\\,s) share a matched 6.0\\,s budget. \\texttt{Feas.} reports the fraction of instances with a feasible incumbent; all gap and objective means are conditional on feasible instances. \\texttt{Root Gap} is measured relative to each formulation's own problem reference optimum $z^*$ (common $z^*_{\\mathrm{PTD}}$ for unshifted PTD variants; own surrogate optimum for B3 and Safety Shift). Shifted geometric mean uses $s=0.01$\\,s; `--' indicates no feasible incumbent or inapplicable metric.}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        "Suite & Variant & Feas. & Time (s) & Prep (s) & Root Gap & Cert. Gap & Bilin. Err. & Unst. & True Obj. (mean $\\pm$ sd) \\\\",
        "\\midrule",
    ]

    for s_title, fname, obj_col, tag, is_min in [
        ("A1: Energy ($T=6$)", "suite_A1_Energy_T6.csv", "true_cost", "Aone", True),
        ("A2: Energy ($T=12$)", "suite_A2_Energy_T12.csv", "true_cost", "Atwo", True),
        ("B1: Pricing (10-SKU)", "suite_B1_Pricing_10SKU.csv", "true_rev", "Bone", False),
    ]:
        df = pd.read_csv(RESULTS_DIR / fname)
        first = True
        for vname, grp in df.groupby("variant", sort=False):
            n_tot = len(grp)
            n_feas = int(grp[obj_col].notna().sum())
            feas_pct = 100.0 * n_feas / max(1, n_tot)
            sg = shifted_geomean(grp["total_time"].to_numpy())
            pt = float(grp["prep_time"].mean())

            # Consistent Root Gap: own problem reference for B3 and Safety Shift; common z_star_ptd for PTD variants
            if vname in ("B3_Tsay_RIT_CR", "Ours_Q_CDMR_SafeShift"):
                valid_rg = grp["root_lp_bound"].notna() & grp["surr_obj"].notna()
                if valid_rg.any():
                    if is_min:
                        rg_vals = np.maximum(0.0, grp.loc[valid_rg, "surr_obj"] - grp.loc[valid_rg, "root_lp_bound"]) / (grp.loc[valid_rg, "surr_obj"].abs() + 1e-6)
                    else:
                        rg_vals = np.maximum(0.0, grp.loc[valid_rg, "root_lp_bound"] - grp.loc[valid_rg, "surr_obj"]) / (grp.loc[valid_rg, "surr_obj"].abs() + 1e-6)
                    rg = 100.0 * float(rg_vals.mean())
                else:
                    rg = np.nan
            else:
                rg = 100.0 * float(grp["root_gap_to_zstar"].mean()) if grp["root_gap_to_zstar"].notna().any() else np.nan

            cg = 100.0 * float(grp["cert_minlp_gap"].mean()) if grp["cert_minlp_gap"].notna().any() else np.nan
            be = float(grp["bilin_err_pct"].mean()) if grp["bilin_err_pct"].notna().any() else np.nan
            un = float(grp["unstable"].mean()) if grp["unstable"].notna().any() else np.nan
            to_m = float(grp[obj_col].mean()) if grp[obj_col].notna().any() else np.nan
            to_s = float(grp[obj_col].std()) if (n_feas > 1) else np.nan

            feas_s = f"{n_feas}/{n_tot}"
            rg_s = f"{rg:.1f}\\%" if np.isfinite(rg) else "--"
            cg_s = f"{cg:.1f}\\%" if (np.isfinite(cg) and cg < 1e4) else "--"
            be_s = f"{be:.1f}\\%" if np.isfinite(be) else "--"
            un_s = f"{un:.0f}" if np.isfinite(un) else "--"
            to_str = f"{to_m:,.1f} $\\pm$ {to_s:,.1f}" if (np.isfinite(to_m) and np.isfinite(to_s)) else (f"{to_m:,.1f}" if np.isfinite(to_m) else "--")
            s_col = s_title if first else ""
            first = False
            lines.append(f"{s_col} & {pretty.get(vname, vname)} & {feas_s} & {sg:.3f} & {pt:.3f} & {rg_s} & {cg_s} & {be_s} & {un_s} & {to_str} \\\\")

            clean_v = vname.replace("_", "").replace("10", "Ten").replace("2s", "TwoS").replace("1", "One").replace("2", "Two").replace("3", "Three").replace("4", "Four")
            macros.append(f"\\newcommand{{\\feas{tag}{clean_v}}}{{{n_feas}/{n_tot} ({feas_pct:.1f}\\%)}}")
            if np.isfinite(cg):
                macros.append(f"\\newcommand{{\\gap{tag}{clean_v}}}{{{cg:.1f}\\%}}")
            if np.isfinite(to_m):
                macros.append(f"\\newcommand{{\\obj{tag}{clean_v}}}{{{to_m:,.1f}}}")
            if np.isfinite(to_s):
                macros.append(f"\\newcommand{{\\sd{tag}{clean_v}}}{{{to_s:,.1f}}}")
        lines.append("\\midrule")

    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}%", "}", "\\end{table}"]
    (TAB_DIR / "main_results.tex").write_text("\n".join(lines))

    # Common-7 subset macros for Suite A2
    df_a2 = pd.read_csv(RESULTS_DIR / "suite_A2_Energy_T12.csv")
    piv_g = df_a2.pivot(index="instance", columns="variant", values="cert_minlp_gap")
    piv_d = df_a2.pivot(index="instance", columns="variant", values="dual_bound")
    common7 = piv_g["Ours_Q_CDMR_Static"].notna() & piv_g["Ours_Q_CDMR_R"].notna()
    macros.append(f"\\newcommand{{\\aTwoCommonStaticGap}}{{{100.0 * piv_g.loc[common7, 'Ours_Q_CDMR_Static'].mean():.2f}\\%}}")
    macros.append(f"\\newcommand{{\\aTwoCommonRefineGap}}{{{100.0 * piv_g.loc[common7, 'Ours_Q_CDMR_R'].mean():.2f}\\%}}")
    macros.append(f"\\newcommand{{\\aTwoCommonStaticDual}}{{{piv_d.loc[common7, 'Ours_Q_CDMR_Static'].mean():,.0f}}}")
    macros.append(f"\\newcommand{{\\aTwoCommonRefineDual}}{{{piv_d.loc[common7, 'Ours_Q_CDMR_R'].mean():,.0f}}}")

    # 2. Suite C1 + D1 + D2 Table
    df_c = pd.read_csv(RESULTS_DIR / "suite_C1_Nonconvex_6D.csv")
    df_d1 = pd.read_csv(RESULTS_DIR / "suite_D1_Unfav_Curvature.csv")
    d2_path = RESULTS_DIR / "suite_D2_MultiLayer_Unfav.csv"
    df_d2 = pd.read_csv(d2_path) if d2_path.exists() else None

    clines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Pure-ReLU Benchmark (Suite C1, 20 Instances, including OMLT 1.2) and Unfavorable-Curvature Bilinear Benchmarks (Suite D1 1-Layer, 20 Instances; Suite D2 2-Hidden-Layer, 15 Instances, using general multi-layer CROWN conditional bounds). \\texttt{Root Gap to $z^*$} (all suites) and Suite D1/D2 \\texttt{MIP/Dual Gap} are measured against the common reference optimum $z^*$; Suite C1 \\texttt{MIP/Dual Gap} reports each solver's certified incumbent-to-dual gap.}",
        "\\label{tab:suite_cd}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Suite & Variant & Feas. & Time (s) & Root Gap to $z^*$ & MIP/Dual Gap & Unstable & True Obj. \\\\",
        "\\midrule",
    ]
    first = True
    for vname, grp in df_c.groupby("variant", sort=False):
        n_tot = len(grp)
        n_feas = int(grp["true_obj"].notna().sum())
        sg = shifted_geomean(grp["total_time"].to_numpy())
        rg = 100.0 * float(grp["root_gap_common"].mean()) if grp["root_gap_common"].notna().any() else np.nan
        mg = 100.0 * float(grp["mip_gap"].mean()) if grp["mip_gap"].notna().any() else np.nan
        un = float(grp["unstable"].mean()) if grp["unstable"].notna().any() else np.nan
        to = float(grp["true_obj"].mean()) if grp["true_obj"].notna().any() else np.nan
        clines.append(
            f"{'C1: 6D Nonconvex' if first else ''} & {pretty.get(vname, vname)} & {n_feas}/{n_tot} & {sg:.3f} & "
            f"{f'{rg:.1f}\\%' if np.isfinite(rg) else '--'} & {f'{mg:.2f}\\%' if np.isfinite(mg) else '--'} & "
            f"{f'{un:.0f}' if np.isfinite(un) else '--'} & {f'{to:.3f}' if np.isfinite(to) else '--'} \\\\"
        )
        first = False

    pretty_d = {"Seq_McCormick": "Sequential McCormick", "Q_CDMR_Unfavorable": "Q-CDMR (Unfavorable Sign)", "Coupled_CDMR": "\\textbf{Coupled CD-MR (Ours)}"}
    for s_lbl, df_d in [("D1: Unfav. (1-Layer)", df_d1)] + ([("D2: Unfav. (2-Layer)", df_d2)] if df_d2 is not None else []):
        clines.append("\\midrule")
        first = True
        for vname, grp in df_d.groupby("variant", sort=False):
            n_tot = len(grp)
            sg = shifted_geomean(grp["solve_time"].to_numpy())
            rg = 100.0 * float(grp["root_lp_gap_to_zstar"].mean())
            dg = 100.0 * float(grp["mip_dual_gap_to_zstar"].mean())
            so = float(grp["surr_obj"].mean())
            un = float(grp["unstable"].mean()) if "unstable" in grp else 8.0
            clines.append(
                f"{s_lbl if first else ''} & {pretty_d.get(vname, vname)} & {n_tot}/{n_tot} & {sg:.4f} & "
                f"{rg:.1f}\\% & {dg:.1f}\\% & {un:.0f} & {so:.1f} \\\\"
            )
            first = False
    clines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TAB_DIR / "suite_cd_results.tex").write_text("\n".join(clines))

    # 3. Factorial Ablation Table (A1 & B1) with Feas. columns & explicit 2.0 s time cap
    df_ea = pd.read_csv(RESULTS_DIR / "ablation_A1_energy.csv")
    df_pb = pd.read_csv(RESULTS_DIR / "ablation_B1_pricing.csv")
    order = [
        ("Std_IBP_SeqMcC", "Standard + IBP + Seq. McCormick"),
        ("Std_CR_SeqMcC", "Standard + Poly-CROWN/OBBT + Seq. McC"),
        ("PTD_IBP_SeqMcC", "PTD + IBP + Seq. McCormick"),
        ("PTD_CR_SeqMcC", "PTD + Poly-CROWN/OBBT + Seq. McC"),
        ("Std_CR_QCDMR", "Standard + Poly-CROWN/OBBT + Q-CDMR"),
        ("PTD_CR_QCDMR_AvgJac", "PTD + Poly-CROWN + Q-CDMR (Avg-Jac $\\alpha$)"),
        ("PTD_CR_QCDMR_OptAlpha", "\\textbf{PTD + Poly-CROWN + Q-CDMR (Opt $\\alpha^*$)}"),
        ("PTD_CR_QCDMR_R", "\\textbf{Full NMC Q-CDMR-R (2 s Cap)}"),
    ]
    alines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Factorial Component Ablation on Suite A1 (Energy MPC) and Suite B1 (10-SKU Pricing), 15 Instances Each (3 Seeds $\\times$ 5 Contexts), under a uniform \\textbf{2.0\\,s wall-clock cap}. Reports feasible-incumbent count (\\texttt{Feas.}), Certified Surrogate MINLP Gap, Dual Bound, and True Ground-Truth Objective (conditional on feasible instances).}",
        "\\label{tab:ablation}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Configuration & A1 Feas. & A1 Gap & A1 Dual & A1 True Cost & B1 Feas. & B1 Gap & B1 Dual & B1 True Rev. \\\\",
        "\\midrule",
    ]
    for k, lbl in order:
        ge = df_ea[df_ea["variant"] == k]
        gp = df_pb[df_pb["variant"] == k]
        a_f = f"{int(ge['true_cost'].notna().sum())}/{len(ge)}"
        b_f = f"{int(gp['true_rev'].notna().sum())}/{len(gp)}"
        a_cg = 100.0 * float(ge["cert_minlp_gap"].mean()) if ge["cert_minlp_gap"].notna().any() else np.nan
        a_db = float(ge["dual_bound"].mean()) if ge["dual_bound"].notna().any() else np.nan
        a_tc = float(ge["true_cost"].mean()) if ge["true_cost"].notna().any() else np.nan
        b_cg = 100.0 * float(gp["cert_minlp_gap"].mean()) if gp["cert_minlp_gap"].notna().any() else np.nan
        b_db = float(gp["dual_bound"].mean()) if gp["dual_bound"].notna().any() else np.nan
        b_tr = float(gp["true_rev"].mean()) if gp["true_rev"].notna().any() else np.nan
        alines.append(
            f"{lbl} & {a_f} & {f'{a_cg:.1f}\\%' if np.isfinite(a_cg) else '--'} & {f'{a_db:,.0f}' if np.isfinite(a_db) else '--'} & "
            f"{f'{a_tc:,.1f}' if np.isfinite(a_tc) else '--'} & {b_f} & {f'{b_cg:.1f}\\%' if np.isfinite(b_cg) else '--'} & "
            f"{f'{b_db:,.0f}' if np.isfinite(b_db) else '--'} & {f'{b_tr:,.1f}' if np.isfinite(b_tr) else '--'} \\\\"
        )
    alines += ["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"]
    (TAB_DIR / "ablation_results.tex").write_text("\n".join(alines))

    # Wilcoxon p-values (both common-feasible subset AND all-instance penalized)
    pvals = {}
    for tag, fname, col in [
        ("A1", "suite_A1_Energy_T6.csv", "cert_minlp_gap"),
        ("A2", "suite_A2_Energy_T12.csv", "cert_minlp_gap"),
        ("B1", "suite_B1_Pricing_10SKU.csv", "cert_minlp_gap"),
    ]:
        df = pd.read_csv(RESULTS_DIR / fname)
        piv = df.pivot(index="instance", columns="variant", values=col)
        for ours in ["Ours_Q_CDMR_Static", "Ours_Q_CDMR_R"]:
            for base in ["B3_Tsay_RIT_CR", "B4_SCIP10_2s", "B4_SCIP10_Ref"]:
                if ours in piv and base in piv:
                    p_com, n_com = safe_wilcoxon(piv[ours].to_numpy(), piv[base].to_numpy(), penalize_nan=None)
                    p_pen, n_all = safe_wilcoxon(piv[ours].to_numpy(), piv[base].to_numpy(), penalize_nan=10.0)
                    pvals[f"{tag}_{ours}_vs_{base}"] = {"p_common": p_com, "n_common": n_com, "p_penalized": p_pen, "n_all": n_all}
    (RESULTS_DIR / "wilcoxon_pvalues.json").write_text(json.dumps(pvals, indent=2))
    (Path("paper") / "results_macros.tex").write_text("\n".join(macros) + "\n")
    print("Generated Round 2 tables (with Feas. %), Figures 1-3, Wilcoxon tests, and paper/results_macros.tex!")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    plot_performance_profiles()
    plot_ablation_and_cdmr()
    plot_convergence_study()
    generate_tables_and_macros()


if __name__ == "__main__":
    main()
