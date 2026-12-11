"""Generate Dolan-More performance profiles, ablation figures, and booktabs LaTeX tables."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("experiments/results/full")
FIG_DIR = Path("paper/figures")
TAB_DIR = Path("paper/tables")


def shifted_geomean(vals: np.ndarray, shift: float = 0.01) -> float:
    vals = np.asarray(vals, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.nan
    return float(np.exp(np.mean(np.log(vals + shift))) - shift)


def compute_dolan_more(df: pd.DataFrame, metric_col: str, variants: list[str], taus: np.ndarray, fail_penalty: float = 1e6) -> dict[str, np.ndarray]:
    """Compute Dolan-More performance profile rho_s(tau) over instances (lower metric_col is better)."""
    piv = df.pivot(index="instance", columns="variant", values=metric_col)
    piv = piv[[v for v in variants if v in piv.columns]].copy()
    # Replace NaN / inf with fail_penalty
    piv = piv.replace([np.inf, -np.inf], np.nan).fillna(fail_penalty)
    best = piv.min(axis=1).clip(lower=1e-6)
    ratios = piv.div(best, axis=0)

    profiles = {}
    for v in piv.columns:
        r = ratios[v].to_numpy()
        profiles[v] = np.array([np.mean(r <= tau) for tau in taus])
    return profiles


def plot_dolan_more_profiles() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    taus = np.logspace(0, 2.2, 200)

    palette = {
        "B1_Vanilla_BigM": ("#8c8c8c", "--", "Vanilla Big-$M$ (B1)"),
        "B2_Vanilla_P3": ("#b3b3b3", ":", "Vanilla $P$-split (B2)"),
        "B3_Tsay_RIT": ("#d95f02", "-.", "Tsay RIT (B3)"),
        "B4_SCIP_MINLP": ("#7570b3", "--", "SCIP MINLP (B4)"),
        "Ours_NMC_SCIP": ("#66a61e", ":", "NMC + SCIP"),
        "Ours_NMC_QuadCDMR": ("#1b9e77", "-", "NMC Q-CDMR (Ours)"),
        "Ours_NMC": ("#1b9e77", "-", "NMC (Ours)"),
    }

    # Panel 1: Energy MPC (A1 + A2 combined, 60 instances, Solve Time)
    df_a1 = pd.read_csv(RESULTS_DIR / "suite_A1_Energy_T6.csv")
    df_a2 = pd.read_csv(RESULTS_DIR / "suite_A2_Energy_T12.csv")
    df_a2["instance"] = df_a2["instance"] + 100
    df_a = pd.concat([df_a1, df_a2], ignore_index=True)
    # Penalize timed-out instances (> 1.95s or gap > 1%)
    df_a["eff_time"] = np.where((df_a["total_time"] <= 1.95) & (df_a["mip_gap"].fillna(1.0) <= 0.01), df_a["total_time"], 1e6)
    prof_a = compute_dolan_more(df_a, "eff_time", ["B1_Vanilla_BigM", "B3_Tsay_RIT", "B4_SCIP_MINLP", "Ours_NMC_QuadCDMR"], taus)
    for v, y in prof_a.items():
        c, ls, lbl = palette[v]
        axes[0].plot(taus, y, color=c, linestyle=ls, label=lbl)
    axes[0].set_xscale("log")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].set_title("Suite A: Energy MPC ($T\\in\\{6,12\\}$, 60 inst.)\nWall-Clock Solve Time")
    axes[0].set_xlabel("Performance Ratio $\\tau$ (log scale)")
    axes[0].set_ylabel("Fraction of Instances Solved $\\rho(\\tau)$")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # Panel 2: Pricing (B1, 30 instances, 2s MIP Gap)
    df_b = pd.read_csv(RESULTS_DIR / "suite_B1_Pricing_10SKU.csv")
    prof_b = compute_dolan_more(df_b, "mip_gap", ["B1_Vanilla_BigM", "B3_Tsay_RIT", "B4_SCIP_MINLP", "Ours_NMC_SCIP", "Ours_NMC_QuadCDMR"], taus)
    for v, y in prof_b.items():
        c, ls, lbl = palette[v]
        axes[1].plot(taus, y, color=c, linestyle=ls, label=lbl)
    axes[1].set_xscale("log")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].set_title("Suite B: 10-SKU Pricing (30 inst.)\n2 s Optimality Gap")
    axes[1].set_xlabel("Gap Ratio $\\tau$ (log scale)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    # Panel 3: 6D Nonconvex (C1, 30 instances, Wall-Clock Solve Time)
    df_c = pd.read_csv(RESULTS_DIR / "suite_C1_Nonconvex_6D.csv")
    df_c["eff_time"] = np.where((df_c["total_time"] <= 1.95) & (df_c["mip_gap"].fillna(1.0) <= 0.01), df_c["total_time"], 1e6)
    prof_c = compute_dolan_more(df_c, "eff_time", ["B1_Vanilla_BigM", "B2_Vanilla_P3", "B3_Tsay_RIT", "Ours_NMC"], taus)
    for v, y in prof_c.items():
        c, ls, lbl = palette[v]
        axes[2].plot(taus, y, color=c, linestyle=ls, label=lbl)
    axes[2].set_xscale("log")
    axes[2].set_ylim(-0.02, 1.05)
    axes[2].set_title("Suite C: 6D Nonconvex (30 inst.)\nWall-Clock Solve Time")
    axes[2].set_xlabel("Performance Ratio $\\tau$ (log scale)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dolan_more_profiles.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "dolan_more_profiles.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_study() -> None:
    df_ea = pd.read_csv(RESULTS_DIR / "ablation_A1_energy.csv")
    df_pb = pd.read_csv(RESULTS_DIR / "ablation_B1_pricing.csv")

    labels = ["Vanilla\n+SeqMcC", "+PTD\nOnly", "+PTD\n+CROWN", "Vanilla\n+Q-CDMR", "Full NMC\n(Ours)"]
    order = ["1_Vanilla_SeqMcC", "2_PTD_Only_SeqMcC", "3_PTD_CROWN_SeqMcC", "4_Vanilla_QuadCDMR", "5_Full_NMC_QuadCDMR"]
    colors = ["#8c8c8c", "#a6cee3", "#1f78b4", "#b2df8a", "#1b9e77"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))

    # Left: Energy MPC A1 Shifted Geo Solve Time (log scale)
    t_ea = [shifted_geomean(df_ea[df_ea["variant"] == v]["total_time"].to_numpy()) for v in order]
    bars0 = axes[0].bar(labels, t_ea, color=colors, edgecolor="black", linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Shifted Geo-Mean Time (s, log)")
    axes[0].set_title("Ablation: Suite A1 Energy MPC (Solve Time)")
    axes[0].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars0, t_ea):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:.3f}s", ha="center", va="bottom", fontsize=8.5)

    # Right: Pricing B1 Root LP Gap (%)
    g_pb = [100.0 * float(df_pb[df_pb["variant"] == v]["root_lp_gap"].mean()) for v in order]
    bars1 = axes[1].bar(labels, g_pb, color=colors, edgecolor="black", linewidth=0.6)
    axes[1].set_ylabel("Mean Root LP Gap (%)")
    axes[1].set_title("Ablation: Suite B1 10-SKU Pricing (Root LP Gap)")
    axes[1].grid(True, axis="y", alpha=0.3)
    for bar, val in zip(bars1, g_pb):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "ablation_study.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "ablation_study.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_latex_tables() -> None:
    suites = [
        ("A1: Energy MPC ($T=6$)", "suite_A1_Energy_T6.csv", "true_cost"),
        ("A2: Energy MPC ($T=12$)", "suite_A2_Energy_T12.csv", "true_cost"),
        ("B1: 10-SKU Pricing", "suite_B1_Pricing_10SKU.csv", "true_rev"),
        ("C1: 6D Nonconvex", "suite_C1_Nonconvex_6D.csv", None),
    ]
    pretty = {
        "B1_Vanilla_BigM": "Vanilla Big-$M$ (B1)",
        "B2_Vanilla_P3": "Vanilla $P$-split (B2)",
        "B3_Tsay_RIT": "Tsay RIT (B3)",
        "B4_SCIP_MINLP": "SCIP MINLP (B4)",
        "Ours_NMC_SCIP": "NMC + SCIP",
        "Ours_NMC_QuadCDMR": "\\textbf{NMC Q-CDMR (Ours)}",
        "Ours_NMC": "\\textbf{NMC (Ours)}",
    }

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{30-Instance Benchmark Results Across Suites A, B, and C (2.0 s Wall-Clock Cap on Apple M6).}",
        "\\label{tab:main_results}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Suite & Variant & Shifted Geo (s) & Solved $\\le 1$ s & Root LP Gap & 2 s MIP Gap & Unstable & True Obj. \\\\",
        "\\midrule",
    ]
    summary_print = []
    for s_title, fname, obj_col in suites:
        df = pd.read_csv(RESULTS_DIR / fname)
        first = True
        for vname, grp in df.groupby("variant", sort=False):
            sg = shifted_geomean(grp["total_time"].to_numpy())
            s1 = 100.0 * float(grp["solved_1s"].mean())
            rlp = 100.0 * float(grp["root_lp_gap"].mean()) if grp["root_lp_gap"].notna().any() else np.nan
            mg = 100.0 * float(grp["mip_gap"].mean()) if grp["mip_gap"].notna().any() else np.nan
            unst = float(grp["unstable"].mean()) if grp["unstable"].notna().any() else np.nan
            tobj = float(grp[obj_col].mean()) if (obj_col and obj_col in grp and grp[obj_col].notna().any()) else np.nan

            rlp_s = f"{rlp:.1f}\\%" if np.isfinite(rlp) else "--"
            mg_s = f"{mg:.2f}\\%" if (np.isfinite(mg) and mg < 1e4) else "--"
            unst_s = f"{unst:.1f}" if np.isfinite(unst) else "--"
            tobj_s = f"{tobj:,.1f}" if np.isfinite(tobj) else "--"

            s_col = s_title if first else ""
            first = False
            lines.append(f"{s_col} & {pretty.get(vname, vname)} & {sg:.4f} & {s1:.1f}\\% & {rlp_s} & {mg_s} & {unst_s} & {tobj_s} \\\\")
            summary_print.append({
                "Suite": s_title, "Variant": vname, "GeoTime(s)": round(sg, 4),
                "Solved<=1s(%)": round(s1, 1), "RootLPGap(%)": round(rlp, 2) if np.isfinite(rlp) else np.nan,
                "MIPGap(%)": round(mg, 2) if (np.isfinite(mg) and mg < 1e4) else np.nan,
                "Unstable": round(unst, 1) if np.isfinite(unst) else np.nan,
                "TrueObj": round(tobj, 1) if np.isfinite(tobj) else np.nan,
            })
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}%", "}", "\\end{table}"]
    (TAB_DIR / "main_results.tex").write_text("\n".join(lines))

    print("\n=== FULL 30-INSTANCE BENCHMARK SUMMARY ===")
    print(pd.DataFrame(summary_print).to_string(index=False))

    # Ablation LaTeX table
    df_ea = pd.read_csv(RESULTS_DIR / "ablation_A1_energy.csv")
    df_pb = pd.read_csv(RESULTS_DIR / "ablation_B1_pricing.csv")
    order = ["1_Vanilla_SeqMcC", "2_PTD_Only_SeqMcC", "3_PTD_CROWN_SeqMcC", "4_Vanilla_QuadCDMR", "5_Full_NMC_QuadCDMR"]
    anames = {
        "1_Vanilla_SeqMcC": "Vanilla Big-$M$ + Seq. McCormick",
        "2_PTD_Only_SeqMcC": "+ PTD-v2 Distillation Only",
        "3_PTD_CROWN_SeqMcC": "+ Polytope-CROWN \\& Selective OBBT",
        "4_Vanilla_QuadCDMR": "Vanilla Big-$M$ + Lifted Q-CDMR",
        "5_Full_NMC_QuadCDMR": "\\textbf{Full NMC (PTD + CROWN + Q-CDMR)}",
    }
    alines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{5-Way Component Ablation on Suite A1 (Energy MPC) and Suite B1 (10-SKU Pricing), 15 Instances Each.}",
        "\\label{tab:ablation}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Configuration & A1 Time (s) & A1 Solved $\\le 1$ s & B1 Root LP Gap & B1 2 s MIP Gap \\\\",
        "\\midrule",
    ]
    abl_print = []
    for k in order:
        ge = df_ea[df_ea["variant"] == k]
        gp = df_pb[df_pb["variant"] == k]
        te = shifted_geomean(ge["total_time"].to_numpy())
        se = 100.0 * float(ge["solved_1s"].mean())
        rg = 100.0 * float(gp["root_lp_gap"].mean())
        mg = 100.0 * float(gp["mip_gap"].mean())
        alines.append(f"{anames[k]} & {te:.4f} & {se:.1f}\\% & {rg:.2f}\\% & {mg:.2f}\\% \\\\")
        abl_print.append({"Config": k, "A1_GeoTime(s)": round(te, 4), "A1_Solved<=1s(%)": round(se, 1), "B1_RootLPGap(%)": round(rg, 2), "B1_MIPGap(%)": round(mg, 2)})
    alines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TAB_DIR / "ablation_results.tex").write_text("\n".join(alines))

    print("\n=== 5-WAY COMPONENT ABLATION SUMMARY ===")
    print(pd.DataFrame(abl_print).to_string(index=False))


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    plot_dolan_more_profiles()
    plot_ablation_study()
    generate_latex_tables()
    print(f"\nGenerated figures in {FIG_DIR}/ and LaTeX tables in {TAB_DIR}/")


if __name__ == "__main__":
    main()
