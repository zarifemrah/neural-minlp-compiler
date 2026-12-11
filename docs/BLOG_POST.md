# Making AI Decisions Fast *and* Certifiably Reliable: Inside `neural-minlp-compiler`

**Quick Links:** [Preprint PDF (Zenodo DOI: 10.5281/zenodo.25107108)](https://doi.org/10.5281/zenodo.25107108) · [Open-Source Code (GitHub)](https://github.com/zarifemrah/neural-minlp-compiler) · [30-Second Casual Explainer](https://github.com/zarifemrah/neural-minlp-compiler/blob/main/docs/CASUAL_EXPLAINER.md)

![Neural-to-MINLP Compiler Hero Illustration](https://raw.githubusercontent.com/zarifemrah/neural-minlp-compiler/main/docs/images/blog_hero_nmc.png)

> **The Short Version (Plain-English Summary):** Modern AI models are great at predicting nonlinear real-world behavior—like retail demand cliffs or battery wear curves—but when you plug them into an optimization solver that multiplies a decision by an AI prediction (such as `price × demand` or `power × cost`), standard solvers stall. We built **`neural-minlp-compiler` (`nmc`)**, an open-source framework that co-designs the neural network and its mathematical relaxation together: it distills a compact network inside the real operating rules, peels off the dominant 1D quadratic curve with zero extra binary switches using a convex optimal slope, bounds only the tiny leftover residual, and adds a provable safety buffer. Across 100 multi-seed benchmark instances on free open-source solvers (`HiGHS` and `SCIP 10`), `nmc` cuts optimality gaps by **2×–3×** in 2–6 seconds on 10-product pricing, eliminates real-world inventory violations completely (**0.00** stockouts), and beats simple linear models by **\$1,050–\$1,995 per dispatch cycle** on power-grid energy management.

---

## Why Naive "AI Inside Optimization" Stalls

When you embed a standard ReLU neural network inside a Mixed-Integer Nonlinear Program (MINLP) using off-the-shelf toolkits (`OMLT`, `reluMIP`, `PySCIPOpt-ML`), two bottlenecks collide:

1. **Hundreds of uncertain yes/no switches:** Every unstable ReLU neuron ($\max(0, s)$) becomes a binary variable. Across a multi-period horizon, an unregularized network easily spawns **224–576 binary switches**.
2. **Bilinear nonconvexity (`decision × AI prediction`):** Multiplying `price × demand(price)` or `power × cost(power)` creates a curved surface. Wrapping it in loose flat boxes (sequential McCormick envelopes) leaves huge relaxation gaps, while spatial branch-and-bound (`SCIP`) struggles in tight 2–6 second windows.

In our non-degenerate benchmarks, vanilla Big-$M$ and $P$-split compilation with box bounds failed to find even a single feasible solution (**0/15**) within 2 seconds on both energy dispatch and 10-SKU pricing.

---

## Four Core Ideas Inside `nmc`

![Naive Loose Relaxation vs Polyhedral-Tight Compilation](https://raw.githubusercontent.com/zarifemrah/neural-minlp-compiler/main/docs/images/blog_comparison_nmc.png)

1. **Two-Phase Polyhedral-Tight Distillation (PTD):** Instead of training over an unconstrained box, we distill a compact ReLU student directly inside the operational polytope $\mathcal{X}(\xi)$, folding exact input/output standardization into the first and last weight matrices (zero extra MILP variables) and cutting unstable neurons roughly in half while keeping holdout $R^2 = 0.991\text{–}0.997$.
2. **Peeling Off the Clean Parabola (`Q-CDMR` with Convex Optimal $\alpha^*$) & Convergent Refinement (`Q-CDMR-R`):** For favorable-curvature products, we decompose $v \cdot y = \alpha^* v^2 + v \cdot r$, approximate $v^2$ with tangent cuts (**zero extra binaries**), cancel $-\alpha^* e_k^\top$ analytically inside the backward CROWN map (**Residual-CROWN**), and choose $\alpha^*$ via a 1-D convex optimization problem (Lemma 2). Wrapping this inside an adaptive Kelley-cut and partition-wise Residual-CROWN loop (`Q-CDMR-R`, Theorem 2) certifies global optimality on the surrogate MINLP.
3. **Conditionally Coupled `CD-MR` for Unfavorable Curvature:** When curvature bends the "wrong" way (e.g., economies-of-scale volume discounts), we proved naive single-neuron disaggregation collapses identically to sequential McCormick—whereas back-propagating multi-layer CROWN conditional active/inactive bounds ($<2\text{ ms}$) strictly tightens the relaxation (Proposition 1) with zero extra binaries.
4. **Exact Dual-Primal OBBT & Qualification-Free Safety Guarantees:** Online, `nmc` runs polytope-CROWN + 15 ms exact dual-primal selective OBBT (Proposition 2). Offline, we audit worst-case discrepancy $\hat{\varepsilon}$ and apply Theorem 1's safety shift so decisions remain **100% feasible** for the true underlying physics or demand model.

---

## Benchmark Highlights (100 Multi-Seed Instances, Open-Source HiGHS 1.16.1 & SCIP 10.0)

| Benchmark Suite | Key Baseline (Cert. Gap / True Obj.) | `nmc` Result (Cert. Gap / True Obj.) | Key Takeaway |
|---|---|---|---|
| **B1: 10-SKU Pricing (2 s)** | `SCIP 10` (42.5% / \$9,022.6) · `Tsay RIT+CR` (29.6% / \$10,229.2) | **`NMC Q-CDMR`** (**14.3%** / **\$10,405.4**) | **2.1×–3.0× tighter** gap ($p = 6.1\times 10^{-5}$) |
| **B1: 10-SKU Pricing (6 s)** | `SCIP 10` (31.0% / \$9,022.6) | **`NMC Q-CDMR-R`** (**12.0%** / **\$10,479.8**) | **2.6× tighter**; **0.00** inventory violations with safety shift |
| **A1: Energy MPC ($T=6$, 2 s)** | `SCIP 10` (55.1% / \$19,300.4) · `OLS MIQP` (\$16,660.0) | **`NMC Q-CDMR`** (**37.3%** / **\$15,610.5**) | Saves **\$3,690/horizon** vs. 2 s SCIP 10 & **\$1,050** vs. OLS |
| **A2: Energy MPC ($T=12$, 6 s)** | `SCIP 10` (52.7% / \$34,029.3) | **`NMC Q-CDMR-R`** (**43.1%** / **\$32,843.2**) | **15/15 (100%)** feasible; saves **\$1,186/horizon** |
| **C1: 6D Pure-ReLU (2 s)** | `OMLT 1.2 Big-M` (8/20 feas., 288.0% root gap) | **`NMC`** (**20/20 feas., 0.255 s, 35.8% root gap**) | Clean hierarchy & best ground-truth objective |
| **D1 & D2: Unfavorable Curvature** | `Seq. McCormick` (6.9% / 8.2% MIP dual gap) | **`Coupled CD-MR`** (**3.0%** / **2.8%** MIP dual gap) | **2.3×–2.9× tighter** in $<1.5\text{ ms}$ (0 extra binaries) |

### Ablation & 60-Second Convergence Regimes
Our 8-way ablation shows that on oscillatory valve-point energy costs, naive average-Jacobian $\alpha$ slightly *hurts* Q-CDMR (`45.2%` vs. `44.7%`), while Lemma 2's convex optimal $\alpha^*$ immediately rescues it (`37.4%`).

![Factorial Ablation and CD-MR Results](https://raw.githubusercontent.com/zarifemrah/neural-minlp-compiler/main/paper/figures/ablation_study.png)

Tracking `Q-CDMR-R` vs. `SCIP 10.0` out to **60 seconds** reveals a clear structural crossover: on own-slope-dominated pricing (Suite B1), `Q-CDMR-R` cuts bilinear error **13.4×** (`9.9% → 0.74%`) and dominates the tactical **2–10 s** window (`11.2%–9.2%` vs. `21.0%–19.0%`), while `SCIP 10.0`'s persistent spatial B&B tree catches up after 10–20 s (especially on cross-term-dominated Suite A1).

![60-Second Convergence Study](https://raw.githubusercontent.com/zarifemrah/neural-minlp-compiler/main/paper/figures/convergence_60s.png)

---

**Explore Further:** [Full 24-Page Preprint (Zenodo DOI: 10.5281/zenodo.25107108)](https://doi.org/10.5281/zenodo.25107108) · [GitHub Code & One-Command Replication](https://github.com/zarifemrah/neural-minlp-compiler)
