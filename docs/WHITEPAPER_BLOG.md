# Making AI Decisions Fast *and* Certifiably Reliable: Inside the Neural-to-MINLP Compiler

*By Emrah Zarifoglu, Ph.D.*  
*Companion to the technical paper: [Certified Polyhedral-Tight Compilation and Iterative Refinement for Hybrid Neural–Bilinear MINLPs](../paper/main.pdf)*

---

## The Gap Between "Predicting" and "Deciding"

Modern AI is remarkably good at **prediction**. A neural network can capture complex, non-smooth physical and economic behaviors—like valve-point generator heat-rate ripples, thermal feeder congestion thresholds, battery depth-of-discharge cliffs, or psychological price-ending cliffs where retail shoppers suddenly switch to competing products.

In fact, on these realistic industrial problems, simple linear or quadratic regression fails badly: in our valve-point energy dispatch benchmark, ordinary linear regression achieves an $R^2$ of only **0.79** (and quadratic regression **0.93**), leading to **\$1,050–\$1,995/horizon in avoidable operating costs** compared to a neural surrogate ($R^2 > 0.996$).

But prediction is only half the job. Operators still have to make **decisions** under hard physical and business rules:
- **In grid-scale energy dispatch (MPC):** Which units should stage up, how much power should each generator and battery dispatch over the next 6–12 periods, and how do we enforce ramp rates and battery state-of-charge balance under tight tactical budgets?
- **In multi-product markdown pricing:** What prices should we set across 10 competing SKUs over four periods to maximize revenue without violating markdown budgets, price monotonicity, or cross-period inventory caps?

That second half—finding the *best* decision subject to hard constraints with a **mathematical optimality and feasibility certificate**—is the domain of **Mixed-Integer Nonlinear Programming (MINLP)**.

So why don't companies simply plug their neural networks directly into an optimization solver?

**Because when you do, the solver usually stalls.**

---

## Why Naive "AI Inside Optimization" Stalls

When you translate a standard ReLU neural network into an optimization model using off-the-shelf toolkits (such as `OMLT`, `reluMIP`, or `PySCIPOpt-ML`), two structural bottlenecks collide:

1. **Every uncertain neuron becomes a yes/no branch.**  
   ReLU networks are built from piecewise-linear switches ($\max(0, s)$). Across a multi-period horizon, an unregularized network encoded with box bounds easily generates **224–576 uncertain binary switches**, causing branch-and-bound trees to explode.
2. **Multiplying a decision by an AI prediction creates a bilinear nonconvexity.**  
   In real industrial problems, you rarely optimize a neural network's output in isolation—you multiply it by your own decision variable:
   - **Energy dispatch cost** = `power dispatched` $\times$ `AI-predicted marginal cost(power, battery state)`
   - **Retail revenue** = `price` $\times$ `AI-predicted demand(prices)`
   
   Multiplying two decision-dependent quantities creates a nonconvex curved surface. Wrapping it in loose flat boxes (sequential McCormick envelopes) leaves huge relaxation gaps, while handing it to spatial branch-and-bound (`SCIP`) often fails to find tight dual bounds or high-quality schedules within tactical 2–6 second windows.

In our non-degenerate benchmarks, **vanilla neural-to-MIP compilation (`Big-M` and `P-split` with box IBP) failed to find a single feasible solution (0/15)** within 2 seconds on both energy dispatch and 10-SKU pricing.

---

## Our Approach: Co-Designing the AI *and* the Math Compiler

Instead of training an AI model in isolation and tossing it over the wall to a solver, we built **`neural-minlp-compiler` (`nmc`)**—an open-source offline/online compilation and iterative refinement framework that co-designs the surrogate network and its polyhedral relaxation together.

Four core ideas power `nmc`:

### 1. Two-Phase Polyhedral-Tight Distillation (PTD)
Most neural networks are trained over an unconstrained rectangular box, wasting capacity on impossible operating states. Instead, `nmc` keeps a high-capacity smooth teacher and distills it into a compact ReLU student sampled directly inside the **operational polytope $\mathcal{X}(\xi)$** (defined by physical and business constraints).
- **Phase 1** jointly minimizes prediction error, a differentiable polytope-box ReLU triangle-height penalty, and $\ell_1$ sparsity, while folding exact affine input/output standardization directly into the first and last weight matrices (**zero extra MILP variables**).
- **Phase 2** prunes near-zero weights ($|w| < 10^{-3}$) and runs a low-learning-rate recovery pass, preserving high accuracy ($R^2 = 0.991\text{–}0.997$) while cutting unstable ReLU binaries roughly in half (e.g., from 48 down to 19–29 per period).

### 2. Peeling Off the Clean Parabola (`Q-CDMR` with Optimal $\alpha^*$) & Convergent Refinement (`Q-CDMR-R`)
When an objective multiplies a decision by its own AI-predicted response—say, `price × demand(price)` or `power × cost(power)`—most of the curvature comes from a clean 1D quadratic trend ($\alpha v^2$).
- **`Q-CDMR` (Zero Extra Binaries):** Symbolically decomposes $v \cdot y = \alpha^* v^2 + v \cdot r$, outer-approximates $v^2$ with linear tangent cuts (**zero binary variables**), and cancels $-\alpha^* e_k^\top$ analytically *inside* the backward CROWN linear map (**Residual-CROWN**) to bound only the much smaller residual $r = y - \alpha^* v$ over $\mathcal{X}(\xi)$.
- **1-D Convex Optimal Slope $\alpha^*$ (Lemma 2):** Rather than guessing $\alpha$ from average gradients—which we show actually *hurts* performance on oscillatory valve-point costs—we prove that the Residual-CROWN width is **convex in $\alpha$** and solve a 1-D convex search ($<30\text{ ms}$) for the globally optimal $\alpha^*$.
- **Convergent Iterative Refinement (`Q-CDMR-R`, Theorem 2):** To close the remaining bilinear relaxation error to arbitrary tolerance $\tau$, `Q-CDMR-R` wraps `Q-CDMR` in a finitely convergent loop adding Kelley tangent cuts on $v^2$ and adaptive Alpine-style $v$-splits with **partition-wise Residual-CROWN** recomputation, reporting a rigorous **certified surrogate MINLP gap** (`UB − LB`) at every iteration.

### 3. Conditionally Coupled `CD-MR` for Unfavorable Curvature
What if curvature goes the "wrong" way—for example, economies-of-scale volume discounts where unit cost *decreases* with order size ($\partial y / \partial v < 0$ in minimization)? There, `Q-CDMR`'s lower tangents cannot tighten the lower bound.
- Using Fourier–Motzkin elimination, we proved that naive disjunctive McCormick–ReLU disaggregation collapses identically to sequential McCormick on a single neuron.
- By back-propagating CROWN linear maps for last-layer pre-activations $s_j(x)$ and solving tiny $d$-variable LPs ($<2\text{ ms}$ total) to obtain **conditional active/inactive bounds** $[v_{\mathrm{act},j}^L, v_{\mathrm{act},j}^U]$ and $[v_{\mathrm{inact},j}^L, v_{\mathrm{inact},j}^U]$, our **Conditionally Coupled `CD-MR`** strictly tightens the relaxation (Proposition 1) with zero extra binary variables.

### 4. Millisecond Online Tightening & Qualification-Free Safety Guarantees
Online—when a live load forecast or inventory snapshot arrives—`nmc` runs polytope-seeded CROWN plus a 15 ms **exact dual-primal selective OBBT** pass (Proposition 2) inside a warm-started **HiGHS** LP. Offline, we estimate the uniform discrepancy $\hat{\varepsilon}$ (audited against 10,000-sample worst-case error) and prove a **qualification-free a-posteriori sandwich certificate** (Theorem 1) whose safety shift $+L_{\Phi_k}\hat{\varepsilon}$ guarantees **true ground-truth constraint feasibility** even when constraints are active at the optimum.

---

## What Happens in Practice? (100-Instance Multi-Seed Benchmarks)

We evaluated `nmc` across **100 multi-seed instances** spanning six non-degenerate benchmark suites on single-threaded open-source **HiGHS 1.16.1**, **SCIP 10.0** (fed the exact same PTD + Polytope-CROWN student network for strict fairness), and **OMLT 1.2.2**:

### 1. 10-SKU, 4-Period Nonlinear Markdown Pricing (Suite B1, 84–87 Binaries)
- **2-Second Real-Time Budget:** `NMC Q-CDMR (2 s)` achieves **15/15 feasibility** and cuts the certified surrogate MINLP gap to **14.3%**—**2.1× tighter** than matched-bound `Tsay RIT + Poly-CROWN` (**29.6%**, $p = 6.1\times 10^{-5}$) and **3.0× tighter** than `SCIP 10.0` at 2 s (**42.5%**, $p = 6.1\times 10^{-5}$).
- **6-Second Matched Budget:** `NMC Q-CDMR-R (6 s)` drives the certified gap down to **12.0%** (**2.6× tighter** than 6 s `SCIP 10.0` at **31.0%**) while earning the highest ground-truth revenue (**\$10,479.8 ± 136.9** vs. **\$9,022.6** for `SCIP 10.0`).
- **Zero Ground-Truth Constraint Violations:** Without safety shifting, unshifted methods violate true inventory caps by **6.0–9.1 units** on average. Enabling Theorem 1's safety shift (`NMC Q-CDMR + Safety Shift`) cuts ground-truth inventory violations to **0.00 across all 15 instances** while still out-earning `SCIP 10.0` (\$9,270.3 vs. \$9,022.6).

### 2. Valve-Point Microgrid & Battery Energy Dispatch MPC (Suites A1 $T=6$ & A2 $T=12$, 134–296 Binaries)
- **Beating Linear MIQP:** OLS MIQP incurs \$16,660 (A1) and \$34,579 (A2) true dispatch cost—**\$1,050 to \$1,995/horizon worse** than `NMC Q-CDMR` (\$15,610 and \$32,584).
- **Suite A1 (2 s / 6 s):** At 2 s, `NMC Q-CDMR` (15/15 feasible) cuts certified gap to **37.3%** vs. **45.4%** (`Tsay RIT + Poly-CROWN`) and **55.1%** (`SCIP 10.0` 2 s, 14/15 feasible), saving **\$3,690/horizon** vs. 2 s `SCIP 10.0`. (Candidly, `Tsay RIT` achieves a slightly lower mean true cost of \$15,460 despite its wider gap, and at 6 s `SCIP 10.0` slightly edges `Q-CDMR-R` on gap—35.3% vs. 36.8%, $p = 0.45$—while `Q-CDMR-R` saves **\$1,552/horizon** in true cost.)
- **Suite A2 ($T=12$, 296 Binaries):** Under 2 s, `Tsay RIT` (4/15) and static `Q-CDMR` (7/15) only find feasible schedules on easier instances. At 6 s, **`NMC Q-CDMR-R` reaches 15/15 (100%) feasibility** with **43.1%** certified gap vs. **52.7%** for 6 s `SCIP 10.0` ($p = 6.1\times 10^{-5}$, saving **\$1,186/horizon**), and beats static `Q-CDMR` on the exact 7/15 common feasible subset (39.70% vs. 40.04% gap).

### 3. Pure-ReLU (`OMLT 1.2`) & Unfavorable-Curvature Procurement (Suites C1, D1, D2)
- **Suite C1 (6D Nonconvex, 20 Instances):** `nmc` (20/20 feasible, **0.255 s**, **35.8%** root LP gap) outperforms `OMLT 1.2 Big-M` (8/20 feasible, 1.959 s, 288.0% root gap), Vanilla Big-$M$, Vanilla $P$-split, and `Tsay RIT + Poly-CROWN`.
- **Suites D1 (1-Layer) & D2 (2-Hidden-Layer, Unfavorable Curvature):** Where unfavorable-sign `Q-CDMR` matches sequential McCormick, **Conditionally Coupled `CD-MR`** cuts MIP dual gaps by **2.3×** on D1 (`6.9% → 3.0%`) and **2.9×** on D2 (`8.2% → 2.8%`, also tightening the root LP gap from 10.0% to 9.2%) with only **1.45 ms** of conditional-bound overhead.

### 4. Ablation & 60-Second Convergence: Knowing Where Each Method Shines
Our 8-way factorial ablation (Figure below) shows why **optimal $\alpha^*$** is essential: on A1's oscillatory valve-point surface, naive average-Jacobian $\alpha$ slightly *degrades* Q-CDMR (`45.2%` vs. `44.7%`), whereas Lemma 2's convex $\alpha^*$ immediately cuts the gap to **37.4%** (and from `19.8% → 14.3%` on B1).

![Factorial Ablation and Unfavorable-Curvature CD-MR](../paper/figures/ablation_study.png)

Tracking `Q-CDMR-R` vs. `SCIP 10.0` out to **60 seconds** reveals two clear structural regimes:
- **Own-Slope-Dominated Pricing (Suite B1):** `Q-CDMR-R` slashes realized bilinear error **13.4×** (**9.9% → 0.74%**) and cuts certified gap from **11.2% → 5.7%**, outperforming `SCIP 10.0` by **1.9×–2.1×** across the tactical **2–10 s** window before `SCIP 10.0`'s persistent spatial B&B tree crosses over around 20 s (reaching 3.5% at 60 s).
- **Cross-Term-Dominated Energy MPC (Suite A1):** `Q-CDMR-R` beats `SCIP 10.0` at 2–5 s (`38.2%` vs. `41.9%`) and cuts bilinear error **2.5×** (`37.4% → 14.7%`), while `SCIP 10.0` closes the cross-variable residual dual bound faster after 10 s (reaching 22.5% at 60 s)—clearly motivating multivariate quadratic cross-term extensions for future work.

![60-Second Convergence Study](../paper/figures/convergence_60s.png)

---

## Why This Matters

As AI moves from passive dashboards into **closed-loop physical and economic control**—balancing power grids, scheduling factories, and pricing live inventory—speed without guarantees is risky, and guarantees without speed are unusable.

By treating a neural network not as an opaque black box, but as a **compilable polyhedral object** co-designed with the optimization solver, `neural-minlp-compiler` delivers tight, rigorously certified bounds and zero-violation operational decisions on free open-source solvers in tactical real-time windows.

---

*Want the full mathematical proofs (Theorems 1–2, Lemmas 1–2, and Propositions 1–2), complete benchmark formulations, 17 automated theorem-verification tests, and one-command replication scripts? Read the full 24-page paper in [paper/main.pdf](../paper/main.pdf) or follow the replication guide in [README.md](../README.md).*
