# `neural-minlp-compiler` (`nmc`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25107108.svg)](https://doi.org/10.5281/zenodo.25107108)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Preprint PDF](https://img.shields.io/badge/Preprint-PDF-b31b1b.svg)](paper/main.pdf)
[![Blog](https://img.shields.io/badge/Blog-openTHEORIE-f57c00.svg)](http://www.opentheorie.org/2026/12/making-ai-decisions-fast-and.html)

**Certified Polyhedral-Tight Compilation and Iterative Refinement for Hybrid Neural–Bilinear MINLPs**

*Emrah Zarifoglu, Ph.D.* (`emrah.zarifoglu@utexas.edu`)

This repository contains the complete open-source implementation and replication package accompanying *"Certified Polyhedral-Tight Compilation and Iterative Refinement for Hybrid Neural–Bilinear MINLPs"*. `nmc` co-designs polytope-aware ReLU distillation (`PTD`), zero-binary Lifted Own-Variable Quadratic + Residual-CROWN envelopes (`Q-CDMR`) with 1-D convex optimal slope selection ($\alpha^*$), conditionally coupled disjunctive McCormick–ReLU (`CD-MR`) for unfavorable curvature, exact dual-primal selective OBBT, and a finitely convergent iterative refinement engine (`Q-CDMR-R`).

---

## Headline Multi-Seed Results (100 Instances, Single-Threaded HiGHS 1.16.1 / SCIP 10.0)

| Benchmark Suite | Key Baseline (Cert. Gap / True Obj.) | `nmc` Result (Cert. Gap / True Obj.) | Highlight |
|---|---|---|---|
| **B1: 10-SKU Pricing (2 s)** | `SCIP 10.0` (42.5% / \$9,022.6) · `Tsay RIT+CR` (29.6% / \$10,229.2) | **`NMC Q-CDMR`** (**14.3%** / **\$10,405.4**) | **2.1×–3.0× tighter** gap ($p = 6.1\times 10^{-5}$) |
| **B1: 10-SKU Pricing (6 s)** | `SCIP 10.0` (31.0% / \$9,022.6) | **`NMC Q-CDMR-R`** (**12.0%** / **\$10,479.8**) | **2.6× tighter**; **0.00** inventory violations with safety shift |
| **A1: Valve-Point Energy ($T=6$, 2 s)** | `SCIP 10.0` (55.1% / \$19,300.4) · `OLS MIQP` (\$16,660.0) | **`NMC Q-CDMR`** (**37.3%** / **\$15,610.5**) | Saves **\$3,690/horizon** vs. 2 s SCIP 10 & **\$1,050** vs. OLS |
| **A2: Valve-Point Energy ($T=12$, 6 s)** | `SCIP 10.0` (52.7% / \$34,029.3) | **`NMC Q-CDMR-R`** (**43.1%** / **\$32,843.2**) | **15/15 (100%)** feasible; saves **\$1,186/horizon** ($p = 6.1\times 10^{-5}$) |
| **C1: 6D Pure-ReLU (2 s)** | `OMLT 1.2 Big-M` (8/20 feas., 288.0% root gap) | **`NMC`** (**20/20 feas., 0.255 s, 35.8% root gap**) | Clean hierarchy & best ground-truth objective |
| **D1 & D2: Unfavorable Curvature** | `Seq. McCormick` (6.9% / 8.2% MIP dual gap) | **`Coupled CD-MR`** (**3.0%** / **2.8%** MIP dual gap) | **2.3×–2.9× tighter** in $<1.5\text{ ms}$ (0 extra binaries) |

---

## Repository Structure

```text
neural-minlp-compiler/
├── src/nmc/
│   ├── distill/      # Two-Phase PTD (ptd.py), baselines, offline discrepancy verifier
│   ├── tighten/      # Polytope-CROWN, Residual-CROWN, optimal alpha*, multi-layer CD-MR bounds, selective OBBT
│   ├── symbolic/     # SymPy coupling pass (graph_pass.py), Q-CDMR, Coupled CD-MR, Glover (convexify.py)
│   ├── compile/      # Direct HiGHS Big-M/P-split (psplit.py), convergent Q-CDMR-R (refinement.py), API
│   └── teachers/     # Non-degenerate benchmark generators (Suites A1/A2, B1, C1)
├── tests/            # 17 automated unit & symbolic/numerical theorem-verification tests
├── experiments/      # Multi-seed runners, 60s convergence study, and table/figure generators
├── docs/             # Plain-English blog post and editorial visuals
├── paper/            # LaTeX manuscript (main.tex, theory.tex, appendix.tex, references.bib) & main.pdf
└── LICENSE           # MIT License
```

---

## Quickstart & One-Command Replication

Tested on Apple Silicon (ARM64, 32 GB RAM, Python 3.12) with single-threaded open-source **HiGHS 1.16.1**, **SCIP 10.0** (`pyscipopt 6.3.0`), **OMLT 1.2.2** (`pyomo 6.11.0`), and **PyTorch 2.15.0**.

```bash
# 1. Install dependencies (via uv)
uv sync

# 2. Run all 17 unit & automated theorem-verification tests (~5 s)
.venv/bin/pytest -v

# 3. Reproduce main multi-seed benchmarks (Suites A1, A2, B1, C1, D1 + 8-way ablations)
PYTHONPATH=src .venv/bin/python experiments/run_revised_benchmarks.py

# 4. Reproduce complete OMLT 1.2 C1 metrics, 2-layer Suite D2, 60s convergence study, and eps audit
PYTHONPATH=src .venv/bin/python experiments/run_round2_experiments.py

# 5. Regenerate all LaTeX tables, macros (paper/results_macros.tex), Wilcoxon tests, and Figures 1-3
PYTHONPATH=src .venv/bin/python experiments/analyze_revised_profiles.py

# 6. Compile manuscript PDF
cd paper && tectonic main.tex
```

---

## Citation

```bibtex
@misc{zarifoglu2026nmc,
  title={Certified Polyhedral-Tight Compilation and Iterative Refinement for Hybrid Neural--Bilinear {MINLP}s},
  author={Zarifoglu, Emrah},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.25107108},
  url={https://doi.org/10.5281/zenodo.25107108}
}
```
