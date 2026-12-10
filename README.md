# Exact Müntz–Legendre operational matrices for fractional physics-informed neural networks

**P. Njionou Sadjang** — University of Douala, National Higher Polytechnic School, Douala, Cameroon
(pnjionou@yahoo.fr)

**H. Donfack** — University of Douala, Douala, Cameroon (hubertdonfack@yahoo.fr)

Manuscript: `tex/muntz_legendre_fpinn.tex` (v5, elsarticle, prepared for
submission to the **Journal of Computational Physics**; **not yet submitted**).
Compiled v5: 18 pages, 0 errors, 0 undefined references, 0 overfull boxes.

## What this is

A fixed matrix **M**_N = W V⁻¹ that maps the values of a neural network at
N nodes (the zeros of the Müntz–Legendre polynomial L_N) to the values of its
Caputo derivative D^μ at the same nodes. The matrix is exact on the Müntz
space Λ_N = span{t^{λ₀}, …, t^{λ_{N−1}}}, with exponents from
Λ(μ; B) = {b + i + jμ}. It replaces automatic differentiation — unavailable
for fractional operators — by one matrix–vector product per training step.

The paper:

- proves exactness on Λ_N, a Gauss-type quadrature property of the nodes,
  and the error bound (1 + Λ_N)·E_N(u), with Λ_N = ‖M_N‖_∞ (certified
  Λ₂₄ values in §4);
- shows the conjecture of Remark 4.7 in the first draft was wrong: square
  collocation on graded nodes fails because of the node placement, not rank
  deficiency (square-graded Λ_N = 1.67×10¹⁵ vs 1.71×10⁶ at Gauss nodes);
- compares the Müntz–Legendre PINN with L1 and L1-2 PINNs in **687 forward
  trainings** and 126 identification searches, including a 2-D
  time-fractional diffusion example where the Müntz–Legendre method matches
  the best baseline at about a tenth of the cost (10.24× fewer network
  evaluations, 104.9× fewer dense time-matrix flops per epoch).

The theory is honestly partial: the proved bound on Λ_N is far too loose
(10³⁵–10⁴⁴ above the certified values) and the joint sup-norm Jackson rate
for the kept space is numerical evidence only, not a proof. See §4 of the
paper and `code/theory/THEORY_REPORT.md`.

## Repository layout

- `tex/` — v5 manuscript sources: `muntz_legendre_fpinn.tex`, all
  `tab_*.tex`, all `fig_*.png`, the compiled `muntz_legendre_fpinn.pdf`,
  and `CONVERSION_NOTES.md` (amsart → elsarticle conversion).
- `code/original_code/fractional_pinn_code/` — the original code as
  received: `muntzleg.py` (operator construction), `fracpinn2.py`
  (trainers, `muntz_matrix_nodes`), `fracpinn.py`, `l12.py`,
  `campaign.py`, `aggregate.py`, `fracinv.py`. Ground truth: if a script
  here disagrees with the paper text, the code is right.
- `code/theory/` — convergence rate / Λ_N bound: `verify_lambda.py`
  (reproduces Λ₂₄ and the Λ_N table), `fit_lambda.py`,
  `estimate_EN.py`, `bernstein_EN.py`, `l2_signed.py`,
  `check_weights.py`, `correct_crude.py`, `recompute_crude_first24.py`,
  plus `*.json` results and `THEORY_REPORT.md`, `theorem_fragment.tex`.
- `code/graded/` — graded-nodes experiment: `build_graded_operators.py`
  (operators from the original code), `train_cells.py` (the 49
  trainings), `crosscheck_B.py`, `reproduce_lambda.py`, plus
  `results.json` (all 49 runs), `graded_operator_diagnostics.json`,
  `GRADED_REPORT.md`, `remark_fragment.tex`, `tab_nodes.tex`.
  `build_operators.py` is a superseded literal reimplementation —
  audit trail only, not used for any reported number.
- `code/newex/` — 2-D example: `train_pde2d.py`,
  `run_campaign2d.py` (the 24 trainings), `summarize2d.py`,
  `exact2d.py`, `verify_formulas.py`, `reproduce_baseline.py`, plus
  `results.json`, the per-run JSONs in `runs/`, `NEWEX_REPORT.md`,
  `section_fragment.tex`, `tab_pde2d.tex`, `fig_pde2d.png`.
- `results/` — pointer to the per-run result files (no duplication; see
  `results/README.md`).
- `CONSOLIDATED_REPORT.md` — consolidated report of the three
  revision tasks (theory, graded nodes, 2-D example).
- `README_VERIFICATION.md` — verification bundle notes (quick checks,
  known quirks).
- `INTEGRATION_NOTES.md` — what changed in v2 and the fixes applied
  during integration.
- `REVIEW_NOTES_v3.md` — the 9 items of an independent review of v2
  and how v3 applied them.

## Environment

Python environment used for all runs: torch **2.14.1+cpu**, mpmath
**1.3.0**, numpy **2.5.4**, scipy **1.18.1** (CPU only, no GPU).
Set one thread per training (`torch.set_num_threads(1)`), as the
scripts do. LaTeX: TeX Live 2023, `pdflatex` (3 passes) rebuilds
`tex/muntz_legendre_fpinn.pdf` from `tex/` alone; `elsarticle.cls`
is required.

## Quick verification (from the repository root)

Add `code/original_code/fractional_pinn_code` to `PYTHONPATH` where a
script imports it. Note: `code/theory/verify_lambda.py` inserts the
original-code directory by an absolute path (see the `sys.path`
line at its top); on another machine, edit that line to point at
your copy of `code/original_code/fractional_pinn_code`.

1. Reproduce Λ₂₄ (paper Table 2 / §4):
   `python3 code/theory/verify_lambda.py` — full sweep, ~10–20 min.
   Expected Λ₂₄: μ=0.3: **2.28e6**, 0.5: **9.66e3**, 0.7: **1.71e6**,
   1/√2: **3.20e6**, 1.5: **3.12e7**.
2. Graded-nodes operators:
   `python3 code/graded/reproduce_lambda.py` (Λ₂₄ agreement) then
   `python3 code/graded/build_graded_operators.py` — expected
   square-graded Λ₂₄ = 1.67e15, exactness error 6.3e-2.
3. 2-D example: `python3 code/newex/verify_formulas.py`
   (operator errors on the exact time factor), then
   `python3 code/newex/run_campaign2d.py` for the 24 trainings
   (several minutes, 3 seeds × 8 configurations).

## Two known quirks in the workers' files (kept as-is, paper is correct)

- `code/newex/results.json` header string says nx = ny = 16, but its
  aggregates prove 12×12 (3 600 evaluations = 25×144); the paper
  says 12×12.
- `code/theory/lambda_N.json` field `log10_lam_crude` uses δ = 0.1
  for all μ; the paper's crude-bound values use the true minimal
  spacing per μ — see `crude_bound_corrected.json`
  (tag `delta_actual`).

## Citation

If you use this code, please cite the paper (preprint / journal
reference to be added after submission) and this repository:

> P. Njionou Sadjang and H. Donfack, "Exact Müntz–Legendre operational
> matrices for fractional physics-informed neural networks",
> DOI: [to be added after the Zenodo archiving of the first release].

## Licence

**To be confirmed by the authors before publishing (MIT proposed).**
No licence file is included yet; do not treat this repository as
licensed until one is added.
