# Müntz–Legendre fPINN — v5 verification bundle

Manuscript v5 (elsarticle, prepared for the Journal of Computational
Physics; **not yet submitted**), 18 pages, + every Python script and
JSON result behind the three requested revisions. Compiled v5:
0 errors, 0 undefined references, 0 overfull boxes. `pdflatex`
(3 passes) rebuilds `tex/muntz_legendre_fpinn.pdf` from `tex/` alone
(`elsarticle.cls` required).

This bundle is the v5 rebuild of the v2/v3 verification bundles:
`tex/` is v5 (amsart → elsarticle conversion, see
`tex/CONVERSION_NOTES.md`); the introduction line 73 and the data
availability statement now both say the code is publicly available
in a public code repository; the data availability statement carries
the placeholder `[PUBLIC DEPOSIT URL — to be inserted once the
deposit is live]`, to be replaced by the Zenodo DOI of the first
release. `code/` is unchanged from the v2 bundle except for the
fresh reproduction of `code/theory/lambda_N.json` (see quick check 1).

## Layout

- `tex/` — v5 sources: `muntz_legendre_fpinn.tex`, `tab_operator.tex`,
  `tab_ode.tex`, `tab_pde.tex`, `tab_ident.tex`, `tab_nodes.tex`,
  `tab_pde2d.tex`, `fig_architecture.png`, `fig_results_forward.png`,
  `fig_pde2d.png`, `muntz_legendre_fpinn.pdf` (compiled v5),
  `CONVERSION_NOTES.md`.
- `code/original_code/fractional_pinn_code/` — the original code as
  received: `muntzleg.py` (operator construction), `fracpinn2.py`
  (trainers, `muntz_matrix_nodes`), `fracpinn.py`, `l12.py`,
  `campaign.py`, `aggregate.py`, `fracinv.py`. Ground truth: if a
  script here disagrees with the paper text, the code is right.
- `code/theory/` — convergence rate / Λ_N bound: `verify_lambda.py`
  (reproduces Λ₂₄ and the Λ_N table), `fit_lambda.py`,
  `estimate_EN.py`, `bernstein_EN.py`, `l2_signed.py`,
  `check_weights.py`, `correct_crude.py`, `recompute_crude_first24.py`,
  plus `*.json` results (`lambda_N.json`, `l2_signed.json`,
  `bernstein_EN.json`, `EN_estimate.json`,
  `crude_bound_corrected.json`, `crude_bound_first24.json`,
  `check_weights.json`, `fit_lambda.json`, `analysis_summary.json`)
  and `THEORY_REPORT.md`, `theorem_fragment.tex`.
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
- `results/` — pointer to the per-run result files (no duplication;
  see `results/README.md`).
- `CONSOLIDATED_REPORT.md` — consolidated report of the three
  revision tasks.
- `INTEGRATION_NOTES.md` — what changed in v2, fixes applied during
  integration, and what is still open.
- `REVIEW_NOTES_v3.md` — the 9 items of an independent review of v2
  and how v3 applied them.

## Quick checks (from the bundle root)

Python environment used: torch 2.14.1+cpu, mpmath 1.3.0, numpy 2.5.4,
scipy 1.18.1. Set one thread per training (`torch.set_num_threads(1)`)
as the scripts do. Add `code/original_code/fractional_pinn_code` to
`PYTHONPATH` where a script imports it. Note:
`code/theory/verify_lambda.py` inserts the original-code directory by
an absolute path (see the `sys.path` line at its top); on another
machine, edit that line to point at your copy of
`code/original_code/fractional_pinn_code`.

1. Reproduce Λ₂₄ (paper Table 2 / §4):
   `python3 code/theory/verify_lambda.py` — full sweep, ~10–20 min.
   Expected μ=0.3: 2.28e6, 0.5: 9.66e3, 0.7: 1.71e6, 1/√2: 3.20e6,
   1.5: 3.12e7.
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
