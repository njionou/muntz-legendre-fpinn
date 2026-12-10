# Per-run results — pointer (no duplication)

The per-run result files live beside the scripts that produced them,
under `code/`; they are not duplicated here.

- Graded-nodes experiment (49 trainings): `code/graded/results.json`
  (all runs), plus `code/graded/results_ext_A.json`,
  `results_ext_C1.json`, `results_ext_C2.json`, `results_ext_D.json`
  and `code/graded/results_w1.json` … `results_w4.json`;
  operator diagnostics in `code/graded/graded_operator_diagnostics.json`.
- 2-D example (24 trainings): `code/newex/results.json` (aggregates)
  and the 24 per-run files in `code/newex/runs/` (plus one pilot run
  in `code/newex/runs_pilot_nx16/`).
- Theory (Λ_N sweep and related quantities): `code/theory/lambda_N.json`,
  `code/theory/l2_signed.json`, `code/theory/bernstein_EN.json`,
  `code/theory/EN_estimate.json`, `code/theory/crude_bound_corrected.json`,
  `code/theory/crude_bound_first24.json`, `code/theory/check_weights.json`,
  `code/theory/fit_lambda.json`, `code/theory/analysis_summary.json`.
- 2-D operator checks: `code/newex/exact2d_check.json`,
  `code/newex/verify_formulas.json`, `code/newex/baseline_reproduction.json`.
