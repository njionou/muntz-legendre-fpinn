# Müntz–Legendre fPINN — v2 (10 December 2026)

Revision of the 12-page draft (`paper_draft/`, v1) answering the three
requests. Now 18 pages, compiles with `pdflatex` (3 passes): 0 errors,
0 undefined references, only the 2 pre-existing overfulls (3.4 pt,
13.8 pt, also in v1). Sources + PDF in this folder; the working
directory with all scripts, JSON results and worker reports is
`~/workspace/paper-muntz-fpinn/` (original code in `original_code/`,
consolidated report in `work/CONSOLIDATED_REPORT.md`).

## 1. Convergence rate / bound on Λ_N — partial, stated honestly (§4)

- Λ₂₄ reproduced from the original code to within 1% for all five μ.
  Growth is dichotomous (fits, not theorems): exp(c√N), c ≈ 3.5–3.9,
  for μ = 0.3, 0.7, 1/√2; power law N^3.33 (μ = 0.5), N^6.92 (μ = 1.5).
- Proved: a crude bound on Λ_N (Thm 4.12) — but it is 10³⁵–10⁵⁰ too
  loose at N = 24, so with the proved bounds alone (1+Λ_N)E_N(u)
  cannot be shown to tend to zero (Cor. 4.23). Proved Jackson rates:
  by truncation for the full exponent set (Thm 4.18), in L² for the
  kept set (Thm 4.20, signed formula — the triangle-inequality version
  is 10⁷–10¹¹× too loose), and a Bernstein sup-norm rate for the
  u-part only (Thm 4.21). The joint sup-norm rate for the kept space
  is numerical evidence only (Prop. 4.22): with certified Λ_N the
  product decays spectrally (10⁻⁷–10⁻¹⁷ at N = 24 in the grid sense,
  10⁻¹⁰–10⁻²⁰ in the proved L² sense). The two open problems of the
  old Remark 4.8 are restated precisely as still open.
- Corrections found: Remark 4.7's spacing claim for μ = 1/√2 was
  wrong (true minimal spacing 0.0503, not 0.12); Table 1 errors at
  N = 24 sit at the float64 rounding floor Λ_N·ε, not the
  approximation floor (Remark 4.24). ‖V⁻¹‖_∞ = 1 is certified
  numerically in all 45 cases, not proved.

## 2. Square collocation on graded nodes — conjecture REFUTED (§4, Rem. 4.7)

- 2×2 design, μ = 0.7, N = 24, same space and training protocol,
  49 trainings. Square collocation on graded nodes fails
  catastrophically (median max error 2.9×10⁻¹, 3/3 seeds, vs
  2.8×10⁻⁴ at the zeros of L₂₄), robust across three graded families.
  Least squares on 48 Gauss nodes matches square Gauss collocation
  exactly (2.8×10⁻⁴, 10 seeds) despite the same rank deficiency
  (rank 23, kernel 25). Node placement is the cause, not rank
  deficiency and not oversampling. For square-graded nodes it acts
  through Λ₂₄ exploding to 1.7×10¹⁵, so the double-precision operator
  is not even exact on Λ₂₄ (error 6.3×10⁻²). New Table 1.
- The old "2 of 3 fail, 1.4×10⁻²" is the no-spacing-rule LS variant
  on seeds 0–2 only; with the spacing rule LS-graded does not fail
  (2.3×10⁻³). What Λ_N alone does not explain (C1 vs A at comparable
  Λ_N) is stated as open.

## 3. New hard example — 2-D time-fractional diffusion (§5.5)

- D_t^μ u = u_xx + u_yy on (0,1)²×(0,1], exact solution
  E_μ(−2π²t^μ) sin πx sin πy, 12×12 Chebyshev grid, 24 trainings,
  3 seeds. ML 24 does **not** beat L1-2/256 on accuracy here
  (1.13×10⁻³ vs 7.11×10⁻⁴ at μ = 0.5; 7.63×10⁻⁴ vs 5.32×10⁻⁴ at
  μ = 0.7 — within 1.6×/1.4×), but the cost claim holds exactly:
  10.24× fewer network evaluations and 104.9× fewer dense
  time-matrix flops (57.1× nonzero) per epoch. Honest claim:
  "matches the best baseline at a tenth of the network evaluations".
  New Table 5 and Figure 3. Pure diffusion, not Allen–Cahn (the
  nonlinear variant was set aside so optimisation difficulty would
  not mix into the cost comparison). ms/epoch in the table is
  load-dependent (ML 91.1 ms at μ = 0.5 vs 14.3 ms at μ = 0.7 for
  identical cost); the exact evaluation/flop ratios are the
  reliable cost statement.

## Counts and cross-references updated

- 614 → 687 forward trainings (614 main campaign + 49 node
  experiment + 24 two-dimensional); 126 identification searches
  unchanged. §5.1 now qualifies the "10 seeds" sentence (3 seeds
  for the square-graded variants and the 2-D problem).
- §6 Scope rewritten (one and two space dimensions); Intro item 2
  softened (at Gauss nodes square ≈ LS); Appendix discarded-table
  LS row qualified; both author TODOs in Remarks 4.7/4.8 closed.
- Table numbering shifted (new Table 1 = nodes; operator table is
  now Table 2); all references are by \ref and were recompiled.

## Fixes applied during integration (not in the worker fragments)

- Table 1 (nodes) was 113 pt too wide; wrapped in \resizebox as
  Table 2 already is. (The coordinator's "same 3 pre-existing
  overfulls" was wrong on this point.)
- Kernel dimensions put on one convention (excluding the t = 0 row):
  25 vs 1, matching Table 1 (the fragment said 26 vs 1).
- Proposition 4.22 reworded: the 599-point grid maxima are lower
  bounds on the interpolant error, i.e. numerical evidence for the
  decay of E_N, not certified upper bounds; Corollary 4.23
  reworded accordingly.
- The spacing correction was applied in place in Remark 4.7 and
  the meta-correction remark dropped (it would have contradicted
  the corrected text).
- "ML 24 ties L1-256 at μ = 0.5" softened to "within a factor 1.2"
  (medians 1.13×10⁻³ vs 9.78×10⁻⁴).

## Known discrepancies in the workers' files (kept as audit trail)

- `work/newex/results.json` header string says nx = ny = 16, but its
  aggregates prove 12×12 (3 600 evaluations = 25×144); the paper
  correctly says 12×12.
- `work/theory/lambda_N.json` field `log10_lam_crude` uses δ = 0.1
  for all μ; the paper's crude values use the true minimal spacing
  per μ (`crude_bound_corrected.json`, tag `delta_actual`).

## Still open (for the authors)

- A proved Λ_N bound anywhere near the true values; a proved joint
  sup-norm Jackson rate for the kept space; proof of ‖V⁻¹‖_∞ = 1 and
  of quadrature-weight positivity in general.
- Why LS-graded differs from square Gauss at comparable Λ_N.
- A nonlinear (Allen–Cahn-type) 2-D variant; a 2-D run at 16×16/20×20
  for all methods; GPU timings.
- Pre-existing author TODOs left in the draft: affiliations and
  e-mails, MSC confirmation, public code repository, funding,
  Borwein 1994 last page, final title/authors of the fractional
  discrete reference.
