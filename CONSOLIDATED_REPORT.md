# Consolidated report — improving "Exact Müntz–Legendre operational matrices for fractional PINNs"

Coordinator verification of the three worker subagents, 2026-12-10.
Working directory: `~/workspace/paper-muntz-fpinn/`. The paper itself
(`paper_draft/`) was **not** edited by any worker or by the coordinator;
all verification compiles were done on scratch copies in `/tmp`.

All three workers built on the paper's original code
(`original_code/fractional_pinn_code/`, imported, not reimplemented),
with torch set to 1 thread per training.

## Coordinator verification performed

- **Cross-worker agreement on Λ₂₄:** all three workers independently
  reproduced the five published Λ₂₄ values from the original code, and
  they agree with each other to full float64 precision
  (e.g. μ=0.7: 1709937.3372491947 in `theory/lambda_N.json`,
  `graded/reproduce_lambda.json`, and `newex/baseline_reproduction.json`;
  ratios to published 0.991–1.007 for all five μ). **No contradiction
  between workers on any shared number.**
- **Graded medians recomputed** from `work/graded/results.json`
  (49 records): A 2.83×10⁻⁴, D 2.82×10⁻⁴, C1 2.30×10⁻³, C2 3.10×10⁻²,
  B 2.94×10⁻¹, Balt 2.30×10⁻¹, B2 3.27×10⁻¹ — all match the report.
  Operator diagnostics recomputed from
  `graded_operator_diagnostics.json`: B Λ=1.6685×10¹⁵, exactness
  6.25×10⁻², rank 3; A Λ=1.709937×10⁶ — match.
- **Newex aggregates recomputed** from `work/newex/results.json` and the
  24 per-run files in `work/newex/runs/`: medians, IQRs, cost ratios
  (10.24× evaluations, 104.86× dense flops, 57.11× nonzero flops) and
  `tab_pde2d.tex` entries all match.
- **Theory numbers spot-checked** in JSON: crude Λ bounds
  (log₁₀ 46.0/41.3/50.6/56.1/42.8 at N=24) and interpolant E_N values
  (e.g. μ=0.3, N=24: 5.25×10⁻¹⁴) match the report; 45/45 Λ_N cases present.
- **LaTeX:** the graded fragment was compiled by the coordinator spliced
  into a scratch copy of the paper (replacing Remark 4.7 and the
  Discussion paragraph): **0 errors, 0 undefined references, 12 pages,
  same 3 pre-existing overfulls**. The theory fragment was compile-checked
  by its worker the same way (0 errors, 0 undefined refs, 16 pages, no new
  overfulls); the newex fragment + table + figure were compile-checked by
  its worker in a standalone test document (0 errors, 0 undefined refs).
  Label/ref audit by the coordinator: theory fragment introduces only new
  labels and cites `Trefethen2013`, whose `\bibitem` it supplies;
  `tab:operator` (referenced by the theory fragment) lives in
  `tab_operator.tex`, `\input` by the paper — present. The newex
  `sec:pde` "collision" is only a `\label` inside a comment line, not a
  real duplicate. The graded `rem:nodes` collision is intentional
  (it is a replacement for the existing remark).
- **No number in any fragment was found unsourced** against its JSON,
  except for the one convention inconsistency flagged below.

## Task 1 — Convergence rate / bound on Λ_N (Worker 1: THEORY)

**Verdict.** Partial success, honestly stated. The published Λ₂₄ values
are reproduced to within 1%; Λ_N grows dichotomously — exp(c√N) with
c≈3.5–3.9 for μ=0.3, 0.7, 1/√2 (λ_{N-1}∼√N) and a power law N^3.33
(μ=0.5) / N^6.92 (μ=1.5) when λ_{N-1} grows linearly in N — but these
are **fits, not theorems**. A rigorous Λ_N bound is proved
(Thm `thm:LambdaBound`) yet is 10³⁵–10⁵⁰ too loose at N=24, so with the
proved bounds alone (1+Λ_N)E_N(u) **cannot** be shown to tend to zero.
What is proved: a Jackson rate by truncation for the full exponent set
(no spacing rule), an L² Jackson rate for the kept set (moment formula +
Parseval, signed Fourier coefficients — the sharp statement), and a
Bernstein sup-norm rate for the u-part only. The joint sup-norm rate for
the kept space is established **numerically** via the interpolant
(Prop `prop:interp`): with the certified Λ_N the product decays
spectrally, to 10⁻⁵–10⁻¹⁷ at N=24 in the numerical sup sense and
10⁻¹⁰–10⁻²⁰ in the proved L² sense. The two open problems of Remark 4.8
remain open, now stated precisely (Cor `cor:gap`).

**Key numbers.** Λ₂₄ reproduced: 2.28×10⁶ / 9.66×10³ / 1.71×10⁶ /
3.20×10⁶ / 3.12×10⁷ (μ=0.3/0.5/0.7/1/√2/1.5). Crude bound at N=24:
10^46.0 / 10^41.3 / 10^50.6 / 10^56.1 / 10^42.8. Operator error on
E_μ(−t^μ) reaches the float64 floor Λ_N·ε at N≥24 and then grows again
at N=40 — Table 1 reports rounding error, not approximation error, at
N=24.

**Paper corrections found.** (i) Remark `rem:gap` is wrong for
μ=1/√2: true minimal spacing is 0.0503 (7μ vs 5.0), not 0.12.
(ii) `exponent_set` drops exponents at distance *exactly* 0.1 (float
rounding decides them); a literal reimplementation of the paper text
gives Λ₂₄=3.15×10⁶ for μ=0.7 instead of 1.71×10⁶.
(iii) ‖V⁻¹‖_∞=1 is certified numerically in all 45 cases (residual
≤2.2×10⁻¹⁴⁹) but **not proved** — stated as a conjecture in the fragment.

**Fragments.**
- `work/theory/theorem_fragment.tex` — replaces Remark 4.8 (Open
  questions) in Section 4; includes `rem:gapcorr` (apply to Remark 4.7)
  and the `Trefethen2013` bibitem to add at the end of the bibliography.
- `work/theory/THEORY_REPORT.md`, `work/theory/lambda_N.json`
  (45 cases), `EN_estimate.json`, `l2_signed.json`,
  `bernstein_EN.json`, `crude_bound_corrected.json`, scripts
  `verify_lambda.py`, `fit_lambda.py`, `correct_crude.py`,
  `estimate_EN.py`, `bernstein_EN.py`, `l2_signed.py`,
  `check_weights.py`, `analyze.py`.

**What remains open.** A proved Λ_N bound within shouting distance of
the true values; a proved joint sup-norm Jackson rate for the kept
(spacing-rule) space; a proof that ‖V⁻¹‖_∞=1 and of quadrature-weight
positivity in general. **Do not quote the triangle-inequality L² bounds**
in `bernstein_EN.json` (`L2_dist_u_LambdaN` / `L2_dist_u_DmuLambdaN`) —
they are 10⁷–10¹¹× too loose; only the signed values `L2_signed_u` /
`L2_signed_Dmu` are the true distances.

## Task 2 — Square collocation on graded nodes (Worker 2: GRADED)

**Verdict. Conjecture REFUTED.** Square collocation on graded nodes
fails catastrophically (median max error 2.9×10⁻¹ over 3 seeds, vs
2.8×10⁻⁴ at Gauss zeros), while least squares on 48 Gauss nodes matches
square Gauss collocation exactly (median 2.8×10⁻⁴ over 10 seeds)
despite the same rank deficiency (rank 23, kernel 26) as the failing
least-squares operator on graded nodes. **Node placement is the cause,
not rank deficiency and not oversampling.** For square-graded nodes it
acts through Λ₂₄, which explodes to 1.7×10¹⁵ (cross-checked by two
independent constructions), so the double-precision operator is not even
exact on Λ₂₄ (error 6.3×10⁻²). The failure is robust across three graded
families (2.9×10⁻¹, 2.3×10⁻¹ denom-23, 3.3×10⁻¹ graded mesh).

**Key numbers** (μ=0.7, N=24, `fracpinn2.train_pde`, 49 trainings).
10 seeds: A (square Gauss) 2.83×10⁻⁴ [1.89, 5.72]×10⁻⁴;
D (LS Gauss48) 2.82×10⁻⁴ [2.01, 3.23]×10⁻⁴;
C1 (LS graded48, gap exponents) 2.30×10⁻³;
C2 (LS graded48, no-gap) 3.11×10⁻². 3 seeds: B (square graded)
2.94×10⁻¹; Balt 2.30×10⁻¹; B2 3.27×10⁻¹. Λ (excl. t=0):
A 1.71×10⁶, B 1.67×10¹⁵, Balt 2.88×10¹², B2 3.13×10¹⁴,
C1 1.08×10⁶, C2 4.59×10⁶, D 3.87×10⁵. The paper's LS Λ range
1.1–4.6×10⁶ is exactly the two exponent selections in the code
(C1/C2). Baseline reproduced: cell A median 2.83×10⁻⁴ vs paper 3.5×10⁻⁴.

**Caveats.** The paper's "2 of 3 fail, 1.4×10⁻²" is reproduced in
pattern only by C2 on seeds 0–2 (8.4×10⁻³, 1.2×10⁻², 2.6×10⁻²), not in
value; absent for C1 — it is variant-dependent, not a property of "the"
LS operator. Λ alone does not explain C1 vs A (similar Λ, 8× worse) nor
C1 vs C2 (Λ 4× apart, errors 13× apart); a placement mechanism beyond Λ
(residual-row distribution / Vandermonde conditioning) is still open and
is stated as such in the fragment. Trap found: the naive graded set
k=1..24 with denominator 23 has a duplicate node (t₂₂=t₂₄) and is exactly
singular — the primary graded set uses denominator 24.

**Fragments.**
- `work/graded/remark_fragment.tex` — replacement Remark 4.7
  (`rem:nodes`) + replacement Discussion paragraph ("Nodes and
  conditioning"). Compile-checked by the coordinator (see above).
- `work/graded/tab_nodes.tex` — 6-row table fragment (`tab:nodes`).
  Nothing in the paper references it yet; add `\input{tab_nodes.tex}`
  and a reference (e.g. in Remark 4.7 or §5.4) when integrating.
- `work/graded/GRADED_REPORT.md`, `work/graded/results.json`
  (49 per-seed records), `graded_operator_diagnostics.json`,
  `graded_operators.npz`, scripts `build_graded_operators.py`,
  `train_cells.py`, `crosscheck_B.py`, `reproduce_lambda.py`.
  `build_operators.py` is the superseded literal reimplementation —
  audit trail only, not used for any number.

**Fix before integrating (coordinator flag).** In `remark_fragment.tex`
the kernel dimensions mix conventions: D is quoted as "kernel of
dimension 26" (counting the inactive t=0 row) while square collocation
is quoted as "one-dimensional kernel, the constants" (excluding t=0).
Use **25 vs 1** (both excluding t=0), consistent with `tab_nodes.tex`,
or 26 vs 2 (both including it).

## Task 3 — New hard example, 2-D (Worker 3: NEWEX)

**Verdict.** A clean 2-D example that works; the accuracy claim is
weaker than hoped, the cost claim holds exactly. Problem:
D_t^μ u = u_xx + u_yy on (0,1)²×(0,1], exact solution
u = E_μ(−2π²t^μ) sin πx sin πy (pure diffusion — the Allen–Cahn
variant was set aside as future work because a nonlinear term would mix
optimisation difficulty into the cost comparison). **ML 24 does not beat
L1-2/256 on accuracy here** (ML within 1.6× / 1.4× of the best baseline),
but the cost claim holds quantitatively: **10.24× fewer network
evaluations and 104.9× fewer dense time-matrix flops (57.1× nonzero)
per epoch**. The honest paper claim for this example is "matches the best
baseline at a tenth of the cost", not "beats it"; the 1-D diffusion
problem remains the accuracy showcase. The μ=0.5 accuracy reversal was
predicted by the operator-error table (ML 2.55×10⁻⁴ vs L1-2/256
8.03×10⁻⁶ over t≥0.1), because the 2-D time factor's Müntz coefficients
decay much more slowly (rate 2π² vs π²).

**Key numbers** (nx=ny=12, 24 trainings, 3 seeds, median [IQR] max error
on a 51×51×51 grid). μ=0.5: ML 1.13×10⁻³ [1.10, 1.53]×10⁻³;
L1-48 1.99×10⁻³; L1-256 9.78×10⁻⁴; L1-2-256 7.11×10⁻⁴.
μ=0.7: ML 7.63×10⁻⁴ [7.20, 8.60]×10⁻⁴; L1-48 2.12×10⁻²;
L1-256 2.74×10⁻³; L1-2-256 5.32×10⁻⁴. Per-epoch evaluations:
ML 3 600 vs K=256 36 864; dense time-matrix flops 90 000 vs 9 437 184.
Wall time per Adam epoch is load-dependent (shared 1.5-CPU quota;
identical-cost runs differ up to ~6× between windows — e.g. ML 91.1 ms
at μ=0.5 vs 14.3 ms at μ=0.7 for the same 3 600 evaluations), so the
exact evaluation/flop ratios, not the ms/epoch column, are the reliable
cost statement; the fragment says this. Final loss is not comparable
across methods (ML ~10⁻⁴ vs L1-2 ~10⁻¹ at μ=0.5 despite the smallest
max error) and is not tabulated. Grid reduced 16→12 on cost grounds
(a single K=256 run at full protocol exceeds 60 min); the spatial floor
3.02×10⁻⁶ is ~30× below the PINN error and identical for all methods,
and the nx=16 ML pilot (6.65×10⁻⁴) is kept aside in
`runs_pilot_nx16/` and is not part of the aggregates.

**Fragments.**
- `work/newex/section_fragment.tex` — new subsection 5.5
  ("Two-dimensional time-fractional diffusion", `sec:pde2d`), to insert
  in §5 after the 1-D diffusion subsection; the Identification
  subsection moves to 5.6. Compile-checked by its worker.
- `work/newex/tab_pde2d.tex` (`tab:pde2d`) and
  `work/newex/fig_pde2d.png` (`fig:pde2d`) — copy both into
  `paper_draft/` when integrating.
- `work/newex/NEWEX_REPORT.md`, `work/newex/results.json`,
  `work/newex/runs/` (24 per-run JSONs), scripts `train_pde2d.py`,
  `run_campaign2d.py`, `summarize2d.py`, `verify_formulas.py`,
  `exact2d.py`, `reproduce_baseline.py`.

**What remains open.** A nonlinear (Allen–Cahn-type) variant; a 2-D run
at nx=ny=16/20 for all methods (too slow on this box); GPU timings.

## Integration notes (for the parent agent / authors)

1. **Where each fragment goes.**
   - Theory: replace the unlabeled "Open questions" remark at the end of
     §4 with `theorem_fragment.tex`; apply its `rem:gapcorr` to Remark
     4.7 (`rem:gap`); add the `Trefethen2013` bibitem at the end of the
     bibliography. Cost: +4 pages (12 → 16 in the worker's splice).
   - Graded: replace Remark 4.7 (`rem:nodes`, lines ~169–175) with the
     remark in `remark_fragment.tex`; replace the "Nodes and
     conditioning" paragraph in §6 with the fragment's Discussion
     paragraph; optionally `\input{tab_nodes.tex}` in §4 or §5.4 and
     reference `tab:nodes`. Cost: 0 pages (replacement). Fix the
     kernel-dimension convention first (25 vs 1, excluding t=0).
   - Newex: insert `section_fragment.tex` after §5.4 (1-D diffusion);
     it becomes §5.5, Identification becomes §5.6 — no other label
     changes are needed (`sec:pde2d`, `tab:pde2d`, `fig:pde2d` are new).
     Copy `tab_pde2d.tex` and `fig_pde2d.png` into `paper_draft/`.
     Cost: ~+2 pages. Figure `fig_results_forward.png` caption
     (panels i, j, l) is unaffected, but a 2-D panel could be added later.
2. **TODOs closed.** The `\todo` in Remark 4.7 ("test square collocation
   on graded nodes before submission") — closed, conjecture refuted.
   The `\todo` in Remark 4.8 ("decide whether to attempt these here or
   state them as open problems") — closed: attempted; partial results
   proved, the two problems restated precisely as still open.
3. **Numbers in the abstract / conclusion / §5.1 that must be updated.**
   - "614 trainings and 126 identification searches" (Introduction item
     4, §5.1 Set-up, Conclusion) no longer covers the new runs:
     49 graded trainings + 24 2-D trainings = 73 more (687 total if all
     counted; the nx=16 pilot is excluded from the aggregates). Decide
     whether to fold them into the campaign total or state them
     separately, and update the counts consistently in all three places.
   - §5.1 "Every configuration is trained with 10 random
     initialisations" — the decisive graded cells used 10 seeds, but the
     square-graded variants used 3 and the 2-D example used 3; qualify
     the sentence.
   - §6 "Scope" paragraph ("We considered one space dimension…") is no
     longer true once the 2-D example is added — rewrite it.
   - Introduction item 2 ("the improvement … over a least-squares
     variant is due to the nodes and to square collocation") needs a
     wording tweak: at Gauss nodes, square and LS collocation are
     indistinguishable (medians 2.83 vs 2.82×10⁻⁴); the improvement over
     LS-graded is due to the nodes, not to squareness.
   - Appendix `tab:discarded` row "diffusion at μ=0.7 fails for 2 of 3
     seeds" should be qualified as the no-gap-exponent LS variant on
     seeds 0–2 (C2), since the gap-rule variant (C1) does not fail.
   - §5.2 / Table 1 text: at N=24 the ML operator errors are at the
     float64 rounding floor Λ_N·ε, not the approximation floor (Worker 1).
   - Remark `rem:gap` text: minimal spacing for μ=1/√2 is 0.0503, not
     0.12; and the spacing rule drops exponents at distance exactly 0.1
     in floating point (Worker 1/2 finding).
4. **Estimated final length:** ~18 pages (12 baseline + 4 theory + ~2
   for the 2-D subsection), before any further edits.
5. **Blockers / honest limitations (summary).** No proved Λ_N bound
   close to the true values; no proved joint sup-norm Jackson rate for
   the kept space; ‖V⁻¹‖_∞=1 certified, not proved; the graded-LS vs
   Gauss gap at comparable Λ_N is unexplained; the 2-D example matches
   rather than beats L1-2/256 on accuracy; ms/epoch timings are
   load-dependent (use the exact flop/evaluation ratios); the newex
   grid is 12×12, not 16×16/20×20.
