# New hard example: 2-D time-fractional diffusion — report

Worker 3, paper-improvement project. Working directory:
`~/workspace/paper-muntz-fpinn/work/newex/` (all scripts, JSON and figures below
are relative to it). The paper itself (`paper_draft/`) was never edited.
All numbers below come from a script run saved in this directory; the script
path is cited next to each number's source.

## 0. Ground truth: the original code, and reproduction of the paper

The original code supplied by the user
(`~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code/`) is the
basis of every experiment here. All matrices come from it via
`campaign.matrix` (MLeg / L1 / L1-2); the spatial matrix from
`fracpinn2.cheb_D2`; the 1-D trainer `fracpinn2.train_pde` is the template
of the new 2-D trainer.

**Reproduction of Table 1** (`reproduce_baseline.py` →
`baseline_reproduction.json`): for every μ ∈ {0.3, 0.5, 0.7, 1/√2, 1.5},
Λ₂₄ is reproduced to within 0.9 % (ratios 0.991–1.007; e.g. μ=0.7:
1 709 937 vs 1.7×10⁶ published) and the operator error on E_μ(−t^μ) over
t ≥ 0.1 to within 1.1 % (e.g. μ=0.5: 7.72×10⁻¹⁵ vs 7.7×10⁻¹⁵; μ=0.7:
1.99×10⁻¹⁴ vs 2.0×10⁻¹⁴). L1 and L1-2 at K=48 and 512 for μ=0.5, 0.7 are
likewise reproduced within ~1 %. The README quick-start check gives
operator error 1.04×10⁻¹⁰ for μ=0.7 ("about 1e-10"). **The code matches the
paper; no discrepancy found.**

Two corrections to my own first from-scratch attempt (now deleted) are worth
recording, since they show why the original code had to be the ground truth:
my `operators.py` built the operator from L₂₃ (23 zeros) instead of L₂₄
(off-by-one in the exponent count), and my L1-2 used the quadratic
interpolant on the *first* interval, whereas the original `l12.py` uses
linear interpolation on the first interval and the quadratic through
(t_{k−1}, t_k, t_{k+1}) on later intervals. Both are fixed by using the
original code.

## 1. The example

**Problem.** Two-dimensional time-fractional diffusion, the direct 2-D
analogue of the paper's §5.3 PDE:

    D_t^μ u = u_xx + u_yy   on (0,1)² × (0,1],
    u(x,y,0) = sin(πx) sin(πy),   u = 0 on the boundary.

**Exact solution** (verified independently in §2):

    u(x,y,t) = E_μ(−2π² t^μ) sin(πx) sin(πy),

since D_t^μ E_μ(−a t^μ) = −a E_μ(−a t^μ) with a = 2π² and
Δ[sin πx sin πy] = −2π² sin πx sin πy.

**Why pure diffusion, not the Allen–Cahn variant.** The task allows choosing
the variant that trains reliably. Pure 2-D diffusion is the direct 2-D
analogue of §5.3, has an exact solution with zero forcing, and isolates
exactly the quantity the example is about — the cost of the time operator
on a tensor grid (256 spatial points multiply the K-vs-N cost ratio). A
nonlinear reaction term would need a manufactured forcing and would mix
optimisation difficulties of the nonlinearity into the cost comparison.
The Allen–Cahn variant remains future work.

**Why it is harder for L1 on cost.** On a tensor grid the time operator is
applied at every spatial point: network evaluations per epoch scale as
K·n_x·n_y (ML: 25·12·12 = 3600; L1-2/K=256: 256·12·12 = 36 864, i.e.
10.24× more), and the dense time-matrix application costs K² per spatial
point (ML: 25² = 625; K=256: 65 536, i.e. 104.9× more flops; counting only
nonzeros of the triangular L1/L1-2 matrices: 32 896 vs 576, i.e. 57.1×).
The spatial D2 cost is identical for all methods. The 2-D solution is also
harder in accuracy: its time factor decays with rate 2π² (vs π² in 1-D),
so its initial layer is ~4× steeper in t, see §3.

## 2. Independent verification of the formulas

`verify_formulas.py` → `verify_formulas.json`.

- **SymPy, termwise:** D^μ of the partial sums of E_μ(−a t^μ) equals −a
  times the partial sums under the power rule, for μ=0.5 and 0.7:
  symbolic difference identically 0, numeric spot checks 0.0.
- **Caputo integral, by quadrature:** D^μ u(t) computed from the definition
  (1/Γ(1−μ))∫₀ᵗ (t−s)^{−μ} u′(s) ds against −a E_μ(−a t^μ), a = 2π².
  The raw integrand fails (u′(s) ~ s^{μ−1}; tanh-sinh samples s where
  u′(s) ~ 10⁵⁰⁰, giving errors up to 10⁵¹ — first version of the check,
  kept in the git-less history of this directory only as a lesson). With
  the substitution s = t·v^{1/μ}, which cancels the s=0 singularity
  exactly (u′(s) = −aμ s^{μ−1} S(s) with S smooth), the quadrature agrees
  to 1.4×10⁻¹⁶ and 4.2×10⁻¹⁷ (μ=0.5, t=0.2, 0.6) and 2.9×10⁻¹⁷ and
  5.8×10⁻¹⁷ (μ=0.7). The S-series itself needs 150 digits internally:
  its terms peak at ~10¹⁰⁸ for μ=0.5, so 50 digits give garbage
  (a second failure mode found and fixed in the same script).
- **ML exactness on Λ₂₄ (Thm 4.1)** with the original matrix: max error
  over the 24 basis powers 1.80×10⁻¹³ (μ=0.5) and 3.85×10⁻¹¹ (μ=0.7) in
  double precision — consistent with Λ₂₄·ε_machine (Λ₂₄ = 9.7×10³ and
  1.7×10⁶).
- **Mittag-Leffler evaluation** (`exact2d.py` → `exact2d_check.json`):
  E_μ(−2π²t^μ) is evaluated by its defining series at 300 digits,
  cross-checked at 250 digits (relative agreement 0.0 in float64). The
  original code's evaluators cannot be used here: `fracpinn.ml` is a
  float64 series for a=1 only, and `fracpinn2.ml_big` (60-digit nsum)
  *does* in fact agree to 12 digits at every checked point — verified
  against the 300-digit series and, for μ=0.5, against the closed form
  E_{1/2}(−a√t) = e^{a²t}erfc(a√t) (agreement 0.0 in float64). The
  300-digit evaluation is kept as the reference because the intermediate
  series terms reach ~10¹⁶⁸, so a float64 series would catastrophically
  cancel. Exact-solution caches: `exact_solution_mu0.5.npz`,
  `exact_solution_mu0.7.npz` (E on the 51-point uniform t-grid;
  E(1) = 0.028546 for μ=0.5, 0.017635 for μ=0.7).

## 3. Operator error on the exact 2-D solution (Table 1 analogue)

`exact2d.py` → `exact2d_check.json`. Max |(M u)_i − D^μ u(t_i)| for
u(t) = E_μ(−2π²t^μ), D^μ u = −2π²u:

| method | μ=0.5, t≥0.1 | μ=0.5, all t>0 | μ=0.7, t≥0.1 | μ=0.7, all t>0 |
|---|---|---|---|---|
| ML, N=24 | 2.55×10⁻⁴ | 2.04×10⁻² | 1.44×10⁻⁶ | 7.13×10⁻³ |
| L1, K=48 | 2.77×10⁻³ | 5.38 | 1.94×10⁻² | 4.90 |
| L1, K=256 | 2.00×10⁻⁴ | 5.39 | 2.06×10⁻³ | 4.52 |
| L1-2, K=256 | 8.03×10⁻⁶ | 12.11 | 9.41×10⁻⁵ | 4.52 |

(At t=0 every method's row is 0 while the true derivative is −2π² ≈ −19.74;
that row is excluded from the loss for every method, as in the paper.)

**Honest finding: at μ=0.5 the ML operator is NOT the most accurate on
this solution.** Its error over t≥0.1 (2.55×10⁻⁴) is 32× larger than
L1-2/K=256 (8.03×10⁻⁶) and essentially tied with L1/K=256 (2.00×10⁻⁴).
The reason is the steeper initial layer: the 2-D time factor
E_μ(−2π²t^μ) has Müntz coefficients (−2π²)^k/Γ(μk+1) that decay much more
slowly than for a=1, so the best-approximation error E_N(u) in Thm 4.5 is
far larger, and Λ₂₄ = 9.7×10³ amplifies it. At μ=0.7 the usual ordering
returns (ML 1.44×10⁻⁶ vs L1-2/256 9.41×10⁻⁵, a 65× advantage). The
operator-error table therefore does *not* by itself predict the PINN
ranking at μ=0.5 — the training results in §5 are what matters, and they
must be read with this caveat. The "all t>0" column is dominated by the
first node for every method (ML: 2.04×10⁻² at t=3.4×10⁻⁵; L1/L1-2: ~5.4
at their first nodes).

**Spatial resolution** (`exact2d.py`): Chebyshev D2 on sin(πx)sin(πy):
nx=16: 6.92×10⁻¹¹; nx=20: 4.82×10⁻¹²; nx=12: 3.02×10⁻⁶ (separate check,
same script pattern). The spatial factor is a single Fourier mode, so
nx=12 already resolves it; the 3.02×10⁻⁶ residual floor is ~30× below the
expected PINN error (~10⁻⁴) and identical for all methods.

## 4. Training protocol and cost decision

`train_pde2d.py` (new code, built on `campaign.matrix` and
`fracpinn2.cheb_D2`). Adaptations from `train_pde` (§5.3), stated in full:

- network: 3 hidden layers × 32 tanh, input (x, y, t, t^μ) (4 inputs
  instead of 3), float64, PyTorch default initialisation, seeds 0–2,
  `torch.set_num_threads(1)`;
- trial function U = sin(πx)sin(πy) + x(1−x)y(1−y) t^μ g_θ(x,y,t,t^μ):
  exact IC and all four BCs (smoke-tested: IC error 0.0, boundary
  max |U| ≤ 1.2×10⁻¹⁶, i.e. float64 rounding of sin π);
- residual R = M_t U − U_xx − U_yy by matrix products (einsum along each
  axis; profiled: the time-matrix einsum costs 0.14 ms/call vs 0.11 ms for
  an explicit matmul — the matrices are not the bottleneck, the network
  forward+backward is);
- loss = mean squared residual over interior spatial points and time rows
  1: (t=0 row excluded, as in `train_pde`);
- Adam 6000 epochs, lr 1e-3 → 1e-5 exponential, then 2 L-BFGS rounds
  (500 iterations, history 50, strong Wolfe) — the paper's protocol,
  unchanged;
- error = max abs error on a 51×51×51 uniform (x, y, t) grid against the
  exact solution; per-epoch Adam times recorded individually, reported as
  median [IQR].

**Cost decision (nx=ny=12, not 16).** Measured on this box
(`probe_timing.py`, 20-epoch probes; `train_pde2d.py` pilot):

| method (μ=0.7, nx=16) | ms / Adam epoch (median) | Adam 6000 est. |
|---|---|---|
| ML, N=24 | 95.2 | 571 s |
| L1, K=48 | 199.4 | 1197 s |
| L1, K=256 | 582.2 | 3493 s |
| L1-2, K=256 | 792.9 | 4757 s |

The pilot ML run (nx=16, μ=0.7, seed 0) took 658 s total
(`runs_pilot_nx16/pde2d_MLeg_K24_mu0.7_s0.json`: maxerr 6.65×10⁻⁴,
1098 L-BFGS closure evaluations). A single L1-2/K=256 run at full
protocol would take well over 60 min, and the 24-run campaign several
hours (the box has 4 cores but a 1.5-CPU shared quota, and other workers
share it). Per the brief ("reduce seeds/grid first"), the grid was
reduced to nx=ny=12 (network evaluations ×0.56; the cost ratios vs ML 24
are independent of nx, and the 3.02×10⁻⁶ spatial floor is identical for
all methods). Seeds stay at 3 (the minimum for a median [IQR]) and the
6000-epoch + 2-L-BFGS protocol is unchanged. The nx=16 pilot is kept
aside in `runs_pilot_nx16/` and is NOT part of the campaign aggregates.

## 5. Campaign results

`run_campaign2d.py` (4 parallel workers) → `runs/pde2d_*.json` (24 runs:
MLeg 24, L1 48, L1 256, L1-2 256 × μ ∈ {0.5, 0.7} × seeds 0–2, nx=ny=12).
Aggregated by `summarize2d.py` → `results.json`, `tab_pde2d.tex`,
`fig_pde2d.png` (+ `fig_pde2d_data.json`). Sum of the 24 run wall times:
35 088 s. The campaign was interrupted twice by the environment (the
runner process was killed, first after ~18 min with 3 runs done, then
after ~112 min with 18 runs done); `run_campaign2d.py` is resumable and
the remaining runs were completed on relaunch — no run was repeated and
no result is affected.

Median [IQR] over 3 seeds of the maximum error on the 51×51×51 grid,
and median ms per Adam epoch (from `results.json`):

| method | μ=0.5 error | μ=0.5 ms/epoch | μ=0.7 error | μ=0.7 ms/epoch |
|---|---|---|---|---|
| ML, N=24 | 1.13×10⁻³ [1.10, 1.53]×10⁻³ | 91.1 | 7.63×10⁻⁴ [7.20, 8.60]×10⁻⁴ | 14.3 |
| L1, K=48 | 1.99×10⁻³ [1.93, 2.37]×10⁻³ | 94.5 | 2.12×10⁻² [2.11, 2.17]×10⁻² | 80.6 |
| L1, K=256 | 9.78×10⁻⁴ [9.01, 10.2]×10⁻⁴ | 316.7 | 2.74×10⁻³ [2.64, 2.90]×10⁻³ | 324.3 |
| L1-2, K=256 | 7.11×10⁻⁴ [7.05, 7.38]×10⁻⁴ | 319.7 | 5.32×10⁻⁴ [5.20, 6.76]×10⁻⁴ | 217.6 |

Per-seed max errors: μ=0.5 — ML 1.07, 1.13, 1.94×10⁻³; L1-48 1.86, 1.99,
2.75×10⁻³; L1-256 1.06, 0.83, 0.98×10⁻³; L1-2-256 0.71, 0.70, 0.77×10⁻³.
μ=0.7 — ML 0.76, 0.68, 0.96×10⁻³; L1-48 2.12, 2.22, 2.11×10⁻²; L1-256
3.07, 2.74, 2.53×10⁻³; L1-2-256 0.82, 0.53, 0.51×10⁻³. The nx=16 pilot
ML run (μ=0.7, seed 0: 6.65×10⁻⁴) sits in the same range as the nx=12
campaign runs, so the grid reduction does not drive the result.

**Verdict — the accuracy edge does not survive in 2-D, the cost edge
does.** L1-2 with 256 points is the most accurate method at both orders
(7.11×10⁻⁴ vs ML 1.13×10⁻³ at μ=0.5; 5.32×10⁻⁴ vs 7.63×10⁻⁴ at μ=0.7):
ML is within 1.6× / 1.4× of the best baseline, not ahead of it. ML beats
L1/256 clearly at μ=0.7 (3.6×) and is tied with it at μ=0.5, and crushes
L1/48 (28× at μ=0.7, 1.8× at μ=0.5). This is exactly what the operator
table of §3 predicted for μ=0.5, where ML's operator error on the 2-D
time factor (2.55×10⁻⁴) is 32× worse than L1-2/256 (8.03×10⁻⁶). The
honest paper claim for this example is therefore "ML matches the best
finite-difference baseline at a tenth of the cost", not "ML beats it";
the 1-D diffusion problem remains the accuracy showcase.

**Cost, measured** (exact counts from the run JSONs, `results.json`
`cost_ratios_vs_ML24`; identical for both μ):

| per Adam epoch | ML 24 | L1 48 | L1 / L1-2 256 | ratio K=256 / ML |
|---|---|---|---|---|
| network evaluations | 3 600 | 6 912 | 36 864 | **10.24×** |
| time-matrix flops, dense (as implemented) | 90 000 | 331 776 | 9 437 184 | **104.86×** |
| time-matrix flops, nonzeros only | 82 944 | 169 200 | 4 736 880 | **57.11×** |
| residual (loss) points | 2 400 | 4 700 | 25 500 | 10.63× |

The measured wall time per Adam epoch is consistent with the evaluation
count only up to batch-vectorisation: in the μ=0.5 window, where all
methods ran concurrently, K=256 costs ~3.5× ML per epoch (317–320 ms vs
91 ms), not 10×. **Timing caveat:** the box has a 1.5-CPU shared quota
with other workers active, so identical-cost runs differ by up to ~6×
between windows (ML: 91.1 ms/epoch at μ=0.5 vs 14.3 ms at μ=0.7 for the
same 3 600 evaluations). Absolute ms/epoch values are therefore
load-dependent; the exact evaluation/flop ratios above are the reliable
cost claim, and the ms/epoch column of the table should be read with
that caveat.

**Final loss is not comparable across methods** and is not tabulated:
ML ~1–2.5×10⁻⁴, L1-48 ~1×10⁻³, L1-256 ~3.5–8×10⁻³, L1-2-256
~2×10⁻² (μ=0.7) and ~1.1×10⁻¹ (μ=0.5) — yet L1-2 has the smallest max
error. The loss is dominated by the first time rows, where the
finite-difference operators are wrong by O(1)–O(10) (§3), so a larger
loss does not mean a worse solution here.

## 6. Deliverables

- `reproduce_baseline.py` → `baseline_reproduction.json` (Table 1
  reproduced from the original code; §0).
- `exact2d.py` → `exact2d_check.json`, `exact_solution_mu0.5.npz`,
  `exact_solution_mu0.7.npz` (exact solution, operator errors, Chebyshev
  checks; §§2–3).
- `verify_formulas.py` → `verify_formulas.json` (SymPy + Caputo
  quadrature + ML exactness; §2).
- `train_pde2d.py` (2-D trainer), `probe_timing.py` (timing probes),
  `run_campaign2d.py` (24-run campaign, resumable),
  `runs/pde2d_*.json` (24 per-run JSONs), `runs_pilot_nx16/` (nx=16 ML
  pilot, not part of the aggregates).
- `summarize2d.py` → `results.json` (per-run + aggregates + cost
  ratios), `tab_pde2d.tex`, `fig_pde2d.png`, `fig_pde2d_data.json`.
- `section_fragment.tex` — LaTeX-ready subsection 5.5 for the paper
  (includes `tab_pde2d.tex` and `fig_pde2d.png`; copy both files into
  `paper_draft/` when integrating). Compile-checked: `test_fragment.tex`
  (minimal document + fragment + table + figure) compiles with pdflatex
  with 0 errors and 0 undefined references (`test_fragment.pdf`, 2 pp.,
  visually checked).
- This report: `NEWEX_REPORT.md`.
