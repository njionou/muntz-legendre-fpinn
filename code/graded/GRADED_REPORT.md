# Graded square collocation — report (Worker 2)

Work dir: `~/workspace/paper-muntz-fpinn/work/graded/`
Paper: `~/workspace/paper-muntz-fpinn/paper_draft/muntz_legendre_fpinn.tex`
Original code: `~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code/`
All experiments use the **original code** (imported, not reimplemented), per the
updated brief. Nothing in `paper_draft/` was edited.

## Verdict (one sentence)

**Conjecture REFUTED:** square collocation on graded nodes fails catastrophically
(median max error $2.9\times10^{-1}$, 3/3 seeds), while a least-squares operator
on 48 Gauss nodes succeeds exactly as well as square Gauss collocation
(median $2.8\times10^{-4}$) despite having the *same* rank deficiency
(rank 23, kernel 26) as the failing least-squares operator on graded nodes —
so the operative factor is node placement, and for square-graded nodes it acts
through the amplification constant, which explodes to
$\Lambda_{24}=1.7\times10^{15}$ (vs $1.7\times10^{6}$ at Gauss zeros).

## 1. Reproduction of the published baseline (original code)

Script: `reproduce_lambda.py` → `reproduce_lambda.json`, `reproduce_lambda.log`.
Quick start: `check_quickstart.py`.

| $\mu$ | $\Lambda_{24}$ reproduced | published (Tab. 1) | ratio | op. error, all nodes | op. error, $t\ge0.1$ |
|---|---|---|---|---|---|
| 0.3 | $2.279\times10^{6}$ | $2.3\times10^{6}$ | 0.991 | $7.3\times10^{-11}$ | $1.1\times10^{-12}$ |
| 0.5 | $9.658\times10^{3}$ | $9.7\times10^{3}$ | 0.996 | $1.2\times10^{-12}$ | $7.7\times10^{-15}$ |
| 0.7 | $1.710\times10^{6}$ | $1.7\times10^{6}$ | 1.006 | $1.0\times10^{-10}$ | $2.0\times10^{-14}$ |
| $1/\sqrt2$ | $3.196\times10^{6}$ | $3.2\times10^{6}$ | 0.999 | $1.4\times10^{-10}$ | $2.6\times10^{-14}$ |
| 1.5 | $3.123\times10^{7}$ | $3.1\times10^{7}$ | 1.007 | $1.1\times10^{-9}$ | $8.5\times10^{-11}$ |

All five $\Lambda_{24}$ values are reproduced to within 1%, and the README
quick-start operator error for $\mu=0.7$ ($1.04\times10^{-10}$ all nodes,
$1.99\times10^{-14}$ for $t\ge0.1$) matches the paper exactly.

Baseline PDE cell A (10 seeds, see §3): median max error $2.83\times10^{-4}$,
IQR $[1.89,5.72]\times10^{-4}$, vs the paper's $3.5\times10^{-4}$,
$[2.5,5.0]\times10^{-4}$ (Tab. `tab_pde.tex`). Reproduced.

## 2. Design

$\mu=0.7$, $N=24$, same space $\Lambda_{24}$ in every cell
($E_{24}=$ `exponent_set(0.7, 24)` $= \{0,0.7,1,1.4,1.7,2,2.1,2.4,2.7,3.0,3.1,
3.4,3.5,3.7,4.0,4.2,4.4,4.7,4.9,5.0,5.2,5.4,5.6,5.7\}$),
same trainer `fracpinn2.train_pde` (network 3×32 tanh, double precision,
Adam 6000 epochs lr $10^{-3}\!\to\!10^{-5}$, 2 L-BFGS rounds of 500 iterations,
$n_x=20$ Chebyshev points, trial $U=\sin\pi x+x(1-x)t^\mu g_\theta$,
error = max abs. error vs the exact solution on a $101\times101$ grid),
torch 1 thread per training. Operators built by `build_graded_operators.py` →
`graded_operators.npz`, `graded_operator_diagnostics.json`.

| cell | operator | nodes | $K$ | built with |
|---|---|---|---|---|
| A | square, Gauss | zeros of $L_{24}$ | 25 (incl. inactive $t{=}0$ row) | `muntzleg.ml_matrix` (dps 150), campaign convention |
| B | square, graded (PRIMARY) | $t_k=((1-\cos\pi k/24)/2)^{1/\mu}$, $k=1..24$ | 25 (incl. inactive $t{=}0$ row) | Legendre basis, `muntzleg` primitives, dps 150 (`square_legendre` in `build_graded_operators.py`) |
| Balt | square, graded (denominator 23) | $t_k=((1-\cos\pi k/23)/2)^{1/\mu}$, $k=0..23$ (incl. $t{=}0,1$) | 24 | same as B |
| B2 | square, graded mesh | $t_k=(k/24)^r$, $r=(2-\mu)/\mu$, $k=1..24$ | 25 (incl. inactive $t{=}0$ row) | same as B |
| C1 | least squares, 48 graded | $t_k=((1-\cos\pi k/47)/2)^{1/\mu}$, $k=0..47$ | 48 | `fracpinn2.muntz_matrix_E` (gap exponents) |
| C2 | least squares, 48 graded | same nodes as C1 | 48 | `fracpinn.muntz_matrix` (no-gap exponents) |
| D | least squares, 48 Gauss | zeros of $L_{48}$ | 49 (incl. inactive $t{=}0$ row) | `fracpinn2.muntz_matrix_nodes` on `muntzleg.zeros_of_LN` nodes |

`train_pde` excludes the first row (`R[1:]`) from the loss in every cell, so the
prepended/included $t=0$ row is inactive throughout, as in the campaign.
$\Lambda_N$ below is reported excluding the $t=0$ row, as in Remark 4.7
(the $t=0$ row changes nothing except for Balt, where it dominates:
$\Lambda=9.7\times10^{14}$ including it vs $2.9\times10^{12}$ excluding it).

**Node-definition trap found (2026-12-10, `debug_V.py` / `debug_V.log`):**
the naive graded set $t_k=((1-\cos\pi k/23)/2)^{1/\mu}$, $k=1..24$, is NOT
24 distinct nodes — $\cos(\pi\cdot22/23)=\cos(\pi\cdot24/23)$, so
$t_{22}=t_{24}$ and the interpolation matrix is *exactly* singular. The
paper's 48-node family ($k=0..47$, denominator 47) does not have this problem.
Cell B therefore uses denominator 24, $k=1..24$; Balt is the denominator-23
variant with $k=0..23$.

## 3. Operator diagnostics

Script: `build_graded_operators.py` (log `build_graded_operators3.log`).
$\Lambda=\|M\|_\infty$ on the float64 matrix actually used in training.
Rank at relative tolerance $10^{-10}$. Exactness $=\max|MV-W|$ on the monomial
basis (rows $t>0$). Operator errors are on the exact solutions
$u(t)=E_\mu(-t^\mu)$ ($\D u=-u$, via `fracpinn.ml`) and
$u(t)=E_\mu(-\pi^2t^\mu)$ ($\D u=-\pi^2u$, the PDE time factor, via
`fracpinn2.ml_big`, mpmath `nsum` at 60 digits).

| cell | $\Lambda$ (excl. $t{=}0$) | rank / kernel | exactness | op. err. $E_\mu(-t^\mu)$ | op. err. $E_\mu(-\pi^2t^\mu)$ |
|---|---|---|---|---|---|
| A | $1.71\times10^{6}$ | 23 / 2 (of 25) | $3.1\times10^{-11}$ | $8.6\times10^{-11}$ | $1.5\times10^{-4}$ (at $t=1.4\times10^{-6}$) |
| B | $1.67\times10^{15}$ | 3 / 22 (of 25) | $6.3\times10^{-2}$ | $1.7\times10^{-2}$ | $4.5\times10^{-1}$ |
| Balt | $2.88\times10^{12}$ | 3 / 21 (of 24) | $1.2\times10^{-4}$ | $1.4\times10^{-4}$ | $6.6\times10^{-3}$ |
| B2 | $3.13\times10^{14}$ | 3 / 22 (of 25) | $5.1\times10^{-3}$ | $8.4\times10^{-3}$ | $4.8\times10^{-1}$ |
| C1 | $1.08\times10^{6}$ | 23 / 25 (of 48) | $2.2\times10^{-11}$ | $1.5\times10^{-11}$ | $1.8\times10^{-5}$ |
| C2 | $4.59\times10^{6}$ | 23 / 25 (of 48) | $5.8\times10^{-11}$ | $1.2\times10^{-10}$ | $3.1\times10^{-4}$ |
| D | $3.87\times10^{5}$ | 23 / 26 (of 49) | $3.6\times10^{-12}$ | $5.5\times10^{-12}$ | $5.8\times10^{-5}$ |

Notes on the table (all from `graded_operator_diagnostics.json`):

- **C1/C2 pin down the paper's quoted range.** Remark 4.7 says the
  least-squares operators have $\Lambda_N$ "between $1.1\times10^{6}$ and
  $4.6\times10^{6}$ (depending on the exponent selection)". Reproduced
  exactly: C1 (gap exponents, `muntz_matrix_E`) $1.08\times10^{6}$,
  C2 (no-gap exponents, `fracpinn.muntz_matrix`) $4.59\times10^{6}$.
  The two numbers are the two exponent selections available in the code.
- **Rank.** Every operator has rank 23 in exact arithmetic on its active part:
  the Caputo derivative kills constants, so $W$ has a zero first column and
  rank $\le23$. The square operators' kernel is (essentially) just the
  constants; the least-squares operators' kernel is 25–26 dimensional
  (oversampling $48-24=24$ plus constants). The "rank 3" entries for B/Balt/B2
  are a *double-precision* statement: with $\|M\|_\infty\sim10^{15}$, only
  3 singular values exceed $10^{-10}\|M\|_2$ — the float64 matrix is
  numerically rank-deficient, and it is not even exact on $\Lambda_{24}$
  (exactness error $6.3\times10^{-2}$ for B). In exact arithmetic B is
  invertible; in double precision it is unusable.
- **Cross-check of $\Lambda_B$** (`crosscheck_B.py`, `crosscheck_B.log`):
  the monomial-basis QR construction `muntz_matrix_nodes` at dps 150 gives
  $\Lambda=1.6685\times10^{15}$, identical to the Legendre-basis value, and
  the two float64 matrices agree entrywise (max difference $0.0$). The
  explosion is real, not an assembly artefact.
- **A's operator error on the PDE time factor** is $1.5\times10^{-4}$ at the
  smallest node — not reported in the paper (which reports only
  $E_\mu(-t^\mu)$). It is of the same order as the PINN error itself.
- A double-precision power series for $E_\mu(-\pi^2t^\mu)$ is unusable
  (terms up to $2.1\times10^{10}$ cancel to $O(1)$; it gave a spurious
  operator error of $4.3\times10^{-2}$ for A — see `diag_pi2.py/log`).
  All $E_\mu(-\pi^2t^\mu)$ values above use `ml_big`.

## 4. Training results

Script: `train_cells.py` (loads `graded_operators.npz`, calls
`fracpinn2.train_pde`). Per-seed numbers: `results.json` (49 records).
Logs: `timing_A0.log`, `train_w1..w4.log`, `train_ext_A/C1/C2/D.log`.
Trainings were run 4 at a time (1 torch thread each); wall time per training
$\sim$2–4 min under contention ($\sim$55 s solo for A).

### 10 seeds (decisive cells)

| cell | median max err. | IQR | min–max | median final loss |
|---|---|---|---|---|
| A (square Gauss) | $2.83\times10^{-4}$ | $[1.89,5.72]\times10^{-4}$ | $1.64\times10^{-4}$–$7.42\times10^{-4}$ | $1.6\times10^{-5}$ |
| D (LS Gauss48) | $2.82\times10^{-4}$ | $[2.01,3.23]\times10^{-4}$ | $1.43\times10^{-4}$–$5.28\times10^{-4}$ | $1.0\times10^{-5}$ |
| C1 (LS graded48, gap) | $2.30\times10^{-3}$ | $[1.66,2.92]\times10^{-3}$ | $6.50\times10^{-4}$–$6.69\times10^{-3}$ | $9.8\times10^{-4}$ |
| C2 (LS graded48, no-gap) | $3.11\times10^{-2}$ | $[2.00,4.21]\times10^{-2}$ | $8.35\times10^{-3}$–$5.71\times10^{-2}$ | $6.1\times10^{-2}$ |

Per-seed max errors (10 seeds, seeds 0–9):
- A: 1.64, 1.76, 1.88, 1.92, 2.77, 2.89, 3.10, 6.59, 6.59, 7.42 ($\times10^{-4}$)
- D: 1.43, 1.47, 1.97, 2.12, 2.80, 2.83, 3.15, 3.26, 4.08, 5.28 ($\times10^{-4}$)
- C1: 0.65, 1.24, 1.47, 2.23, 2.25, 2.36, 2.86, 2.93, 3.29, 6.69 ($\times10^{-3}$)
- C2: 0.84, 1.16, 1.98, 2.05, 2.55, 3.66, 4.07, 4.26, 4.38, 5.71 ($\times10^{-2}$)

### 3 seeds (square-graded variants — all fail, not extended)

| cell | median max err. | per-seed max errors | median final loss |
|---|---|---|---|
| B (square graded) | $2.94\times10^{-1}$ | 2.89, 2.94, 3.03 ($\times10^{-1}$) | 1.79 |
| Balt (square graded, denom 23) | $2.30\times10^{-1}$ | 2.24, 2.30, 2.45 ($\times10^{-1}$) | 0.94 |
| B2 (square graded mesh) | $3.27\times10^{-1}$ | 3.24, 3.27, 3.61 ($\times10^{-1}$) | 1.03 |

Square-graded fails *worse* than least-squares-graded: median error
$\sim10^{3}$ times the Gauss baseline, final loss $\sim10^{5}$ times larger
($\sim$1 vs $\sim10^{-5}$) — the training never gets off the ground.

### Reading

- **D = A.** Least squares on 48 Gauss nodes is indistinguishable from square
  Gauss collocation (medians $2.82$ vs $2.83\times10^{-4}$; IQRs overlap
  fully). Oversampling by 2 and the 25-dimensional kernel do not hurt at all
  when the nodes are Gauss nodes.
- **C vs D isolates placement.** C1, C2 and D share the same space, the same
  oversampling factor, the same rank (23) and the same kernel dimension
  (25–26); only the node placement differs. D succeeds, C1 is $8\times$
  worse than A, C2 is $110\times$ worse. Rank deficiency therefore cannot
  be the cause of the graded-LS failure.
- **B isolates square-vs-LS at fixed graded placement — and inverts the
  conjecture.** At graded nodes, square collocation is far worse than
  least squares (median $2.9\times10^{-1}$ vs $2.3\times10^{-3}$/ $3.1\times10^{-2}$).
  The reason is visible in §3: $\Lambda$ explodes from $1.7\times10^{6}$
  (Gauss) to $1.7\times10^{15}$ (graded square), so the double-precision
  operator is not exact on $\Lambda_{24}$ (error $6.3\times10^{-2}$) and the
  residual is dominated by amplification of rounding/optimisation error.
  Corollary 4.6 *does* separate the two here — in the opposite direction
  from what the conjecture assumed.
- **The paper's "2 of 3 fail, $1.4\times10^{-2}$" is reproduced qualitatively
  only by C2** (no-gap exponents): seeds 0–2 give $8.4\times10^{-3}$,
  $1.2\times10^{-2}$, $2.6\times10^{-2}$ — 2 of 3 above $10^{-2}$ — but the
  quoted maximum $1.4\times10^{-2}$ is not reproduced exactly (ours is
  $2.6\times10^{-2}$ on seeds 0–2, and over 10 seeds C2 reaches
  $5.7\times10^{-2}$). With gap exponents (C1) there is no such failure
  at all (median $2.3\times10^{-3}$ over 10 seeds). The paper does not say
  which LS construction produced its $1.4\times10^{-2}$; the number should
  be treated as variant-dependent, not as a property of "the" LS operator.
- **What is still unexplained:** $\Lambda$ alone does not explain C1 vs A
  (similar $\Lambda$: $1.08\times10^{6}$ vs $1.71\times10^{6}$, yet C1 is
  $8\times$ worse) nor C1 vs C2 ($\Lambda$ differs by $4\times$, errors by
  $13\times$). Node placement matters beyond $\Lambda$ — e.g. through the
  distribution of residual rows (graded nodes concentrate rows near $t=0$,
  where the loss weights the singular region heavily) or through the
  conditioning of the monomial Vandermonde — but this design does not
  separate those mechanisms. The one clean conclusion is negative: it is
  not rank deficiency, and it is not oversampling.

## 5. Code-vs-paper discrepancies found (code is ground truth)

1. **Exponent spacing rule.** The paper (Remark 2.1) says a non-integer
   exponent closer than $\delta=0.1$ to one already kept is dropped. The code
   (`fracpinn2.exponent_set`) drops exponents *at* distance 0.1 as well,
   because of float rounding: for $\mu=0.7$ it drops 2.8, 3.8, 4.1, 4.5, 4.8
   (all exactly 0.1 above a kept exponent in exact arithmetic). All results
   here use the code's set. A literal reimplementation of the paper text
   (my first attempt, `build_operators.py`, superseded) gives
   $\Lambda_{24}=3.15\times10^{6}$ for $\mu=0.7$ instead of the published
   $1.7\times10^{6}$ — the published numbers come from the code's set.
   The paper text should say "closer than or equal to 0.1 (in floating
   point)" or the code should use an exact comparison.
2. **`ml_matrix` returns 3 values** `(M, t, info)`; the README quick start
   writes `M, t = MLg.ml_matrix(...)[:2]` — correct as written, but a plain
   two-variable unpack (as in my first check script) fails. Minor.
3. **Remark 4.7's $\Lambda$ range** ($1.1$–$4.6\times10^{6}$) is the span of
   the two LS builders in the code (C1 $1.08\times10^{6}$, C2 $4.59\times10^{6}$),
   not a range over a single construction. Worth one clause in the remark.
4. **Remark 4.7's failure figure** ($1.4\times10^{-2}$, 2 of 3 seeds) is
   variant-dependent (§4): reproduced in pattern by C2 on seeds 0–2, not in
   value; absent for C1. The remark as written overstates its robustness.

## 6. Files

- `check_quickstart.py`, `reproduce_lambda.py` — baseline reproduction (§1)
- `build_graded_operators.py` — all operators + diagnostics (§2–3);
  `graded_operators.npz`, `graded_operator_diagnostics.json`
- `train_cells.py` — PDE trainings (§4); `results.json` (49 records: A/C1/C2/D
  seeds 0–9, B/Balt/B2 seeds 0–2)
- `crosscheck_B.py` — independent monomial-QR check of $\Lambda_B$
- `diag_pi2.py` — why a double series for $E_\mu(-\pi^2t^\mu)$ is unusable
- `test_square_legendre.py`, `test_pivoted_lu.py`, `debug_V.py` — diagnostics
  of the square-operator assembly and the duplicate-node trap (§2)
- `build_operators.py` — SUPERSEDED first attempt (literal reimplementation
  from the paper text; failed on the duplicate-node graded set and used the
  text's exponent set, giving $\Lambda_{24}=3.15\times10^{6}$). Kept for the
  audit trail; nothing in it was used for the numbers above.
- `remark_fragment.tex` — LaTeX-ready replacement for Remark 4.7 + a
  Discussion paragraph; `tab_nodes.tex` — table fragment for the paper.
  **Caveat:** `pdflatex` disappeared from this VM during the task (VM
  replacement; TeX Live does not survive it), so the fragments were NOT
  compiled — they were checked programmatically instead (braces balanced,
  `$` even, `\begin`/`\end` matched, every `\ref` target exists in the
  paper, every number re-verified against `results.json` /
  `graded_operator_diagnostics.json`). Recompile after reinstalling TeX Live.
