# THEORY REPORT — Worker 1 (THEORY)

Paper: **"Exact Müntz–Legendre operational matrices for fractional PINNs"**
(P. Njionou Sadjang and H. Donfack).
Work directory: `~/workspace/paper-muntz-fpinn/work/theory/`
Date: 2026-12-10. All numbers below come from the scripts in this directory;
the script path is cited next to each number's source. No number is copied
from the paper as if it were computed here.

## 0. Verdict (summary)

1. **The published $\Lambda_{24}$ values are reproduced** from the paper's
   original code (`ml_matrix`, 150 digits) to within 1% for all five $\mu$
   (`verify_lambda.py`, `lambda_N.json`).
2. **$\Lambda_N$ grows fast and the growth law is dichotomous**
   (`fit_lambda.py`): $\Lambda_N\sim\exp(c\sqrt N)$ with
   $c\approx3.5$–$3.9$ when $\lambda_{N-1}\sim\sqrt N$ ($\mu=0.3,0.7,1/\sqrt2$),
   and $\Lambda_N\sim N^p$ with $p\approx3.33$ ($\mu=0.5$) and $p\approx6.92$
   ($\mu=1.5$) when $\lambda_{N-1}$ grows linearly in $N$.
3. **A rigorous bound on $\Lambda_N$ is proved** (Theorem `thm:LambdaBound` in the
   fragment), but it is astronomically loose: at $N=24$ it is $10^{41}$–$10^{56}$
   against true values $10^{4}$–$10^{7}$ (`correct_crude.py`). The looseness is
   entirely in $\|W\|_\infty$; $\|V^{-1}\|_\infty=1$ is *certified* numerically
   (residual $\le2.2\times10^{-149}$) and its mechanism is identified.
4. **A Jackson-type rate for $E_N(u)$ is proved in $L^2$** (Theorem `thm:JacksonL2` in
   the fragment, via the Müntz–Legendre moment formula + Parseval), and
   **in sup norm for the $u$-part only** (Theorem `thm:BernsteinML`, Bernstein), and
   **in sup norm for the full exponent set without the spacing rule**
   (Theorem `thm:JacksonTrunc`, truncation). The joint sup-norm rate
   $E_N(u)=\inf_{v\in\Lambda_N}\max(\|u-v\|_\infty,\|D^\mu(u-v)\|_\infty)$
   for the *actual* (spacing-rule) space is **not proved**; it is established
   numerically through the interpolant (Proposition `prop:interp`).
5. **The honest gap (Corollary `cor:gap`):** with the *proved* $\Lambda_N$ bound
   alone, $(1+\Lambda_N)E_N(u)\to0$ **cannot** be shown — the crude
   $\Lambda_N$ bound grows like $\exp(O(N\log N))$ while the proved $E_N$
   rate decays only like $\exp(-c\sqrt N)$. With the *certified* $\Lambda_N$
   values, the product decays spectrally in the computed range, both in the
   proved $L^2$ sense (to $10^{-12}$–$10^{-20}$ at $N=24$) and in the numerical
   sup-norm sense (to $10^{-5}$–$10^{-17}$ at $N=24$). A proved bound on the
   growth of $\Lambda_N$ and a proved joint sup-norm Jackson rate remain the
   two open problems of Remark 4.8 — now stated precisely, with the exact
   point at which each available argument stops.

## 1. Methods and scripts

All experiments import the paper's original code from
`~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code/`
(`muntzleg.py`, `fracpinn2.py`, `fracpinn.py`); no operator or trainer was
reimplemented from the paper text. The convention of the campaign is kept:
$M_N$ is $N\times N$ on the $N$ zeros of $L_N$ (the inactive $t=0$ row of
the campaign is excluded, as in Remark 4.7 of the paper).

| Script | What it does | Output |
|---|---|---|
| `verify_lambda.py` | $\Lambda_N$ sweep (45 cases), residual certificate, exactness, operator error on $E_\mu(-t^\mu)$, crude $\|W\|_\infty$ bound, truncation tail bound, Lebesgue constants ($N\le24$), independent checks of the analytic facts of §7 | `lambda_N.json`, `verify_lambda.log` |
| `fit_lambda.py` | Growth-law fits of $\Lambda_N$ and $\lambda_{N-1}$ | `fit_lambda.json` |
| `correct_crude.py` | Recomputes the crude bound with $\delta$ = actual min spacing | `crude_bound_corrected.json` |
| `estimate_EN.py` | Interpolant bound on $E_N(E_\mu)$: monomial Vandermonde solve at 80 dps, 599-point grid | `EN_estimate.json` |
| `bernstein_EN.py` | Bernstein sup-norm bound ($u$-part), triangle-inequality $L^2$ upper bounds (see §6.3 on why they are loose) | `bernstein_EN.json` |
| `l2_signed.py` | **Signed** (true) one-sided $L^2$ distances via the moment formula | `l2_signed.json` (merged into `bernstein_EN.json`) |
| `check_weights.py` | Positivity of the quadrature weights; row sums of $\|V^{-1}\|$ | `check_weights.json` |
| `analyze.py` | Assembles every number used in this report from the JSONs | `analyze_stdout.log`, `analysis_summary.json` |

Precision: operator construction at 150 digits (as in Algorithm 1 of the
paper); interpolant solves at 80 digits; $L^2$ moment sums in double precision
in the log domain (values $\ge10^{-45}$ are far above the truncation floor
$\sim10^{-48}$, see §6.2). The float64 operator $M_N$ is the matrix rounded
to double precision, as in the paper.

## 2. Reproduction of the published $\Lambda_{24}$

Source: `verify_lambda.py` → `lambda_N.json` (`lam_cert` field).
Published values are from `paper_draft/tab_operator.tex`.

| $\mu$ | reproduced $\Lambda_{24}$ | published | ratio |
|---|---|---|---|
| 0.3 | $2.278714\times10^{6}$ | $2.3\times10^{6}$ | 0.991 |
| 0.5 | $9.658340\times10^{3}$ | $9.7\times10^{3}$ | 0.996 |
| 0.7 | $1.709937\times10^{6}$ | $1.7\times10^{6}$ | 1.006 |
| $1/\sqrt2$ | $3.195779\times10^{6}$ | $3.2\times10^{6}$ | 0.999 |
| 1.5 | $3.122966\times10^{7}$ | $3.1\times10^{7}$ | 1.007 |

All five agree to within 1% (the paper quotes two significant figures).
The README quick-start check also reproduces: for $\mu=0.7$, operator error
on $E_\mu(-t^\mu)$ for $t\ge0.1$ is $1.987\times10^{-14}$ (paper: $2.0\times10^{-14}$)
and $\Lambda_{24}(0.7)=1.709937\times10^{6}$ (paper: $1.7\times10^{6}$).

**Certificate.** Each $\Lambda_N$ is certified by a residual certificate
(`verify_lambda.py`): with $X$ the computed approximate inverse of $V$,
$r_1=\|VX-I\|_\infty\le2.2\times10^{-149}$ over all 45 cases, hence
$\|V^{-1}-X\|_\infty\le\|X\|_\infty r_1/(1-r_1)$ (Neumann series) and
$\|\M_N\|_\infty$ is certified to $\sim10^{-148}$ absolute. Exactness on
$\Lambda_N$ (max error over the basis, float64 matrix) is at most
$2.1\times10^{-8}$ over all 45 cases (worst case $\mu=1/\sqrt2$), and at
most $3.6\times10^{-12}$ for $\mu=0.5$.

## 3. The $\Lambda_N$ sweep and its growth law

Source: `lambda_N.json` (`lam_cert`), fits from `fit_lambda.py`
(`fit_lambda.json`, least squares on $N\ge8$).

### 3.1 Values

| $N$ | $\mu=0.3$ | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 4 | $4.66\times10^{1}$ | $2.97\times10^{1}$ | $4.13\times10^{1}$ | $4.14\times10^{1}$ | $2.06\times10^{2}$ |
| 8 | $1.14\times10^{3}$ | $2.58\times10^{2}$ | $1.02\times10^{3}$ | $1.03\times10^{3}$ | $1.76\times10^{4}$ |
| 12 | $1.26\times10^{4}$ | $9.59\times10^{2}$ | $1.07\times10^{4}$ | $1.19\times10^{4}$ | $2.60\times10^{5}$ |
| 16 | $9.10\times10^{4}$ | $2.48\times10^{3}$ | $7.65\times10^{4}$ | $9.45\times10^{4}$ | $1.85\times10^{6}$ |
| 20 | $5.04\times10^{5}$ | $5.23\times10^{3}$ | $3.97\times10^{5}$ | $6.01\times10^{5}$ | $8.69\times10^{6}$ |
| 24 | $2.28\times10^{6}$ | $9.66\times10^{3}$ | $1.71\times10^{6}$ | $3.20\times10^{6}$ | $3.12\times10^{7}$ |
| 28 | $8.91\times10^{6}$ | $1.63\times10^{4}$ | $6.46\times10^{6}$ | $1.53\times10^{7}$ | $9.30\times10^{7}$ |
| 32 | $2.86\times10^{7}$ | $2.56\times10^{4}$ | $2.17\times10^{7}$ | $6.43\times10^{7}$ | $2.41\times10^{8}$ |
| 40 | $2.10\times10^{8}$ | $5.49\times10^{4}$ | $1.87\times10^{8}$ | $8.71\times10^{8}$ | $1.20\times10^{9}$ |

Largest exponent $\lambda_{N-1}$ (`lambda_N.json`): for $\mu=0.3$ it grows
$0.9,1.5,2.1,2.6,3.1,3.6,4.2,4.9,6.2$ (i.e. $\sim\sqrt N$);
for $\mu=0.5$ it is $(N-1)/2$ ($1.5,3.5,\dots,19.5$); for $\mu=1.5$ it is
$N/2$ ($2,4,\dots,20$); for $\mu=0.7$ it grows $1.4,2.4,3.4,4.2,5.0,5.7,
6.4,7.0,8.3$ ($\sim\sqrt N$); for $\mu=1/\sqrt2$,
$1.414,2.414,3.121,3.828,4.414,4.950,5.414,5.950,6.950$.

### 3.2 Empirical growth law (honest statement)

The dichotomy is driven by $\lambda_{N-1}$:

* **$\lambda_{N-1}\sim\sqrt N$ ($\mu=0.3,0.7,1/\sqrt2$):**
  $\log_{10}\Lambda_N$ is linear in $\sqrt N$:
  $\mu=0.3$: $\log_{10}\Lambda_N\approx-2.64+3.50\sqrt N$ ($R^2=0.99817$,
  max residual $0.31$ in $\log_{10}$);
  $\mu=0.7$: $-2.72+3.47\sqrt N$ ($R^2=0.99928$, max res. $0.16$);
  $\mu=1/\sqrt2$: $-4.16+3.91\sqrt N$ ($R^2=0.99998$, max res. $0.035$ —
  essentially exact).
* **$\lambda_{N-1}$ linear in $N$ ($\mu=0.5,1.5$):** $\Lambda_N$ is a power
  law in $N$:
  $\mu=0.5$: $\Lambda_N\approx0.039\,N^{3.334}$ ($R^2=0.99990$, max res. $0.028$);
  $\mu=1.5$: $\Lambda_N\approx2.0\times10^{-5}\,N^{6.919}$ ($R^2=0.99977$,
  max res. $0.086$).

These are *fits*, not theorems: they describe the 9 computed values per
$\mu$ over $N\in[8,40]$. The $\sqrt N$ fits have max residuals up to $0.31$
in $\log_{10}$ ($\mu=0.3$), i.e. a factor $\sim2$; the power laws are
essentially exact (max residual $0.03$–$0.09$ in $\log_{10}$). No fit is
claimed outside the computed range. The operator-error fits are poor
($R^2\approx0.3$–$0.65$) because the error hits the float64 floor — see §8.

### 3.3 Why $\lambda_{N-1}\sim\sqrt N$ or $\sim N$

The kept exponents are the $N$ smallest elements of
$\{i+j\mu:i,j\ge0\}$ (with the spacing rule). Counting gives
(Lemma 7.4, proved in §7): $\lambda_{N-1}\ge\sqrt{\min(1,\mu)\,N}-1$,
verified numerically with margin $\ge0.73$ in all 45 cases
(`fit_lambda.json`, `checks`). The upper behaviour depends on $\mu$:
for $\mu=0.5$ and $1.5$ the pure powers $j\mu$ alone already give
$\lambda_{N-1}=(N-1)/2$ and $N/2$; for the other $\mu$ the mixed powers
$i+j\mu$ fill in densely and $\lambda_{N-1}\sim\sqrt{2\mu N}$.

## 4. $\|V^{-1}\|_\infty=1$: certified fact, open proof

Source: `lambda_N.json` (`nVinv_cert`), `check_weights.py` →
`check_weights.json`.

In **all 45 cases** $\|V^{-1}\|_\infty=1.0$ exactly (float64), with residual
$r_1\le2.2\times10^{-149}$. Hence $\Lambda_N=\|WV^{-1}\|_\infty\le\|W\|_\infty$,
and the growth of $\Lambda_N$ is carried by $\|W\|_\infty$; the crude bound
of §5 is a bound on $\|W\|_\infty$ times the certified factor $1$. (E.g.
$\mu=0.3$, $N=4$: $\|W\|_\infty=100.40$ while $\Lambda_N=46.62$.)

**Mechanism (numerically established, not proved).** Row $0$ of $V^{-1}$ is
exactly the Gauss-type quadrature weight vector $w$ of Theorem 4.4:
$w^TV=e_0^\top$ because $\sum_iw_i\sqrt{1+2\lambda_j}L_j(t_i)
=\sqrt{1+2\lambda_j}\int_0^1L_j=\sqrt{1+2\lambda_j}\,\delta_{j0}$.
`check_weights.py` ($N=8,24$, all five $\mu$) finds:
$w_i>0$ for all $i$ (smallest weight $1.9\times10^{-8}$ at $\mu=0.3$, $N=24$;
largest smallest-weight $1.7\times10^{-2}$ at $\mu=1.5$, $N=8$),
$\sum_iw_i=1$ and $\sum_i|w_i|=1$ to 12 digits, so row $0$ of $|V^{-1}|$
sums to exactly $1$; every other row sums to $0.79$–$0.95$ ($<1$).
A Cauchy–Schwarz heuristic explains why the other rows stay below $1$:
$(V^{-1})_{ji}\approx w_i\varphi_j(t_i)$ with $\varphi_j=\sqrt{1+2\lambda_j}L_j$
(matches to $\sim4$ digits when checked directly), and
$\sum_iw_i|\varphi_j(t_i)|\le\sqrt{\sum_iw_i\varphi_j(t_i)^2}\approx1$;
but $V^\top WV\ne I$ exactly (error $\sim6\times10^{-3}$) and
$\max_i|\varphi_j(t_i)|$ reaches $113$ ($\mu=0.3$, $N=12$), so the
near-identity is nontrivial. **An exact proof that $\|V^{-1}\|_\infty=1$
is not given here** — it is stated as a certified numerical fact plus a
conjecture in the fragment (Remark `rem:Vinv`). A proof would presumably go
through positivity of the quadrature weights plus a sharp estimate of
$\sum_iw_i|\varphi_j(t_i)|$.

## 5. A rigorous (crude) bound on $\Lambda_N$

Source: `verify_lambda.py` (`Wbound`, `lam_crude`) corrected by
`correct_crude.py` (`crude_bound_corrected.json`, tag `delta_actual`).

**Theorem `thm:LambdaBound` (proved).** Let $\delta>0$ be the minimal spacing of the
kept exponents $\lambda_0,\dots,\lambda_{N-1}$ and
$\lambda_{\max}=\lambda_{N-1}$. Then, with $\|V^{-1}\|_\infty$ replaced by
its certified value $1$,
$$
\Lambda_N\ \le\ \sum_{j=0}^{N-1}\sqrt{1+2\lambda_{\max}}\,(j+1)
\left(\frac{2\lambda_{\max}+1}{\delta}\right)^j(\lambda_{\max}+1)^\mu .
$$
*Proof.* $\Lambda_N\le\|W\|_\infty\|V^{-1}\|_\infty$. The coefficient bound
$|c_{j,k}|\le((2\lambda_{\max}+1)/\delta)^j$ follows from (2.2):
the numerator of $c_{j,k}$ is a product of $j$ factors each
$\le2\lambda_{\max}+1$, the denominator a product of $j$ factors each
$\ge\delta$. The Caputo factor satisfies
$\Gamma(\lambda_k+1)/\Gamma(\lambda_k+1-\mu)\le(\lambda_k+1)^\mu
\le(\lambda_{\max}+1)^\mu$ (Lemma 7.3: Gautschi + monotonicity of the
ratio, verified numerically, max ratio $/(\lambda_k+1)^\mu\le0.994$ at
50 digits). Every surviving term has $\lambda_k\ge\mu$ (verified:
$\min(\lambda_k-\mu)\ge0$ over all 45 cases, min $4.5\times10^{-13}$ for
$\mu=1/\sqrt2$; the terms with $\lambda_k\in\{0,\dots,m-1\}$ vanish for
Caputo derivatives), hence $t^{\lambda_k-\mu}\le1$ on $(0,1]$. Summing
$|(\D L_j)(t)|\le(j+1)((2\lambda_{\max}+1)/\delta)^j(\lambda_{\max}+1)^\mu$
over $j$ with the factor $\sqrt{1+2\lambda_j}\le\sqrt{1+2\lambda_{\max}}$
gives the bound on $\|W\|_\infty$. ∎

**Values (corrected $\delta$ = actual min spacing).** The original
computation used $\delta=0.1$ throughout, which is wrong for
$\mu=1/\sqrt2$ (see §6.1 below). With the correct $\delta$:

| $\mu$ | $\delta$ | crude bound, $N=24$ ($\log_{10}$) | true $\Lambda_{24}$ | gap | crude, $N=40$ ($\log_{10}$) |
|---|---|---|---|---|---|
| 0.3 | 0.1 | $10^{46.0}$ | $2.28\times10^{6}$ | $10^{39.7}$ | $10^{85.4}$ |
| 0.5 | 0.5 | $10^{41.3}$ | $9.66\times10^{3}$ | $10^{37.3}$ | $10^{77.3}$ |
| 0.7 | 0.1 | $10^{50.6}$ | $1.71\times10^{6}$ | $10^{44.4}$ | $10^{90.5}$ |
| $1/\sqrt2$ | 0.0503 | $10^{56.1}$ | $3.20\times10^{6}$ | $10^{49.6}$ | $10^{99.2}$ |
| 1.5 | 0.5 | $10^{42.8}$ | $3.12\times10^{7}$ | $10^{35.3}$ | $10^{79.0}$ |

The bound is honest but useless in practice: it overestimates by
$10^{35}$–$10^{50}$ at $N=24$. The loss is in the coefficient bound
$|c_{j,k}|\le((2\lambda_{\max}+1)/\delta)^j$, which ignores the massive
cancellations in the alternating sums defining $L_j$ and $W$. Any
substantially better rigorous bound on $\Lambda_N$ would need a sharp
estimate of the Müntz–Legendre coefficients or of the Lebesgue constant
of interpolation at the zeros of $L_N$ (computed on a 300-point grid for
$N\le24$: values $5$–$61$, non-monotone in $N$ — `lambda_N.json`,
`lebesgue_grid`; max $60.86$). This is left as an open problem.

## 6. Corrections and observations on the paper

### 6.1 Remark 4.7 (spacing rule) is wrong for $\mu=1/\sqrt2$

Source: `fit_lambda.json` (`checks.min_spacing`), `lambda_N.json`
(`min_spacing`).

The paper (Remark `rem:gap`) says: "for $\mu=1/\sqrt2$ alone the set has
minimal spacing $0.12$ and the rule changes nothing." This is false.
The kept set for $\mu=1/\sqrt2$ contains **both** $7\mu=4.949747\dots$
**and** the integer $5.0$ (gap $0.050253$), likewise $1+7\mu$ vs $6.0$ and
$2+7\mu$ vs $7.0$, because `exponent_set` keeps all integers
unconditionally. The true minimal spacing for $\mu=1/\sqrt2$ is
$0.050253$, not $0.12$. The rule drops nothing for $\mu=1/\sqrt2$ at
$N\le24$ (the paper's $N$), but drops $5+\mu=5.707107\dots$ (against kept
$4+4\mu=5.656854\dots$, gap $0.050253$) at $N\ge32$, and also $6.414214$,
$6.707107$ at $N=40$. Minimal spacings overall: $\mu=0.3$: $0.1$;
$\mu=0.5$: $0.5$; $\mu=0.7$: $0.1$; $\mu=1/\sqrt2$: $0.0503$;
$\mu=1.5$: $0.5$. The fragment corrects the remark (Remark `rem:gapcorr`).

A related float64 subtlety (worth a footnote): some dropped exponents sit
at a displayed gap of exactly $0.1$ (e.g. $\mu=0.3$: $3.3$ dropped against
kept $3.2$; $\mu=0.7$: $2.8$ dropped against $2.7$) and are decided by
float64 rounding: $11\times0.3-3.2=0.09999999999999964<0.1$ in double
precision. Dropped exponents at $N=24$: $\mu=0.3$: $1.9,2.3,2.8,3.3$;
$\mu=0.7$: $2.8,3.8,4.1,4.5,4.8,5.1,5.5$; $\mu=0.5$ and $1.5$: none.

### 6.2 The operator error on $E_\mu(-t^\mu)$ is rounding-dominated

Source: `lambda_N.json` (`operr_all`), `analyze.py`.

| $N$ | $\mu=0.3$ | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 4 | $5.2\times10^{-2}$ | $3.3\times10^{-2}$ | $5.7\times10^{-2}$ | $5.8\times10^{-2}$ | $4.2\times10^{-1}$ |
| 8 | $2.9\times10^{-4}$ | $4.4\times10^{-5}$ | $9.0\times10^{-4}$ | $9.3\times10^{-4}$ | $1.7\times10^{-3}$ |
| 12 | $1.7\times10^{-6}$ | $1.3\times10^{-8}$ | $9.2\times10^{-6}$ | $9.0\times10^{-6}$ | $9.6\times10^{-6}$ |
| 16 | $1.6\times10^{-8}$ | $1.7\times10^{-12}$ | $2.0\times10^{-8}$ | $9.8\times10^{-8}$ | $8.5\times10^{-11}$ |
| 20 | $1.1\times10^{-10}$ | $1.1\times10^{-13}$ | $3.5\times10^{-10}$ | $1.1\times10^{-9}$ | $1.2\times10^{-10}$ |
| 24 | $7.3\times10^{-11}$ | $1.2\times10^{-12}$ | $1.0\times10^{-10}$ | $1.4\times10^{-10}$ | $1.1\times10^{-9}$ |
| 28 | $7.8\times10^{-10}$ | $2.2\times10^{-13}$ | $1.3\times10^{-10}$ | $1.2\times10^{-9}$ | $3.5\times10^{-9}$ |
| 32 | $1.1\times10^{-9}$ | $4.5\times10^{-13}$ | $6.5\times10^{-10}$ | $2.1\times10^{-9}$ | $2.6\times10^{-9}$ |
| 40 | $1.8\times10^{-8}$ | $3.1\times10^{-13}$ | $4.1\times10^{-9}$ | $5.7\times10^{-8}$ | $5.1\times10^{-8}$ |

The error decays spectrally, reaches the float64 floor $\sim10^{-13}$–$10^{-10}$,
then *grows* again at $N=40$ (e.g. $\mu=0.3$: $1.8\times10^{-8}$;
$\mu=1.5$: $5.1\times10^{-8}$). The ratio
$\text{op.\ err}/(\Lambda_N\varepsilon)$, $\varepsilon=2.22\times10^{-16}$,
is $0.03$–$0.54$ at $N\ge24$ for every $\mu$ ($0.06$–$7.97$ at $N=20$):
at $N\ge24$ the tabulated operator error is at the double-precision
rounding floor $\Lambda_N\varepsilon$, not at the approximation floor.
(At $N\le12$ the ratio is $\gg1$: approximation-dominated.) The true approximation error
is far smaller — see the interpolant values in §6.4, e.g.
$\mu=0.5$, $N=24$: operator error $1.2\times10^{-12}$ vs exact-arithmetic
interpolant error $8.1\times10^{-21}$. **Consequence for the paper:**
Table `tab_operator.tex` reports rounding error, not approximation error,
at $N=24$; the text should say so.

Limitation of the original code found during the sweep: at $\mu=0.5$,
$N=40$ (and later $\mu=1.5$, $N=40$) the original `zeros_of_LN`
6000-point logarithmic grid found only 38/40 zeros. The sweep used a
retry with 20000- then 60000-point grids (`robust_zeros` in
`verify_lambda.py`). This affects only $N=40$, not the paper's $N\le24$.

## 7. Jackson-type rates for $E_N(u)$

Notation: $E_N(u)=\inf_{v\in\Lambda_N}\max(\|u-v\|_\infty,\|D^\mu(u-v)\|_\infty)$
as in Theorem 4.5, $\Lambda_N=\operatorname{span}\{t^{\lambda_0},\dots,
t^{\lambda_{N-1}}\}$ the kept (spacing-rule) space,
$M=\max(1,\mu)$, $m=\min(1,\mu)$. The solution class is
$u=\sum_{i,j\ge0}c_{ij}t^{i+j\mu}$ with geometrically decaying coefficients
$|c_{ij}|\le C\rho^{i+j}$, $\rho<1$; in particular
$u=E_\mu(-t^\mu)=\sum_{k\ge0}(-1)^kt^{\mu k}/\Gamma(\mu k+1)$ satisfies this
with $\rho=e^{-\mu/2}$ and $C=\max_{k<e^{3/2}/\mu}e^{\mu k/2}/\Gamma(\mu k+1)$
(Stirling lower bound $\Gamma(x+1)\ge(x/e)^x$; see the fragment).

### 7.1 Truncation rate — proved for the full exponent set

**Theorem `thm:JacksonTrunc` (proved).** Let $\Lambda_N^{\mathrm{full}}$ be the space
spanned by *all* powers $t^{i+j\mu}\le\lambda_{N-1}$ (no spacing rule),
$K=\lfloor\lambda_{N-1}/M\rfloor$. Then for $u$ as above there is
$v\in\Lambda_N^{\mathrm{full}}$ with
$$
\|u-v\|_\infty\le C\,\frac{(K+2)\rho^{K+1}}{(1-\rho)^2},\qquad
\|D^\mu(u-v)\|_\infty\le C(M+1)^\mu\,\rho^{K+1}(K+2)^{\mu+1}
\frac{S_{\mu+1}}{1-\sqrt\rho},
$$
where $S_p=\sup_{s\ge0}(1+s)^pe^{-as}\le\max(1,(p/a)^pe^{a-p})$,
$a=|\log\rho|/2$. Since $K\ge\lfloor(\sqrt{mN}-1)/M\rfloor$ (Lemma 7.4),
both bounds are $\le\mathrm{poly}(N)\exp(-c\sqrt N)$ with
$c=|\log\rho|\sqrt m/M$.

*Proof sketch.* Take $v$ the truncation of the series to exponents in the
full set. A tail term has $i+j\mu>\lambda_{N-1}$, hence $i+j\ge(i+j\mu)/M>K$;
there are $m+1$ pairs with $i+j=m$. The $u$-bound is
$\sum_{m>K}(m+1)\rho^m\le(K+2)\rho^{K+1}/(1-\rho)^2$. For the $D^\mu$-bound,
$\|D^\mu t^{i+j\mu}\|_\infty\le(i+j\mu+1)^\mu\le(M+1)^\mu(m+1)^\mu$ by
Lemma 7.3 (Gautschi), and
$\sum_{m>K}(m+1)^{\mu+1}\rho^m\le\rho^{K+1}(K+2)^{\mu+1}S_{\mu+1}/(1-\sqrt\rho)$
by the $S_p$ estimate. ∎ (Full proof in the fragment.)

**Caveat (important).** This is proved for the *full* set. The paper's
$\Lambda_N$ drops exponents closer than $\delta=0.1$ to a kept one, so
the truncation approximant is not in $\Lambda_N$; the dropped terms
(up to 17 at $N=40$, $\mu=0.7$) are not covered by this argument, and
crude ways of handling them (nearest kept neighbour) give an
$N$-independent floor, because $\|t^\lambda-t^\kappa\|_\infty$ and
$\|D^\mu(t^\lambda-t^\kappa)\|_\infty$ do not go to $0$ with $N$ for
fixed $|\lambda-\kappa|$. The dropped terms *are* well approximated —
the $L^2$ theorem below shows why (the moment product $M_n(\lambda)$
contains the small factor $\lambda-\kappa$) — but a sup-norm proof for
the kept set is not given here. The loose truncation bound that *does*
apply to the kept set is recorded for completeness: with
$\mathrm{EN\_bound}$ from `lambda_N.json` (tail bound $+$ dropped terms
bounded by their coefficients), $(1+\Lambda_N)\cdot\mathrm{EN\_bound}$
is $4.6\times10^{5}$ ($\mu=0.3$, $N=24$) and $6.7\times10^{3}$ ($\mu=0.7$,
$N=24$), and it *grows* with $N$ for $\mu=0.3,0.7,1/\sqrt2$ — it is a valid
upper bound, but too weak to show decay. Only for $\mu=0.5$ and $1.5$
does it decay ($9.9\times10^{-5}$ and $6.7\times10^{-2}$ at $N=24$;
$1.3\times10^{-13}$ and $2.2\times10^{-9}$ at $N=40$).

### 7.2 $L^2$ rate — proved for the actual kept set (sharp)

**Lemma 7.1 (moment formula, proved by residues).**
$$
\int_0^1t^\lambda L_n(t)\,dt=
\frac{\prod_{j<n}(\lambda-\lambda_j)}{\prod_{j\le n}(\lambda+\lambda_j+1)},
\qquad\lambda\ge0.
$$
*Proof.* $\int_0^1t^\lambda L_n=\sum_kc_{n,k}/(\lambda+\lambda_k+1)$.
The rational function
$R(z)=\prod_{j<n}(z+\lambda_j+1)/[(z+\lambda+1)\prod_{j\le n}(z-\lambda_j)]$
has residues $c_{n,k}/(\lambda+\lambda_k+1)$ at $z=\lambda_k$,
residue $-\prod_{j<n}(\lambda-\lambda_j)/\prod_{j\le n}(\lambda+\lambda_j+1)$
at $z=-\lambda-1$, and residue $0$ at $\infty$ (since $zR(z)\to0$);
the sum of all residues is $0$. ∎
Verified numerically in `verify_lambda.py` (4 cases, relative difference
$\le1.1\times10^{-41}$ at 50 digits). The same residue trick gives
$L_n(1)=\sum_kc_{n,k}=1$ (Lemma 7.2).

**Theorem `thm:JacksonL2` (proved, one-sided $L^2$ Jackson rate).** Let
$\nu_j=\lambda_j-\mu$ for $\lambda_j\ge\mu$ (so $D^\mu\Lambda_N=
\operatorname{span}\{t^{\nu_0},\dots,t^{\nu_{N-2}}\}$), and let
$M_n$, $M^\nu_n$ be the moment products of Lemma 7.1 for the
$\lambda$- and $\nu$-systems. For $u=E_\mu(-t^\mu)$,
$$
\operatorname{dist}_2(u,\Lambda_N)^2
=\sum_{n\ge N}(1+2\lambda_n)\Bigl|\sum_{k\ge0}\frac{(-1)^kM_n(\mu k)}
{\Gamma(\mu k+1)}\Bigr|^2,\qquad
\operatorname{dist}_2(u,D^\mu\Lambda_N)^2
=\sum_{n\ge N-1}(1+2\nu_n)\Bigl|\sum_{k\ge0}\frac{(-1)^kM^\nu_n(\mu k)}
{\Gamma(\mu k+1)}\Bigr|^2.
$$
*Proof.* Parseval in the orthonormal bases
$\varphi_n=\sqrt{1+2\lambda_n}L_n$ (complete in $L^2(0,1)$ by
Müntz–Szász, since $\lambda_n<\mu(n+1)$ gives $\sum_n1/\lambda_n=\infty$;
same for the $\nu$-system), using Lemma 7.1 and uniform convergence of
the Mittag-Leffler series on $[0,1]$ to pass the inner product through
the sum. ∎

**Computed values** (`l2_signed.py` → `l2_signed.json`; the sums are
evaluated iteratively in the log domain, $k$ up to $a_k<10^{-50}$,
$n$ up to $N+800$; the truncation error on each distance is
$\lesssim10^{-48}$):

| $N$ | $\mu=0.3$ ($u$ / $D^\mu$) | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 8 | $7.2\times10^{-8}$ / $5.0\times10^{-7}$ | $8.1\times10^{-8}$ / $7.6\times10^{-7}$ | $3.3\times10^{-7}$ / $1.0\times10^{-5}$ | $3.5\times10^{-7}$ / $1.1\times10^{-5}$ | $8.5\times10^{-8}$ / $1.6\times10^{-5}$ |
| 12 | $1.5\times10^{-11}$ / $3.7\times10^{-10}$ | $6.9\times10^{-12}$ / $7.7\times10^{-11}$ | $3.6\times10^{-10}$ / $1.4\times10^{-8}$ | $3.9\times10^{-10}$ / $1.2\times10^{-8}$ | $1.9\times10^{-11}$ / $1.4\times10^{-8}$ |
| 16 | $4.4\times10^{-14}$ / $4.7\times10^{-13}$ | $3.4\times10^{-16}$ / $4.2\times10^{-15}$ | $2.3\times10^{-13}$ / $5.1\times10^{-12}$ | $2.1\times10^{-13}$ / $3.1\times10^{-11}$ | $3.1\times10^{-16}$ / $1.3\times10^{-13}$ |
| 24 | $1.2\times10^{-20}$ / $5.6\times10^{-19}$ | $2.4\times10^{-25}$ / $3.5\times10^{-24}$ | $4.3\times10^{-19}$ / $2.4\times10^{-17}$ | $2.5\times10^{-18}$ / $3.0\times10^{-16}$ | $6.1\times10^{-25}$ / $1.9\times10^{-21}$ |
| 32 | $7.8\times10^{-26}$ / $1.5\times10^{-24}$ | $4.9\times10^{-35}$ / $8.3\times10^{-34}$ | $1.8\times10^{-24}$ / $2.8\times10^{-21}$ | $5.4\times10^{-24}$ / $2.3\times10^{-21}$ | $5.7\times10^{-34}$ / $2.2\times10^{-30}$ |
| 40 | $9.5\times10^{-32}$ / $1.5\times10^{-30}$ | $4.0\times10^{-45}$ / $7.7\times10^{-44}$ | $1.6\times10^{-27}$ / $9.0\times10^{-24}$ | $1.9\times10^{-28}$ / $2.0\times10^{-26}$ | $1.1\times10^{-43}$ / $5.1\times10^{-40}$ |

Empirical decay (fits of $\log_{10}$ vs $N$, $N\ge8$, `analyze.py`):
the $D^\mu$ distance decays like $10^{-0.73N}$ ($\mu=0.3$, $R^2=0.999$),
$10^{-1.16N}$ ($\mu=0.5$, $R^2=0.998$), $10^{-0.58N}$ ($\mu=0.7$,
$R^2=0.972$, max residual $1.75$ in $\log_{10}$ — the least clean fit),
$10^{-0.64N}$ ($\mu=1/\sqrt2$, $R^2=0.999$), $10^{-1.08N}$ ($\mu=1.5$,
$R^2=0.997$). I.e. roughly a factor $10^{-2.3}$ to $10^{-4.6}$ per $+4$ in
$N$ — far faster than the $\exp(-c\sqrt N)$ truncation rate, because the
signed Fourier coefficients exploit the alternating signs of the
Mittag-Leffler series. The $D^\mu$ distance is larger than the $u$
distance throughout, by a factor between $7$ and $\sim5.6\times10^{3}$
(largest for $\mu=0.7,1.5$ at large $N$).

**Consistency check (passed 25/25).** In every case where the interpolant
was computed, $\operatorname{dist}_2(u,\Lambda_N)\le\|u-v\|_\infty$ and
$\operatorname{dist}_2(u,D^\mu\Lambda_N)\le\|D^\mu(u-v)\|_\infty$
(`l2_signed.py`, `check_u`/`check_D` all True). E.g. $\mu=0.3$, $N=8$:
$\|u-v\|_2=7.24\times10^{-8}$ by direct quadrature vs
$\operatorname{dist}_2=7.239\times10^{-8}$ by the moment formula.

**Warning about an earlier loose version.** `bernstein_EN.py` first computed
triangle-inequality upper bounds
$\operatorname{dist}_2\le\sum_k|a_k|\operatorname{dist}_2(t^{\mu k})$
(values $10^{7}$–$10^{11}$ times larger than the signed distances, e.g.
$\mu=0.3$, $N=24$: $1.59\times10^{-11}$ vs the true $1.18\times10^{-20}$).
Those are valid upper bounds but uselessly loose: they discard the
alternating signs $(-1)^k$, whose cancellation is the whole story. They
are kept in `bernstein_EN.json` as `L2_dist_u_LambdaN` /
`L2_dist_u_DmuLambdaN` (triangle) and must **not** be quoted as the
$L^2$ distances; the signed values are `L2_signed_u` / `L2_signed_Dmu`.

### 7.3 Bernstein sup-norm rate — $u$-part only

**Theorem `thm:BernsteinML` (proved).** Let $d=d_N$ be the largest integer with
$\{0,\mu,\dots,d\mu\}\subset\Lambda_N$ (all pure powers kept). For
$u=E_\mu(-t^\mu)$ and every $\rho>1$ there is $v\in\Lambda_N$ with
$$
\|u-v\|_\infty\le\frac{2K_\mu e^{3\rho^{1/\mu}}\rho^{-d}}{\rho-1},
\qquad K_\mu=(4e/\mu+8)e^2,
$$
and with the numerically verified sharper constant $K_\mu=1$ for
$1\le\rho\le20$.
*Proof.* $u(t)=f(t^\mu)$ with $f(z)=E_\mu(-z)$ entire. The Chebyshev
truncation of $g(x)=f((x+1)/2)$ at degree $d$ satisfies
$\|g-p_d\|_\infty\le2M_\rho\rho^{-d}/(\rho-1)$ (Trefethen,
*Approximation Theory and Approximation Practice*, Thm 8.2), where
$M_\rho=\max_{E_\rho}|g|$ on the Bernstein ellipse. On $E_\rho$,
$|s|\le\rho$ (with $s=(x+1)/2$), $|E_\mu(-s)|\le E_\mu(|s|)\le E_\mu(\rho)$,
and $E_\mu(\rho)\le K_\mu e^{3\rho^{1/\mu}}$ (Lemma 7.5, proved from
$\Gamma(x+1)\ge(x/e)^x$; the constant $3$ with $K_\mu=1$ is verified
numerically on $[1,20]$ at 50 digits — constant $2$ fails for $\mu=0.3$).
Then $p_d(t^\mu)\in\operatorname{span}\{1,t^\mu,\dots,t^{d\mu}\}
\subset\Lambda_N$. ∎

**Values** (`bernstein_EN.py`, $\rho$ optimised on a grid):

| $N$ | $\mu=0.3$ ($d$ / bound) | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 8 | $5$ / $7.5\times10^{2}$ | $8$ / $1.2\times10^{2}$ | $3$ / $2.3\times10^{2}$ | $3$ / $2.3\times10^{2}$ | $3$ / $1.9\times10^{1}$ |
| 16 | $9$ / $4.5\times10^{2}$ | $16$ / $3.4$ | $3$ / $2.3\times10^{2}$ | $5$ / $1.1\times10^{2}$ | $5$ / $1.0$ |
| 24 | $10$ / $3.9\times10^{2}$ | $24$ / $1.9\times10^{-2}$ | $3$ / $2.3\times10^{2}$ | $7$ / $4.0\times10^{1}$ | $8$ / $2.5\times10^{-3}$ |
| 40 | $10$ / $3.9\times10^{2}$ | $40$ / $2.0\times10^{-8}$ | $3$ / $2.3\times10^{2}$ | $9$ / $1.2\times10^{1}$ | $13$ / $5.0\times10^{-9}$ |

The bound is useful only when $d_N$ grows with $N$: $\mu=0.5$ ($d=N$) and
$\mu=1.5$ ($d=1,3,4,5,7,8,9,11,13$). For $\mu=0.3$ it saturates at
$d=10$ ($N\ge20$) and for $\mu=0.7$ at $d=3$ ($N\ge8$), because the
spacing rule drops pure powers ($3.3$ for $\mu=0.3$; $2.8$ for $\mu=0.7$)
and the chain of consecutive pure powers breaks. **The $D^\mu$ part is
not covered** by this bound: the Chebyshev truncation in the variable
$s=t^\mu$ controls $u$ but gives no control of $\|D^\mu(u-v)\|_\infty$
for the same $v$, and the $D^\mu$ part is the dominant one in practice
(§7.4). A joint sup-norm rate would need a simultaneous approximant,
which this route does not provide.

### 7.4 Joint sup-norm rate — numerical (interpolant)

**Proposition `prop:interp` (numerical).** Let $v_N$ be the interpolant of
$u=E_\mu(-t^\mu)$ in $\Lambda_N$ at the zeros of $L_N$ (monomial
Vandermonde solve at 80 digits, residuals $10^{-81}$–$10^{-73}$).
Then $E_N(u)\le\max(\|u-v_N\|_\infty,\|D^\mu(u-v_N)\|_\infty)$ on a
599-point grid (log-spaced $10^{-6}$–$1$ plus uniform), values:

| $N$ | $\mu=0.3$ ($u$ / $D^\mu$) | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 8 | $1.1\times10^{-5}$ / $5.9\times10^{-4}$ | $2.6\times10^{-6}$ / $9.5\times10^{-5}$ | $1.4\times10^{-5}$ / $5.1\times10^{-3}$ | $1.4\times10^{-5}$ / $5.4\times10^{-3}$ | $4.8\times10^{-7}$ / $3.1\times10^{-3}$ |
| 12 | $5.1\times10^{-9}$ / $2.4\times10^{-6}$ | $3.5\times10^{-10}$ / $2.8\times10^{-8}$ | $3.0\times10^{-8}$ / $4.8\times10^{-5}$ | $2.6\times10^{-8}$ / $4.6\times10^{-5}$ | $3.2\times10^{-10}$ / $2.0\times10^{-5}$ |
| 16 | $7.5\times10^{-12}$ / $1.1\times10^{-8}$ | $2.4\times10^{-14}$ / $3.3\times10^{-12}$ | $1.5\times10^{-11}$ / $7.4\times10^{-8}$ | $5.9\times10^{-11}$ / $4.0\times10^{-7}$ | $2.2\times10^{-15}$ / $4.1\times10^{-10}$ |
| 24 | $2.6\times10^{-18}$ / $5.3\times10^{-14}$ | $2.4\times10^{-23}$ / $8.1\times10^{-21}$ | $2.8\times10^{-17}$ / $2.0\times10^{-12}$ | $2.8\times10^{-16}$ / $2.2\times10^{-11}$ | $3.4\times10^{-23}$ / $8.9\times10^{-17}$ |
| 32 | $1.7\times10^{-23}$ / $7.6\times10^{-19}$ | $5.6\times10^{-33}$ / $4.0\times10^{-30}$ | $5.0\times10^{-22}$ / $3.9\times10^{-17}$ | $1.4\times10^{-20}$ / $6.8\times10^{-15}$ | $3.6\times10^{-32}$ / $4.8\times10^{-25}$ |

Source: `estimate_EN.py` → `EN_estimate.json`. Caveats: these are maxima
over the grid (a lower bound on the true sup-norm error of the
interpolant); the maxima are attained at the smallest grid point
$t=10^{-6}$ in almost all cases (proxy for the $t\to0$ limit; one
exception: $\mu=1.5$, $N=16$, $u$-part max at $t=1$), and the $D^\mu$
part dominates throughout (by a factor $\sim50$ to $\sim10^{6}$). The values are
consistent with the $L^2$ theorem (25/25 checks, §7.2) and with the
operator error being rounding-dominated (§6.2).

## 8. The product $(1+\Lambda_N)E_N(u)$ — what is proved and what is not

Source: `l2_signed.json`, `EN_estimate.json`, `lambda_N.json`, `analyze.py`.

**Proved ($L^2$ version).** With the certified $\Lambda_N$ and the proved
$L^2$ distances of Theorem `thm:JacksonL2`,
$(1+\Lambda_N)\max(\operatorname{dist}_2(u,\Lambda_N),
\operatorname{dist}_2(u,D^\mu\Lambda_N))$ decays spectrally for every $\mu$:

| $N$ | $\mu=0.3$ | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 4 | $8.2\times10^{-2}$ | $9.0\times10^{-2}$ | $3.0\times10^{-1}$ | $3.1\times10^{-1}$ | $1.1\times10^{1}$ |
| 8 | $5.7\times10^{-4}$ | $2.0\times10^{-4}$ | $1.0\times10^{-2}$ | $1.1\times10^{-2}$ | $2.8\times10^{-1}$ |
| 16 | $4.2\times10^{-8}$ | $1.0\times10^{-11}$ | $3.9\times10^{-7}$ | $3.0\times10^{-6}$ | $2.4\times10^{-7}$ |
| 24 | $1.3\times10^{-12}$ | $3.4\times10^{-20}$ | $4.1\times10^{-11}$ | $9.7\times10^{-10}$ | $6.0\times10^{-14}$ |
| 40 | $3.2\times10^{-22}$ | $4.2\times10^{-39}$ | $1.7\times10^{-15}$ | $1.7\times10^{-17}$ | $6.1\times10^{-31}$ |

(This is a product of a certified $\Lambda_N$ with a *proved formula*
evaluated numerically — the $L^2$ rate itself is a theorem; the numbers
are its evaluation. It is one-sided $L^2$, not the sup-norm $E_N$ of
Theorem 4.5, so it does not by itself bound the operator error.)

**Numerical (sup-norm version).** With the certified $\Lambda_N$ and the
numerical interpolant bound of Proposition `prop:interp`,
$(1+\Lambda_N)E_N^{\mathrm{interp}}$ decays spectrally:

| $N$ | $\mu=0.3$ | $\mu=0.5$ | $\mu=0.7$ | $\mu=1/\sqrt2$ | $\mu=1.5$ |
|---|---|---|---|---|---|
| 8 | $6.7\times10^{-1}$ | $2.5\times10^{-2}$ | $5.3$ | $5.5$ | $5.5\times10^{1}$ |
| 12 | $3.0\times10^{-2}$ | $2.7\times10^{-5}$ | $5.1\times10^{-1}$ | $5.5\times10^{-1}$ | $5.3$ |
| 16 | $1.0\times10^{-3}$ | $8.2\times10^{-9}$ | $5.6\times10^{-3}$ | $3.7\times10^{-2}$ | $7.7\times10^{-4}$ |
| 24 | $1.2\times10^{-7}$ | $7.8\times10^{-17}$ | $3.4\times10^{-6}$ | $7.0\times10^{-5}$ | $2.8\times10^{-9}$ |
| 32 | $2.2\times10^{-11}$ | $1.0\times10^{-25}$ | $8.4\times10^{-10}$ | $4.4\times10^{-7}$ | $1.2\times10^{-16}$ |

Note the product is $>1$ at $N=8$ for $\mu=0.7,1/\sqrt2,1.5$ (and at
$N=12$ for $\mu=1.5$): the bound of Theorem 4.5 is not small for small
$N$; it becomes small only for $N\gtrsim16$.

**Not proved (the gap).** With the *proved* $\Lambda_N$ bound of §5
($\exp(O(N\log N))$) and the *proved* $E_N$ rates of §7.1/§7.3
($\exp(-c\sqrt N)$ at best), the product $(1+\Lambda_N)E_N(u)$ **cannot**
be shown to tend to $0$. The Bernstein $u$-part bound does not even
decay for $\mu=0.3,0.7$ (saturated $d$), so
$(1+\Lambda_N)\times$Bernstein grows: $8.8\times10^{8}$ ($\mu=0.3$,
$N=24$), $4.0\times10^{8}$ ($\mu=0.7$, $N=24$), $1.3\times10^{8}$
($\mu=1/\sqrt2$, $N=24$). Only for $\mu=0.5$ does the proved Bernstein
product decay ($1.8\times10^{2}$ at $N=24$, $1.1\times10^{-3}$ at $N=40$).
This is Corollary `cor:gap` in the fragment. The two missing pieces are
exactly the two open questions of Remark 4.8: (i) a proved bound on the
growth of $\Lambda_N$ (the crude bound is $10^{35}$–$10^{50}$ too loose);
(ii) a proved joint sup-norm Jackson rate for the kept space (the
truncation rate covers the full set; the $L^2$ rate covers the kept set
in $L^2$; the sup-norm joint rate is numerical only).

**Practical reading.** The certified $\Lambda_N$ grows at most like
$\exp(3.9\sqrt N)$ (worst $\mu$) or $N^{6.9}$, while the (numerical and
$L^2$) $E_N$ decays like $10^{-0.6N}$–$10^{-1.2N}$ — exponentially in $N$,
far faster. The product therefore decays in practice, and $N=24$ is well
past the point where $(1+\Lambda_N)E_N\ll1$ for every $\mu$ in the
numerical sup-norm sense ($10^{-5}$–$10^{-17}$) and in the proved $L^2$
sense ($10^{-10}$–$10^{-20}$). The failure of the operator error to
decrease beyond $N\approx20$–$24$ in float64 (§6.2) is rounding, not
approximation.

## 9. Lemmas used (with proofs or verification status)

* **Lemma 7.1 (moment formula)** — proved by residues (§7.2); verified
  numerically (4 cases, rel. diff. $\le1.1\times10^{-41}$, 50 digits,
  `verify_lambda.py`).
* **Lemma 7.2 ($L_n(1)=1$)** — proved by the same residue trick
  ($\sum_kc_{n,k}=1$ since $\operatorname{Res}_\infty=-1$); verified
  numerically (3 cases, `verify_lambda.py`).
* **Lemma 7.3 (Gamma ratio)** — $\Gamma(x+1)/\Gamma(x+1-\mu)$ increasing
  in $x$ (log-derivative $\psi(x+1)-\psi(x+1-\mu)>0$, $\psi$ increasing,
  DLMF 5.11.2) and $\le(x+1)^\mu$ (Gautschi: the log-ratio is
  $\int_{x+1-\mu}^{x+1}\psi<\mu\log(x+1)$). Verified numerically:
  max ratio $/(x+1)^\mu\le0.994$ on a grid at 50 digits
  (`verify_lambda.py`).
* **Lemma 7.4 (counting)** — $N\le(\lambda_{N-1}+1)(\lambda_{N-1}/\mu+1)
  \le(\lambda_{N-1}+1)^2/\min(1,\mu)$, hence
  $\lambda_{N-1}\ge\sqrt{\min(1,\mu)N}-1$. Verified with margin $\ge0.73$
  in all 45 cases (`fit_lambda.py`).
* **Lemma 7.5 ($E_\mu$ growth)** — $E_\mu(\rho)\le K_\mu e^{3\rho^{1/\mu}}$
  for all $\rho\ge0$, $K_\mu=(4e/\mu+8)e^2$, proved from
  $\Gamma(x+1)\ge(x/e)^x$ by splitting the series at $\mu k=2e\rho^{1/\mu}$
  (see the fragment). The sharper $K_\mu=1$ is verified numerically on
  $\rho\in[1,20]$ at 50 digits (`verify_lambda.py`); constant $2$ in the
  exponent fails for $\mu=0.3$ (max $\log E_\mu-2\rho^{1/\mu}=+0.0845$).
* **Caputo power formula** (paper eq. (1)) — verified by direct quadrature
  of the Caputo integral (4 cases, 30 digits, `verify_lambda.py`).
* **$D^\mu E_\mu(-t^\mu)=-E_\mu(-t^\mu)$** — verified by independent mpmath
  series at 50 digits (difference $0.0$, `verify_lambda.py`).
* **Bernstein ellipse geometry** — $\max|s|$ on $E_\rho$ is
  $(\rho+1/\rho)/2\le\rho$ (checked $\rho=1.5,3,10$); $|E_\mu(-s)|\le
  E_\mu(|s|)$ on ellipse points (max difference $0.0$,
  `verify_lambda.py`).

## 10. Open problems (for the paper, stated precisely)

1. **A proved bound on the growth of $\Lambda_N$** for the zeros of
   $L_N$. Available: the crude bound of §5 ($10^{35}$–$10^{50}$ too loose)
   and the certified values of §3. Missing: anything in between — e.g. a
   sharp estimate of the Müntz–Legendre coefficients $c_{j,k}$, of the
   Lebesgue constant of interpolation at the zeros of $L_N$, or a
   Markov/Bernstein-type inequality for $D^\mu$ on $\Lambda_N$.
2. **A proved joint sup-norm Jackson rate** for $E_N(u)$ on the kept
   (spacing-rule) space. Available: truncation rate for the full set
   (§7.1), $L^2$ rate for the kept set (§7.2), Bernstein $u$-part rate
   (§7.3), numerical interpolant rate (§7.4). Missing: a sup-norm
   argument that handles the dropped exponents and the $D^\mu$ part
   simultaneously.
3. **A proof that $\|V^{-1}\|_\infty=1$** (certified numerically in all 45
   cases; mechanism identified in §4).
4. **Positivity of the quadrature weights** in general (checked numerically
   here for $N=8,24$; the paper checks $\mu=0.7$, $N=12$).

## 11. File inventory (work/theory/)

`verify_lambda.py`, `lambda_N.json` (45 cases, 48 KB), `fit_lambda.py`,
`fit_lambda.json`, `correct_crude.py`, `crude_bound_corrected.json`,
`estimate_EN.py`, `EN_estimate.json` (25 cases),
`bernstein_EN.py`, `bernstein_EN.json`, `l2_signed.py`, `l2_signed.json`,
`check_weights.py`, `check_weights.json`, `analyze.py`,
`analysis_summary.json`, `THEORY_REPORT.md` (this file),
`theorem_fragment.tex` (LaTeX-ready fragment for Section 4).
Logs: `verify_lambda.log`, `fit_lambda_stdout.log`,
`bernstein_EN_stdout.log`, `l2_signed_stdout.log`,
`estimate_EN_stdout.log`, `analyze_stdout.log`,
`check_weights_stdout.log`.

## 12. Compile check of the fragment

The fragment was spliced into a scratch copy of the paper
(`scratch_check/`, never touching `paper_draft/`) and compiled with
pdflatex (TeX Live 2023, reinstalled after a VM replacement wiped it;
`texlive_install2.log`, `texlive_science.log`). Result after 3 passes:
**0 errors, 0 undefined references, 16 pages** (baseline paper: 12 pages).
The only 3 overfulls are the pre-existing ones of the baseline
(vbox 1.51pt; hbox 3.44pt at lines 74–76; hbox 13.76pt at lines 92–93) —
the fragment introduces no new overfull (two of its own were fixed in
the fragment: the `eq:LambdaCrude` display split with `multline`, the
`rem:signs` inequality displayed, and the `thm:LambdaBound` title
shortened). Baseline comparison in `scratch_baseline/` (0 errors,
same 3 overfulls, 12 pages).
