# Code for "Exact Müntz–Legendre operational matrices for fractional physics-informed neural networks"

P. Njionou Sadjang, H. Donfack — draft of December 2026.

Requirements: Python ≥ 3.10, numpy, scipy, pandas, mpmath, torch (CPU is enough).

## Files

| file | content |
|---|---|
| `muntzleg.py` | Müntz–Legendre polynomials (Borwein–Erdélyi coefficients), zeros of L_N, and the Caputo operational matrix M_N = W V⁻¹ (150 digits, then float64). **The method of the paper.** |
| `fracpinn2.py` | Exponent selection `exponent_set` (exponents b + i + jμ with the 0.1 spacing rule); network with power features; ODE trainer (singular t^{1/3} problem); time-fractional diffusion PINN (Chebyshev D2 in space); optimiser helper `_fit`. |
| `fracpinn.py` | Basic tools: Mittag-Leffler function `ml`, L1 matrix and graded mesh, monomial Müntz least-squares matrix (earlier variant, Appendix A), ODE PINN `Net`/`train` for D^μu = −u and the nonlinear problem. |
| `l12.py` | L1-2 scheme as an operational matrix on a graded mesh (baseline). |
| `campaign.py` | The full 10-seed campaign: list of jobs, identification of μ, resumable workers writing `fractional_matrices/campaign/worker{i}.csv`. |
| `aggregate.py` | Summary tables (median, IQR, mean ± sd) from the campaign CSVs. |
| `fracinv.py` | Earlier identification script (step 4, monomial Müntz and L1); superseded by `identify` in `campaign.py`, kept for reference. |

## Quick start

```python
import numpy as np
import fracpinn2 as F, muntzleg as MLg, fracpinn

mu = 0.7
M, t = MLg.ml_matrix(mu, F.exponent_set(mu, 25))     # 24 nodes = zeros of L_24
u = fracpinn.ml(t, mu)                               # exact solution of D^mu u = -u
print(np.abs(M @ u + u).max())                       # operator error, about 1e-10
```

Training one ODE PINN (the campaign prepends an inactive t = 0 row, because the trainers leave out the first row of the residual):

```python
M0 = np.zeros((25, 25)); M0[1:, 1:] = M; t0 = np.concatenate([[0.0], t])
print(fracpinn.train(mu, M0, t0, 'linear', seed=0, adam=10000, rounds=3))
```

## Reproducing the campaign

Run in the folder containing these files (two processes in parallel on two cores, about 2 h in total):

```python
import campaign; campaign.worker(0, 2)   # in process 1
import campaign; campaign.worker(1, 2)   # in process 2
```

Then `aggregate.summary(aggregate.load())` gives the tables of the paper. Workers resume from their CSV if interrupted.

## Notes
- All trainings use float64 and `torch.set_num_threads(1)` per worker; timings in the paper were measured that way on a 2-core CPU.
- `muntzleg.ml_matrix` takes 1–6 s per order; `l12.l12_matrix` with 512 points takes a few seconds (pure Python loops).
