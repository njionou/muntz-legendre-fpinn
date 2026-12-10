"""L1-2 scheme on a nonuniform mesh as an operational matrix (Caputo, 0 < mu < 1).

D^mu u(t_n) = sum_k int_{t_k}^{t_{k+1}} (t_n - s)^{-mu} / Gamma(1-mu) u'(s) ds, with
u' from linear interpolation on [t_0, t_1] (L1) and from the quadratic through
t_{k-1}, t_k, t_{k+1} on [t_k, t_{k+1}], k >= 1 (Gao–Sun–Zhang L1-2, here on a graded mesh).
Each kernel integral is done in closed form.
"""
import numpy as np
from scipy.special import rgamma


_gx, _gw = np.polynomial.legendre.leggauss(16)


def _int(tn, a, b, A, B, mu):
    """int_a^b (tn - s)^(-mu) (A - B (tn - s)) ds, with tau = tn - s.
    Closed form when the interval touches or nearly touches the singularity (lo/hi < 0.5);
    16-point Gauss–Legendre otherwise, which avoids cancellation between nearly equal powers."""
    lo, hi = tn - b, tn - a
    if lo <= 0.5 * hi:
        return (A * (hi ** (1 - mu) - lo ** (1 - mu)) / (1 - mu)
                - B * (hi ** (2 - mu) - lo ** (2 - mu)) / (2 - mu))
    tau = 0.5 * (hi + lo) + 0.5 * (hi - lo) * _gx
    return 0.5 * (hi - lo) * np.sum(_gw * tau ** (-mu) * (A - B * tau))


def l12_matrix(t, mu):
    N = len(t); M = np.zeros((N, N)); c = rgamma(1 - mu)
    for n in range(1, N):
        tn = t[n]
        # first interval: linear
        h = t[1] - t[0]
        w = _int(tn, t[0], t[1], 1 / h, 0.0, mu)
        M[n, 1] += c * w; M[n, 0] -= c * w
        for k in range(1, n):
            nodes = (k - 1, k, k + 1)
            for j in nodes:
                p, q = [t[m] for m in nodes if m != j]
                D = (t[j] - p) * (t[j] - q)
                a, b = -(p + q) / D, 2 / D            # l_j'(s) = a + b s
                A, B = a + b * tn, b                  # = A - B (tn - s)
                M[n, j] += c * _int(tn, t[k], t[k + 1], A, B, mu)
    return M


def graded_l12(K, mu):
    # r = (3-mu)/mu (the theoretical choice) makes the first steps ~1e-15 for mu <= 0.5 and the
    # quadratic interpolation then amplifies rounding (errors up to 1e2); r = min((2-mu)/mu, 3) was the
    # most accurate of the gradings tested (step7_l12_grading.csv).
    r = min((2 - mu) / mu, 3.0)
    return (np.arange(K) / (K - 1)) ** r
