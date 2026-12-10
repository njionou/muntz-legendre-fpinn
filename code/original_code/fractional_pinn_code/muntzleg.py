"""Müntz–Legendre basis and Caputo operational matrix.

L_n(t) = sum_{k=0}^n c_{n,k} t^{lam_k},
c_{n,k} = prod_{j=0}^{n-1} (lam_k + lam_j + 1) / prod_{j=0, j!=k}^{n} (lam_k - lam_j)
(Borwein–Erdélyi), orthogonal on [0,1]: int_0^1 L_n L_m dt = delta_nm / (1 + 2 lam_n).
Collocation at the N zeros of L_N (all simple, in (0,1)); basis L_0..L_{N-1} (orthonormalised).
Everything at `dps` digits; the matrix is cast to float64 at the end.
"""
import numpy as np, mpmath as mp


def coeffs(lam, n):
    c = []
    for k in range(n + 1):
        num = mp.fprod(lam[k] + lam[j] + 1 for j in range(n))
        den = mp.fprod(lam[k] - lam[j] for j in range(n + 1) if j != k)
        c.append(num / den)
    return c


def L_eval(lam, c, t):
    return mp.fsum(ck * (t ** lk if lk != 0 else mp.mpf(1)) for ck, lk in zip(c, lam))


def caputo_term(g, mu, t):
    m = int(mp.ceil(mu))
    if g == int(g) and g < m: return mp.mpf(0)
    if t == 0: return mp.gamma(g + 1) if abs(g - mu) < mp.mpf(10) ** (-20) else mp.mpf(0)
    return mp.gamma(g + 1) / mp.gamma(g + 1 - mu) * t ** (g - mu)


def zeros_of_LN(lam, N, grid=6000):
    c = coeffs(lam, N)
    f = lambda t: L_eval(lam, c, t)
    # log-spaced grid: zeros of Müntz–Legendre polynomials cluster towards 0
    s = [mp.mpf(10) ** (-mp.mpf(30) * (1 - mp.mpf(i) / grid)) for i in range(grid + 1)]
    vals = [f(x) for x in s]
    roots = []
    for a, b, fa, fb in zip(s[:-1], s[1:], vals[:-1], vals[1:]):
        if fa == 0: roots.append(a)
        elif fa * fb < 0: roots.append(mp.findroot(f, (a, b), solver='illinois'))
    return roots


def ml_matrix(mu, lam_float, dps=150, check_orth=False):
    """Returns (M, t, info): M maps values at the N zeros of L_N to Caputo D^mu values there."""
    with mp.workdps(dps):
        mu_ = mp.mpf(mu)
        lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g) for g in lam_float]
        N = len(lam) - 1                       # basis L_0..L_{N-1}, nodes = N zeros of L_N
        t = zeros_of_LN(lam, N)
        if len(t) != N:
            raise RuntimeError(f'found {len(t)} zeros of L_N, expected {N}')
        V = mp.matrix(N, N); W = mp.matrix(N, N)
        for j in range(N):
            c = coeffs(lam, j); nrm = mp.sqrt(1 + 2 * lam[j])
            for i in range(N):
                V[i, j] = nrm * L_eval(lam[:j + 1], c, t[i])
                W[i, j] = nrm * mp.fsum(ck * caputo_term(lk, mu_, t[i]) for ck, lk in zip(c, lam[:j + 1]))
        M = W * mp.inverse(V)
        info = {}
        if check_orth:
            c2, c3 = coeffs(lam, 2), coeffs(lam, 3)
            info['orth_L2L3'] = float(mp.quad(lambda x: L_eval(lam[:3], c2, x) * L_eval(lam[:4], c3, x), [0, 1]))
            info['norm_L3'] = float(mp.quad(lambda x: L_eval(lam[:4], c3, x) ** 2, [0, 1]) * (1 + 2 * lam[3]))
        Mf = np.array([[float(M[i, j]) for j in range(N)] for i in range(N)])
        return Mf, np.array([float(x) for x in t]), info
