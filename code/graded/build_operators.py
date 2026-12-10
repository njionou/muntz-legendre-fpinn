"""Build Muntz-Legendre operators for the graded-square experiment.

Reimplementation of Algorithm 1 of muntz_legendre_fpinn.tex:
  exponents Lambda(mu;B) = {b+i+j*mu}, spacing rule delta=0.1
  (integers always kept; a non-integer closer than 0.1 to one already kept is dropped)
  L_n(t) = sum_k c_{n,k} t^{lambda_k},
  c_{n,k} = prod_{j=0}^{n-1}(lambda_k+lambda_j+1) / prod_{j!=k}(lambda_k-lambda_j)
  V_ij = sqrt(1+2 lambda_j) L_j(t_i),  W_ij = sqrt(1+2 lambda_j) (D^mu L_j)(t_i)
  square operator M = W V^{-1};  least-squares operator M_LS = W48 pinv(V48).

Cells (mu=0.7, N=24, B={0}):
  A square-Gauss : nodes = zeros of L_24
  B square-graded: nodes t_k = ((1-cos(pi k/23))/2)^{1/mu}, k=1..24
  B2 square-graded-mesh (robustness): nodes t_k = (k/24)^r, r=(2-mu)/mu, k=1..24
  C LS-graded48 : nodes t_k = ((1-cos(pi k/47))/2)^{1/mu}, k=0..47 (includes t=0 and t=1)
  D LS-Gauss48  : nodes = zeros of L_48 (48 nodes, oversampling x2, Gauss placement)

Run:  python build_operators.py
Outputs: operators.npz, operator_diagnostics.json
"""
import json, time, sys
from fractions import Fraction
import numpy as np
import mpmath as mp

MU = mp.mpf('0.7')
MU_FRAC = Fraction(7, 10)
N = 24
OUT = "operators.npz"


def exponents(n_needed, mu_frac=MU_FRAC, delta=mp.mpf('0.1')):
    """First n_needed exponents of Lambda(mu;{0}) with the spacing rule."""
    vals = set()
    for i in range(0, 120):
        for j in range(0, 120):
            v = Fraction(i, 1) + j * mu_frac
            if v <= 40:
                vals.add(v)
    ordered = sorted(vals)
    kept = []
    for v in ordered:
        if len(kept) >= n_needed:
            break
        if v.denominator == 1:  # integer: always kept
            kept.append(v)
        else:
            if not kept or (v - kept[-1]) >= Fraction(1, 10):
                kept.append(v)
    return [mp.mpf(v.numerator) / v.denominator for v in kept], kept


def coeff_table(lams, n_max):
    """c[n][k] for 0<=k<=n<=n_max, mpmath at current dps."""
    c = {}
    for n in range(n_max + 1):
        row = []
        for k in range(n + 1):
            lk = lams[k]
            num = mp.mpf(1)
            for j in range(n):
                num *= (lk + lams[j] + 1)
            den = mp.mpf(1)
            for j in range(n + 1):
                if j != k:
                    den *= (lk - lams[j])
            row.append(num / den)
        c[n] = row
    return c


def L_eval(n, t, lams, c):
    s = mp.mpf(0)
    for k in range(n + 1):
        s += c[n][k] * mp.power(t, lams[k])
    return s


def find_zeros(n, lams, c, n_grid=6000):
    """Sign changes of L_n on a log grid of (1e-30,1), refined by bisection.
    Scan at 80 digits: at 30 digits L_48 is pure cancellation noise
    (max |c_{48,k}| ~ 7e46; L_48(0.5) came out -2.3e14 instead of 7.2e-3)."""
    # scan at full precision (slow but necessary for n=48)
    ts = [mp.mpf(10) ** (mp.mpf(-30) + mp.mpf(30) * i / (n_grid - 1))
          for i in range(n_grid)]
    vals = [L_eval(n, t, lams, c) for t in ts]
    brackets = []
    for i in range(n_grid - 1):
        if vals[i] == 0:
            brackets.append((ts[i], ts[i]))
        elif vals[i] * vals[i + 1] < 0:
            brackets.append((ts[i], ts[i + 1]))
    zeros = []
    for a, b in brackets:
        if a == b:
            zeros.append(a)
            continue
        fa = L_eval(n, a, lams, c)
        for _ in range(200):
            mid = (a + b) / 2
            fm = L_eval(n, mid, lams, c)
            if fa * fm <= 0:
                b = mid
            else:
                a, fa = mid, fm
            if b - a < mp.mpf('1e-70'):
                break
        zeros.append((a + b) / 2)
    return zeros


def caputo_power(lam, t):
    """D^mu t^lam, m=ceil(mu)=1 for mu=0.7."""
    if lam == 0:
        return mp.mpf(0)
    return mp.gamma(lam + 1) / mp.gamma(lam + 1 - MU) * mp.power(t, lam - MU)


def build_VW(nodes, lams, c):
    """V, W (mpmath matrices) at given nodes, basis j=0..N-1."""
    m = len(nodes)
    V = mp.matrix(m, N)
    W = mp.matrix(m, N)
    for i, t in enumerate(nodes):
        for j in range(N):
            s = mp.sqrt(1 + 2 * lams[j])
            # L_j(t)
            lj = mp.mpf(0)
            dlj = mp.mpf(0)
            for k in range(j + 1):
                lj += c[j][k] * mp.power(t, lams[k])
                dlj += c[j][k] * caputo_power(lams[k], t)
            V[i, j] = s * lj
            W[i, j] = s * dlj
    return V, W


def mittag_leffler_mu(z, dps=50):
    """E_mu(z) = sum z^k/Gamma(mu k+1) in mpmath (independent series evaluation)."""
    old = mp.mp.dps
    mp.mp.dps = dps
    s = mp.mpf(0)
    for k in range(200):
        term = mp.power(z, k) / mp.gamma(MU * k + 1)
        s += term
        if abs(term) < mp.mpf('1e-55'):
            break
    mp.mp.dps = old
    return s


def main():
    t0 = time.time()
    mp.mp.dps = 80
    lams49, lams49_frac = exponents(49)
    lams = lams49[:25]
    print("lambda_0..lambda_24 =", [str(x) for x in lams], flush=True)
    print("lambda_25..lambda_48 =", [str(x) for x in lams49[25:]], flush=True)
    print("min spacing among first 25:",
          float(min(lams[i+1]-lams[i] for i in range(24))), flush=True)
    c = coeff_table(lams49, 48)
    print(f"coeff table done {time.time()-t0:.1f}s", flush=True)

    # --- zeros of L_24 and L_48 ---
    z24 = find_zeros(24, lams49, c)
    print(f"L24 zeros: {len(z24)} found {time.time()-t0:.1f}s", flush=True)
    assert len(z24) == 24
    z48 = find_zeros(48, lams49, c)
    print(f"L48 zeros: {len(z48)} found {time.time()-t0:.1f}s", flush=True)
    assert len(z48) == 48

    # --- node sets ---
    nodes = {}
    nodes['A_gauss24'] = z24
    nodes['B_graded24'] = [((1 - mp.cos(mp.pi * k / 23)) / 2) ** (1 / MU)
                           for k in range(1, 25)]
    r = (2 - MU) / MU
    nodes['B2_mesh24'] = [(mp.mpf(k) / 24) ** r for k in range(1, 25)]
    nodes['C_graded48'] = [((1 - mp.cos(mp.pi * k / 47)) / 2) ** (1 / MU)
                           for k in range(0, 48)]
    nodes['D_gauss48'] = z48
    for k, v in nodes.items():
        print(k, "t_min=%.3e t_max=%.6f" % (float(min(v)), float(max(v))), flush=True)

    # --- square operators A, B, B2 ---
    results = {}
    store = {}
    for key in ['A_gauss24', 'B_graded24', 'B2_mesh24']:
        V, W = build_VW(nodes[key], lams, c)
        Mmp = W * mp.inverse(V)
        M = np.array([[float(Mmp[i, j]) for j in range(N)] for i in range(N)])
        store[key + '_M'] = M
        store[key + '_nodes'] = np.array([float(t) for t in nodes[key]])
        results[key] = square_diag(key, M, nodes[key], lams, c)
        print(key, "Lambda=%.3e" % results[key]['Lambda_inf'],
              "condV=%.2e" % results[key]['cond_V'], flush=True)

    # --- least-squares operators C, D ---
    for key in ['C_graded48', 'D_gauss48']:
        V, W = build_VW(nodes[key], lams, c)
        Vd = np.array([[float(V[i, j]) for j in range(N)] for i in range(48)])
        Wd = np.array([[float(W[i, j]) for j in range(N)] for i in range(48)])
        M = Wd @ np.linalg.pinv(Vd)
        store[key + '_M'] = M
        store[key + '_nodes'] = np.array([float(t) for t in nodes[key]])
        results[key] = ls_diag(key, M, Vd, Wd, nodes[key])
        print(key, "Lambda=%.3e Lambda_excl_t0=%.3e" % (
            results[key]['Lambda_inf'], results[key]['Lambda_inf_excl_t0']),
            "rank=%d" % results[key]['rank_M'],
            "sv_min_nonzero=%.2e" % results[key]['sv_M'][23], flush=True)

    np.savez(OUT, **store)
    with open("operator_diagnostics.json", "w") as f:
        json.dump({"mu": 0.7, "N": 24,
                   "lambda": [str(x) for x in lams],
                   "lambda_25_48": [str(x) for x in lams49[25:]],
                   "cells": results,
                   "build_seconds": time.time() - t0}, f, indent=2)
    print("saved", OUT, "total %.1fs" % (time.time() - t0), flush=True)


def square_diag(key, M, nodes, lams, c):
    # exactness on Lambda_N: check M * t^{lambda_j} == D^mu t^{lambda_j} at nodes
    # (independent mpmath evaluation of both sides)
    exact_err = 0.0
    for j in range(N):
        lam = lams[j]
        v = np.array([float(mp.power(t, lam)) for t in nodes])
        dv = np.array([float(caputo_power(lam, t)) for t in nodes])
        err = np.max(np.abs(M @ v - dv))
        exact_err = max(exact_err, float(err))
    lam_inf = float(np.max(np.sum(np.abs(M), axis=1)))
    sv = np.linalg.svd(M, compute_uv=False)
    Vd = None
    # cond(V): rebuild V in double from L_j evaluations via mpmath coefficients
    V = np.zeros((N, N))
    for i, t in enumerate(nodes):
        for j in range(N):
            lj = mp.mpf(0)
            for k in range(j + 1):
                lj += c[j][k] * mp.power(t, lams[k])
            V[i, j] = float(mp.sqrt(1 + 2 * lams[j]) * lj)
    condV = float(np.linalg.cond(V))
    # operator error on E_mu(-t^mu) and E_mu(-pi^2 t^mu), exact via series
    u1 = np.array([float(mittag_leffler_mu(-mp.power(t, MU))) for t in nodes])
    u2 = np.array([float(mittag_leffler_mu(-(mp.pi ** 2) * mp.power(t, MU)))
                   for t in nodes])
    e1 = np.max(np.abs(M @ u1 + u1))
    e1g = np.max(np.abs((M @ u1 + u1)[np.array([float(t) for t in nodes]) >= 0.1]))
    e2 = np.max(np.abs(M @ u2 + (mp.pi ** 2) * u2))
    return {"type": "square", "n_nodes": len(nodes),
            "Lambda_inf": lam_inf,
            "cond_V": condV,
            "sv_min": float(sv[-1]), "sv_max": float(sv[0]),
            "rank_M": int(np.sum(sv > 1e-10 * sv[0])),
            "exactness_max_err_on_LambdaN": exact_err,
            "op_err_E_mu_minus_tmu": float(e1),
            "op_err_E_mu_minus_tmu_tge0.1": float(e1g),
            "op_err_E_mu_minus_pi2tmu": float(e2),
            "nodes": [float(t) for t in nodes]}


def ls_diag(key, M, Vd, Wd, nodes):
    lam_inf = float(np.max(np.sum(np.abs(M), axis=1)))
    # exclude t=0 row if present
    rows = [i for i, t in enumerate(nodes) if float(t) > 0]
    lam_ex = float(np.max(np.sum(np.abs(M[rows]), axis=1))) if rows else lam_inf
    svM = np.linalg.svd(M, compute_uv=False)
    svV = np.linalg.svd(Vd, compute_uv=False)
    # exactness on Lambda_N: M V should equal W
    exact_err = float(np.max(np.abs(M @ Vd - Wd)))
    u1 = np.array([float(mittag_leffler_mu(-mp.power(t, MU))) for t in nodes])
    u2 = np.array([float(mittag_leffler_mu(-(mp.pi ** 2) * mp.power(t, MU)))
                   for t in nodes])
    e1 = float(np.max(np.abs(M @ u1 + u1)))
    e2 = float(np.max(np.abs(M @ u2 + (mp.pi ** 2) * u2)))
    return {"type": "least_squares", "n_nodes": len(nodes),
            "Lambda_inf": lam_inf, "Lambda_inf_excl_t0": lam_ex,
            "cond_V": float(np.linalg.cond(Vd)),
            "sv_V": [float(x) for x in svV],
            "sv_M": [float(x) for x in svM],
            "rank_M": int(np.sum(svM > 1e-10 * svM[0])),
            "kernel_dim_M": int(48 - np.sum(svM > 1e-10 * svM[0])),
            "exactness_max_err_MV_minus_W": exact_err,
            "op_err_E_mu_minus_tmu": e1,
            "op_err_E_mu_minus_pi2tmu": e2,
            "nodes": [float(t) for t in nodes]}


if __name__ == "__main__":
    main()
