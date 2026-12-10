"""Graded-square experiment: build all operators with the ORIGINAL code.

Cells (mu=0.7, N=24, E24 = exponent_set(0.7,24) from fracpinn2):
  A square-Gauss : campaign MLeg — ml_matrix(mu, exponent_set(mu,25)), dps=150,
                   zeros of L_24; inactive t=0 row/col prepended (campaign convention).
  B square-graded (PRIMARY): Legendre-basis square operator (muntzleg.coeffs /
                   L_eval / caputo_term, dps=150, same assembly as ml_matrix)
                   on t_k = ((1-cos(pi k/24))/2)^{1/mu}, k=1..24 ; t=0 row/col prepended.
                   NOTE: the naive k=1..24 with denominator 23 is NOT 24 distinct
                   nodes — cos(pi*22/23) = cos(pi*24/23), so t_22 = t_24 and the
                   interpolation matrix is exactly singular (found 2026-12-10).
  Balt square-graded (denominator 23): t_k = ((1-cos(pi k/23))/2)^{1/mu},
                   k=0..23 (includes t=0 and t=1, the exact K=24 analogue of the
                   paper's 48-node family); passed as-is, first row excluded by train_pde.
  B2 square-graded-mesh: nodes t_k = (k/24)^r, r=(2-mu)/mu, k=1..24.
  C1 LS-graded48 (gap exponents): muntz_matrix_E(mu, E24, K=48) — fracpinn2,
                   nodes fracpinn.graded_nodes(48,mu) = ((1-cos(pi k/47))/2)^{1/mu},
                   k=0..47 (includes t=0); passed as-is to train_pde.
  C2 LS-graded48 (no-gap exponents): fracpinn.muntz_matrix(mu, 24, K=48) — the
                   Appendix monomial variant, same graded nodes, exponents()
                   without the spacing rule.
  D LS-Gauss48 : muntz_matrix_nodes(mu, E24, zeros of L_48) — 48 Gauss nodes,
                   oversampling x2 like C but Gauss placement; t=0 row/col prepended.

train_pde (fracpinn2) excludes the first row R[1:] from the loss, so the prepended
t=0 row is inactive in every cell, exactly as in the campaign.

Diagnostics are computed from the float64 matrices actually passed to train_pde.
Operator error on u(t)=E_mu(-pi^2 t^mu) (PDE time factor, D^mu u = -pi^2 u) uses
fracpinn2.ml_big (mpmath nsum, dps=60) — a double-precision power series is
UNUSABLE here (terms up to 2e10 cancel to O(1); it gave a spurious 4.3e-2).
Error on E_mu(-t^mu) uses fracpinn.ml.

Run: python build_graded_operators.py
Outputs: graded_operators.npz, graded_operator_diagnostics.json
"""
import sys, time, json
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
import mpmath as mp
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg, fracpinn
from scipy.special import gamma as sp_gamma

MU = 0.7
N = 24
_MLBIG_CACHE = {}


def ml_big_cached(ti):
    key = round(float(ti), 12)
    if key not in _MLBIG_CACHE:
        _MLBIG_CACHE[key] = F.ml_big(-np.pi ** 2 * float(ti) ** MU, MU)
    return _MLBIG_CACHE[key]


def square_legendre(mu, lam_float, nodes, dps=150):
    """M = W V^{-1} in the orthonormalised Legendre basis, exactly as ml_matrix
    does, but at caller-supplied nodes. Returns float64 M and float nodes."""
    with mp.workdps(dps):
        mu_ = mp.mpf(mu)
        lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g)
               for g in lam_float]
        n = len(nodes)
        assert n == len(lam) - 1
        t = [mp.mpf(x) for x in nodes]
        V = mp.matrix(n, n); W = mp.matrix(n, n)
        for j in range(n):
            c = MLg.coeffs(lam, j); nrm = mp.sqrt(1 + 2 * lam[j])
            for i in range(n):
                V[i, j] = nrm * MLg.L_eval(lam[:j + 1], c, t[i])
                W[i, j] = nrm * mp.fsum(ck * MLg.caputo_term(lk, mu_, t[i])
                                        for ck, lk in zip(c, lam[:j + 1]))
        M = W * mp.inverse(V)
        return (np.array([[float(M[i, j]) for j in range(n)] for i in range(n)]),
                np.array([float(x) for x in t]))


def prepend_zero(M, t):
    K = M.shape[0]
    M0 = np.zeros((K + 1, K + 1)); M0[1:, 1:] = M
    return M0, np.concatenate([[0.0], t])


def diag(M, t, E, label):
    """Diagnostics of a KxK operator M on nodes t (t[0] may be 0, inactive row)."""
    K = len(t)
    lam_all = float(np.abs(M).sum(1).max())
    rows = np.array([i for i in range(K) if t[i] > 0])
    lam_ex = float(np.abs(M[rows]).sum(1).max())
    svM = np.linalg.svd(M, compute_uv=False)
    rank = int(np.sum(svM > 1e-10 * svM[0])) if svM[0] > 0 else 0
    V = np.array([[ti ** g if g != 0 else 1.0 for g in E] for ti in t])
    W = np.zeros_like(V)
    for i, ti in enumerate(t):
        for j, g in enumerate(E):
            if g == int(g) and g < 1:
                W[i, j] = 0.0
            elif ti > 0:
                W[i, j] = sp_gamma(g + 1) / sp_gamma(g + 1 - MU) * ti ** (g - MU)
            else:
                W[i, j] = sp_gamma(g + 1) if abs(g - MU) < 1e-9 else 0.0
    svV = np.linalg.svd(V, compute_uv=False)
    exact_err = float(np.max(np.abs((M @ V)[rows] - W[rows]))) if len(rows) else 0.0
    u1 = np.array([fracpinn.ml(np.array([ti]), MU)[0] if ti > 0 else 1.0 for ti in t])
    e1 = float(np.max(np.abs((M @ u1 + u1)[rows])))
    u2 = np.array([ml_big_cached(ti) if ti > 0 else 1.0 for ti in t])
    e2 = float(np.max(np.abs((M @ u2 + np.pi ** 2 * u2)[rows])))
    i2 = int(np.argmax(np.abs((M @ u2 + np.pi ** 2 * u2)[rows])))
    d = dict(label=label, K=K, Lambda_inf=lam_all, Lambda_inf_excl_t0=lam_ex,
             sv_M_max=float(svM[0]), sv_M_min=float(svM[-1]),
             sv_M_24th=float(svM[23]) if K >= 24 else None,
             sv_M_25th=float(svM[24]) if K >= 25 else None,
             rank_M=rank, kernel_dim_M=int(K - rank),
             cond_V_monomial=float(svV[0] / svV[-1]),
             sv_V_min=float(svV[-1]), sv_V_max=float(svV[0]),
             exactness_MV_minus_W=float(exact_err),
             op_err_E_mu_minus_tmu=float(e1), op_err_E_mu_minus_pi2tmu=float(e2),
             op_err_pi2_argmax_t=float(t[rows][i2]),
             nodes=[float(x) for x in t])
    print("%s: K=%d Lambda=%.4e (excl t0 %.4e) rank=%d kernel=%d condV(monomial)=%.2e "
          "exactness=%.2e op_err_pi2=%.2e (at t=%.3g) op_err_1=%.2e" % (
              label, K, lam_all, lam_ex, rank, K - rank, d['cond_V_monomial'],
              exact_err, e2, d['op_err_pi2_argmax_t'], e1), flush=True)
    return d


def main():
    t00 = time.time()
    E24 = F.exponent_set(MU, 24)
    E25 = F.exponent_set(MU, 25)
    print("E24 =", E24, flush=True)
    store, diags = {}, {}

    # --- A: square Gauss (campaign MLeg) ---
    t0 = time.time()
    M, tA, _ = MLg.ml_matrix(MU, E25)
    M0, t0n = prepend_zero(M, tA)
    store['A_M'] = M0; store['A_t'] = t0n
    diags['A'] = diag(M0, t0n, E24, "A square-Gauss (MLeg, dps150)")
    print("  A built in %.0fs" % (time.time() - t0), flush=True)

    # --- B, Balt, B2: square collocation on graded nodes (Legendre basis) ---
    with mp.workdps(80):
        nodesB = [((1 - mp.cos(mp.pi * k / 24)) / 2) ** (1 / mp.mpf(MU)) for k in range(1, 25)]
        nodesBalt = [((1 - mp.cos(mp.pi * k / 23)) / 2) ** (1 / mp.mpf(MU)) for k in range(0, 24)]
        r = (2 - mp.mpf(MU)) / mp.mpf(MU)
        nodesB2 = [(mp.mpf(k) / 24) ** r for k in range(1, 25)]
    assert len(set(float(x) for x in nodesB)) == 24
    assert len(set(float(x) for x in nodesBalt)) == 24
    assert len(set(float(x) for x in nodesB2)) == 24
    for key, nodes, lab, pre in [
            ('B', nodesB, "B square-graded denom24 k=1..24", True),
            ('Balt', nodesBalt, "Balt square-graded denom23 k=0..23", False),
            ('B2', nodesB2, "B2 square-graded-mesh (k/24)^r", True)]:
        t0 = time.time()
        M, t = square_legendre(MU, E25, nodes)
        if pre:
            M, t = prepend_zero(M, t)
        store[key + '_M'] = M; store[key + '_t'] = t
        diags[key] = diag(M, t, E24, lab)
        print("  %s built in %.0fs" % (key, time.time() - t0), flush=True)

    # --- C1, C2: least squares on 48 graded nodes ---
    t0 = time.time()
    M, t = F.muntz_matrix_E(MU, E24, K=48)
    store['C1_M'] = M; store['C1_t'] = t
    diags['C1'] = diag(M, t, E24, "C1 LS-graded48 (gap exponents, muntz_matrix_E)")
    print("  C1 built in %.0fs; nodes t[0]=%.3g t[1]=%.3e t[-1]=%.6f" % (time.time() - t0, t[0], t[1], t[-1]), flush=True)
    t0 = time.time()
    M, t = fracpinn.muntz_matrix(MU, 24, K=48)
    store['C2_M'] = M; store['C2_t'] = t
    E_nogap = fracpinn.exponents(MU, 24)
    diags['C2'] = diag(M, t, E_nogap, "C2 LS-graded48 (no-gap exponents, fracpinn.muntz_matrix)")
    print("  C2 built in %.0fs; no-gap exponents=%s" % (time.time() - t0, E_nogap), flush=True)

    # --- D: least squares on 48 Gauss nodes (zeros of L_48) ---
    t0 = time.time()
    with mp.workdps(80):
        lam49 = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g)
                 for g in F.exponent_set(MU, 49)]
        z48 = MLg.zeros_of_LN(lam49, 48)
    print("  L48 zeros: %d found in %.0fs, t_min=%.3e t_max=%.6f" % (
        len(z48), time.time() - t0, float(min(z48)), float(max(z48))), flush=True)
    assert len(z48) == 48
    t0 = time.time()
    M, t = F.muntz_matrix_nodes(MU, E24, z48, dps=80)
    M0, t0n = prepend_zero(M, t)
    store['D_M'] = M0; store['D_t'] = t0n
    diags['D'] = diag(M0, t0n, E24, "D LS-Gauss48 (zeros of L_48)")
    print("  D built in %.0fs" % (time.time() - t0), flush=True)

    np.savez("graded_operators.npz", **store)
    json.dump({"mu": MU, "N": N, "E24": E24, "cells": diags,
               "build_seconds": time.time() - t00},
              open("graded_operator_diagnostics.json", "w"), indent=2)
    print("saved graded_operators.npz + graded_operator_diagnostics.json (total %.0fs)" % (time.time() - t00), flush=True)


if __name__ == "__main__":
    main()
