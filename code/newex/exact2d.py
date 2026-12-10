"""Exact solution of the 2-D time-fractional diffusion example and operator
checks on its time factor.

Problem: D_t^mu u = u_xx + u_yy on (0,1)^2 x (0,1], u(x,y,0) = sin(pi x) sin(pi y),
u = 0 on the boundary. Exact solution:
    u(x,y,t) = E_mu(-2 pi^2 t^mu) sin(pi x) sin(pi y),
since D_t^mu E_mu(-a t^mu) = -a E_mu(-a t^mu) with a = 2 pi^2, and
Delta [sin(pi x) sin(pi y)] = -2 pi^2 sin(pi x) sin(pi y).

Mittag-Leffler evaluation: the series sum_k z^k/Gamma(mu k+1) has intermediate
terms up to ~1e168 for mu=0.5, z=-2 pi^2, so float64 series summation (as in
fracpinn.ml and fracpinn2.ml_big at 60 digits) is NOT adequate here: it
catastrophically cancels. We evaluate at 300 digits with mpmath and verify
against 250 digits (agreement required < 1e-40). The check
`fracpinn2.ml_big` comparison below documents the failure of the 60-digit
nsum for a = 2 pi^2.

Also verifies the Chebyshev D2 matrices (fracpinn2.cheb_D2) on the spatial
factor sin(pi x) sin(pi y) for nx = 16 and 20.

Writes exact2d_check.json and exact_solution_mu{0.5,0.7}.npz (E_mu on the
51-point uniform t-grid used for error evaluation).
"""
import json
import sys

import numpy as np
from mpmath import mp, mpf, gamma

sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import campaign  # noqa: E402
import fracpinn2 as F  # noqa: E402


def E_mu_series(mu, z, dps):
    """E_mu(z) by the defining series at dps digits."""
    with mp.workdps(dps):
        mu = mpf(mu)
        z = mpf(z)
        s = mpf(0)
        k = 0
        while True:
            term = z**k / gamma(mu * k + 1)
            s += term
            if k > 10 and abs(term) < abs(s) * mpf(10) ** (-(dps - 30)):
                break
            k += 1
            if k > 10000:
                raise RuntimeError("series did not converge")
        return +s


def E_mu_half_closed_form(a, t):
    """Independent closed form for mu=1/2: E_{1/2}(-a sqrt(t)) =
    exp(a^2 t) erfc(a sqrt(t)). Evaluated at 80 digits."""
    with mp.workdps(80):
        a = mpf(a)
        t = mpf(t)
        return float(mp.exp(a**2 * t) * mp.erfc(a * mp.sqrt(t)))


def E_mu_float(mu, z):
    """Double-precision E_mu(z); cross-checked at 250 vs 300 digits."""
    v300 = E_mu_series(mu, z, 300)
    v250 = E_mu_series(mu, z, 250)
    rel = abs(v300 - v250) / max(abs(v300), mpf("1e-300"))
    assert rel < mpf("1e-40"), (mu, z, rel)
    return float(v300)


def E_mu_on_grid(mu, tvals):
    return np.array([E_mu_float(mu, -2 * np.pi**2 * float(t) ** mu)
                     for t in tvals])


def operator_error_2d(method, mu, K):
    """Max |(M u)_i - D^mu u(t_i)| for u(t) = E_mu(-2 pi^2 t^mu),
    D^mu u = -2 pi^2 u. Returns errors over t>=0.1, over all positive nodes,
    at the first positive node, and the value at t=0 (row 0) if present."""
    M, t = campaign.matrix(method, mu, K)
    a = 2 * np.pi**2
    u = np.array([E_mu_float(mu, -a * float(ti) ** mu) for ti in t])
    du = -a * u
    err = np.abs(M @ u - du)
    pos = t > 0
    out = {
        "err_tge0.1": float(np.max(err[t >= 0.1])),
        "err_all_positive": float(np.max(err[pos])),
        "err_first_positive": float(err[pos][np.argmin(t[pos])]),
        "first_positive_node": float(t[pos][np.argmin(t[pos])]),
        "Lambda": float(np.abs(M).sum(1).max()),
        "Lambda_excl_t0_row": float(np.abs(M[1:]).sum(1).max()),
    }
    if t[0] == 0.0:
        out["err_at_t0"] = float(err[0])
        out["true_Dmu_at_t0"] = float(du[0])
    return out


def main():
    out = {}

    # 1. high-precision E_mu(-2 pi^2 t^mu) vs the original code's evaluators
    for mu in (0.5, 0.7):
        for tval in (0.1, 0.5, 1.0):
            z = -2 * np.pi**2 * tval**mu
            v = E_mu_float(mu, z)
            # fracpinn.ml: float64 series with a=1 scaling -- NOT applicable to
            # a=2 pi^2 (it evaluates E_mu(-t^mu)); ml_big: 60-digit nsum.
            try:
                v_big = F.ml_big(z, mu)
            except Exception as e:  # noqa: BLE001
                v_big = f"FAILED: {e!r}"
            entry = {
                "E_300digit": v, "ml_big_60digit": v_big,
            }
            if mu == 0.5:
                # closed form E_{1/2}(-a sqrt(t)) = exp(a^2 t) erfc(a sqrt(t))
                v_cf = E_mu_half_closed_form(2 * np.pi**2, tval)
                entry["closed_form_erfc"] = v_cf
                entry["closed_form_abs_diff"] = abs(v - v_cf)
            out[f"E_mu{mu}_t{tval}"] = entry
            print(f"mu={mu} t={tval}: E={v:.12f} ml_big(60-digit nsum)={v_big} "
                  + (f"closed-form={entry.get('closed_form_erfc', float('nan')):.12f}"
                     if mu == 0.5 else ""), flush=True)

    # 2. operator error on the 2-D time factor, all methods x mu
    for mu in (0.5, 0.7):
        for method, K in (("MLeg", 24), ("L1", 48), ("L1", 256), ("L1-2", 256)):
            r = operator_error_2d(method, mu, K)
            out[f"op_{method}_K{K}_mu{mu}"] = r
            print(f"{method} K={K} mu={mu}: err(t>=0.1)={r['err_tge0.1']:.3e} "
                  f"err(all pos)={r['err_all_positive']:.3e} "
                  f"err(first)={r['err_first_positive']:.3e} "
                  f"Lambda(excl t0)={r['Lambda_excl_t0_row']:.3e}", flush=True)

    # 3. Chebyshev D2 on the spatial factor, nx = 16 and 20
    for nx in (16, 20):
        x, D2 = F.cheb_D2(nx)
        s = np.sin(np.pi * x)
        err1 = float(np.max(np.abs(D2 @ s + np.pi**2 * s)))
        # 2-D Laplacian on the tensor grid
        S = np.outer(s, s)
        Lap = D2 @ S + S @ D2.T
        err2 = float(np.max(np.abs(Lap + 2 * np.pi**2 * S)))
        out[f"cheb_nx{nx}"] = {"D2_sin_err": err1, "Lap_sinsin_err": err2}
        print(f"nx={nx}: D2 sin err={err1:.2e}, 2-D Laplacian err={err2:.2e}",
              flush=True)

    # 4. exact-solution cache on the 51-point uniform t-grid (error evaluation)
    te = np.linspace(0, 1, 51)
    for mu in (0.5, 0.7):
        E = E_mu_on_grid(mu, te)
        np.savez(f"exact_solution_mu{mu}.npz", t=te, E=E)
        out[f"exact_cache_mu{mu}"] = {"E_at_t1": float(E[-1]), "E_at_t0": float(E[0])}
        print(f"mu={mu}: cached E on 51-point t-grid, E(1)={E[-1]:.6f}",
              flush=True)

    with open("exact2d_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote exact2d_check.json + exact_solution_mu*.npz")


if __name__ == "__main__":
    main()
