"""Independent cross-checks of the analytic formulas used by the 2-D example.

1. SymPy (symbolic, termwise): D^mu of the partial sums of E_mu(-a t^mu)
   equals -a times the partial sums, using the power rule
   D^mu t^lam = Gamma(lam+1)/Gamma(lam+1-mu) t^(lam-mu).
2. mpmath quadrature of the Caputo integral definition
   D^mu u(t) = 1/Gamma(1-mu) int_0^t (t-s)^{-mu} u'(s) ds
   for u(t) = E_mu(-a t^mu), a = 2 pi^2, at a few t, against -a E_mu(-a t^mu).
   The integrand is singular at s=0 (u'(s) ~ s^{mu-1}) and at s=t;
   mpmath.quad handles both endpoint singularities.
3. Exactness of the ORIGINAL ML matrix on the Muntz space (Thm 4.1):
   M_N applied to t^{lam_j} equals D^mu t^{lam_j} at the nodes, for the
   24 basis exponents, using muntzleg.ml_matrix from the original code.

Writes verify_formulas.json.
"""
import json
import math
import sys

import numpy as np
import sympy as sp
from mpmath import mp, mpf, gamma, quad

mp.dps = 50

sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
sys.path.insert(0, ".")
import fracpinn2 as F  # noqa: E402
import muntzleg as MLg  # noqa: E402


def sympy_check(mu_val, a_val, nterms=6):
    """Termwise symbolic check with SymPy on partial sums."""
    t, mu, a = sp.symbols("t mu a", positive=True)
    S = sum((-a) ** k * t ** (mu * k) / sp.gamma(mu * k + 1)
            for k in range(nterms))
    DS = sum((-a) ** k / sp.gamma(mu * k + 1)
             * (sp.gamma(mu * k + 1) / sp.gamma(mu * k + 1 - mu)
                * t ** (mu * k - mu))
             for k in range(1, nterms))
    DS = sp.simplify(DS)
    target = -a * sum((-a) ** j * t ** (mu * j) / sp.gamma(mu * j + 1)
                      for j in range(nterms - 1))
    diff = sp.simplify(DS - target)
    f_diff = sp.lambdify((t, mu, a), diff, "mpmath")
    vals = [abs(complex(f_diff(0.37, mu_val, a_val))),
            abs(complex(f_diff(0.83, mu_val, a_val)))]
    return {"symbolic_diff_is_zero": str(diff) == "0",
            "numeric_abs_diff_at_spots": vals}


def caputo_quad_check(mu, a, tval):
    """Caputo derivative by direct quadrature vs -a E_mu(-a t^mu).

    The raw integrand (t-s)^{-mu} u'(s) has u'(s) ~ s^{mu-1} at s=0, and
    tanh-sinh samples s where u'(s) is astronomically large, so the raw
    quadrature fails. Substitute s = t v^{1/mu}: with
    u'(s) = -a mu s^{mu-1} S(s), S(s) = sum_{k>=1} (-a)^{k-1} k
    s^{mu(k-1)}/Gamma(mu k+1) (smooth, S(0) = 1/Gamma(mu+1)), the s=0
    singularity cancels exactly and
        D^mu u(t) = -a/Gamma(1-mu) int_0^1 (1-v^{1/mu})^{-mu}
                    S(t v^{1/mu}) dv,
    which has only the integrable endpoint singularity at v=1.
    The reference value uses E_mu_float (300 digits, cross-checked)."""
    from exact2d import E_mu_float
    with mp.workdps(50):
        mu = mpf(mu)
        a = mpf(a)
        t = mpf(tval)

        def Sfun(s):
            # S(s) = sum_{k>=1} (-a)^{k-1} k s^{mu(k-1)}/Gamma(mu k+1).
            # Its terms peak at ~1e108 for mu=0.5 (a = 2 pi^2), so the
            # series must be summed well above the 50 digits of the
            # quadrature: use 150 digits internally.
            with mp.workdps(150):
                s = mpf(s)
                tot = mpf(0)
                for k in range(1, 2000):
                    term = (-a) ** (k - 1) * k * s ** (mu * (k - 1)) \
                        / gamma(mu * k + 1)
                    tot += term
                    if abs(term) < mpf("1e-45"):
                        break
                return +tot

        def integrand(v):
            return (1 - v ** (1 / mu)) ** (-mu) * Sfun(t * v ** (1 / mu))

        val = -a / gamma(1 - mu) * quad(integrand, [mpf(0), mpf(1)])
        exact = -a * E_mu_float(float(mu), -float(a) * float(t) ** float(mu))
        return float(val), float(exact), float(abs(val - exact))


def main():
    out = {}
    for mu in (0.5, 0.7):
        out[f"sympy_mu{mu}"] = sympy_check(mu, 2 * float(mp.pi) ** 2)
        for tval in (0.2, 0.6):
            v, e, d = caputo_quad_check(mu, 2 * float(mp.pi) ** 2, tval)
            out[f"quad_mu{mu}_t{tval}"] = {
                "caputo_by_quadrature": v, "minus_a_E": e, "abs_diff": d}
            print(f"mu={mu} t={tval}: quad={v:.12f} exact={e:.12f} "
                  f"diff={d:.2e}", flush=True)

    # ML exactness on the Muntz space (Thm 4.1) with the ORIGINAL matrix
    for mu in (0.5, 0.7):
        M, t = MLg.ml_matrix(mu, F.exponent_set(mu, 25))[:2]
        lam = F.exponent_set(mu, 24)
        worst = 0.0
        for lj in lam:
            u = t ** lj
            if lj == 0:
                du = np.zeros_like(t)
            else:
                du = math.gamma(lj + 1) / math.gamma(lj + 1 - mu) * t ** (lj - mu)
            worst = max(worst, float(np.max(np.abs(M @ u - du))))
        out[f"ML_exactness_mu{mu}"] = {"max_err_over_basis": worst}
        print(f"mu={mu}: ML exactness on Lambda_24 basis: {worst:.2e}",
              flush=True)

    with open("verify_formulas.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote verify_formulas.json")


if __name__ == "__main__":
    main()
