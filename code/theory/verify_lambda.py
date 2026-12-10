"""Worker 1 — THEORY. Lambda_N sweep for the Muntz-Legendre operational matrix.

Reuses the ORIGINAL code (~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code/):
  muntzleg.{coeffs, L_eval, zeros_of_LN, caputo_term, ml_matrix},
  fracpinn2.exponent_set, fracpinn.ml.
Adds, on top of the original primitives:
  * build_all(): V, W, X=V^{-1}, M_mp=W X in mpmath at dps digits, with a
    rigorous residual certificate for ||M - M_mp||_inf (Neumann-series bound),
    hence a certified upper bound on Lambda_N = ||M_N||_inf;
  * a crude closed-form analytic bound on ||W||_inf (coefficient estimate
    |c_{j,k}| <= ((2 lam_max+1)/delta)^j, Gautschi/digamma Gamma-ratio bound);
  * exactness check of M on Lambda_N, operator error on E_mu(-t^mu);
  * tail bounds for E_N(E_mu) (truncation of the Mittag-Leffler series);
  * numerical verification of the analytic inequalities used (Gamma-ratio
    monotonicity, Gautschi, Caputo power formula by direct quadrature).

Run:  python verify_lambda.py   (from this directory; ~10-20 min for the full sweep)
Output: lambda_N.json, verify_lambda.log
"""
import sys, os, json, time, math
sys.path.insert(0, os.path.expanduser(
    "~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"))
import numpy as np
import mpmath as mp
import muntzleg as MLg
import fracpinn2 as F
import fracpinn

WORK = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(WORK, "verify_lambda.log"), "w", buffering=1)
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n")

MUS = [0.3, 0.5, 0.7, 1 / math.sqrt(2), 1.5]
NS = [4, 8, 12, 16, 20, 24, 28, 32, 40]
DELTA = 0.1
DPS = 150

# ---------------------------------------------------------------- checks of analytic facts
def check_caputo_power():
    """Verify Eq.(1) D^mu t^lam by direct quadrature of the Caputo integral."""
    log("== check Caputo power formula (1) by direct quadrature, 30 dps ==")
    with mp.workdps(30):
        for mu, lam, t in [(mp.mpf("0.7"), mp.mpf("2.3"), mp.mpf("0.4")),
                           (mp.mpf("0.5"), mp.mpf("1.5"), mp.mpf("0.9")),
                           (mp.mpf("1.5"), mp.mpf("3.7"), mp.mpf("0.6")),
                           (mp.mpf("0.3"), mp.mpf("0.3"), mp.mpf("0.2"))]:
            m = int(mp.ceil(mu))
            # d^m/ds^m s^lam = lam*(lam-1)*...*(lam-m+1) s^(lam-m)
            c = mp.mpf(1)
            for r in range(m):
                c *= (lam - r)
            integ = mp.quad(lambda s: (t - s) ** (m - mu - 1) * c * s ** (lam - m),
                            [0, t])
            direct = integ / mp.gamma(m - mu)
            formula = MLg.caputo_term(lam, mu, t)
            log(f"  mu={mu} lam={lam} t={t}: direct={mp.nstr(direct, 12)} "
                f"formula={mp.nstr(formula, 12)} rel.diff="
                f"{mp.nstr(abs(direct - formula) / abs(formula), 3)}")

def check_gamma_facts():
    """psi increasing => Gamma(x+1)/Gamma(x+1-mu) increasing in x;
    Gautschi: Gamma(x+mu)/Gamma(x) >= x^mu for x>=1, 0<mu<1 (and the
    x^{mu} lower bound used for the tail majorant). Checked on a grid."""
    log("== check Gamma-ratio monotonicity + Gautschi on grids, 50 dps ==")
    with mp.workdps(50):
        worst_mono = mp.mpf(0); worst_gau = mp.mpf(0)
        for mu in [mp.mpf("0.3"), mp.mpf("0.5"), mp.mpf("0.7"), mp.mpf("0.7071067811865476")]:
            xs = [mp.mpf(1) + mp.mpf(k) / 20 for k in range(0, 400)]
            prev = None
            for x in xs:
                r = mp.gamma(x + 1) / mp.gamma(x + 1 - mu)
                if prev is not None:
                    worst_mono = min(worst_mono, r - prev)  # must stay >= 0
                prev = r
                g = mp.gamma(x + mu) / mp.gamma(x) / x ** mu  # must stay >= 1
                worst_gau = min(worst_gau, g - 1)
        log(f"  min increment of Gamma(x+1)/Gamma(x+1-mu) over grid: {mp.nstr(worst_mono, 3)} (>=0 required)")
        log(f"  min (Gautschi ratio - 1) over grid: {mp.nstr(worst_gau, 3)} (>=0 required)")

def check_ml_identity():
    """D^mu E_mu(-t^mu) = -E_mu(-t^mu), independent mpmath series at 50 dps."""
    log("== check D^mu E_mu(-t^mu) = -E_mu(-t^mu) by mpmath series, 50 dps ==")
    with mp.workdps(50):
        for mu in [mp.mpf("0.3"), mp.mpf("0.7"), mp.mpf("1.5")]:
            for t in [mp.mpf("0.1"), mp.mpf("0.5"), mp.mpf("1.0")]:
                E = mp.nsum(lambda k: (-1) ** k * t ** (mu * k) / mp.gamma(mu * k + 1),
                            [0, mp.inf])
                # termwise D^mu: k=0 term vanishes; k>=1 -> (-1)^k t^{mu(k-1)}/Gamma(mu(k-1)+1)
                DE = mp.nsum(lambda k: (-1) ** (k + 1) * t ** (mu * k) / mp.gamma(mu * k + 1),
                             [0, mp.inf])
                log(f"  mu={mp.nstr(mu,4)} t={t}: E={mp.nstr(E,10)} "
                    f"D^mu E + E = {mp.nstr(DE + E, 3)}")

def robust_zeros(lam, N, dps=150):
    """zeros_of_LN with progressively denser grids (the 6000-point log grid
    can miss two adjacent zeros of L_N for large N)."""
    for grid in (6000, 20000, 60000):
        with mp.workdps(dps):
            t = MLg.zeros_of_LN(lam, N, grid=grid)
        if len(t) == N:
            if grid > 6000:
                log(f"    (zero search needed grid={grid})")
            return t
        log(f"    (zero search grid={grid} found {len(t)}/{N}, retrying denser)")
    raise RuntimeError(f"found {len(t)} zeros of L_N, expected {N} (grids tried)")

# ---------------------------------------------------------------- operator build
def build_all(mu, lam_float, dps=DPS):
    """Return dict with mp-certified Lambda_N bound, float64 Lambda_N, nodes,
    exactness residual, operator error on E_mu, crude analytic bound."""
    with mp.workdps(dps):
        mu_ = mp.mpf(mu)
        lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g)
               for g in lam_float]
        N = len(lam) - 1
        t = robust_zeros(lam, N, dps=dps)
        V = mp.matrix(N, N); W = mp.matrix(N, N)
        for j in range(N):
            c = MLg.coeffs(lam, j); nrm = mp.sqrt(1 + 2 * lam[j])
            for i in range(N):
                V[i, j] = nrm * MLg.L_eval(lam[:j + 1], c, t[i])
                W[i, j] = nrm * mp.fsum(ck * MLg.caputo_term(lk, mu_, t[i])
                                        for ck, lk in zip(c, lam[:j + 1]))
        X = mp.inverse(V)
        Mmp = W * X
        # --- residual certificate (all in mp arithmetic at dps digits) ---
        R1 = V * X - mp.eye(N)
        R2 = W * X - Mmp
        def infnorm(A):
            return max(mp.fsum(abs(A[i, j]) for j in range(A.cols)) for i in range(A.rows))
        r1 = infnorm(R1); r2 = infnorm(R2)
        nX = infnorm(X); nW = infnorm(W); nMmp = infnorm(Mmp)
        # ||V^-1 - X|| <= ||X|| r1/(1-r1); ||M-Mmp|| <= ||W|| ||V^-1-X|| + r2
        assert r1 < mp.mpf("1e-50"), f"residual r1 too large: {r1}"
        dVinv = nX * r1 / (1 - r1)
        nVinv_cert = nX + dVinv
        dM = nW * dVinv + r2
        lam_cert = nMmp + dM
        # --- crude analytic bound on ||W||_inf ---
        lam_max = lam[N - 1]
        G = mp.gamma(lam_max + 1) / mp.gamma(lam_max + 1 - mu_)  # Gamma ratio, increasing in lam
        base = (2 * lam_max + 1) / mp.mpf(DELTA)
        Wbound = mp.mpf(0)
        for j in range(N):
            # |D^mu L_j(t)| <= (j+1) * ((2 lam_max+1)/delta)^j * G ; t^(lam-mu)<=1
            # for surviving terms (lam_k >= mu, verified below); vanishing terms are 0.
            Wbound += mp.sqrt(1 + 2 * lam[j]) * (j + 1) * base ** j * G
        lam_crude = Wbound * nVinv_cert
        # surviving exponents all >= mu ?
        m = int(mp.ceil(mu_))
        surv_min = min([lk for lk in lam if not (lk == int(lk) and lk < m)] or [mp.mpf(0)])
        # --- float64 matrix for the error measurements ---
        Mf = np.array([[float(Mmp[i, j]) for j in range(N)] for i in range(N)])
        tf = np.array([float(x) for x in t])
        lam_f = np.array([float(x) for x in lam])
        out = dict(N=N, mu=float(mu), lam_max=float(lam_max),
                   lam_cert=float(lam_cert), lam_float=float(infnorm(mp.matrix(Mf.tolist()))),
                   nVinv_cert=float(nVinv_cert), nW=float(nW), nMmp=float(nMmp),
                   r1=float(r1), r2=float(r2),
                   log10_lam_crude=float(mp.log10(lam_crude)),
                   lam_crude=float(lam_crude), Wbound=float(Wbound),
                   surv_min=float(surv_min), t_min=float(tf[0]), t_max=float(tf[-1]),
                   min_spacing=float(min(lam[i+1] - lam[i] for i in range(len(lam) - 1))))
        # exactness on Lambda_N: M @ t^lam_j vs D^mu t^lam_j (float64, formula (1))
        ex = 0.0
        for j in range(N):
            g = lam_f[j]
            v = tf ** g if g != 0 else np.ones(N)
            if g == int(g) and g < m:
                dv = np.zeros(N)
            else:
                from scipy.special import gamma as _g
                dv = _g(g + 1) / _g(g + 1 - mu) * tf ** (g - mu)
            ex = max(ex, float(np.abs(Mf @ v - dv).max()))
        out["exactness_maxerr"] = ex
        # operator error on E_mu(-t^mu): D^mu u = -u
        u = fracpinn.ml(tf, mu)
        err = Mf @ u + u
        out["operr_all"] = float(np.abs(err).max())
        out["operr_tge01"] = float(np.abs(err[tf >= 0.1]).max())
        # tail bound for E_N(E_mu): truncation to exponents <= lam_max
        # K = first k with mu*k > lam_max ; tail_u = sum_{k>=K} 1/Gamma(mu k+1),
        # tail_D = sum_{k>=K-1} 1/Gamma(mu k+1)  (D^mu shifts the series by one)
        K = int(mp.floor(lam_max / mu_)) + 1
        out["K_trunc"] = K
        tail_u = mp.nsum(lambda k: 1 / mp.gamma(mu_ * k + 1), [K, mp.inf])
        tail_D = mp.nsum(lambda k: 1 / mp.gamma(mu_ * k + 1), [max(K - 1, 0), mp.inf])
        out["tail_u"] = float(tail_u); out["tail_D"] = float(tail_D)
        out["EN_bound"] = float(max(tail_u, tail_D))
        out["prod_bound"] = float(lam_cert * max(tail_u, tail_D))
        return out, Mf, tf, lam_f, X, V, W

def lebesgue_grid(mu, lam_float, X, dps=50, npts=300):
    """Numerically computed Lebesgue constant of interpolation in Lambda_N at
    the zeros of L_N: max_t sum_i |ell_i(t)| on a grid (diagnostic, not a proof)."""
    with mp.workdps(dps):
        mu_ = mp.mpf(mu)
        lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g)
               for g in lam_float]
        N = len(lam) - 1
        t = MLg.zeros_of_LN(lam, N)
        # log-spaced + uniform grid
        pts = sorted(set([mp.mpf(10) ** (-mp.mpf(6) * (1 - mp.mpf(i) / 150)) for i in range(151)]
                         + [mp.mpf(i) / 150 for i in range(1, 151)]))
        # precompute basis values sqrt(1+2 lam_j) L_j(s) for all grid points
        coeffs = [MLg.coeffs(lam, j) for j in range(N)]
        leb = mp.mpf(0)
        for s in pts:
            basis = [mp.sqrt(1 + 2 * lam[j]) * MLg.L_eval(lam[:j + 1], coeffs[j], s)
                     for j in range(N)]
            # ell_i(s) = sum_j X[j,i] * basis_j(s)
            tot = mp.mpf(0)
            for i in range(N):
                tot += abs(mp.fsum(X[j, i] * basis[j] for j in range(N)))
            leb = max(leb, tot)
        return float(leb)

def save_json(results, published):
    with open(os.path.join(WORK, "lambda_N.json"), "w") as f:
        json.dump({"mus": MUS, "Ns": NS, "dps": DPS, "delta": DELTA,
                   "published_Lambda24": {str(k): v for k, v in published.items()},
                   "results": results}, f, indent=1)

def main():
    t_start = time.time()
    check_caputo_power()
    check_gamma_facts()
    check_ml_identity()
    published = {0.3: 2.3e6, 0.5: 9.7e3, 0.7: 1.7e6, 1 / math.sqrt(2): 3.2e6, 1.5: 3.1e7}
    # --- resume from partial results, if any ---
    results = []
    done = set()
    p = os.path.join(WORK, "lambda_N.json")
    if os.path.exists(p):
        try:
            old = json.load(open(p))
            results = old["results"]; done = {(r["mu"], r["N"]) for r in results}
            log(f"resuming: {len(results)} (mu,N) already done")
        except Exception as e:
            log(f"could not resume ({e}); starting fresh")
    # --- reproduce published Lambda_24 with the ORIGINAL ml_matrix ---
    log("== reproduce published Lambda_24 with original ml_matrix (dps=150) ==")
    for mu in MUS:
        t0 = time.time()
        M, t, _ = MLg.ml_matrix(mu, F.exponent_set(mu, 25))
        lam24 = float(np.abs(M).sum(1).max())
        log(f"  mu={mu:.6g}: reproduced Lambda_24={lam24:.6g} published={published[mu]:.6g} "
            f"ratio={lam24 / published[mu]:.3f} build={time.time()-t0:.1f}s")
    # --- sweep ---
    log("== sweep Lambda_N ==")
    for mu in MUS:
        for N in NS:
            if (mu, N) in done:
                log(f"  mu={mu:.6g} N={N:2d} (already done, skipped)")
                continue
            t0 = time.time()
            lam = F.exponent_set(mu, N + 1)
            try:
                out, Mf, tf, lam_f, X, V, W = build_all(mu, lam)
            except Exception as e:
                log(f"  mu={mu:.6g} N={N:2d} FAILED: {type(e).__name__}: {e}")
                results.append({"mu": mu, "N": N, "failed": f"{type(e).__name__}: {e}",
                                "exponents": lam})
                save_json(results, published)
                continue
            out["exponents"] = lam
            if N <= 24:
                out["lebesgue_grid"] = lebesgue_grid(mu, lam, X)
            else:
                out["lebesgue_grid"] = None
            results.append(out)
            save_json(results, published)
            log(f"  mu={mu:.6g} N={N:2d} lam_max={out['lam_max']:.4f} "
                f"Lambda={out['lam_cert']:.6g} (float {out['lam_float']:.6g}) "
                f"Leb_grid={out['lebesgue_grid']} ||V^-1||={out['nVinv_cert']:.12g} "
                f"operr={out['operr_all']:.3g} exact={out['exactness_maxerr']:.3g} "
                f"log10_crude={out['log10_lam_crude']:.1f} ENbnd={out['EN_bound']:.3g} "
                f"prod={out['prod_bound']:.3g} ({time.time()-t0:.1f}s)")
    log(f"total {time.time()-t_start:.1f}s; wrote lambda_N.json")

if __name__ == "__main__":
    main()
