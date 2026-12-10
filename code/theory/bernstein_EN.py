"""Worker 1 — THEORY. Bernstein sup-norm rate (u-part) for E_mu and one-sided
L^2 Jackson rates via the Muntz-Legendre moment formula.

Moment formula (Lemma, proved by residues in THEORY_REPORT.md, verified
numerically in verify_lambda.py):
    int_0^1 t^lam L_n(t) dt = prod_{j<n}(lam-lam_j) / prod_{j<=n}(lam+lam_j+1)
hence, for the Muntz space with exponents (lam_j),
    dist_2(t^lam, span{t^lam_0..t^lam_{N-1}})^2
        = sum_{n>=N} (1+2 lam_n) |M_n(lam)|^2,
    M_n(lam) = prod_{j<n}(lam-lam_j)/prod_{j<=n}(lam+lam_j+1),
computed here in the log domain. Applied (i) to Lambda_N itself and
(ii) to D^mu Lambda_N, whose exponents are nu_j = lam_j - mu (lam_j >= mu).

Bernstein bound (u-part only) for u = E_mu(-t^mu) = f(t^mu), f entire:
with d = largest integer such that {0, mu, ..., d*mu} are all kept in
Lambda_N, and M_rho = max_{E_rho} |f| <= exp(3 rho^{1/mu}) (verified
numerically in the checks of verify_lambda.py / below),
    ||u - v||_inf <= 2 M_rho rho^{-d} / (rho - 1)   for some v in Lambda_N.
The D^mu part is NOT covered by this bound (see THEORY_REPORT.md); the
joint sup-norm rate is the numerical interpolant bound of estimate_EN.py.

Reads work/theory/lambda_N.json ; writes bernstein_EN.json .
"""
import json, math, os
import numpy as np
import mpmath as mp
import sys
sys.path.insert(0, os.path.expanduser(
    "~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"))
import fracpinn2 as F

WORK = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(WORK, "lambda_N.json")))
res = [r for r in D["results"] if "failed" not in r]

def log_Mn(lam_val, exps, n):
    """log|M_n(lam)| for the exponent sequence exps (list, 0-indexed)."""
    s = 0.0
    for j in range(n):
        s += math.log(abs(lam_val - exps[j]))
    for j in range(n + 1):
        s -= math.log(lam_val + exps[j] + 1.0)
    return s

def dist2_power(lam_val, exps, N, n_tail=800):
    """dist_2(t^lam, span of first N exponents), via the moment formula.
    exps must contain at least N + n_tail exponents."""
    if any(abs(lam_val - g) < 1e-9 for g in exps[:N]):
        return 0.0
    # log|M_N| then cumulative ratios
    lm = log_Mn(lam_val, exps, N)
    tot = 0.0
    # term n=N: (1+2 lam_N) |M_N|^2 ; then step n -> n+1
    for n in range(N, N + n_tail):
        if n > N:
            if abs(lam_val - exps[n - 1]) < 1e-12:
                break  # lam coincides with a later exponent: M_m = 0 for m > n
            lm += math.log(abs(lam_val - exps[n - 1])) - math.log(lam_val + exps[n] + 1.0)
        t = (1.0 + 2.0 * exps[n]) * math.exp(2.0 * lm)
        tot += t
        if n > N + 50 and t < 1e-32 * max(tot, 1e-300):
            break
    return math.sqrt(tot)

def bernstein_u_bound(mu, d):
    """min over rho>1 of 2 exp(3 rho^{1/mu}) rho^{-d}/(rho-1)."""
    best = (float("inf"), None)
    for rho in np.concatenate([np.linspace(1.01, 10, 900), np.linspace(10.1, 60, 200)]):
        arg = 3.0 * rho ** (1.0 / mu)
        if arg > 600:
            continue
        v = 2.0 * math.exp(arg) * rho ** (-d) / (rho - 1.0)
        if v < best[0]:
            best = (v, float(rho))
    return best

def kept_sequence(mu, count):
    """Kept exponents (same spacing rule as fracpinn2.exponent_set) up to
    `count` entries, generating candidates only up to a sufficient bound."""
    bound = 30.0
    while True:
        cand = sorted({round(i + j * mu, 12) for i in range(int(bound) + 2)
                       for j in range(int(bound / mu) + 3)})
        out = []
        for g in cand:
            if abs(g - round(g)) < 1e-9 or all(abs(g - h) >= 0.1 for h in out):
                out.append(g)
            if len(out) >= count:
                return out
        bound *= 2.0

out = []
for r in res:
    mu = float(r["mu"]); N = int(r["N"]); lam_max = float(r["lam_max"])
    kept = r["exponents"]
    # sanity: local kept-sequence generator must reproduce exponent_set
    assert kept_sequence(mu, N + 1)[:N + 1] == kept, "kept_sequence mismatch"
    # consecutive pure powers
    d = -1
    while any(abs((d + 1) * mu - g) < 1e-9 for g in kept):
        d += 1
    bb, rho_star = bernstein_u_bound(mu, d)
    # long exponent sequences (kept, with spacing rule) for the moment sums
    exps = kept_sequence(mu, N + 802)
    # D^mu Lambda_N exponents nu_j = lam_j - mu (lam_j >= mu), in order
    nu = [g - mu for g in exps if g >= mu - 1e-12]
    Np = sum(1 for g in kept[:N] if g >= mu - 1e-12)
    # one-sided L^2 distances of u = sum_k a_k t^{mu k}
    K = int(math.floor(lam_max / mu)) + 1
    d2_lam = 0.0; d2_nu = 0.0; kmax = 0
    for k in range(K, 400):
        ak = 1.0 / float(mp.gamma(mu * k + 1))
        if ak < 1e-18 and k > K + 5:
            break
        kmax = k
        lk = mu * k
        d2_lam += ak * dist2_power(lk, exps, N)
        d2_nu += ak * dist2_power(lk, nu, Np)
    rec = dict(mu=mu, N=N, lam_max=lam_max, d_consec=d,
               bernstein_u_bound=bb, bernstein_rho_star=rho_star,
               L2_dist_u_LambdaN=d2_lam, L2_dist_u_DmuLambdaN=d2_nu,
               Lambda=float(r["lam_cert"]),
               prod_Bernstein=float(r["lam_cert"]) * bb,
               prod_L2=max(d2_lam, d2_nu) * float(r["lam_cert"]),
               K_trunc=K, kmax=kmax, Np=Np)
    out.append(rec)
    print(f"  mu={mu:.6g} N={N:2d} d={d:2d} Bernstein_u={bb:.3e} (rho*={rho_star:.2f}) "
          f"L2_Lam={d2_lam:.3e} L2_Dmu={d2_nu:.3e} prod_B={rec['prod_Bernstein']:.3e} "
          f"prod_L2={rec['prod_L2']:.3e}", flush=True)

json.dump(out, open(os.path.join(WORK, "bernstein_EN.json"), "w"), indent=1)
print("wrote bernstein_EN.json")
