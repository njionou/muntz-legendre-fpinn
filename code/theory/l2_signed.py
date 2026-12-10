"""Worker 1 — THEORY. SIGNED one-sided L^2 Jackson distances for
u = E_mu(-t^mu) = sum_k (-1)^k t^{mu k} / Gamma(mu k + 1).

The earlier bernstein_EN.py computed TRIANGLE-INEQUALITY upper bounds
dist_2(u, Lambda_N) <= sum_k |a_k| dist_2(t^{mu k}, Lambda_N), which are
valid but very loose: the alternating signs (-1)^k cause massive
cancellation in the Fourier coefficients. The correct computation is
    dist_2(u, span{t^{lam_0..lam_{N-1}}})^2
        = sum_{n>=N} (1+2 lam_n) |<u, L_n>|^2,
    <u, L_n> = sum_k (-1)^k a_k M_n(mu k),
    M_n(lam) = prod_{j<n}(lam-lam_j) / prod_{j<=n}(lam+lam_j+1),
with M_n evaluated iteratively in the log domain (sign tracked).
Same for D^mu Lambda_N with exponents nu_j = lam_j - mu.

Consistency check (must hold, and is printed): dist_2(u, Lambda_N) <=
||u - v_interp||_inf and dist_2(u, D^mu Lambda_N) <= ||D^mu(u - v_interp)||_inf
with v_interp from EN_estimate.json.

Reads lambda_N.json, EN_estimate.json, bernstein_EN.json (triangle bounds,
for comparison). Writes l2_signed.json and updates bernstein_EN.json with
the signed values.
"""
import json, math, os
import mpmath as mp
import sys
sys.path.insert(0, os.path.expanduser(
    "~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"))
import fracpinn2 as F

WORK = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(WORK, "lambda_N.json")))
res = [r for r in D["results"] if "failed" not in r]
EN = {(e["mu"], e["N"]): e for e in json.load(open(os.path.join(WORK, "EN_estimate.json")))}
TRI = {(e["mu"], e["N"]): e for e in json.load(open(os.path.join(WORK, "bernstein_EN.json")))}


def kept_sequence(mu, count):
    """Kept exponents (same spacing rule as fracpinn2.exponent_set)."""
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


def signed_dist2(mu, exps, N, n_tail=800):
    """dist_2(u, span of first N exponents of exps), u = E_mu(-t^mu),
    via the signed moment-formula Fourier coefficients."""
    S = [0.0] * n_tail
    kmax = 0
    for k in range(0, 600):
        ak = 1.0 / float(mp.gamma(mu * k + 1))
        if ak < 1e-50 and k > 10:
            # tail bound: omitted |S[n]| <= sum_{k>kmax} a_k/(mu k+1) <~ 1e-52,
            # hence dist error <~ 2e-50, far below every reported value.
            break
        kmax = k
        lk = mu * k
        sgn = -1.0 if (k % 2) else 1.0
        lm = -math.log(lk + exps[0] + 1.0)  # log|M_0|, M_0 = 1/(lk+1)
        ms = 1.0
        for n in range(0, N + n_tail):
            if n >= N:
                if lm > -745:
                    S[n - N] += sgn * ak * ms * math.exp(lm)
            if n == N + n_tail - 1:
                break
            d = lk - exps[n]
            if abs(d) < 1e-12:
                break  # M_{n+1} = 0 and all later M's vanish
            if d < 0:
                ms = -ms
            lm += math.log(abs(d)) - math.log(lk + exps[n + 1] + 1.0)
    tot = 0.0
    for i, s in enumerate(S):
        n = N + i
        tot += (1.0 + 2.0 * exps[n]) * s * s
    return math.sqrt(tot), kmax


out = []
for r in res:
    mu = float(r["mu"]); N = int(r["N"])
    exps = kept_sequence(mu, N + 802)
    assert exps[:N + 1] == r["exponents"], "kept_sequence mismatch"
    nu = [g - mu for g in exps if g >= mu - 1e-12]
    Np = sum(1 for g in r["exponents"][:N] if g >= mu - 1e-12)
    d2_lam, k1 = signed_dist2(mu, exps, N)
    d2_nu, k2 = signed_dist2(mu, nu, Np)
    e = EN.get((mu, N))
    tri = TRI[(mu, N)]
    rec = dict(mu=mu, N=N, lam_cert=float(r["lam_cert"]),
               L2_signed_u=d2_lam, L2_signed_Dmu=d2_nu,
               L2_triangle_u=tri["L2_dist_u_LambdaN"],
               L2_triangle_Dmu=tri["L2_dist_u_DmuLambdaN"],
               prod_L2_signed=max(d2_lam, d2_nu) * float(r["lam_cert"]),
               kmax=max(k1, k2), Np=Np)
    if e is not None:
        rec["EN_interp_u"] = e["err_u"]
        rec["EN_interp_D"] = e["err_D"]
        rec["check_u"] = d2_lam <= e["err_u"] * 1.0000001
        rec["check_D"] = d2_nu <= e["err_D"] * 1.0000001
    out.append(rec)
    print(f"  mu={mu:.6g} N={N:2d} L2sig_u={d2_lam:.3e} L2sig_D={d2_nu:.3e} "
          f"prod={rec['prod_L2_signed']:.3e} tri_u={tri['L2_dist_u_LambdaN']:.2e} "
          f"tri_D={tri['L2_dist_u_DmuLambdaN']:.2e}"
          + (f" chk_u={rec.get('check_u')} chk_D={rec.get('check_D')}" if e else ""), flush=True)

json.dump(out, open(os.path.join(WORK, "l2_signed.json"), "w"), indent=1)
# merge the signed values into bernstein_EN.json
B = json.load(open(os.path.join(WORK, "bernstein_EN.json")))
for b in B:
    m = {(o["mu"], o["N"]): o for o in out}[(b["mu"], b["N"])]
    b["L2_signed_u"] = m["L2_signed_u"]
    b["L2_signed_Dmu"] = m["L2_signed_Dmu"]
    b["prod_L2_signed"] = m["prod_L2_signed"]
json.dump(B, open(os.path.join(WORK, "bernstein_EN.json"), "w"), indent=1)
print("wrote l2_signed.json; updated bernstein_EN.json")
