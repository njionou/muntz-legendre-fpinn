"""Review v2, item 2 follow-up (10/12/2026).

The crude bound (Thm 4.12) uses delta = minimal spacing of the SPANNING
exponents lambda_0..lambda_{N-1}. lambda_N.json stores N+1 exponents
(lambda_0..lambda_N; lambda_N defines L_N and its zeros), and its
min_spacing is taken over all N+1 -- for mu=1/sqrt(2) that includes the
gap 0.0503 between lambda_23=7*mu and lambda_24=5. The spanning set
lambda_0..lambda_23 has minimal spacing 0.1213. This script recomputes
the crude bound at N=24 with delta = min spacing of the first N
exponents. Only mu=1/sqrt(2) changes: 10^56.1 -> 10^47.3; the other four
values reproduce exactly (46.0/41.3/50.6/42.8), validating the formula.
Writes crude_bound_first24.json.
"""
import json, os
import mpmath as mp

WORK = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(WORK, "lambda_N.json")))

def crude(mu, exponents, delta):
    with mp.workdps(50):
        mu_ = mp.mpf(mu)
        lam = [mp.mpf(g) for g in exponents]
        N = len(lam) - 1
        lam_max = lam[N - 1]
        G = mp.gamma(lam_max + 1) / mp.gamma(lam_max + 1 - mu_)
        base = (2 * lam_max + 1) / mp.mpf(delta)
        Wb = mp.mpf(0)
        for j in range(N):
            Wb += mp.sqrt(1 + 2 * lam[j]) * (j + 1) * base ** j * G
        return Wb

out = []
for r in D["results"]:
    if r["N"] != 24:
        continue
    ex = r["exponents"]
    delta = min(ex[j + 1] - ex[j] for j in range(23))  # lambda_0..lambda_23
    nV = mp.mpf(r["nVinv_cert"])
    with mp.workdps(50):
        bound = crude(r["mu"], ex, delta) * nV
        out.append({"mu": r["mu"], "N": 24, "delta_first24": delta,
                    "log10_crude": float(mp.log10(bound))})
        print("mu=%.4f delta=%.4f log10 crude=%.1f" % (r["mu"], delta, float(mp.log10(bound))))
json.dump(out, open(os.path.join(WORK, "crude_bound_first24.json"), "w"), indent=1)
print("wrote crude_bound_first24.json")
