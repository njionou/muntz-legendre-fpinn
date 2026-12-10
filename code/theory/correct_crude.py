"""Worker 1 — THEORY. Correction to the crude analytic Lambda_N bound.

verify_lambda.py used delta=0.1 (the spacing-rule parameter) in the
coefficient estimate |c_{j,k}| <= ((2 lam_max+1)/delta)^j. That is valid
only if all kept exponents are >= delta apart. For mu=1/sqrt(2) the kept
set contains 7*mu=4.949747 AND the integer 5 (gap 0.050253), because the
rule keeps all integers unconditionally (fracpinn2.exponent_set). The
correct delta is therefore the ACTUAL minimum spacing of the kept set,
stored as min_spacing in lambda_N.json. This script recomputes the crude
bound with delta = min_spacing (and also with delta=0.1 for comparison),
using the stored exponents, lam_max and certified ||V^-1||.

Writes crude_bound_corrected.json ; also prints a compact table.
"""
import json, math, os
import mpmath as mp

WORK = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(WORK, "lambda_N.json")))
res = [r for r in D["results"] if "failed" not in r]

def crude(mu, exponents, delta):
    """log10 of the crude bound Lambda_N <= ||W||_inf * ||V^-1||_cert,
    ||W||_inf <= sum_j sqrt(1+2 lam_j)(j+1)((2 lam_max+1)/delta)^j G,
    G = Gamma(lam_max+1)/Gamma(lam_max+1-mu). All in mpmath (50 dps)."""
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
for r in res:
    mu = float(r["mu"]); N = int(r["N"])
    with mp.workdps(50):
        nVinv = mp.mpf(r["nVinv_cert"])
        for tag, delta in (("delta_actual", float(r["min_spacing"])),
                           ("delta_0.1", 0.1)):
            Wb = crude(mu, r["exponents"], delta)
            bound = Wb * nVinv
            out.append({"mu": mu, "N": N, "tag": tag, "delta": delta,
                        "log10_crude": float(mp.log10(bound)),
                        "crude": float(bound)})
    print(f"  mu={mu:.6g} N={N:2d} min_spacing={r['min_spacing']:.4f} "
          f"log10 crude (delta actual)={out[-2]['log10_crude']:.1f} "
          f"(delta 0.1: {out[-1]['log10_crude']:.1f}) Lambda={r['lam_cert']:.4g}",
          flush=True)

json.dump(out, open(os.path.join(WORK, "crude_bound_corrected.json"), "w"), indent=1)
print("wrote crude_bound_corrected.json")
