"""Worker 1 — THEORY. Final analysis: assemble every number used in
THEORY_REPORT.md from the computed JSONs (lambda_N.json, EN_estimate.json,
bernstein_EN.json, l2_signed.json, crude_bound_corrected.json,
fit_lambda.json). Prints tables + fits; saves analysis_summary.json.
No new heavy computation.
"""
import json, math, os
import numpy as np

WORK = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(os.path.join(WORK, "lambda_N.json")))["results"]
EN = {(e["mu"], e["N"]): e for e in json.load(open(os.path.join(WORK, "EN_estimate.json")))}
B = {(e["mu"], e["N"]): e for e in json.load(open(os.path.join(WORK, "bernstein_EN.json")))}
S = {(e["mu"], e["N"]): e for e in json.load(open(os.path.join(WORK, "l2_signed.json")))}
CR = json.load(open(os.path.join(WORK, "crude_bound_corrected.json")))
FIT = json.load(open(os.path.join(WORK, "fit_lambda.json")))["fits"]
MUS = sorted({r["mu"] for r in L})
NS = sorted({r["N"] for r in L})
EPS = 2.220446049250313e-16

pub = {0.3: 2.3e6, 0.5: 9.7e3, 0.7: 1.7e6, 0.7071067811865475: 3.2e6, 1.5: 3.1e7}
print("== reproduction of published Lambda_24 ==")
for mu in MUS:
    r = [x for x in L if x["mu"] == mu and x["N"] == 24][0]
    print(f"  mu={mu:.6g}: reproduced {r['lam_cert']:.6e}  published {pub[mu]:.2e}  "
          f"ratio {r['lam_cert']/pub[mu]:.4f}")

print("\n== Lambda_N table (certified) ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        r = [x for x in L if x["mu"] == mu and x["N"] == N][0]
        row += f"N{N}={r['lam_cert']:.2e} "
    print(row)

print("\n== operator error on E_mu(-t^mu) (float64 matrix, all nodes) ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        r = [x for x in L if x["mu"] == mu and x["N"] == N][0]
        row += f"N{N}={r['operr_all']:.1e} "
    print(row)

print("\n== op_err / (Lambda_N * eps) ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        r = [x for x in L if x["mu"] == mu and x["N"] == N][0]
        row += f"N{N}={r['operr_all']/(r['lam_cert']*EPS):.2f} "
    print(row)

print("\n== lam_max ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        r = [x for x in L if x["mu"] == mu and x["N"] == N][0]
        row += f"N{N}={r['lam_max']:.3f} "
    print(row)

print("\n== fits of log10 Lambda_N (N>=8, from fit_lambda.py) ==")
for mu in MUS:
    f = FIT[str(mu)]
    s = f["logLam_vs_sqrtN[N>=8]"]; p = f["logLam_vs_logN[N>=8]"]
    print(f"  mu={mu:.6g}: log10 Lam = {s['a']:.3f} + {s['b']:.3f} sqrt(N) "
          f"(R2={s['R2']:.5f}, maxres={s['maxres']:.3f}) | "
          f"power law: Lam ~ {10**p['a']:.3g} N^{p['b']:.3f} "
          f"(R2={p['R2']:.5f}, maxres={p['maxres']:.3f})")

def linfit(xs, ys):
    A = np.vstack([np.ones(len(xs)), xs]).T
    c, *_ = np.linalg.lstsq(A, np.array(ys), rcond=None)
    pred = A @ c
    ss = 1 - float(np.sum((np.array(ys) - pred) ** 2)) / float(np.sum((np.array(ys) - np.mean(ys)) ** 2))
    return c[0], c[1], ss, float(np.max(np.abs(np.array(ys) - pred)))

print("\n== fits of log10 L2-signed distances vs N (N>=8) ==")
for mu in MUS:
    for key in ("L2_signed_u", "L2_signed_Dmu"):
        xs, ys = [], []
        for N in NS:
            if N >= 8 and (mu, N) in S:
                xs.append(N); ys.append(math.log10(S[(mu, N)][key]))
        a, b, r2, mr = linfit(xs, ys)
        print(f"  mu={mu:.6g} {key}: log10 = {a:.2f} {b:+.3f} N (R2={r2:.5f}, maxres={mr:.3f})"
              f"  => x10^{b:.2f} per +1 N, x{10**(4*b):.2g} per +4 N")

print("\n== (1+Lambda_N) * E_N(interp) [sup, joint, numerical] ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in (8, 12, 16, 24, 32):
        if (mu, N) in EN:
            lam = [x for x in L if x["mu"] == mu and x["N"] == N][0]["lam_cert"]
            row += f"N{N}={(1+lam)*EN[(mu, N)]['EN_interp']:.1e} "
    print(row)

print("\n== (1+Lambda_N) * L2-signed (proved, one-sided L2) ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        row += f"N{N}={S[(mu, N)]['prod_L2_signed']:.1e} "
    print(row)

print("\n== Bernstein u-bound and (1+Lambda)*Bernstein ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in NS:
        b = B[(mu, N)]
        row += f"N{N}: d={b['d_consec']} B={b['bernstein_u_bound']:.1e} prod={(1+b['Lambda'])*b['bernstein_u_bound']:.1e} | "
    print(row)

print("\n== crude analytic bound (corrected delta) vs certified Lambda_N ==")
# crude_bound_corrected.json: list of dicts, possibly duplicated (delta=actual / delta=0.1)
seen = {}
for r in CR:
    if r.get("tag") == "delta_actual":
        seen[(r["mu"], r["N"])] = r
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in (24, 40):
        r = seen.get((mu, N))
        lam = [x for x in L if x["mu"] == mu and x["N"] == N][0]["lam_cert"]
        row += f"N{N}: crude 10^{r['log10_crude']:.1f} vs certified {lam:.2e} (gap 10^{r['log10_crude']-math.log10(lam):.1f}) "
    print(row)

print("\n== truncation tail bound EN_bound and (1+Lambda)*EN_bound ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in (12, 24, 32, 40):
        r = [x for x in L if x["mu"] == mu and x["N"] == N][0]
        row += f"N{N}: ENb={r['EN_bound']:.1e} prod={(1+r['lam_cert'])*r['EN_bound']:.1e} "
    print(row)

print("\n== E_N(interp) split u / D ==")
for mu in MUS:
    row = "  mu=%.6g: " % mu
    for N in (8, 12, 16, 24, 32):
        if (mu, N) in EN:
            e = EN[(mu, N)]
            row += f"N{N}: u={e['err_u']:.1e} D={e['err_D']:.1e} | "
    print(row)

print("\n== ||V^-1||_inf, residuals, exactness (worst over all 45) ==")
print("  max ||V^-1||-1 =", max(r["nVinv_cert"] - 1 for r in L))
print("  max r1 =", max(r["r1"] for r in L), " max r2 =", max(r["r2"] for r in L))
print("  max exactness err =", max(r["exactness_maxerr"] for r in L))
print("  max lebesgue (N<=24) =", max(r["lebesgue_grid"] for r in L if r["lebesgue_grid"] is not None))

summary = {
    "reproduction": {str(mu): [x for x in L if x["mu"] == mu and x["N"] == 24][0]["lam_cert"]
                     for mu in MUS},
    "published": {str(mu): pub[mu] for mu in MUS},
    "crude_corrected": {f"{mu}|{N}": seen[(mu, N)]["log10_crude"] for mu in MUS for N in (24, 40)},
}
json.dump(summary, open(os.path.join(WORK, "analysis_summary.json"), "w"), indent=1, default=str)
print("\nwrote analysis_summary.json")
