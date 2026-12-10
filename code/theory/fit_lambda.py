"""Worker 1 — THEORY. Growth-law fits for Lambda_N and related diagnostics.

Reads work/theory/lambda_N.json (produced by verify_lambda.py) and fits
candidate growth laws by least squares; writes fit_lambda.json.
"""
import json, math, os
import numpy as np

WORK = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(WORK, "lambda_N.json")))
res = [r for r in D["results"] if "failed" not in r]

def fit(x, y):
    """Least squares y ~ a + b x; returns (a, b, R^2, max abs residual)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"a": float(coef[0]), "b": float(coef[1]),
            "R2": 1 - ss_res / ss_tot, "maxres": float(np.abs(y - pred).max())}

out = {"fits": {}, "checks": {}}
for mu in D["mus"]:
    mu_f = float(mu)
    rows = [r for r in res if r["mu"] == mu]
    rows.sort(key=lambda r: r["N"])
    N = np.array([r["N"] for r in rows], float)
    lam = np.array([r["lam_cert"] for r in rows], float)
    lmax = np.array([r["lam_max"] for r in rows], float)
    operr = np.array([r["operr_all"] for r in rows], float)
    loglam = np.log(lam)
    cands = {
        "logLam_vs_logN": (np.log(N), loglam),
        "logLam_vs_sqrtN": (np.sqrt(N), loglam),
        "logLam_vs_N": (N, loglam),
        "logLam_vs_lamMax": (lmax, loglam),
        "logLam_vs_sqrtLamMax": (np.sqrt(lmax), loglam),
        "logLam_vs_lamMax2": (lmax ** 2, loglam),
        "logOperr_vs_sqrtN": (np.sqrt(N), np.log(operr)),
        "logOperr_vs_N": (N, np.log(operr)),
        "lamMax_vs_sqrtN": (np.sqrt(N), lmax),
    }
    out["fits"][str(mu)] = {}
    for name, (x, y) in cands.items():
        for tag, m in (("N>=8", N >= 8), ("all", N >= 0)):
            out["fits"][str(mu)][f"{name}[{tag}]"] = fit(x[m], y[m])
    # per-N diagnostics: consecutive pure powers, dropped exponents
    d_consec, dropped = {}, {}
    for r in rows:
        kept = set(r["exponents"])
        d = -1
        while any(abs((d + 1) * mu_f - g) < 1e-9 for g in kept):
            d += 1
        d_consec[str(r["N"])] = d
        cand = sorted({round(i + j * mu_f, 12) for i in range(80)
                       for j in range(int(80 / mu_f) + 3)})
        drop_r = [c for c in cand if c <= r["lam_max"] + 1e-9
                  and not any(abs(c - g) < 1e-9 for g in kept)]
        dropped[str(r["N"])] = [
            [round(c, 6), round(min(kept, key=lambda g: abs(g - c)), 6),
             round(abs(c - min(kept, key=lambda g: abs(g - c))), 6)]
            for c in drop_r]
    out["checks"][str(mu)] = {
        "min_lamMax_minus_sqrtMuN_minus1": float(np.min(lmax - (np.sqrt(mu_f * N) - 1))),
        "min_lamMax_minus_sqrtMin1MuN_minus1": float(np.min(lmax - (np.sqrt(min(1.0, mu_f) * N) - 1))),
        "min_spacing": float(min(r["min_spacing"] for r in rows)),
        "min_surv_minus_mu": float(min(r["surv_min"] - mu_f for r in rows)),
        "max_nVinv_minus_1": float(max(r["nVinv_cert"] - 1 for r in rows)),
        "min_nVinv": float(min(r["nVinv_cert"] for r in rows)),
        "max_r1": float(max(r["r1"] for r in rows)),
        "max_r2": float(max(r["r2"] for r in rows)),
        "max_exactness": float(max(r["exactness_maxerr"] for r in rows)),
        "d_consec_pure_powers": d_consec,
        "dropped": dropped,
        "lamMax_over_sqrtN": [float(l / math.sqrt(n)) for l, n in zip(lmax, N)],
    }

json.dump(out, open(os.path.join(WORK, "fit_lambda.json"), "w"), indent=1)
for mu in D["mus"]:
    print(f"=== mu={mu} ===")
    for name, f in out["fits"][str(mu)].items():
        if "[N>=8]" in name:
            print(f"  {name:32s} slope={f['b']:9.4f} intercept={f['a']:9.4f} R2={f['R2']:.5f} maxres={f['maxres']:.3f}")
    c = out["checks"][str(mu)]
    print(f"  checks: min(lamMax-(sqrt(min(1,mu) N)-1))={c['min_lamMax_minus_sqrtMin1MuN_minus1']:.3f} "
          f"min_spacing={c['min_spacing']:.4f} min(surv-mu)={c['min_surv_minus_mu']:.2e} "
          f"max(||V^-1||-1)={c['max_nVinv_minus_1']:.3e} max_r1={c['max_r1']:.2e} "
          f"max_exactness={c['max_exactness']:.2e}")
    print(f"  d_consec (pure powers t^(j mu), j=0..d kept): {c['d_consec_pure_powers']}")
    print(f"  dropped exponents [value, nearest kept, gap]: {c['dropped']}")
    print(f"  lamMax/sqrt(N): {[round(v, 3) for v in c['lamMax_over_sqrtN']]}")
print("wrote fit_lambda.json")
