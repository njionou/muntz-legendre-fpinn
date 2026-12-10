"""Worker 1 — THEORY. Numerical upper bound on E_N(E_mu) via the interpolant.

For each (mu, N): let v in Lambda_N be the interpolant of u = E_mu(-t^mu)
at the zeros of L_N (monomial Vandermonde solve in 80-digit arithmetic).
Then E_N(u) <= max(||u - v||_inf, ||D^mu(u - v)||_inf), evaluated on a
fine grid (600 points, log-spaced near 0 + uniform). D^mu u = -u is used
for the exact derivative (verified independently in verify_lambda.py).
This is a *numerical* upper bound (grid max), not a proved bound; it
quantifies how loose the truncation tail bound in lambda_N.json is.

Run: python estimate_EN.py  (~10-15 min)
Output: EN_estimate.json
"""
import sys, os, json, time, math
sys.path.insert(0, os.path.expanduser(
    "~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"))
import numpy as np
import mpmath as mp
import muntzleg as MLg
import fracpinn2 as F

WORK = os.path.dirname(os.path.abspath(__file__))
LOG = open(os.path.join(WORK, "estimate_EN.log"), "w", buffering=1)
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n")

MUS = [0.3, 0.5, 0.7, 1 / math.sqrt(2), 1.5]
NS = [8, 12, 16, 24, 32]
DPS = 80

def E_ml(s, mu):
    tot = mp.mpf(0)
    for k in range(400):
        term = (-1) ** k * s ** (mu * k) / mp.gamma(mu * k + 1)
        tot += term
        if abs(term) < mp.mpf("1e-70") and k > 10:
            break
    return tot

def one(mu, N):
    with mp.workdps(DPS):
        mu_ = mp.mpf(mu)
        m = int(mp.ceil(mu_))
        lam_f = F.exponent_set(mu, N + 1)
        lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g) for g in lam_f]
        t = MLg.zeros_of_LN(lam, N)
        assert len(t) == N
        u_nodes = [E_ml(ti, mu_) for ti in t]
        Vm = mp.matrix(N, N)
        for i in range(N):
            for j in range(N):
                Vm[i, j] = t[i] ** lam[j] if lam[j] != 0 else mp.mpf(1)
        b = mp.lu_solve(Vm, mp.matrix(u_nodes))
        # residual of the solve (certificate for the interpolant coefficients)
        res = max(abs(mp.fsum(Vm[i, j] * b[j] for j in range(N)) - u_nodes[i])
                  for i in range(N))
        # grid
        pts = sorted(set([mp.mpf(10) ** (-mp.mpf(6) * (1 - mp.mpf(i) / 300)) for i in range(301)]
                         + [mp.mpf(i) / 300 for i in range(1, 301)]))
        # D^mu coefficients of the monomials
        dc = []
        for g in lam:
            if g == int(g) and g < m:
                dc.append(mp.mpf(0))
            else:
                dc.append(mp.gamma(g + 1) / mp.gamma(g + 1 - mu_))
        err_u = mp.mpf(0); err_d = mp.mpf(0); arg_u = None; arg_d = None
        for s in pts:
            v = mp.fsum(b[j] * (s ** lam[j] if lam[j] != 0 else mp.mpf(1))
                        for j in range(N))
            dv = mp.fsum(b[j] * dc[j] * (s ** (lam[j] - mu_) if lam[j] - mu_ != 0 else mp.mpf(1))
                         for j in range(N))
            u = E_ml(s, mu_)
            e1 = abs(u - v); e2 = abs(-u - dv)
            if e1 > err_u: err_u, arg_u = e1, s
            if e2 > err_d: err_d, arg_d = e2, s
        return dict(mu=mu, N=N, EN_interp=float(max(err_u, err_d)),
                    err_u=float(err_u), err_D=float(err_d),
                    arg_u=float(arg_u), arg_D=float(arg_d),
                    solve_residual=float(res), grid_n=len(pts))

def main():
    t0 = time.time()
    out = []
    p = os.path.join(WORK, "EN_estimate.json")
    done = set()
    if os.path.exists(p):
        try:
            out = json.load(open(p)); done = {(r["mu"], r["N"]) for r in out}
            log(f"resuming: {len(out)} done")
        except Exception as e:
            log(f"could not resume ({e})")
    for mu in MUS:
        for N in NS:
            if (mu, N) in done:
                continue
            t1 = time.time()
            try:
                r = one(mu, N)
            except Exception as e:
                log(f"  mu={mu:.6g} N={N} FAILED: {type(e).__name__}: {e}")
                out.append({"mu": mu, "N": N, "failed": f"{type(e).__name__}: {e}"})
                json.dump(out, open(p, "w"), indent=1)
                continue
            out.append(r)
            json.dump(out, open(p, "w"), indent=1)
            log(f"  mu={mu:.6g} N={N:2d} E_N(interp)={r['EN_interp']:.3e} "
                f"(u {r['err_u']:.3e} @ {r['arg_u']:.3g}, D {r['err_D']:.3e} @ {r['arg_D']:.3g}) "
                f"solve_res={r['solve_residual']:.2e} ({time.time()-t1:.1f}s)")
    log(f"total {time.time()-t0:.1f}s; wrote EN_estimate.json")

if __name__ == "__main__":
    main()
