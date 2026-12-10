"""Reproduce published Lambda_24 (tab_operator.tex) from the ORIGINAL code.
Paper: mu=0.3: 2.3e6, 0.5: 9.7e3, 0.7: 1.7e6, 1/sqrt2: 3.2e6, 1.5: 3.1e7.
Also operator error on E_mu(-t^mu) (paper: t>=0.1 errors; all-node max <=1.4e-10 for mu<1)."""
import sys, time, json
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg, fracpinn

published = {0.3: 2.3e6, 0.5: 9.7e3, 0.7: 1.7e6, 1/np.sqrt(2): 3.2e6, 1.5: 3.1e7}
out = {}
for mu in [0.3, 0.5, 0.7, 1/np.sqrt(2), 1.5]:
    t0=time.time()
    E = F.exponent_set(mu, 25)
    M, t, _ = MLg.ml_matrix(mu, E)
    u = fracpinn.ml(t, mu)
    err = np.abs(M @ u + u)
    sv = np.linalg.svd(M, compute_uv=False)
    lam = float(np.abs(M).sum(1).max())
    out[str(mu)] = dict(exponents=E, Lambda=float(lam), Lambda_published=published[mu],
        ratio=float(lam/published[mu]), op_err_all=float(err.max()),
        op_err_tge0p1=float(err[t>=0.1].max()), sv_min=float(sv[-1]), sv_max=float(sv[0]),
        t_min=float(t.min()), t_max=float(t.max()), seconds=time.time()-t0)
    print("mu=%.6g Lambda=%.4e published=%.2e ratio=%.3f op_err_all=%.2e op_err_t>=0.1=%.2e (%.0fs)"
          % (mu, lam, published[mu], lam/published[mu], err.max(), err[t>=0.1].max(), time.time()-t0), flush=True)
json.dump(out, open("reproduce_lambda.json","w"), indent=2)
print("saved reproduce_lambda.json")
