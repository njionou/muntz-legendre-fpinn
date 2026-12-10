"""Worker 1 — THEORY. Check the mechanism behind ||V^-1||_inf = 1:
row 0 of V^-1 is the Gauss-type quadrature weight vector w (w^T V = e_0^T);
verify w_i > 0, sum w_i = 1, and max_j sum_i |(V^-1)_ji| = 1, for a subset
of (mu, N). Uses the original muntzleg primitives at 80 dps.
Writes check_weights.json.
"""
import json, math, os, sys
import mpmath as mp
sys.path.insert(0, os.path.expanduser(
    "~/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"))
import muntzleg as MLg
import fracpinn2 as F

WORK = os.path.dirname(os.path.abspath(__file__))
out = []
for mu in (0.3, 0.5, 0.7, 1 / math.sqrt(2), 1.5):
    for N in (8, 24):
        with mp.workdps(80):
            lam_f = F.exponent_set(mu, N + 1)
            lam = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g)
                   for g in lam_f]
            t = MLg.zeros_of_LN(lam, N)
            V = mp.matrix(N, N)
            for j in range(N):
                c = MLg.coeffs(lam, j)
                nrm = mp.sqrt(1 + 2 * lam[j])
                for i in range(N):
                    V[i, j] = nrm * MLg.L_eval(lam[:j + 1], c, t[i])
            X = mp.inverse(V)
            w = [X[0, i] for i in range(N)]
            rowsum = [mp.fsum(abs(X[j, i]) for i in range(N)) for j in range(N)]
            rec = dict(mu=mu, N=N, min_weight=float(min(w)),
                       sum_weight=float(mp.fsum(w)),
                       sum_abs_weight=float(mp.fsum(abs(x) for x in w)),
                       max_rowsum=float(max(rowsum)),
                       row0_rowsum=float(rowsum[0]),
                       max_other_rowsum=float(max(rowsum[1:])),
                       r1=float(mp.norm(V * X - mp.eye(N), 'inf')))
            out.append(rec)
            print(f"  mu={mu:.6g} N={N}: min_w={rec['min_weight']:.3e} "
                  f"sum_w={rec['sum_weight']:.12f} sum|w|={rec['sum_abs_weight']:.12f} "
                  f"max_rowsum={rec['max_rowsum']:.12f} "
                  f"max_other={rec['max_other_rowsum']:.4f} r1={rec['r1']:.1e}", flush=True)
json.dump(out, open(os.path.join(WORK, "check_weights.json"), "w"), indent=1)
print("wrote check_weights.json")
