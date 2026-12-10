"""Reproduce the paper's Table 1 (tab_operator.tex) from the ORIGINAL code.

Uses campaign.matrix / muntzleg.ml_matrix / fracpinn.l1_matrix / l12.l12_matrix
exactly as the campaign does (including the prepended inactive t=0 row for ML).
Lambda_N is ||M_N||_inf of the 24x24 matrix, i.e. excluding the t=0 row,
as in Remark 4.7 of the paper.

Writes baseline_reproduction.json with reproduced vs published values.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import campaign  # noqa: E402
import fracpinn  # noqa: E402

# Published Table 1 values: (err ML24 t>=0.1, Lambda_24)
PUB_ML = {
    0.3: (1.1e-12, 2.3e6),
    0.5: (7.7e-15, 9.7e3),
    0.7: (2.0e-14, 1.7e6),
    1 / np.sqrt(2): (2.6e-14, 3.2e6),
    1.5: (8.5e-11, 3.1e7),
}
# Published L1 / L1-2 errors (t>=0.1), K=48 and K=512
PUB_L1 = {0.5: {48: 2.8e-3, 512: 8.1e-5}, 0.7: {48: 6.9e-3, 512: 3.2e-4}}
PUB_L12 = {0.5: {48: 4.2e-4, 512: 9.8e-7}, 0.7: {48: 8.1e-4, 512: 3.1e-6}}


def op_err(M, t, mu):
    """Max |(M u)_i - D^mu u(t_i)| for u = E_mu(-t^mu), D^mu u = -u."""
    u = fracpinn.ml(t, mu)
    err = np.abs(M @ u + u)
    pos = t > 0
    return float(np.max(err[t >= 0.1])), float(np.max(err[pos])), \
        float(err[pos][np.argmin(t[pos])])


def main():
    out = {"ML": {}, "L1": {}, "L1-2": {}}
    for mu, (pub_err, pub_lam) in PUB_ML.items():
        t0 = time.perf_counter()
        M0, t0v = campaign.matrix("MLeg", mu, 24)
        build_s = time.perf_counter() - t0
        M = M0[1:, 1:]  # drop the inactive t=0 row/col
        lam = float(np.abs(M).sum(1).max())
        e01, eall, efirst = op_err(M, t0v[1:], mu)
        out["ML"][str(mu)] = {
            "Lambda_24_reproduced": lam, "Lambda_24_published": pub_lam,
            "ratio_Lambda": lam / pub_lam,
            "err_tge0.1_reproduced": e01, "err_tge0.1_published": pub_err,
            "ratio_err": e01 / pub_err,
            "err_all_nodes": eall, "err_first_positive_node": efirst,
            "smallest_node": float(t0v[1]), "build_seconds": build_s,
        }
        print(f"mu={mu}: Lambda_24={lam:.4e} (pub {pub_lam:.2e}, ratio {lam/pub_lam:.3f}) "
              f"err(t>=0.1)={e01:.2e} (pub {pub_err:.1e}) build={build_s:.1f}s",
              flush=True)

    for mu in (0.5, 0.7):
        for K in (48, 512):
            for meth, pub in (("L1", PUB_L1), ("L1-2", PUB_L12)):
                t0 = time.perf_counter()
                M, t = campaign.matrix(meth, mu, K)
                build_s = time.perf_counter() - t0
                e01, eall, efirst = op_err(M, t, mu)
                lam = float(np.abs(M).sum(1).max())
                out[meth][f"mu{mu}_K{K}"] = {
                    "err_tge0.1_reproduced": e01,
                    "err_tge0.1_published": pub[mu][K],
                    "ratio_err": e01 / pub[mu][K],
                    "err_all_positive_nodes": eall,
                    "err_first_positive_node": efirst,
                    "Lambda": lam, "build_seconds": build_s,
                }
                print(f"{meth} mu={mu} K={K}: err(t>=0.1)={e01:.2e} "
                      f"(pub {pub[mu][K]:.1e}, ratio {e01/pub[mu][K]:.3f}) "
                      f"build={build_s:.1f}s", flush=True)

    with open("baseline_reproduction.json", "w") as f:
        json.dump(out, f, indent=2)
    print("wrote baseline_reproduction.json")


if __name__ == "__main__":
    main()
