"""Aggregate the 2-D campaign into results.json, tab_pde2d.tex and fig_pde2d.png.

Reads runs/pde2d_*.json (24 runs: 4 methods x mu in {0.5, 0.7} x 3 seeds),
exact2d_check.json (operator errors on the 2-D time factor) and
baseline_reproduction.json. Writes results.json, tab_pde2d.tex,
fig_pde2d.png and fig_pde2d_data.json.
"""
import glob
import json

import numpy as np

METHODS = [("MLeg", 24), ("L1", 48), ("L1", 256), ("L1-2", 256)]
MUS = (0.5, 0.7)


def med_iqr(vals):
    v = np.array(vals, float)
    return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))


def fmt(x):
    """1.13e-03 -> 1.1\\times10^{-3} (paper style)."""
    m, e = f"{x:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def main():
    runs = []
    for path in sorted(glob.glob("runs/pde2d_*.json")):
        with open(path) as f:
            runs.append(json.load(f))
    assert len(runs) == 24, f"expected 24 runs, found {len(runs)}"

    with open("exact2d_check.json") as f:
        op = json.load(f)

    agg = {}
    for method, K in METHODS:
        for mu in MUS:
            sel = [r for r in runs if r["method"] == method and r["K"] == K
                   and r["mu"] == mu]
            assert len(sel) == 3, (method, K, mu, len(sel))
            e_med, e_q1, e_q3 = med_iqr([r["maxerr"] for r in sel])
            m_med, m_q1, m_q3 = med_iqr([r["ms_per_adam_epoch_median"] for r in sel])
            t_med, _, _ = med_iqr([r["total_s"] for r in sel])
            agg[f"{method}_K{K}_mu{mu}"] = {
                "method": method, "K": K, "mu": mu, "n_seeds": 3,
                "seeds": [r["seed"] for r in sel],
                "maxerr_median": e_med, "maxerr_q1": e_q1, "maxerr_q3": e_q3,
                "maxerr_per_seed": [r["maxerr"] for r in sel],
                "ms_per_adam_epoch_median": m_med,
                "ms_per_adam_epoch_q1": m_q1, "ms_per_adam_epoch_q3": m_q3,
                "total_s_median": t_med,
                "total_s_per_seed": [r["total_s"] for r in sel],
                "rel_l2_median": float(np.median([r["rel_l2"] for r in sel])),
                "network_evals_per_epoch": sel[0]["network_evals_per_epoch"],
                "n_loss_points": sel[0]["n_loss_points"],
                "time_matrix_dense_flops_per_epoch":
                    sel[0]["time_matrix_dense_flops_per_epoch"],
                "time_matrix_nonzero_flops_per_epoch":
                    sel[0]["time_matrix_nonzero_flops_per_epoch"],
                "spatial_D2_flops_per_epoch": sel[0]["spatial_D2_flops_per_epoch"],
            }

    # cost ratios vs ML 24 (per mu; the ratios are mu-independent)
    ml = agg["MLeg_K24_mu0.5"]
    ratios = {}
    for method, K in METHODS:
        a = agg[f"{method}_K{K}_mu0.5"]
        ratios[f"{method}_K{K}"] = {
            "network_evals_ratio_vs_ML24":
                a["network_evals_per_epoch"] / ml["network_evals_per_epoch"],
            "time_matrix_dense_flops_ratio_vs_ML24":
                a["time_matrix_dense_flops_per_epoch"]
                / ml["time_matrix_dense_flops_per_epoch"],
            "time_matrix_nonzero_flops_ratio_vs_ML24":
                a["time_matrix_nonzero_flops_per_epoch"]
                / ml["time_matrix_nonzero_flops_per_epoch"],
        }

    total_wall = float(sum(r["total_s"] for r in runs))
    results = {
        "example": "2-D time-fractional diffusion D_t^mu u = u_xx + u_yy, "
                   "u(x,y,0)=sin(pi x) sin(pi y), u=0 on boundary; "
                   "exact u = E_mu(-2 pi^2 t^mu) sin(pi x) sin(pi y)",
        "grid": "nx=ny=16 Chebyshev-Gauss-Lobatto in space; "
                "ML: 24 zeros of L_24 (+ inactive t=0 row); L1/L1-2: K nodes",
        "protocol": "3 hidden layers x 32 tanh, input (x,y,t,t^mu), float64, "
                    "Adam 6000 epochs lr 1e-3->1e-5, 2 L-BFGS rounds (500 iters), "
                    "3 seeds (0,1,2), torch 1 thread; "
                    "error = max abs error on 51x51x51 uniform grid",
        "n_runs": len(runs),
        "total_cpu_seconds_all_runs": total_wall,
        "aggregates": agg,
        "cost_ratios_vs_ML24": ratios,
        "operator_error_on_2d_time_factor": {
            k: v for k, v in op.items() if k.startswith("op_")},
        "chebyshev_checks": {k: v for k, v in op.items() if k.startswith("cheb_")},
        "per_run": runs,
    }
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)

    # ---- LaTeX table (style of tab_pde.tex) ----
    lines = [
        r"\begin{table}[t]\centering\footnotesize",
        r"\caption{Two-dimensional time-fractional diffusion "
        r"$D_t^\mu u=u_{xx}+u_{yy}$ on $(0,1)^2\times(0,1]$, exact solution "
        r"$u=E_\mu(-2\pi^2t^\mu)\sin\pi x\sin\pi y$: median [interquartile range] "
        r"over 3 seeds of the maximum error on a $51\times51\times51$ grid, "
        r"and median time per Adam epoch. $K$ is the number of time nodes; "
        r"all methods use $12\times12$ Chebyshev points in space.}",
        r"\label{tab:pde2d}",
        r"\begin{tabular}{lcccc}\toprule",
        r"method & \multicolumn{2}{c}{$\mu=0.5$} & \multicolumn{2}{c}{$\mu=0.7$}\\"
        r" & error & ms/epoch & error & ms/epoch\\\midrule",
    ]
    labels = {"MLeg": r"ML, $N=24$", "L1": None, "L1-2": None}
    for method, K in METHODS:
        lab = labels[method] if method == "MLeg" else \
            (rf"L1, $K={K}$" if method == "L1" else rf"L1-2, $K={K}$")
        cells = []
        for mu in MUS:
            a = agg[f"{method}_K{K}_mu{mu}"]
            cells.append(
                f"${fmt(a['maxerr_median'])}$\\,[${fmt(a['maxerr_q1'])}, "
                f"{fmt(a['maxerr_q3'])}$] & {a['ms_per_adam_epoch_median']:.1f}")
        lines.append(lab + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    with open("tab_pde2d.tex", "w") as f:
        f.write("\n".join(lines))

    # ---- figure: median error vs median ms/epoch + error bars ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    markers = {"MLeg": "o", "L1": "s", "L1-2": "^"}
    colors = {0.5: "#1f77b4", 0.7: "#d62728"}
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8))
    labels_a = {}
    for method, K in METHODS:
        for mu in MUS:
            a = agg[f"{method}_K{K}_mu{mu}"]
            lab = f"{method} {K}, $\\mu$={mu}" if method != "MLeg" \
                else f"ML 24, $\\mu$={mu}"
            ax[0].loglog(a["ms_per_adam_epoch_median"], a["maxerr_median"],
                         marker=markers[method], color=colors[mu], ms=8,
                         ls="none")
            labels_a[(a["ms_per_adam_epoch_median"],
                      a["maxerr_median"])] = lab
    for (xx, yy), lab in labels_a.items():
        # the L1-2 256 (mu=0.7) label would run off the right edge: put it left
        if lab.startswith("L1-2 256") and "0.7" in lab:
            ax[0].annotate(lab, (xx, yy), fontsize=7.5,
                           xytext=(-4, 4), textcoords="offset points",
                           ha="right")
        else:
            ax[0].annotate(lab, (xx, yy), fontsize=7.5,
                           xytext=(4, 4), textcoords="offset points")
    ax[0].set_xlabel("median ms per Adam epoch")
    ax[0].set_ylabel("median max error")
    ax[0].set_xticks([10, 100, 300])
    ax[0].set_xticklabels(["10", "100", "300"])
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].set_title("(a) accuracy vs cost")
    xs = np.arange(len(METHODS))
    for j, mu in enumerate(MUS):
        meds = [agg[f"{m}_K{k}_mu{mu}"]["maxerr_median"] for m, k in METHODS]
        q1 = [agg[f"{m}_K{k}_mu{mu}"]["maxerr_q1"] for m, k in METHODS]
        q3 = [agg[f"{m}_K{k}_mu{mu}"]["maxerr_q3"] for m, k in METHODS]
        ax[1].errorbar(xs + (j - 0.5) * 0.35, meds,
                       yerr=[np.array(meds) - np.array(q1),
                             np.array(q3) - np.array(meds)],
                       fmt=markers["MLeg"] if False else "o",
                       color=colors[mu], capsize=4,
                       label=f"$\\mu$={mu}")
    ax[1].set_yscale("log")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([f"{m} {k}" if m != "MLeg" else "ML 24"
                           for m, k in METHODS], fontsize=9)
    ax[1].set_ylabel("median max error [IQR]")
    ax[1].legend(fontsize=9)
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].set_title("(b) median max error, 3 seeds")
    fig.tight_layout()
    fig.savefig("fig_pde2d.png", dpi=150)
    figdata = {k: {"maxerr_median": v["maxerr_median"],
                   "maxerr_q1": v["maxerr_q1"], "maxerr_q3": v["maxerr_q3"],
                   "ms_per_adam_epoch_median": v["ms_per_adam_epoch_median"]}
               for k, v in agg.items()}
    with open("fig_pde2d_data.json", "w") as f:
        json.dump(figdata, f, indent=2)
    print("wrote results.json, tab_pde2d.tex, fig_pde2d.png, fig_pde2d_data.json")
    for k, v in agg.items():
        print(f"{k}: err={v['maxerr_median']:.2e} [{v['maxerr_q1']:.2e}, "
              f"{v['maxerr_q3']:.2e}] ms/epoch={v['ms_per_adam_epoch_median']:.2f} "
              f"total_s med={v['total_s_median']:.1f}")


if __name__ == "__main__":
    main()
