"""2-D time-fractional diffusion PINN.

Problem: D_t^mu u = u_xx + u_yy on (0,1)^2 x (0,1], u(x,y,0) = sin(pi x) sin(pi y),
u = 0 on the boundary. Exact solution
    u(x,y,t) = E_mu(-2 pi^2 t^mu) sin(pi x) sin(pi y)
(see exact2d.py; the Mittag-Leffler factor is evaluated at 300 digits there).

This is the direct 2-D analogue of fracpinn2.train_pde (same network size,
same optimiser protocol, same loss convention), with the adaptations stated
in NEWEX_REPORT.md:
  * tensor grid: K time nodes (method's own) x nx x ny Chebyshev-Gauss-Lobatto
    points in space, nx = ny = 12 in the campaign (see NEWEX_REPORT.md for
    the cost decision; a nx=16 pilot run is kept in runs_pilot_nx16/);
  * network input (x, y, t, t^mu), 3 hidden layers x 32 tanh, float64;
  * trial function U = sin(pi x) sin(pi y) + x(1-x) y(1-y) t^mu g_theta,
    exact initial and boundary conditions on all four sides;
  * residual R = M_t U - U_xx - U_yy by matrix products (einsum along each
    axis); loss = mean squared residual over interior spatial points and
    time rows 1: (the t=0 row is excluded for every method, as in train_pde);
  * Adam 6000 epochs, lr 1e-3 -> 1e-5 exponential, then 2 L-BFGS rounds
    (500 iterations, history 50, strong Wolfe);
  * error = max abs error on a 51x51x51 uniform (x, y, t) grid against the
    exact solution cached by exact2d.py; per-epoch Adam times are recorded
    individually and summarised as median [IQR].

All matrices come from the ORIGINAL code via campaign.matrix (MLeg / L1 /
L1-2); the spatial matrix comes from fracpinn2.cheb_D2.

Usage:
  python train_pde2d.py --method MLeg --K 24 --mu 0.7 --seed 0 --nx 16 \
      --out runs/method_mu_seed.json
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

ORIG = "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"
sys.path.insert(0, ORIG)
import campaign  # noqa: E402
import fracpinn2 as F  # noqa: E402


class NetPDE2D(torch.nn.Module):
    def __init__(s, mu, width=32, depth=3):
        super().__init__()
        s.mu = mu
        L = [torch.nn.Linear(4, width), torch.nn.Tanh()]
        for _ in range(depth - 1):
            L += [torch.nn.Linear(width, width), torch.nn.Tanh()]
        s.f = torch.nn.Sequential(*L, torch.nn.Linear(width, 1))

    def forward(s, X, Y, T):  # hard IC and BCs on all four sides
        tm = T ** s.mu
        g = s.f(torch.stack([X, Y, T, tm], -1)).squeeze(-1)
        return (torch.sin(np.pi * X) * torch.sin(np.pi * Y)
                + X * (1 - X) * Y * (1 - Y) * tm * g)


def train_pde2d(mu, Mt_np, t, nx, seed, adam=6000, lbfgs=500, rounds=2, lr=1e-3):
    torch.manual_seed(seed)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    x, D2 = F.cheb_D2(nx)
    net = NetPDE2D(mu)
    Kt = len(t)
    T, X, Y = np.meshgrid(t, x, x, indexing="ij")  # (Kt, nx, ny)
    Tt, Xt, Yt = torch.tensor(T), torch.tensor(X), torch.tensor(Y)
    Mt, D2t = torch.tensor(Mt_np), torch.tensor(D2)

    def loss():
        U = net(Xt, Yt, Tt)                                   # (Kt, nx, ny)
        DtU = torch.einsum("ij,jkl->ikl", Mt, U)              # time-fractional
        Uxx = torch.einsum("ib,abc->aic", D2t, U)             # d2/dx2
        Uyy = torch.einsum("jc,abc->abj", D2t, U)             # d2/dy2
        R = DtU - Uxx - Uyy
        return (R[1:, 1:-1, 1:-1] ** 2).mean()  # t=0 row and boundary exact

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2) ** (1 / adam))
    epoch_times = []
    t0 = time.perf_counter()
    for _ in range(adam):
        te0 = time.perf_counter()
        opt.zero_grad()
        L = loss()
        L.backward()
        opt.step()
        sch.step()
        epoch_times.append(time.perf_counter() - te0)
    ta = time.perf_counter() - t0
    n_closure = [0]

    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14,
                           tolerance_change=1e-16, history_size=50,
                           line_search_fn="strong_wolfe")

    def cl():
        n_closure[0] += 1
        o2.zero_grad()
        L = loss()
        L.backward()
        return L

    t1 = time.perf_counter()
    for _ in range(rounds):
        o2.step(cl)
    tlbfgs = time.perf_counter() - t1
    total = time.perf_counter() - t0

    # error on a 51x51x51 uniform grid
    cache = np.load(f"exact_solution_mu{mu}.npz")
    te, E = cache["t"], cache["E"]
    xe = np.linspace(0, 1, 51)
    Sx = np.sin(np.pi * xe)
    Uex = E[:, None, None] * Sx[None, :, None] * Sx[None, None, :]
    Te, Xe, Ye = np.meshgrid(te, xe, xe, indexing="ij")
    with torch.no_grad():
        Ue = net(torch.tensor(Xe), torch.tensor(Ye), torch.tensor(Te)).numpy()
    err = np.abs(Ue - Uex)
    et = np.array(epoch_times) * 1e3  # ms

    # cost accounting (from the shapes actually used)
    cost = {
        "n_time_rows": Kt,
        "nx": nx, "ny": nx,
        "network_evals_per_epoch": Kt * nx * nx,
        "n_loss_points": (Kt - 1) * (nx - 2) * (nx - 2),
        "time_matrix_dense_flops_per_epoch": Kt * Kt * nx * nx,
        "time_matrix_nonzero_flops_per_epoch": int(np.count_nonzero(Mt_np)) * nx * nx,
        "time_matrix_nnz": int(np.count_nonzero(Mt_np)),
        "spatial_D2_flops_per_epoch": Kt * 2 * nx * nx * nx,
    }
    return dict(
        maxerr=float(err.max()), rel_l2=float(np.linalg.norm(err) / np.linalg.norm(Uex)),
        final_loss=float(loss().detach()),
        ms_per_adam_epoch_median=float(np.median(et)),
        ms_per_adam_epoch_q1=float(np.percentile(et, 25)),
        ms_per_adam_epoch_q3=float(np.percentile(et, 75)),
        adam_s=float(ta), lbfgs_s=float(tlbfgs), total_s=float(total),
        n_lbfgs_closure_evals=int(n_closure[0]),
        **cost,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--mu", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--nx", type=int, default=16)
    ap.add_argument("--adam", type=int, default=6000)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    M, t = campaign.matrix(args.method, args.mu, args.K)
    build_s = time.perf_counter() - t0
    res = train_pde2d(args.mu, M, t, args.nx, args.seed,
                      adam=args.adam, rounds=args.rounds)
    res.update(method=args.method, K=args.K, mu=args.mu, seed=args.seed,
               matrix_build_s=build_s)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"{args.method} K={args.K} mu={args.mu} seed={args.seed}: "
          f"maxerr={res['maxerr']:.3e} "
          f"ms/epoch med={res['ms_per_adam_epoch_median']:.2f} "
          f"total={res['total_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
