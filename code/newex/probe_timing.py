"""Timing probe: 20 Adam epochs for one (method, mu) on the 2-D grid,
no L-BFGS, no error evaluation. Used to calibrate the campaign budget
before committing to full runs.

Usage: python probe_timing.py --method L1 --K 256 --mu 0.7 --nx 16 --epochs 20
"""
import argparse
import sys
import time

import numpy as np
import torch

ORIG = "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code"
sys.path.insert(0, ORIG)
sys.path.insert(0, ".")
import campaign  # noqa: E402
import fracpinn2 as F  # noqa: E402
from train_pde2d import NetPDE2D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--mu", type=float, required=True)
    ap.add_argument("--nx", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    M, t = campaign.matrix(args.method, args.mu, args.K)
    build_s = time.perf_counter() - t0
    x, D2 = F.cheb_D2(args.nx)
    torch.manual_seed(0)
    net = NetPDE2D(args.mu)
    Kt = len(t)
    T, X, Y = np.meshgrid(t, x, x, indexing="ij")
    Tt, Xt, Yt = torch.tensor(T), torch.tensor(X), torch.tensor(Y)
    Mt, D2t = torch.tensor(M), torch.tensor(D2)

    def loss():
        U = net(Xt, Yt, Tt)
        DtU = torch.einsum("ij,jkl->ikl", Mt, U)
        Uxx = torch.einsum("ib,abc->aic", D2t, U)
        Uyy = torch.einsum("jc,abc->abj", D2t, U)
        R = DtU - Uxx - Uyy
        return (R[1:, 1:-1, 1:-1] ** 2).mean()

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad()
        L = loss()
        L.backward()
        opt.step()
    ts = []
    for _ in range(args.epochs):
        te0 = time.perf_counter()
        opt.zero_grad()
        L = loss()
        L.backward()
        opt.step()
        ts.append(time.perf_counter() - te0)
    ts = np.array(ts) * 1e3
    print(f"{args.method} K={args.K} mu={args.mu} nx={args.nx}: "
          f"matrix_build={build_s:.1f}s loss0={float(L.detach()):.3e} "
          f"ms/epoch median={np.median(ts):.1f} "
          f"mean={ts.mean():.1f} "
          f"-> Adam6000 est={6000*np.median(ts)/1000:.0f}s "
          f"network_evals/epoch={Kt*args.nx*args.nx}")


if __name__ == "__main__":
    main()
