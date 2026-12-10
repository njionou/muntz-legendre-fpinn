"""Run the 2-D campaign: 4 methods x {mu=0.5, 0.7} x 3 seeds = 24 trainings.

Methods: MLeg K=24, L1 K=48, L1 K=256, L1-2 K=256 (the task's list).
Each training runs train_pde2d.py as a subprocess with torch 1 thread;
up to 4 run concurrently (4 CPU cores). Resumable: existing runs/*.json
files are skipped. Writes one JSON per run into runs/.

Usage: python run_campaign2d.py [--workers 4] [--nx 16]
"""
import argparse
import json
import os
import subprocess
import sys
import time

JOBS = []
for mu in (0.5, 0.7):
    for method, K in (("MLeg", 24), ("L1", 48), ("L1", 256), ("L1-2", 256)):
        for seed in (0, 1, 2):
            JOBS.append((method, K, mu, seed))


def run_one(job, nx):
    method, K, mu, seed = job
    out = f"runs/pde2d_{method}_K{K}_mu{mu}_s{seed}.json"
    if os.path.exists(out):
        print(f"skip {out} (exists)", flush=True)
        return out
    cmd = [sys.executable, "train_pde2d.py", "--method", method, "--K", str(K),
           "--mu", str(mu), "--seed", str(seed), "--nx", str(nx), "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(f"FAILED {job}:\n{r.stderr[-2000:]}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    # nx=ny=12: see NEWEX_REPORT.md (cost decision). The spatial factor is a
    # single Fourier mode; cheb_D2(12) resolves it to 3e-6 in the residual,
    # ~30x below the expected PINN error, and the cost ratios vs ML 24 are
    # independent of nx. The paper's epoch/L-BFGS protocol is kept unchanged.
    ap.add_argument("--nx", type=int, default=12)
    args = ap.parse_args()
    os.makedirs("runs", exist_ok=True)
    t0 = time.perf_counter()
    # simple process pool over the job list
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, j, args.nx) for j in JOBS]
        for f in concurrent.futures.as_completed(futs):
            f.result()
    print(f"campaign done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
