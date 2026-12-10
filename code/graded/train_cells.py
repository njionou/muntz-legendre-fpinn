"""Run PDE trainings (fracpinn2.train_pde, original code) for graded cells.
Usage: python train_cells.py CELL1,CELL2,... SEED1,SEED2,... [OUTFILE]
Cells: A B Balt B2 C1 C2 D  (operators from graded_operators.npz)
Appends per-seed dicts to OUTFILE (default results.json); skips already-done (cell,seed).
torch 1 thread, float64, Adam 6000 + 2x L-BFGS(500) exactly as in the paper/campaign.
"""
import sys, os, json, time
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
torch.set_num_threads(1)
import fracpinn2 as F

def main():
    cells = sys.argv[1].split(",")
    seeds = [int(s) for s in sys.argv[2].split(",")]
    outpath = sys.argv[3] if len(sys.argv) > 3 else "results.json"
    data = np.load("graded_operators.npz")
    done = []
    if os.path.exists(outpath):
        done = json.load(open(outpath))
    have = {(r["cell"], r["seed"]) for r in done}
    for cell in cells:
        M, t = data[cell + "_M"], data[cell + "_t"]
        for seed in seeds:
            if (cell, seed) in have:
                print("skip %s seed %d (done)" % (cell, seed), flush=True); continue
            t0 = time.time()
            r = F.train_pde(0.7, M, t, 20, seed)
            rec = dict(cell=cell, seed=seed, mu=0.7, nx=20, adam=6000, lbfgs=500,
                       rounds=2, **{k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                    for k, v in r.items()},
                       wall_s=time.time() - t0)
            done.append(rec)
            json.dump(done, open(outpath, "w"), indent=2)
            print("%s seed %d: maxerr=%.3e rel_l2=%.3e final_loss=%.3e ms/epoch=%.2f total_s=%.1f wall=%.0fs"
                  % (cell, seed, rec["maxerr"], rec["rel_l2"], rec["final_loss"],
                     rec["ms_per_adam_epoch"], rec["total_s"], rec["wall_s"]), flush=True)
    print("done; %d records in %s" % (len(done), outpath), flush=True)

if __name__ == "__main__":
    main()
