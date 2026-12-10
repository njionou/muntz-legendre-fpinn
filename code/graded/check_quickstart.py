"""README quick-start + exponent-set check (original code, ground truth)."""
import sys, time, json
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg, fracpinn

t0=time.time()
mu=0.7
E=F.exponent_set(mu,25)
print("E25 =", E)
print("my earlier list was [0,0.7,1,1.4,1.7,2,2.1,2.4,2.7,2.8,3,3.1,3.4,3.5,3.7,3.8,4,4.1,4.2,4.4,4.5,4.7,4.8,4.9,5.0]")
M,t,_=MLg.ml_matrix(mu,E)
print("ml_matrix time %.1fs  t_min=%.3e t_max=%.6f"%(time.time()-t0, t.min(), t.max()))
u=fracpinn.ml(t,mu)
err=np.abs(M@u+u)
print("operator error max all nodes %.3e ; t>=0.1 %.3e"%(err.max(), err[t>=0.1].max()))
print("Lambda_24 (inf norm, no t=0 row) = %.4e"%np.abs(M).sum(1).max())
print("sv M: max %.3e min %.3e cond %.3e"%(np.linalg.svd(M,compute_uv=False)[0], np.linalg.svd(M,compute_uv=False)[-1], np.linalg.cond(M)))
