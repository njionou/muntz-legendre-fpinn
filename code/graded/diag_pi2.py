import sys
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg, fracpinn
from scipy.special import gamma as sp_gamma
MU=0.7
E25=F.exponent_set(MU,25)
M,t,_=MLg.ml_matrix(MU,E25)
def series(z):
    s=0.0; mx=0.0
    for k in range(200):
        term=z**k/sp_gamma(MU*k+1); mx=max(mx,abs(term)); s+=term
    return s, mx
for ti in [0.01,0.1,0.3,0.7,1.0]:
    a,mx=series(-np.pi**2*ti**MU)
    b=F.ml_big(-np.pi**2*ti**MU, MU)
    print("t=%.2f series=%.15f ml_big=%.15f diff=%.2e maxterm=%.2e"%(ti,a,b,abs(a-b),mx))
u_series=np.array([series(-np.pi**2*ti**MU)[0] for ti in t])
u_big=np.array([F.ml_big(-np.pi**2*ti**MU, MU) for ti in t])
print("u series vs ml_big max diff %.2e"%np.abs(u_series-u_big).max())
print("M@u+pi^2 u with series u: %.3e"%np.abs(M@u_series+np.pi**2*u_series).max())
print("M@u+pi^2 u with ml_big u: %.3e"%np.abs(M@u_big+np.pi**2*u_big).max())
print("argmax node t=%.4g"%t[np.argmax(np.abs(M@u_big+np.pi**2*u_big))])
# also: how big is the missing t^2.8 component? coefficients of E_mu(-pi^2 t^mu)
for k in range(8):
    print("k=%d coeff=%.3e power=%.2f in Lambda24? %s"%(k, (-np.pi**2)**k/sp_gamma(MU*k+1), MU*k, (MU*k) in F.exponent_set(MU,24)))
