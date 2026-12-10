import sys
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
import mpmath as mp
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg
MU=0.7
with mp.workdps(80):
    nodesB=[((1-mp.cos(mp.pi*k/23))/2)**(1/mp.mpf(MU)) for k in range(1,25)]
print("nodesB floats:", [float(x) for x in nodesB])
print("distinct?", len(set(float(x) for x in nodesB)))
print("min gap:", min(abs(float(nodesB[i+1])-float(nodesB[i])) for i in range(23)))
# build V at dps150 via the same routine as test_pivoted_lu
import importlib.util
spec=importlib.util.spec_from_file_location('tpl','test_pivoted_lu.py')
# instead inline the builder here
def square_legendre_VW(mu, lam_float, nodes, dps=150):
    with mp.workdps(dps):
        mu_=mp.mpf(mu)
        lam=[mp.mpf(round(g)) if abs(g-round(g))<1e-9 else mp.mpf(g) for g in lam_float]
        N=len(lam)-1
        t=[mp.mpf(x) for x in nodes]
        V=mp.matrix(N,N); W=mp.matrix(N,N)
        for j in range(N):
            c=MLg.coeffs(lam,j); nrm=mp.sqrt(1+2*lam[j])
            for i in range(N):
                V[i,j]=nrm*MLg.L_eval(lam[:j+1],c,t[i])
                W[i,j]=nrm*mp.fsum(ck*MLg.caputo_term(lk,mu_,t[i]) for ck,lk in zip(c,lam[:j+1]))
        return V,W,lam
E25=F.exponent_set(MU,25)
V,W,lam=square_legendre_VW(MU,E25,nodesB)
Vd=np.array([[float(V[i,j]) for j in range(24)] for i in range(24)])
sv=np.linalg.svd(Vd,compute_uv=False)
print("double V: sv_max=%.3e sv_min=%.3e cond=%.3e"%(sv[0],sv[-1],sv[0]/sv[-1]))
print("V[0,:] =", Vd[0])
print("V[1,:] =", Vd[1])
print("V[-1,:] =", Vd[-1])
# pivots in mpmath
U=mp.matrix(V); n=24
for k in range(n):
    piv=max(range(k,n), key=lambda i: abs(U[i,k]))
    print("k=%d pivot=%.3e (row %d)"%(k, float(abs(U[piv,k])), piv), flush=True)
    if U[piv,k]==0:
        print("ZERO PIVOT at k=%d; column below:"%k, [float(U[i,k]) for i in range(k,n)])
        break
    if piv!=k:
        for j in range(n): U[k,j],U[piv,j]=U[piv,j],U[k,j]
    for i in range(k+1,n):
        U[i,k]/=U[k,k]
        for j in range(k+1,n): U[i,j]-=U[i,k]*U[k,j]
