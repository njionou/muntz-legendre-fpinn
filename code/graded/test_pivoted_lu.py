"""Pivoted LU solve in mpmath (mp.inverse/mp.qr have no pivoting and fail on
graded-node V whose leading principal minors are near-singular)."""
import sys, time
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
import mpmath as mp
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg

MU=0.7
def lu_piv(A):
    n=A.rows
    U=mp.matrix(A); P=list(range(n))
    for k in range(n):
        piv=max(range(k,n), key=lambda i: abs(U[i,k]))
        if U[piv,k]==0: raise ZeroDivisionError("singular")
        if piv!=k:
            for j in range(n): U[k,j],U[piv,j]=U[piv,j],U[k,j]
            P[k],P[piv]=P[piv],P[k]
        for i in range(k+1,n):
            U[i,k]/=U[k,k]
            for j in range(k+1,n): U[i,j]-=U[i,k]*U[k,j]
    return U,P

def lu_solve(U,P,B):
    n=U.rows; m=B.cols
    # apply permutation to B rows
    Pb=mp.matrix(n,m)
    for i in range(n):
        for j in range(m): Pb[i,j]=B[P[i],j]
    Y=mp.matrix(n,m)
    for i in range(n):
        for j in range(m):
            Y[i,j]=Pb[i,j]-mp.fsum(U[i,k]*Y[k,j] for k in range(i))
    X=mp.matrix(n,m)
    for i in range(n-1,-1,-1):
        for j in range(m):
            X[i,j]=(Y[i,j]-mp.fsum(U[i,k]*X[k,j] for k in range(i+1,n)))/U[i,i]
    return X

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
Mref,tG,_=MLg.ml_matrix(MU,E25)
# Gauss cross-check with pivoted LU
V,W,lam=square_legendre_VW(MU,E25,tG)
U,P=lu_piv(V)
X=lu_solve(U,P,mp.eye(24))
Mf=np.array([[float((W*X)[i,j]) for j in range(24)] for i in range(24)])
print("Gauss pivoted-LU: |M-Mref|_max=%.3e Lambda=%.4e"%(np.abs(Mf-Mref).max(), np.abs(Mf).sum(1).max()))
# graded nodes
with mp.workdps(80):
    nodesB=[((1-mp.cos(mp.pi*k/23))/2)**(1/mp.mpf(MU)) for k in range(1,25)]
    r=(2-mp.mpf(MU))/mp.mpf(MU)
    nodesB2=[(mp.mpf(k)/24)**r for k in range(1,25)]
for name,nodes in [("B graded",nodesB),("B2 mesh",nodesB2)]:
    t0=time.time()
    V,W,lam=square_legendre_VW(MU,E25,nodes)
    U,P=lu_piv(V)
    X=lu_solve(U,P,mp.eye(24))
    M=W*X
    Mf=np.array([[float(M[i,j]) for j in range(24)] for i in range(24)])
    # independent exactness check in mpmath: M @ t^lam_j vs D^mu t^lam_j at nodes (dps150)
    with mp.workdps(150):
        mu_=mp.mpf(MU)
        worst=mp.mpf(0)
        for j in range(24):
            g=lam[j]
            v=mp.matrix([ (mp.mpf(x)**g if g!=0 else mp.mpf(1)) for x in nodes])
            dv=mp.matrix([ MLg.caputo_term(g,mu_,mp.mpf(x)) for x in nodes])
            err=max(abs((M*v)[i]-dv[i]) for i in range(24))
            worst=max(worst,err)
    print("%s: pivoted-LU OK Lambda=%.4e sv_min=%.2e exactness(worst |M v-Dv|, mpmath)=%.2e (%.0fs)"
          %(name, np.abs(Mf).sum(1).max(), np.linalg.svd(Mf,compute_uv=False)[-1], float(worst), time.time()-t0), flush=True)
    np.save("M_%s.npy"%name.split()[0], Mf)
