"""Square-graded operator in the LEGENDRE basis (muntzleg primitives), dps=150.
Mirrors ml_matrix but with caller-supplied nodes. Tests: inverse vs QR solve,
and reproduction of ml_matrix on Gauss nodes."""
import sys, time
sys.path.insert(0, "/home/hatch/workspace/paper-muntz-fpinn/original_code/fractional_pinn_code")
import numpy as np, torch
import mpmath as mp
torch.set_num_threads(1)
import fracpinn2 as F, muntzleg as MLg

MU=0.7
def square_legendre(mu, lam_float, nodes, dps=150):
    with mp.workdps(dps):
        mu_=mp.mpf(mu)
        lam=[mp.mpf(round(g)) if abs(g-round(g))<1e-9 else mp.mpf(g) for g in lam_float]
        N=len(lam)-1
        t=[mp.mpf(x) for x in nodes]
        assert len(t)==N
        V=mp.matrix(N,N); W=mp.matrix(N,N)
        for j in range(N):
            c=MLg.coeffs(lam,j); nrm=mp.sqrt(1+2*lam[j])
            for i in range(N):
                V[i,j]=nrm*MLg.L_eval(lam[:j+1],c,t[i])
                W[i,j]=nrm*mp.fsum(ck*MLg.caputo_term(lk,mu_,t[i]) for ck,lk in zip(c,lam[:j+1]))
        return V,W

E25=F.exponent_set(MU,25)
Mref,tG,_=MLg.ml_matrix(MU,E25)
# cross-check on Gauss nodes
V,W=square_legendre(MU,E25,tG)
M1=W*mp.inverse(V)
M1f=np.array([[float(M1[i,j]) for j in range(24)] for i in range(24)])
print("Gauss nodes: |M_legendre - M_ml_matrix|_max = %.3e"%np.abs(M1f-Mref).max())
print("  Lambda legendre=%.4e ref=%.4e"%(np.abs(M1f).sum(1).max(), np.abs(Mref).sum(1).max()))
# graded nodes
with mp.workdps(80):
    nodesB=[((1-mp.cos(mp.pi*k/23))/2)**(1/mp.mpf(MU)) for k in range(1,25)]
    r=(2-mp.mpf(MU))/mp.mpf(MU)
    nodesB2=[(mp.mpf(k)/24)**r for k in range(1,25)]
for name,nodes in [("B graded",nodesB),("B2 mesh",nodesB2)]:
    t0=time.time()
    V,W=square_legendre(MU,E25,nodes)
    Vd=np.array([[float(V[i,j]) for j in range(24)] for i in range(24)])
    print("%s: cond(V) double=%.3e  (%.0fs to build V,W)"%(name, np.linalg.cond(Vd), time.time()-t0), flush=True)
    try:
        M=W*mp.inverse(V)
        Mf=np.array([[float(M[i,j]) for j in range(24)] for i in range(24)])
        print("  inverse OK Lambda=%.4e sv_min=%.2e"%(np.abs(Mf).sum(1).max(), np.linalg.svd(Mf,compute_uv=False)[-1]), flush=True)
    except Exception as e:
        print("  inverse FAILED:", repr(e), flush=True)
    # QR route
    Q,R=mp.qr(V)
    Mq=W*(mp.inverse(R)*Q.T)
    Mqf=np.array([[float(Mq[i,j]) for j in range(24)] for i in range(24)])
    print("  QR route Lambda=%.4e sv_min=%.2e"%(np.abs(Mqf).sum(1).max(), np.linalg.svd(Mqf,compute_uv=False)[-1]), flush=True)
