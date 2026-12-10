
import numpy as np, mpmath as mp, time, torch
from scipy.special import rgamma

def exponents(mu, N):
    vals = sorted({round(i + j*mu, 12) for i in range(N+2) for j in range(int(N/mu)+3)})
    return vals[:N]

def graded_nodes(K, mu):
    r = max(1.0, 1.0/min(mu, 1.0))
    return [((1 - mp.cos(mp.pi*k/(K-1)))/2)**r for k in range(K)]

def muntz_matrix(mu, N, K=None, dps=80, nodes=None):
    """Caputo D^mu operational matrix, exact on span{t^(i+j mu)}; built at dps digits, returned in float64."""
    with mp.workdps(dps):
        mu_ = mp.mpf(mu); m = int(mp.ceil(mu_))
        E = [mp.mpf(g) if abs(g - round(g)) > 1e-9 else mp.mpf(round(g)) for g in exponents(mu, N)]
        t = [mp.mpf(x) for x in nodes] if nodes is not None else graded_nodes(K or 2*N, mu_)
        K = len(t)
        V = mp.matrix(K, N); W = mp.matrix(K, N)
        for i in range(K):
            for j, g in enumerate(E):
                V[i, j] = t[i]**g if g != 0 else mp.mpf(1)
                if g == int(g) and g < m: W[i, j] = 0
                elif t[i] > 0: W[i, j] = mp.gamma(g+1)/mp.gamma(g+1-mu_)*t[i]**(g-mu_)
                else: W[i, j] = mp.gamma(g+1) if g == mu_ else 0
        Q, R = mp.qr(V)
        Q1 = mp.matrix(K, N); R1 = mp.matrix(N, N)
        for i in range(K):
            for j in range(N): Q1[i, j] = Q[i, j]
        for i in range(N):
            for j in range(N): R1[i, j] = R[i, j]
        M = W*(mp.inverse(R1)*Q1.T)
        return np.array([[float(M[i, j]) for j in range(K)] for i in range(K)]), np.array([float(x) for x in t])

def l1_matrix(t, mu):
    N = len(t); M = np.zeros((N, N)); c = rgamma(2-mu)
    for n in range(1, N):
        k = np.arange(n)
        w = c*((t[n]-t[k])**(1-mu) - (t[n]-t[k+1])**(1-mu))/(t[k+1]-t[k])
        np.add.at(M[n], k+1, w); np.add.at(M[n], k, -w)
    return M

def graded_np(K, mu):
    r = (2-mu)/mu
    return (np.arange(K)/(K-1))**r

def ml(t, mu, K=200):
    z = -np.asarray(t, float)**mu
    return sum(z**k*rgamma(mu*k+1) for k in range(K))

class Net(torch.nn.Module):
    def __init__(s, mu, width=32, depth=3):
        super().__init__(); s.mu = mu
        L = [torch.nn.Linear(2, width), torch.nn.Tanh()]
        for _ in range(depth-1): L += [torch.nn.Linear(width, width), torch.nn.Tanh()]
        s.f = torch.nn.Sequential(*L, torch.nn.Linear(width, 1))
    def forward(s, t):                       # hard initial condition(s): u = 1 + t^mu g(t, t^mu)
        tm = t**s.mu
        return 1 + tm*s.f(torch.stack([t, tm], -1)).squeeze(-1)

def train(mu, M, t, problem, seed, adam=4000, lbfgs=500, rounds=1, lr=1e-3, u_data=None, t_data=None):
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    net = Net(mu)
    Mt = torch.tensor(M); tt = torch.tensor(t)
    f = torch.tensor(-ml(t, mu) + ml(t, mu)**2) if problem == 'nonlinear' else None
    def loss():
        u = net(tt); Du = Mt@u
        r = Du + u if problem == 'linear' else Du + u**2 - f
        return (r[1:]**2).mean()             # node t=0 left out for every method (u(0) is exact by construction)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2)**(1/adam))  # lr decays 100x over Adam
    t0 = time.perf_counter()
    for _ in range(adam):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sched.step()
    t_adam = time.perf_counter() - t0
    opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16, history_size=50, line_search_fn='strong_wolfe')
    def closure():
        opt2.zero_grad(); L = loss(); L.backward(); return L
    for _ in range(rounds):
        opt2.step(closure)
    total = time.perf_counter() - t0
    te = np.linspace(0, 1, 1001)
    with torch.no_grad(): ue = net(torch.tensor(te)).numpy()
    err = np.abs(ue - ml(te, mu))
    return dict(maxerr=err.max(), rel_l2=np.linalg.norm(err)/np.linalg.norm(ml(te, mu)), final_loss=float(loss().detach()), ms_per_adam_epoch=1e3*t_adam/adam, total_s=total)
