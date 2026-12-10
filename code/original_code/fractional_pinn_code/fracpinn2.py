"""Harder tests (point 2) and the time-fractional diffusion PDE (point 5)."""
import numpy as np, mpmath as mp, time, torch
from scipy.special import rgamma, gamma
import fracpinn
from fracpinn import l1_matrix, graded_np, ml


# ---------- Müntz matrix with a user-given exponent set ----------
def exponent_set(mu, N, extra=(), gap=0.1):
    """N smallest values of b + i + j*mu (b in {0} U extra); integers always kept, and a
    non-integer exponent closer than `gap` to one already kept is dropped (near-duplicate
    exponents make the basis nearly collinear; see step5_exponent_gap_check.csv)."""
    cand = sorted({round(b + i + j * mu, 12) for b in (0.0, *extra)
                   for i in range(N + 2) for j in range(int(N / mu) + 3)})
    out = []
    for g in cand:
        if abs(g - round(g)) < 1e-9 or all(abs(g - h) >= gap for h in out): out.append(g)
        if len(out) == N: break
    return out


def muntz_matrix_E(mu, E, K=None, dps=80):
    N = len(E)
    with mp.workdps(dps):
        mu_ = mp.mpf(mu); m = int(mp.ceil(mu_))
        Em = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g) for g in E]
        t = fracpinn.graded_nodes(K or 2 * N, mu_)
        K = len(t)
        V = mp.matrix(K, N); W = mp.matrix(K, N)
        for i in range(K):
            for j, g in enumerate(Em):
                V[i, j] = t[i] ** g if g != 0 else mp.mpf(1)
                if g == int(g) and g < m: W[i, j] = 0
                elif t[i] > 0: W[i, j] = mp.gamma(g + 1) / mp.gamma(g + 1 - mu_) * t[i] ** (g - mu_)
                else: W[i, j] = mp.gamma(g + 1) if abs(g - mu_) < 1e-9 else 0
        Q, R = mp.qr(V)
        Q1 = mp.matrix(K, N); R1 = mp.matrix(N, N)
        for i in range(K):
            for j in range(N): Q1[i, j] = Q[i, j]
        for i in range(N):
            for j in range(N): R1[i, j] = R[i, j]
        M = W * (mp.inverse(R1) * Q1.T)
        return np.array([[float(M[i, j]) for j in range(K)] for i in range(K)]), np.array([float(x) for x in t])


# ---------- generic network: u = 1 + g(phi(t)) - g(phi(0)), phi = (t^e for e in feats) ----------
class NetF(torch.nn.Module):
    def __init__(s, feats, width=32, depth=3):
        super().__init__(); s.feats = feats
        L = [torch.nn.Linear(len(feats), width), torch.nn.Tanh()]
        for _ in range(depth - 1): L += [torch.nn.Linear(width, width), torch.nn.Tanh()]
        s.f = torch.nn.Sequential(*L, torch.nn.Linear(width, 1))

    def phi(s, t): return torch.stack([t ** e for e in s.feats], -1)

    def forward(s, t):
        z = torch.zeros(1, dtype=t.dtype)
        return 1 + (s.f(s.phi(t)) - s.f(s.phi(z))).squeeze(-1)


# ---------- test problems ----------
def u_hard(t): t = np.asarray(t, float); return 1 + t ** (1 / 3) + np.sin(2 * t)


def Du_hard(t, mu):
    t = np.asarray(t, float); tp = np.where(t > 0, t, 1.0)
    d = gamma(4 / 3) * rgamma(4 / 3 - mu) * tp ** (1 / 3 - mu)
    d = d + sum((-1) ** k * 2 ** (2 * k + 1) * tp ** (2 * k + 1 - mu) * rgamma(2 * k + 2 - mu) for k in range(40))
    return np.where(t > 0, d, np.nan)


def _fit(net, loss, adam, lbfgs, rounds, lr):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2) ** (1 / adam))
    t0 = time.perf_counter()
    for _ in range(adam):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sch.step()
    ta = time.perf_counter() - t0
    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16,
                           history_size=50, line_search_fn='strong_wolfe')

    def cl():
        o2.zero_grad(); L = loss(); L.backward(); return L
    for _ in range(rounds): o2.step(cl)
    return ta, time.perf_counter() - t0


def train_ode(problem, mu, M, t, feats, seed, adam=10000, lbfgs=500, rounds=3, lr=1e-3):
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    net = NetF(feats)
    Mt, tt = torch.tensor(M), torch.tensor(t)
    if problem == 'hard':
        f = torch.tensor(np.nan_to_num(Du_hard(t, mu) + u_hard(t) ** 2))
        exact = u_hard
    else:
        f = None; exact = lambda s: ml(s, mu)

    def loss():
        u = net(tt); r = Mt @ u + (u ** 2 - f if problem == 'hard' else u)
        return (r[1:] ** 2).mean()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2) ** (1 / adam))
    t0 = time.perf_counter()
    for _ in range(adam):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sch.step()
    ta = time.perf_counter() - t0
    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16,
                           history_size=50, line_search_fn='strong_wolfe')

    def cl():
        o2.zero_grad(); L = loss(); L.backward(); return L
    for _ in range(rounds): o2.step(cl)
    te = np.linspace(0, 1, 1001)
    with torch.no_grad(): ue = net(torch.tensor(te)).numpy()
    err = np.abs(ue - exact(te))
    return dict(maxerr=err.max(), rel_l2=np.linalg.norm(err) / np.linalg.norm(exact(te)),
                final_loss=float(loss().detach()), ms_per_adam_epoch=1e3 * ta / adam,
                total_s=time.perf_counter() - t0)


# ---------- time-fractional diffusion: D_t^mu u = u_xx, u(x,0)=sin(pi x), u(0,t)=u(1,t)=0 ----------
def cheb_D2(n):
    """Second-derivative matrix on n Chebyshev-Gauss-Lobatto points mapped to [0,1]."""
    k = np.arange(n); x = np.cos(np.pi * k / (n - 1))
    c = np.ones(n); c[0] = c[-1] = 2; c *= (-1) ** k
    X = np.tile(x, (n, 1)).T
    D = np.outer(c, 1 / c) / (X - X.T + np.eye(n)); D -= np.diag(D.sum(1))
    xs = (1 - x) / 2                       # increasing in [0,1]; d/dxs = -2 d/dx
    D1 = -2 * D
    return xs, D1 @ D1


def ml_big(z, mu, dps=60):
    with mp.workdps(dps):
        return float(mp.nsum(lambda k: mp.mpf(z) ** k / mp.gamma(mu * k + 1), [0, mp.inf]))


def exact_pde(x, t, mu):
    E = np.array([ml_big(-np.pi ** 2 * ti ** mu, mu) for ti in t])
    return np.outer(E, np.sin(np.pi * x))           # shape (len t, len x)


class NetPDE(torch.nn.Module):
    def __init__(s, mu, width=32, depth=3):
        super().__init__(); s.mu = mu
        L = [torch.nn.Linear(3, width), torch.nn.Tanh()]
        for _ in range(depth - 1): L += [torch.nn.Linear(width, width), torch.nn.Tanh()]
        s.f = torch.nn.Sequential(*L, torch.nn.Linear(width, 1))

    def forward(s, X, T):                            # hard IC and BC
        tm = T ** s.mu
        g = s.f(torch.stack([X, T, tm], -1)).squeeze(-1)
        return torch.sin(np.pi * X) + X * (1 - X) * tm * g


def muntz_matrix_r(mu, N, r, dps=80):
    """Müntz matrix on K=2N nodes ((1-cos)/2)^r, exponents from exponent_set (gap rule)."""
    E = exponent_set(mu, N)
    with mp.workdps(dps):
        nodes = [((1 - mp.cos(mp.pi * k / (2 * N - 1))) / 2) ** r for k in range(2 * N)]
    return muntz_matrix_nodes(mu, E, nodes, dps)


def muntz_matrix_nodes(mu, E, nodes, dps=80):
    N = len(E)
    with mp.workdps(dps):
        mu_ = mp.mpf(mu); m = int(mp.ceil(mu_))
        Em = [mp.mpf(round(g)) if abs(g - round(g)) < 1e-9 else mp.mpf(g) for g in E]
        t = [mp.mpf(x) for x in nodes]; K = len(t)
        V = mp.matrix(K, N); W = mp.matrix(K, N)
        for i in range(K):
            for j, g in enumerate(Em):
                V[i, j] = t[i] ** g if g != 0 else mp.mpf(1)
                if g == int(g) and g < m: W[i, j] = 0
                elif t[i] > 0: W[i, j] = mp.gamma(g + 1) / mp.gamma(g + 1 - mu_) * t[i] ** (g - mu_)
                else: W[i, j] = mp.gamma(g + 1) if abs(g - mu_) < 1e-9 else 0
        Q, R = mp.qr(V)
        Q1 = mp.matrix(K, N); R1 = mp.matrix(N, N)
        for i in range(K):
            for j in range(N): Q1[i, j] = Q[i, j]
        for i in range(N):
            for j in range(N): R1[i, j] = R[i, j]
        M = W * (mp.inverse(R1) * Q1.T)
        return np.array([[float(M[i, j]) for j in range(K)] for i in range(K)]), np.array([float(x) for x in t])


def train_pde(mu, Mt_np, t, nx, seed, adam=6000, lbfgs=500, rounds=2, lr=1e-3, rowscale=False):
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    x, D2 = cheb_D2(nx)
    net = NetPDE(mu)
    T, X = np.meshgrid(t, x, indexing='ij')         # (K_t, n_x)
    Tt, Xt = torch.tensor(T), torch.tensor(X)
    Mt, D2t = torch.tensor(Mt_np), torch.tensor(D2)
    rn = np.abs(Mt_np).sum(1)
    w = torch.tensor(np.minimum(1.0, np.median(rn) / np.maximum(rn, 1e-300)) if rowscale else np.ones(len(t)))

    def loss():
        U = net(Xt, Tt)                              # (K_t, n_x)
        R = (Mt @ U - U @ D2t.T) * w[:, None]        # D_t^mu U - U_xx, rows optionally scaled down to the median row size
        return (R[1:, 1:-1] ** 2).mean()             # t=0 and the boundary are exact by construction
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2) ** (1 / adam))
    t0 = time.perf_counter()
    for _ in range(adam):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sch.step()
    ta = time.perf_counter() - t0
    o2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14, tolerance_change=1e-16,
                           history_size=50, line_search_fn='strong_wolfe')

    def cl():
        o2.zero_grad(); L = loss(); L.backward(); return L
    for _ in range(rounds): o2.step(cl)
    xe = np.linspace(0, 1, 101); te = np.linspace(0, 1, 101)
    Te, Xe = np.meshgrid(te, xe, indexing='ij')
    with torch.no_grad(): Ue = net(torch.tensor(Xe), torch.tensor(Te)).numpy()
    Ux = exact_pde(xe, te, mu)
    err = np.abs(Ue - Ux)
    return dict(maxerr=err.max(), rel_l2=np.linalg.norm(err) / np.linalg.norm(Ux),
                final_loss=float(loss().detach()), ms_per_adam_epoch=1e3 * ta / adam,
                total_s=time.perf_counter() - t0)
