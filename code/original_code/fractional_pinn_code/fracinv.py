"""Step 4: identify the fractional order mu from noisy data (profile approach).

For a candidate mu, a PINN is trained from a fixed seed on
    loss = mean((u(t_d) - y_d)^2) + mean(residual^2),
with the residual D^mu u + u computed by the chosen operational matrix.
The identified mu minimises the trained loss (bounded Brent search).
"""
import numpy as np, torch, time
from scipy.optimize import minimize_scalar
import fracpinn


def fit_loss(mu, method, t_d, y_d, seed=0, adam=3000, lbfgs=300, K=48):
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    if method == 'Muntz':
        M, t = fracpinn.muntz_matrix(mu, K // 2)
    else:
        t = fracpinn.graded_np(K, mu); M = fracpinn.l1_matrix(t, mu)
    net = fracpinn.Net(mu)
    Mt, tt = torch.tensor(M), torch.tensor(t)
    td, yd = torch.tensor(t_d), torch.tensor(y_d)

    def loss():
        u = net(tt); r = Mt @ u + u
        return ((net(td) - yd) ** 2).mean() + (r[1:] ** 2).mean()

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=(1e-2) ** (1 / adam))
    for _ in range(adam):
        opt.zero_grad(); L = loss(); L.backward(); opt.step(); sched.step()
    opt2 = torch.optim.LBFGS(net.parameters(), max_iter=lbfgs, tolerance_grad=1e-14,
                             tolerance_change=1e-16, history_size=50, line_search_fn='strong_wolfe')

    def closure():
        opt2.zero_grad(); L = loss(); L.backward(); return L
    opt2.step(closure)
    return float(loss().detach())


def identify(mu_true, noise, method, K=48, n_data=100, seed=0, bounds=(0.2, 0.95)):
    rng = np.random.default_rng(seed)
    t_d = np.linspace(0, 1, n_data + 1)[1:]
    y = fracpinn.ml(t_d, mu_true)
    y_d = y + noise * np.abs(y) * rng.standard_normal(n_data)
    trace = []
    t0 = time.perf_counter()

    def J(mu):
        v = fit_loss(mu, method, t_d, y_d, K=K)
        trace.append((mu, v)); return v
    res = minimize_scalar(J, bounds=bounds, method='bounded', options=dict(xatol=1e-3))
    return dict(mu_true=mu_true, noise=noise, method=method, K=K, mu_hat=res.x,
                rel_err_pct=100 * abs(res.x - mu_true) / mu_true, evals=len(trace),
                time_s=time.perf_counter() - t0), trace
