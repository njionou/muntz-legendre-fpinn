"""Full campaign (step 7): 10 seeds, Müntz–Legendre vs L1 and L1-2 baselines; identification of mu with 10 noise draws.

Run as: worker(i, n) in n parallel processes; each resumes from its own CSV.
"""
import os, sys, time, json, numpy as np, pandas as pd, torch
from scipy.optimize import minimize_scalar
import fracpinn, fracpinn2 as F, muntzleg as MLg, l12

S2 = 1 / np.sqrt(2)
SEEDS = range(10)
OUT = 'fractional_matrices/campaign'


# ---------------- matrices ----------------
_cache = {}
def matrix(method, mu, K, extra=()):
    key = (method, round(mu, 6), K, extra)
    if key in _cache: return _cache[key]
    if method == 'MLeg':                      # Müntz–Legendre at the K zeros of L_K; inactive t=0 row prepended
        M, t = MLg.ml_matrix(mu, F.exponent_set(mu, K + 1, extra))[:2]
        M0 = np.zeros((K + 1, K + 1)); M0[1:, 1:] = M
        res = (M0, np.concatenate([[0.0], t]))
    elif method == 'L1':
        t = fracpinn.graded_np(K, mu); res = (fracpinn.l1_matrix(t, mu), t)
    elif method == 'L1-2':
        t = l12.graded_l12(K, mu); res = (l12.l12_matrix(t, mu), t)
    _cache[key] = res
    return res


# ---------------- jobs ----------------
def jobs():
    J = []
    base = [('L1', 48), ('L1', 512), ('L1-2', 48), ('L1-2', 512)]
    for mu in [0.3, 0.5, 0.7, S2, 1.5]:
        for meth, K in [('MLeg', 24)] + (base if mu < 1 else []):
            for s in SEEDS: J.append(dict(exp='ode_linear', mu=mu, method=meth, K=K, seed=s))
    for mu in [0.5, 0.7]:
        for meth, K in [('MLeg', 24)] + base:
            for s in SEEDS: J.append(dict(exp='ode_nonlinear', mu=mu, method=meth, K=K, seed=s))
    for mu in [0.5, S2]:
        for meth, K, ex in [('MLeg', 24, ()), ('MLeg', 24, (1/3,))] + [(m, k, ()) for m, k in base]:
            for s in SEEDS: J.append(dict(exp='ode_singular_t13', mu=mu, method=meth, K=K, extra=list(ex), seed=s))
    for mu in [0.5, 0.7]:
        for meth, K in [('MLeg', 24), ('L1', 48), ('L1', 256), ('L1-2', 48), ('L1-2', 256)]:
            for s in SEEDS: J.append(dict(exp='pde', mu=mu, method=meth, K=K, seed=s))
    for mu in [0.5, 0.7]:
        for noise, draws in [(0.0, [0]), (0.01, range(10)), (0.05, range(10))]:
            for meth, K in [('MLeg', 24), ('L1-2', 512)]:
                for dr in draws: J.append(dict(exp='identify_mu', mu=mu, method=meth, K=K, noise=noise, seed=dr))
    # added after the first pass: L1 at 512 points as a second identification baseline (appended so earlier indices are unchanged)
    for mu in [0.5, 0.7]:
        for noise, draws in [(0.0, [0]), (0.01, range(10)), (0.05, range(10))]:
            for dr in draws: J.append(dict(exp='identify_mu', mu=mu, method='L1', K=512, noise=noise, seed=dr))
    return J


def key(j): return json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in j.items()}, sort_keys=True)


# ---------------- identification ----------------
def identify(mu_true, noise, method, K, draw, n_data=100):
    rng = np.random.default_rng(draw)
    t_d = np.linspace(0, 1, n_data + 1)[1:]
    y = fracpinn.ml(t_d, mu_true); y_d = y + noise * np.abs(y) * rng.standard_normal(n_data)
    td, yd = torch.tensor(t_d), torch.tensor(y_d)

    def J(mu):
        M, t = matrix(method, mu, K)
        torch.manual_seed(0); net = fracpinn.Net(mu); Mt, tt = torch.tensor(M), torch.tensor(t)
        def loss():
            u = net(tt); r = Mt @ u + u
            return ((net(td) - yd) ** 2).mean() + (r[1:] ** 2).mean()
        F._fit(net, loss, 3000, 300, 1, 1e-3)
        return float(loss().detach())
    t0 = time.perf_counter(); n = [0]
    def Jc(mu): n[0] += 1; return J(mu)
    res = minimize_scalar(Jc, bounds=(0.2, 0.95), method='bounded', options=dict(xatol=1e-3))
    return dict(mu_hat=res.x, rel_err_pct=100 * abs(res.x - mu_true) / mu_true, evals=n[0], total_s=time.perf_counter() - t0)


# ---------------- runner ----------------
def run(j):
    torch.set_default_dtype(torch.float64)
    mu, meth, K, s = j['mu'], j['method'], j['K'], j['seed']
    if j['exp'] == 'identify_mu':
        return identify(mu, j['noise'], meth, K, s)
    M, t = matrix(meth, mu, K, tuple(j.get('extra', ())))
    if j['exp'] == 'ode_linear':
        return fracpinn.train(mu, M, t, 'linear', s, adam=10000, rounds=3)
    if j['exp'] == 'ode_nonlinear':
        return fracpinn.train(mu, M, t, 'nonlinear', s, adam=10000, rounds=3)
    if j['exp'] == 'ode_singular_t13':
        return F.train_ode('hard', mu, M, t, [1, mu, 1 / 3], s)
    if j['exp'] == 'pde':
        return F.train_pde(mu, M, t, 20, s)


def worker(i, n):
    torch.set_num_threads(1)
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/worker{i}.csv'
    done = set(pd.read_csv(path)['key']) if os.path.exists(path) else set()
    rows = pd.read_csv(path).to_dict('records') if os.path.exists(path) else []
    J = [j for idx, j in enumerate(jobs()) if idx % n == i]
    for j in J:
        k = key(j)
        if k in done: continue
        try:
            r = run(j)
        except Exception as e:
            r = dict(error=repr(e)[:300])
        rows.append(dict(key=k, **{a: (str(b) if isinstance(b, list) else b) for a, b in j.items()}, **r))
        pd.DataFrame(rows).to_csv(path, index=False)
    print(f'worker {i}: done {len(J)} jobs')
