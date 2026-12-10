"""Aggregate the step-7 campaign: summary tables (median, IQR, mean±sd, success rate) per experiment."""
import glob, numpy as np, pandas as pd


def load():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('fractional_matrices/campaign/worker*.csv'))], ignore_index=True)
    d['label'] = d.method + ' ' + d.K.astype(str) + np.where(d.get('extra', pd.Series(['[]'] * len(d))).fillna('[]').astype(str).str.contains('0.33'), ' +t^(1/3)', '')
    d['mu'] = d.mu.round(4)
    return d


def summary(d):
    fw = d[d.exp != 'identify_mu']
    g = fw.groupby(['exp', 'mu', 'label'])
    s = g.maxerr.agg(n='count', median='median', q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75),
                     worst='max', mean='mean', sd='std').reset_index()
    s['ms_per_epoch'] = g.ms_per_adam_epoch.median().values
    s['total_s_median'] = g.total_s.median().values
    iden = d[d.exp == 'identify_mu']
    if iden.empty or 'noise' not in iden: return s, pd.DataFrame()
    gi = iden.groupby(['mu', 'noise', 'label'])
    si = gi.rel_err_pct.agg(n='count', mean='mean', sd='std', median='median', worst='max').reset_index()
    si['mu_hat_mean'] = gi.mu_hat.mean().values
    si['total_s_median'] = gi.total_s.median().values
    return s, si
