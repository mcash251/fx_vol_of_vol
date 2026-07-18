# -*- coding: utf-8 -*-
"""
ml_nn.py — Neural Network (MLP) add-on for ml_pipeline.py
==========================================================
Runs a walk-forward MLP on the same features as XGBoost, then appends
nn_lp and nn_ls methods to ml_oos_results.csv and rebuilds the dashboard.

Usage: python ml_nn.py
"""
import json, logging, re, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT       = Path(__file__).resolve().parent
FEAT_FILE  = ROOT / "ml_features.csv"
OOS_FILE   = ROOT / "ml_oos_results.csv"
DASH_FILE  = ROOT / "ml_portfolio_backtest.html"
TRAIN_MONTHS = 12

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger("ml_nn")

# ── Optimisers (copied from ml_pipeline.py) ───────────────────────────────────
STRESS_LIMIT = 1_000_000

def lp_stress(pred_df):
    cands = pred_df[pred_df['pred_y'] < 0].nsmallest(30, 'pred_y').copy()
    if len(cands) < 2:
        return [], np.array([])
    c  = cands['pred_y'].values
    G  = cands['gamma0'].abs().fillna(0).values
    V  = cands['vega0'].abs().fillna(0).values
    su = cands['stress_up'].abs().values
    sd = cands['stress_dn'].abs().values
    A  = np.vstack([G, V, su, sd])
    b  = np.array([60_000, 250_000, STRESS_LIMIT, STRESS_LIMIT])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0,1)]*len(cands), method='highs')
    if res.success and res.x.max() > 0.05:
        mask = res.x > 0.05
        return cands.iloc[mask]['option_id'].tolist(), res.x[mask]
    return [], np.array([])

def lp_long_short(pred_df, stress_limit=3_000_000, max_weight=1,
                  gamma_limit=60_000, vega_limit=250_000, n_cands=30):
    neg = pred_df[pred_df['pred_y'] < 0]
    pos = pred_df[pred_df['pred_y'] > 0]
    shorts = (neg.nsmallest(n_cands, 'pred_y') if n_cands else neg).copy()
    longs  = (pos.nlargest(n_cands,  'pred_y') if n_cands else pos).copy()
    if len(shorts) < 2:
        return [], np.array([])
    ns, nl = len(shorts), len(longs)
    c_s = shorts['pred_y'].values
    c_l = -longs['pred_y'].values if nl > 0 else np.array([])
    c   = np.concatenate([c_s, c_l]) if nl > 0 else c_s
    def _a(col, df): return df[col].fillna(0).values
    g_s  = np.abs(_a('gamma0', shorts)); v_s  = np.abs(_a('vega0', shorts))
    su_s = _a('stress_up', shorts);      sd_s = _a('stress_dn', shorts)
    if nl > 0:
        g_l  = np.abs(_a('gamma0', longs));  v_l  = np.abs(_a('vega0', longs))
        su_l = _a('stress_up', longs);        sd_l = _a('stress_dn', longs)
        row_g = np.concatenate([g_s, g_l]); row_v = np.concatenate([v_s, v_l])
        row_su = np.concatenate([-su_s, su_l])
        row_sd = np.concatenate([-sd_s, sd_l])
    else:
        row_g = g_s; row_v = v_s; row_su = -su_s; row_sd = -sd_s
    A_ub = np.array([row_g, row_v, row_su, row_sd])
    b_ub = np.array([gamma_limit, vega_limit, stress_limit, stress_limit])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(0, max_weight)]*(ns+nl), method='highs')
    if not res.success or res.x.max() < max_weight*0.05:
        return [], np.array([])
    thresh = max_weight * 0.05
    x_s = res.x[:ns]; x_l = res.x[ns:] if nl > 0 else np.array([])
    oids, wts = [], []
    for i, oid in enumerate(shorts['option_id']):
        if x_s[i] > thresh: oids.append(oid); wts.append(-x_s[i])
    if nl > 0:
        for i, oid in enumerate(longs['option_id']):
            if x_l[i] > thresh: oids.append(oid); wts.append(+x_l[i])
    return oids, np.array(wts)

# ── Walk-forward MLP ──────────────────────────────────────────────────────────
def run_nn_backtest(feat, dpnl):
    FEATURES = [c for c in feat.columns if c not in
                ['option_id','dtYMD','date','currency','target_21d',
                 'totalpnl_usd','usd_base','ym']]
    feat = feat.copy()
    feat['date'] = pd.to_datetime(feat['date'].astype(str))
    feat['ym']   = feat['date'].dt.to_period('M')
    months = sorted(feat['ym'].unique())
    oos_start = TRAIN_MONTHS
    log.info("MLP walk-forward: %d OOS windows", len(months) - oos_start)
    oos_rows = []

    for i, oos_m in enumerate(months[oos_start:]):
        oos_idx     = months.index(oos_m)
        train_end   = months[oos_idx - 1]
        train_start = months[oos_idx - TRAIN_MONTHS]
        tr  = feat[(feat['ym'] >= train_start) & (feat['ym'] <= train_end)].dropna(subset=['target_21d']+FEATURES)
        ood = feat[feat['ym'] == oos_m].dropna(subset=FEATURES)
        if len(tr) < 100 or len(ood) == 0:
            continue

        # Train MLP: lbfgs with single hidden layer — fast on CPU
        scaler = StandardScaler()
        Xtr = scaler.fit_transform(tr[FEATURES].fillna(0).values)
        Xod = scaler.transform(ood[FEATURES].fillna(0).values)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            nn = MLPRegressor(hidden_layer_sizes=(8,), solver='lbfgs',
                              max_iter=15, random_state=42)
            nn.fit(Xtr, tr['target_21d'].values)
        ood = ood.copy()
        ood['pred_y'] = nn.predict(Xod)

        first_day = feat[feat['ym']==oos_m]['date'].min()
        pred_day  = ood[ood['date'] == first_day].copy()
        if len(pred_day) == 0:
            pred_day = ood.groupby('option_id').first().reset_index()

        pd_ = pred_day.set_index('option_id')
        def _tc(oids, wts):
            return sum(float(pd_.loc[o,'tc_per_option']) * abs(float(wts[k]))
                       for k, o in enumerate(oids) if o in pd_.index)

        # nn_lp: LP short-only with MLP signal
        nn_lp_oids, nn_lp_wts = lp_stress(pred_day)
        # nn_ls: LP long/short with MLP signal, $3M stress
        nn_ls_oids, nn_ls_wts = lp_long_short(pred_day, stress_limit=3_000_000,
                                               max_weight=1, n_cands=30)

        nn_methods = {'nn_lp': (nn_lp_oids, nn_lp_wts),
                      'nn_ls': (nn_ls_oids, nn_ls_wts)}

        for mname, (oids, wts) in nn_methods.items():
            if oids:
                oos_rows.append({'date': first_day, 'method': mname,
                                 'pnl': -_tc(oids, wts), 'n_pos': len(oids), 'type': 'tc'})

        ood_dates = sorted(ood['date'].unique())
        period_pnl = dpnl[(dpnl['date'] >= ood_dates[0]) & (dpnl['date'] <= ood_dates[-1])]
        for dt in ood_dates:
            day_pnl = period_pnl[period_pnl['date']==dt].set_index('option_id')['totalpnl_usd']
            for mname, (oids, wts) in nn_methods.items():
                if not oids: continue
                # nn_lp is short-only; nn_ls is signed
                avail = [o for o in oids if o in day_pnl.index]
                if not avail: continue
                aw = np.array([wts[oids.index(o)] for o in avail])
                if mname == 'nn_lp':
                    pnl = -(day_pnl[avail].values * aw).sum()
                else:
                    pnl = (aw * day_pnl[avail].values).sum()
                oos_rows.append({'date': dt, 'method': mname, 'pnl': float(pnl),
                                 'n_pos': len(avail), 'type': 'pnl'})

        if (i+1) % 10 == 0:
            log.info("  Window %d/84 done", i+1)

    return pd.DataFrame(oos_rows)

# ── Dashboard update ──────────────────────────────────────────────────────────
def update_dashboard(full_oos, feat_cols_ref):
    if not DASH_FILE.exists():
        log.warning("Dashboard not found, skipping"); return
    template = DASH_FILE.read_text(encoding='utf-8')
    m = re.search(r'const DATA = (\{.*?\});', template, re.DOTALL)
    if not m:
        log.warning("DATA block not found in dashboard"); return
    data = json.loads(m.group(1))

    colors = {'nn_lp':'#ffa657','nn_ls':'#ff7b72'}
    labels = {'nn_lp':'Neural Net + LP (short-only)','nn_ls':'Neural Net + LP L/S ($3M)'}
    total_days = (full_oos['date'].max() - full_oos['date'].min()).days / 365.25

    for mname in ['nn_lp','nn_ls']:
        sub = full_oos[full_oos['method']==mname].copy().set_index('date').sort_index()
        if sub.empty: continue
        net_daily = sub['pnl'].resample('B').sum().fillna(0)
        pnl_only  = sub[sub['type']=='pnl']['pnl'].resample('B').sum().fillna(0)
        gross = float(sub[sub['type']=='pnl']['pnl'].sum())
        tc    = float(sub[sub['type']=='tc']['pnl'].sum())
        net   = gross + tc
        cum   = net_daily.cumsum()
        dd    = float((cum - cum.cummax()).min())
        sh    = float((net_daily.mean()/net_daily.std())*np.sqrt(252)) if net_daily.std()>0 else 0
        win   = float((net_daily>0).sum()/max((net_daily!=0).sum(),1))
        n_pos = float(sub[sub['type']=='pnl']['n_pos'].mean())
        ann   = sub['pnl'].resample('YE').sum()
        annual = {str(d.year): round(float(v)) for d,v in ann.items()}
        cum_s  = [[str(d.date()), round(float(v))]
                  for d,v in cum.resample('ME').last().dropna().items()]
        data['methods'][mname] = {
            'label': labels[mname], 'color': colors[mname],
            'gross': round(gross), 'tc': round(tc), 'net': round(net),
            'sharpe_net': round(sh,2), 'sharpe_gross': round(sh,2),
            'max_dd': round(dd), 'win_rate': round(win,4), 'n_pos': round(n_pos,1),
            'annual': annual, 'cum_series': cum_s,
        }
        log.info("  %-10s  gross=%+.0f  tc=%+.0f  net=%+.0f  sharpe=%.2f",
                 mname, gross, tc, net, sh)

    json_str = json.dumps(data, separators=(',',':'))
    new_html = re.sub(r'const DATA = \{.*?\};', lambda _: f'const DATA = {json_str};',
                      template, flags=re.DOTALL)
    DASH_FILE.write_text(new_html, encoding='utf-8')
    log.info("Dashboard updated")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import time
    t0 = time.perf_counter()

    log.info("Loading features from %s", FEAT_FILE)
    feat = pd.read_csv(FEAT_FILE, parse_dates=['date'])
    log.info("  %d rows, %d options", len(feat), feat['option_id'].nunique())

    log.info("Loading daily P&L lookup...")
    dpnl = pd.read_csv(ROOT / "ml_daily_pnl.csv", parse_dates=['date'])

    nn_oos = run_nn_backtest(feat, dpnl)
    log.info("MLP backtest done: %d records", len(nn_oos))

    # Merge with existing XGBoost results
    existing = pd.read_csv(OOS_FILE, parse_dates=['date'])
    existing = existing[~existing['method'].isin(['nn_lp','nn_ls'])]
    full_oos = pd.concat([existing, nn_oos], ignore_index=True)
    full_oos.to_csv(OOS_FILE, index=False)
    log.info("OOS results saved: %d total records", len(full_oos))

    update_dashboard(full_oos, feat.columns.tolist())

    for m in ['nn_lp','nn_ls']:
        sub  = nn_oos[nn_oos['method']==m]
        if sub.empty: continue
        gross = sub[sub['type']=='pnl']['pnl'].sum()
        tc    = sub[sub['type']=='tc']['pnl'].sum()
        log.info("  %-10s  gross=%+.0f  tc=%+.0f  net=%+.0f",
                 m, gross, tc, gross+tc)

    log.info("Done in %.1fs", time.perf_counter()-t0)
