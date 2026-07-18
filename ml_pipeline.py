# -*- coding: utf-8 -*-
"""
ml_pipeline.py — XGBoost Walk-Forward ML Portfolio Pipeline
=============================================================

Rebuilds the ML feature matrix from data.csv, runs the walk-forward
XGBoost backtest, and updates ml_portfolio_backtest.html.

Called automatically by pipeline.py after fast_backtest.py updates data.csv.

Usage
-----
  python ml_pipeline.py                  # full rebuild
  python ml_pipeline.py --skip-features  # use existing ml_features.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent
FEATURES_FILE  = ROOT / "ml_features.csv"
DAILY_PNL_FILE = ROOT / "ml_daily_pnl.csv"
OOS_FILE       = ROOT / "ml_oos_results.csv"
DASH_FILE      = ROOT / "ml_portfolio_backtest.html"
DATA_FILE      = ROOT / "data.csv"

# Last date with real continuous market data in data.csv.
# Auto-detects the end of the historical daily series (no gaps > 5 business days).
# Rows in data.csv beyond this are synthetic forward-filled placeholders.
def _real_data_cutoff():
    import sqlite3
    try:
        from config import db_path as _db
    except ImportError:
        _db = str(ROOT / "fx.db")
    try:
        conn = sqlite3.connect(_db)
        # Find last date of the contiguous historical series in sabr_cube
        # (gap > 5 bdays means forward-fill territory started)
        dates = pd.read_sql_query(
            "SELECT DISTINCT date FROM sabr_cube ORDER BY date", conn
        )['date'].astype(int).tolist()
        conn.close()
        cutoff = dates[0]
        for i in range(1, len(dates)):
            gap = (datetime.strptime(str(dates[i]), '%Y%m%d') -
                   datetime.strptime(str(dates[i-1]), '%Y%m%d')).days
            if gap > 7:   # break in the series
                break
            cutoff = dates[i]
        return cutoff
    except Exception:
        return 20251202

from datetime import datetime as _dt
REAL_DATA_CUTOFF = _real_data_cutoff()

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger("ml_pipeline")

STRESS_LIMIT = 1_000_000
NOTIONAL     = 1_000_000
TRAIN_MONTHS = 6

# ── SABR + B76 helpers ────────────────────────────────────────────────────────
def sabr_v_vec(al, ro, nu, F, K, T):
    al,ro,nu,F,K,T = [np.asarray(x, float) for x in (al,ro,nu,F,K,T)]
    atm = np.abs(F-K) < 1e-8*F
    z = np.where(atm, 1e-9, nu/np.clip(al,1e-10,None)*np.log(np.where(atm,1.0,F/np.where(atm,F,K))))
    sq = np.sqrt(np.clip(1-2*ro*z+z**2, 1e-12, None))
    x  = np.where(atm, 1e-9, np.log((sq+z-ro)/np.clip(1-ro, 1e-10, None)))
    adj = 1 + (ro*al*nu/4 + (2-3*ro**2)*nu**2/24)*T
    return np.clip(al * np.where(np.abs(x)<1e-8, 1.0, z/x) * adj, 1e-4, 2.0)

def b76_vec(F, K, T, sig, is_call):
    T = np.clip(T,1e-6,None); sig = np.clip(sig,1e-4,None); sqT = np.sqrt(T)
    d1 = (np.log(F/K)+0.5*sig**2*T)/(sig*sqT); d2 = d1-sig*sqT
    return np.where(is_call, F*norm.cdf(d1)-K*norm.cdf(d2), K*norm.cdf(-d2)-F*norm.cdf(-d1))


# ── Step 1: Build feature matrix ──────────────────────────────────────────────
def build_features(data_file: Path) -> pd.DataFrame:
    log.info("Building feature matrix from %s", data_file)
    raw = pd.read_csv(data_file)
    raw = raw[raw['dtYMD'] <= REAL_DATA_CUTOFF]
    log.info("  Raw rows: %d (through %d)", len(raw), REAL_DATA_CUTOFF)

    # data.csv value columns are stored in USD for ALL pairs since the
    # 2026-07-08 unit fix (patch_panel_units_greeks.py) — no conversion needed.
    raw['usd_base'] = raw['currency'].isin(['USDJPY','USDCAD'])
    raw['totalpnl_usd'] = raw['totalpnl']
    raw['price_usd']    = raw['price']

    # Deduplicate
    raw = raw.drop_duplicates(subset=['option_id','dtYMD']).copy()

    # Corrected 21-day forward realized P&L in USD
    raw = raw.sort_values(['option_id','dtYMD'])
    def forward_21d(s):
        return s.rolling(21, min_periods=5).sum().shift(-21)
    raw['target_21d'] = raw.groupby('option_id')['totalpnl_usd'].transform(forward_21d)

    # Features
    raw['is_call']    = (raw['option_type'].str.upper() == 'C').astype(float)
    raw['abs_delta']  = raw['delta'].abs()
    raw['T1']         = raw['term']
    raw['al0']        = raw['alpha'];  raw['ro0'] = raw['rho'];  raw['nu0'] = raw['nu']
    raw['delta0']     = raw['delta']
    # vega in data.csv is already USD for all pairs (2026-07-08 unit fix)
    raw['vega0']      = raw['vega']

    # gamma0 and volga0: stored column is zero everywhere in the DB — compute analytically
    # from SABR-implied vol + B76 Greek formulas.
    # B76 gamma  = N'(d1)/(F*σ*√T)          [Δ per unit-F, per $1M notional, per 1% spot move]
    # B76 volga  = vega × d1×d2/σ            [$ per (1% vol)², per $1M notional]
    _F    = raw['fwd'].values.astype(float)
    _K    = raw['strike'].values.astype(float).clip(1e-6)
    _T    = raw['term'].values.astype(float).clip(1e-4)
    _sig  = sabr_v_vec(raw['al0'].values, raw['ro0'].values, raw['nu0'].values, _F, _K, _T)
    _sqT  = np.sqrt(_T)
    _d1   = (np.log(_F / _K) + 0.5 * _sig**2 * _T) / (_sig * _sqT)
    _d2   = _d1 - _sig * _sqT
    _Npd1 = norm.pdf(_d1)

    # gamma0: Δ per 1% spot move per $1M notional, USD-adjusted
    _graw = _Npd1 / (_F * _sig * _sqT) * NOTIONAL * 0.01
    raw['gamma0'] = np.where(raw['usd_base'].values, _graw / _F, _graw)

    # vega0 (recompute for consistency — very close to stored value)
    _vraw = _F * _Npd1 * _sqT * NOTIONAL * 0.01   # $ per 1% vol
    _vusd = np.where(raw['usd_base'].values, _vraw / _F, _vraw)
    # Use stored vega0 if available and non-trivial (fallback to computed).
    # Stored vega is already USD for all pairs (2026-07-08 unit fix).
    _stored = raw['vega'].values
    raw['vega0'] = np.where(np.abs(_stored) > 1.0, _stored, _vusd)

    # volga0: $ per (1% vol)² per $1M notional, USD-adjusted
    # Note: _vusd is already in USD for both pair types, so _volraw is also USD.
    # Do NOT divide by F again for usd_base pairs (that was a double-correction bug).
    _volraw = _vusd * _d1 * _d2 / _sig * 0.01
    raw['volga0'] = _volraw   # already USD for all currency pairs

    raw['theta0_daily'] = raw['theta_b76'] / 252
    raw['price0_usd'] = raw['price_usd']
    raw['exp_ret_scaled'] = raw.get('expected_ret', np.nan)

    # Strike required for stress
    raw['strike'] = raw['strike']

    # Stress P&L (±10% spot shock, full SABR+B76 revaluation)
    for shock_name, shock in [('stress_up', 0.10), ('stress_dn', -0.10)]:
        nF  = raw['fwd'].values * (1 + shock)
        sig = sabr_v_vec(raw['al0'].values, raw['ro0'].values, raw['nu0'].values,
                         nF, raw['strike'].values, raw['T1'].values)
        pr  = b76_vec(nF, raw['strike'].values, raw['T1'].values, sig, raw['is_call'].values)
        new_usd = np.where(raw['usd_base'].values, pr*NOTIONAL/nF, pr*NOTIONAL)
        dF  = nF - raw['fwd'].values
        dh  = np.where(raw['usd_base'].values,
                       raw['delta0'].values*dF*NOTIONAL/nF,
                       raw['delta0'].values*dF*NOTIONAL)
        raw[shock_name] = -(new_usd - raw['price0_usd'].values) + dh

    # Transaction cost: vol_half_spread × vega0
    # vega0 is in USD per 1% vol change. Half-spread = 0.15 vol points = 0.15% vol.
    VOL_HALF_SPREAD = 0.15
    raw['tc_per_option'] = VOL_HALF_SPREAD * raw['vega0'].abs().fillna(0)

    # Momentum features
    raw['date'] = pd.to_datetime(raw['dtYMD'].astype('Int64').astype(str), format='%Y%m%d', errors='coerce')
    for window, col in [(21,'mom_1m'),(63,'mom_3m'),(126,'mom_6m')]:
        raw[col] = raw.groupby('option_id')['totalpnl_usd'].transform(
            lambda s: s.rolling(window, min_periods=5).sum().shift(1))

    # Temporal lag features: capture vol surface dynamics over time
    for lag, sfx in [(1,'_l1'),(5,'_l5')]:
        for col in ['al0','ro0','nu0','vega0','fwd','price0_usd']:
            raw[f'{col}{sfx}'] = raw.groupby('option_id')[col].shift(lag)
    for col in ['al0','vega0','fwd','price0_usd']:
        raw[f'd{col}_1d'] = raw[col] - raw[f'{col}_l1']
        raw[f'd{col}_5d'] = raw[col] - raw[f'{col}_l5']
    raw['mom_5d'] = raw.groupby('option_id')['totalpnl_usd'].transform(
        lambda s: s.rolling(5, min_periods=2).sum().shift(1))

    # ── Vol-regime features: timing when OTM smile premium is rich ─────────────
    # SABR ν/α: implied vol-of-vol relative to vol level (smile premium per unit vol)
    raw['nu_alpha_ratio'] = raw['nu0'] / raw['al0'].clip(0.001)

    # Realized vol-of-vol: rolling std of daily SABR alpha changes
    raw['vov_real_5d']  = raw.groupby('option_id')['dal0_1d'].transform(
        lambda s: s.rolling(5,  min_periods=3).std())
    raw['vov_real_21d'] = raw.groupby('option_id')['dal0_1d'].transform(
        lambda s: s.rolling(21, min_periods=7).std())

    # Implied/realized vol-of-vol ratio: high → OTM smile priced rich vs actual vol moves
    raw['nu_vov_ratio'] = raw['nu0'] / raw['vov_real_21d'].clip(0.001)

    BASE_FEATS = ['al0','ro0','nu0','T1','delta0','abs_delta','gamma0','vega0',
                  'volga0','theta0_daily','fwd','price0_usd','stress_up','stress_dn',
                  'tc_per_option','is_call','mom_1m','mom_3m','mom_6m',
                  'nu_alpha_ratio','vov_real_5d','vov_real_21d','nu_vov_ratio']
    LAG_FEATS  = ([f'{c}{s}' for c in ['al0','ro0','nu0','vega0','fwd','price0_usd']
                              for s in ['_l1','_l5']] +
                  [f'd{c}{s}' for c in ['al0','vega0','fwd','price0_usd']
                               for s in ['_1d','_5d']] + ['mom_5d'])
    FEATURES = BASE_FEATS + LAG_FEATS
    keep = ['option_id','dtYMD','date','currency','target_21d',
            'totalpnl_usd','usd_base','stress_up','stress_dn','tc_per_option'] + FEATURES
    # Deduplicate while preserving order
    seen = set(); keep_dedup = [c for c in keep if c in raw.columns and not (seen.add(c) or c in seen - {c})]
    seen2 = set(); keep_dedup = [c for c in keep if c in raw.columns and c not in seen2 and not seen2.add(c)]
    feat = raw[keep_dedup].copy()
    feat = feat[feat['price0_usd'] > 1.0].copy()
    log.info("  Feature rows after price filter: %d", len(feat))
    return feat


# ── Step 2: Save daily P&L lookup ─────────────────────────────────────────────
def build_daily_pnl(data_file: Path) -> pd.DataFrame:
    raw = pd.read_csv(data_file)
    raw = raw[raw['dtYMD'] <= REAL_DATA_CUTOFF]
    raw['usd_base'] = raw['currency'].isin(['USDJPY','USDCAD'])
    raw['totalpnl_usd'] = np.where(raw['usd_base'], raw['totalpnl']/raw['fwd'], raw['totalpnl'])
    dpnl = (raw[['option_id','dtYMD','totalpnl_usd']]
            .dropna(subset=['totalpnl_usd'])
            .drop_duplicates(subset=['option_id','dtYMD'])
            .reset_index(drop=True))
    dpnl['date'] = pd.to_datetime(dpnl['dtYMD'].astype('Int64').astype(str), format='%Y%m%d', errors='coerce')
    return dpnl


# ── Portfolio methods ─────────────────────────────────────────────────────────
def rank_stress(pred_df):
    src = pred_df[pred_df['pred_y'] < 0].nsmallest(50, 'pred_y')
    if len(src) == 0:
        src = pred_df.nsmallest(5, 'pred_y')
    opt_ids = src['option_id'].tolist()
    while len(opt_ids) > 1:
        sub = src[src['option_id'].isin(opt_ids)]
        w   = np.ones(len(sub))
        if max((sub['stress_up'].abs()*w).sum(),
               (sub['stress_dn'].abs()*w).sum()) <= STRESS_LIMIT:
            break
        opt_ids = opt_ids[:-1]
    return opt_ids, np.ones(len(opt_ids))

def lp_stress(pred_df):
    cands = pred_df[pred_df['pred_y'] < 0].nsmallest(30, 'pred_y').copy()
    if len(cands) < 2:
        return rank_stress(pred_df)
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
    return rank_stress(pred_df)

def baseline_stress(pred_df):
    src = pred_df.nsmallest(50, 'pred_y')
    opt_ids = src['option_id'].tolist()
    while len(opt_ids) > 1:
        sub = src[src['option_id'].isin(opt_ids)]
        w   = np.ones(len(sub))
        if max((sub['stress_up'].abs()*w).sum(),
               (sub['stress_dn'].abs()*w).sum()) <= STRESS_LIMIT:
            break
        opt_ids = opt_ids[:-1]
    return opt_ids, np.ones(len(opt_ids))

def lp_long_short(pred_df, stress_limit=3_000_000, max_weight=1,
                  gamma_limit=60_000, vega_limit=250_000, n_cands=30):
    """LP optimizer with both long and short positions and NET stress constraint.

    Shorts options with the most negative pred_y (expect them to lose value).
    Longs options with the most positive pred_y (expect them to gain value).
    Longs partially offset shorts' stress, allowing a larger gross book for
    the same net risk budget.

    Parameters
    ----------
    stress_limit : net USD P&L limit per scenario (up and down)
    max_weight   : upper bound per position (1 = unit notional, 5 = 5× notional)
    gamma_limit  : aggregate |gamma| cap
    vega_limit   : aggregate |vega| USD cap
    n_cands      : candidates per side (None = all)

    Returns signed weights: negative = short, positive = long.
    P&L formula (backtest): portfolio_pnl = sum(signed_w * day_pnl)
    """
    neg = pred_df[pred_df['pred_y'] < 0]
    pos = pred_df[pred_df['pred_y'] > 0]
    shorts = (neg.nsmallest(n_cands, 'pred_y') if n_cands else neg).copy()
    longs  = (pos.nlargest(n_cands,  'pred_y') if n_cands else pos).copy()
    if len(shorts) < 2:
        return [], np.array([])

    ns, nl = len(shorts), len(longs)

    # Objective: minimize sum(c) → maximise expected P&L from both legs
    # Shorts: pred_y_s < 0 → minimising pred_y_s*w_s maximises short profit
    # Longs:  pred_y_l > 0 → minimising -pred_y_l*w_l maximises long profit
    c_s = shorts['pred_y'].values
    c_l = -longs['pred_y'].values if nl > 0 else np.array([])
    c   = np.concatenate([c_s, c_l]) if nl > 0 else c_s

    def _arr(col, df):
        return df[col].fillna(0).values

    g_s  = np.abs(_arr('gamma0',   shorts)); v_s  = np.abs(_arr('vega0',    shorts))
    su_s = _arr('stress_up', shorts);        sd_s = _arr('stress_dn', shorts)

    if nl > 0:
        g_l  = np.abs(_arr('gamma0',   longs)); v_l  = np.abs(_arr('vega0',    longs))
        su_l = _arr('stress_up', longs);        sd_l = _arr('stress_dn', longs)
        # Combined rows: [short_cols | long_cols]
        row_g  = np.concatenate([g_s,  g_l])
        row_v  = np.concatenate([v_s,  v_l])
        # Net stress_up P&L = su_s*w_s + (-su_l)*w_l  ≥  -stress_limit
        #   → -(su_s*w_s - su_l*w_l) ≤ stress_limit
        #   → A_row = [-su_s, +su_l]
        row_su = np.concatenate([-su_s, su_l])
        row_sd = np.concatenate([-sd_s, sd_l])
    else:
        row_g  = g_s;  row_v  = v_s
        row_su = -su_s; row_sd = -sd_s

    A_ub = np.array([row_g, row_v, row_su, row_sd])
    b_ub = np.array([gamma_limit, vega_limit, stress_limit, stress_limit])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(0, max_weight)] * (ns + nl), method='highs')

    if not res.success or res.x.max() < 0.05:
        return [], np.array([])

    x_s = res.x[:ns]
    x_l = res.x[ns:] if nl > 0 else np.array([])

    thresh = max_weight * 0.05
    oids, wts = [], []
    for i, oid in enumerate(shorts['option_id']):
        if x_s[i] > thresh:
            oids.append(oid); wts.append(-x_s[i])   # negative → short
    if nl > 0:
        for i, oid in enumerate(longs['option_id']):
            if x_l[i] > thresh:
                oids.append(oid); wts.append(+x_l[i])  # positive → long

    return oids, np.array(wts)



def short_volga_neutral(pred_df, stress_limit=1_000_000, max_weight=1.0,
                        eps_delta=0.5, eps_gamma=50_000, eps_vega=1_000):
    """
    Construct a portfolio that is SHORT VOLGA while delta, gamma, and vega neutral.

    Strategy logic (classic FX vol arb):
      • OTM options have high volga-per-vega (vol convexity is expensive)
      • ATM options have low volga-per-vega but high gamma-per-vega
      • Sell OTM (high volga, short vega) + Buy ATM (low volga, restore vega)
      • Net exposure: short vol-of-vol, flat on vol level, spot, and gamma

    LP formulation:
      Minimize  sum(volga0_i * w_i)      ← most negative = most short volga
      subject to
        |sum(delta0_i * w_i)| ≤ eps_delta    (delta neutral)
        |sum(gamma0_i * w_i)| ≤ eps_gamma    (gamma neutral)
        |sum(vega0_i  * w_i)| ≤ eps_vega     (vega neutral)
        sum(stress_up_i * w_i) ≤ stress_limit   (net stress bound)
       -sum(stress_up_i * w_i) ≤ stress_limit
        sum(stress_dn_i * w_i) ≤ stress_limit
       -sum(stress_dn_i * w_i) ≤ stress_limit
        -max_weight ≤ w_i ≤ max_weight

    Does NOT use ML predictions — pure greek-optimization strategy.
    Returns signed weights: positive = long, negative = short.
    """
    df = pred_df.dropna(subset=['delta0','gamma0','vega0','volga0',
                                'stress_up','stress_dn']).copy()
    if len(df) < 5:
        return [], np.array([])

    delta  = df['delta0'].values.astype(float)
    gamma  = df['gamma0'].values.astype(float)
    vega   = df['vega0'].values.astype(float)
    volga  = df['volga0'].values.astype(float)
    su     = df['stress_up'].values.astype(float)
    sd     = df['stress_dn'].values.astype(float)

    # Objective: minimize sum(volga * w)  →  maximise short-volga exposure
    c = volga

    # A_ub @ w ≤ b_ub
    A_ub = np.array([
        delta,   -delta,     # |delta exposure| ≤ eps_delta
        gamma,   -gamma,     # |gamma exposure| ≤ eps_gamma
        vega,    -vega,      # |vega  exposure| ≤ eps_vega
        su,      -su,        # net stress_up  bounds
        sd,      -sd,        # net stress_dn  bounds
    ])
    b_ub = np.array([
        eps_delta, eps_delta,
        eps_gamma, eps_gamma,
        eps_vega,  eps_vega,
        stress_limit, stress_limit,
        stress_limit, stress_limit,
    ])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(-max_weight, max_weight)] * len(df),
                  method='highs')

    if not res.success:
        return [], np.array([])

    thresh = max_weight * 0.05
    oids, wts = [], []
    for i, oid in enumerate(df['option_id'].values):
        if abs(res.x[i]) > thresh:
            oids.append(oid)
            wts.append(float(res.x[i]))

    if not oids:
        return [], np.array([])
    return oids, np.array(wts)


def short_strangle_hedged(pred_df, stress_limit=1_000_000,
                           max_hedge_weight=2.0, eps_delta=0.5,
                           eps_gamma=50_000, eps_vega=1_000):
    """
    Sell 6-month OTM strangles (25D and 10D), hedge with shorter-dated options.

    Strategy economics:
      • Short 6M 25D/10D strangles: collect vol-smile premium + positive theta
      • Hedge via 1-4M options (both long and short allowed):
          – shorter-dated options have higher gamma/vega ratio
          – LP finds the cheapest mix that makes delta, gamma, vega ≈ 0
      • Result: theta-POSITIVE (short-dated hedges cost less theta per gamma unit)
        + net short volga (6M OTM smile premium decays)
      • Structurally different from vg_neutral: no ATM 6M longs paying heavy decay

    Short leg weights: -1.0 for 25D options, -2.0 for 10D options (10:20 ratio)
    Hedge leg: LP optimizes signed weights on T ∈ [0.03, 0.35] options.
    """
    df = pred_df.dropna(subset=['delta0','gamma0','vega0','volga0',
                                'stress_up','stress_dn']).copy()
    df = df[df['vega0'].abs() > 50]  # skip near-zero-vega outliers

    # ── Short leg: 6M-ish OTM options (pre-specified weights) ─────────────────
    shorts_25d = df[(df['T1']>=0.35)&(df['T1']<=0.55)&
                    (df['abs_delta']>=0.20)&(df['abs_delta']<=0.30)]
    shorts_10d = df[(df['T1']>=0.35)&(df['T1']<=0.55)&
                    (df['abs_delta']>=0.07)&(df['abs_delta']<=0.15)]

    if len(shorts_25d) + len(shorts_10d) < 2:
        return [], np.array([])

    W_25D, W_10D = -1.0, -2.0  # 10:20 strangle ratio by notional

    def _net(df_, w, col):
        return float((df_[col].fillna(0).values * w).sum())

    nd_short = _net(shorts_25d,W_25D,'delta0') + _net(shorts_10d,W_10D,'delta0')
    ng_short = _net(shorts_25d,W_25D,'gamma0') + _net(shorts_10d,W_10D,'gamma0')
    nv_short = _net(shorts_25d,W_25D,'vega0')  + _net(shorts_10d,W_10D,'vega0')
    su_short = _net(shorts_25d,W_25D,'stress_up') + _net(shorts_10d,W_10D,'stress_up')
    sd_short = _net(shorts_25d,W_25D,'stress_dn') + _net(shorts_10d,W_10D,'stress_dn')

    # ── Hedge leg: shorter-dated options ──────────────────────────────────────
    hedges = df[(df['T1']>=0.03)&(df['T1']<=0.35)].reset_index(drop=True)
    if len(hedges) < 4:
        return [], np.array([])

    delta_h = hedges['delta0'].fillna(0).values
    gamma_h = hedges['gamma0'].fillna(0).values
    vega_h  = hedges['vega0'].fillna(0).values
    su_h    = hedges['stress_up'].fillna(0).values
    sd_h    = hedges['stress_dn'].fillna(0).values
    tc_h    = hedges['tc_per_option'].fillna(0).values

    # Objective: minimize hedge TC (cheapest implementation)
    c = tc_h

    # Constraints: total portfolio greeks ≈ 0
    # delta_h @ w + nd_short ∈ [-eps_d, eps_d]
    # → delta_h @ w ≤  eps_d - nd_short
    # → -delta_h @ w ≤ eps_d + nd_short
    eps_d = max(eps_delta, abs(nd_short) * 0.02)
    eps_g = max(eps_gamma, abs(ng_short) * 0.02)
    eps_v = max(eps_vega,  abs(nv_short) * 0.02)

    A_ub = np.array([
        delta_h,  -delta_h,
        gamma_h,  -gamma_h,
        vega_h,   -vega_h,
        su_h,     -su_h,
        sd_h,     -sd_h,
    ])
    b_ub = np.array([
        eps_d - nd_short,  eps_d + nd_short,
        eps_g - ng_short,  eps_g + ng_short,
        eps_v - nv_short,  eps_v + nv_short,
        stress_limit - su_short,  stress_limit + su_short,
        stress_limit - sd_short,  stress_limit + sd_short,
    ])

    res = linprog(c, A_ub=A_ub, b_ub=b_ub,
                  bounds=[(-max_hedge_weight, max_hedge_weight)] * len(hedges),
                  method='highs')

    if not res.success:
        return [], np.array([])

    # Build result: shorts (fixed weights) + hedge (LP weights)
    thresh = max_hedge_weight * 0.05
    oids, wts = [], []

    for _, row in shorts_25d.iterrows():
        oids.append(row['option_id']); wts.append(W_25D)
    for _, row in shorts_10d.iterrows():
        oids.append(row['option_id']); wts.append(W_10D)

    for i, oid in enumerate(hedges['option_id'].values):
        if abs(res.x[i]) > thresh:
            oids.append(oid); wts.append(float(res.x[i]))

    if not oids:
        return [], np.array([])
    return oids, np.array(wts)


# ── Step 3: Walk-forward backtest ─────────────────────────────────────────────
def run_backtest(feat: pd.DataFrame, dpnl: pd.DataFrame,
                 window_slice: slice = None) -> pd.DataFrame:
    import xgboost as xgb
    from sklearn.covariance import LedoitWolf

    FEATURES = [c for c in ['al0','ro0','nu0','T1','delta0','abs_delta','gamma0','vega0',
                             'volga0','theta0_daily','fwd','price0_usd','stress_up','stress_dn',
                             'tc_per_option','is_call','mom_1m','mom_3m','mom_6m',
                             'nu_alpha_ratio','vov_real_5d','vov_real_21d','nu_vov_ratio']
                if c in feat.columns]

    feat = feat.copy()
    feat['date'] = pd.to_datetime(feat['date'].astype(str))
    feat['ym'] = feat['date'].dt.to_period('M')
    months = sorted(feat['ym'].unique())
    oos_start = TRAIN_MONTHS

    oos_months = months[oos_start:]
    if window_slice is not None:
        oos_months = oos_months[window_slice]
    log.info("Walk-forward: %d months total, OOS from %s, running %d windows",
             len(months), months[oos_start], len(oos_months))
    oos_daily = []

    for i, oos_m in enumerate(oos_months):
        oos_idx    = months.index(oos_m)
        train_end  = months[oos_idx - 1]
        train_start= months[oos_idx - TRAIN_MONTHS]
        tr  = feat[(feat['ym'] >= train_start) & (feat['ym'] <= train_end)].dropna(subset=['target_21d']+FEATURES)
        ood = feat[feat['ym'] == oos_m].dropna(subset=FEATURES)
        if len(tr) < 100 or len(ood) == 0:
            continue

        model = xgb.XGBRegressor(
            n_estimators=100, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            min_child_weight=10, reg_alpha=0.1, reg_lambda=1.0,
            tree_method='hist', verbosity=0)
        model.fit(tr[FEATURES].values, tr['target_21d'].values)

        ood = ood.copy()
        ood['pred_y'] = model.predict(ood[FEATURES].values)

        first_day = feat[feat['ym']==oos_m]['date'].min()
        pred_day  = ood[ood['date'] == first_day]
        if len(pred_day) == 0:
            pred_day = ood.groupby('option_id').first().reset_index()

        # ls_lp  : $3M stress, weights [0,1], top-30 each side (baseline L/S)
        # ls_xl  : $10M stress, weights [0,5], all candidates, gamma/vega 5× looser
        ls_oids,    ls_wts    = lp_long_short(pred_day,
                                               stress_limit=3_000_000, max_weight=1,
                                               gamma_limit=60_000,  vega_limit=250_000,
                                               n_cands=30)
        ls_xl_oids, ls_xl_wts = lp_long_short(pred_day,
                                               stress_limit=10_000_000, max_weight=5,
                                               gamma_limit=300_000, vega_limit=1_250_000,
                                               n_cands=None)
        ls_methods = {'ls_lp': (ls_oids,    ls_wts),
                      'ls_xl': (ls_xl_oids, ls_xl_wts)}


        port = {
            'rank':     rank_stress(pred_day),
            'lp':       lp_stress(pred_day),
            'baseline': baseline_stress(pred_day),
        }

        # TC at entry (all methods)
        pd_ = pred_day.set_index('option_id')

        def _tc(oids, wts):
            """TC = sum(|w| * tc_per_option) regardless of direction."""
            return sum(float(pd_.loc[o,'tc_per_option']) * abs(float(wts[k]))
                       for k, o in enumerate(oids) if o in pd_.index)

        for mname, (oids, wts) in port.items():
            tc_total = _tc(oids, wts)
            oos_daily.append({'date':first_day,'method':mname,'pnl':-tc_total,
                              'n_pos':len(oids),'type':'tc'})
        for mname, (oids, wts) in ls_methods.items():
            if oids:
                oos_daily.append({'date':first_day,'method':mname,'pnl':-_tc(oids, wts),
                                  'n_pos':len(oids),'type':'tc'})

        # Daily P&L
        ood_dates = sorted(ood['date'].unique())
        period_pnl = dpnl[(dpnl['date'] >= ood_dates[0]) & (dpnl['date'] <= ood_dates[-1])]
        for dt in ood_dates:
            day_pnl = period_pnl[period_pnl['date']==dt].set_index('option_id')['totalpnl_usd']

            # Short-only methods (positive weights → negate day_pnl)
            for mname, (oids, wts) in port.items():
                avail = [o for o in oids if o in day_pnl.index]
                if not avail:
                    continue
                aw  = np.array([wts[oids.index(o)] for o in avail])
                pnl = -(day_pnl[avail].values * aw).sum()
                oos_daily.append({'date':dt,'method':mname,'pnl':float(pnl),
                                  'n_pos':len(avail),'type':'pnl'})

            # Long/short methods (signed weights: pnl = sum(w * day_pnl))
            for mname, (oids, wts) in ls_methods.items():
                if not oids:
                    continue
                avail_ls = [o for o in oids if o in day_pnl.index]
                if avail_ls:
                    aw_ls = np.array([wts[oids.index(o)] for o in avail_ls])
                    pnl_ls = (aw_ls * day_pnl[avail_ls].values).sum()
                    oos_daily.append({'date':dt,'method':mname,'pnl':float(pnl_ls),
                                      'n_pos':len(avail_ls),'type':'pnl'})

        if (i+1) % 10 == 0:
            log.info("  Window %d/%d done", i+1, len(months)-oos_start)

    return pd.DataFrame(oos_daily)


# ── Step 4: Build dashboard ────────────────────────────────────────────────────
def build_dashboard(oos: pd.DataFrame, feat: pd.DataFrame, output: Path):
    methods = ['rank','lp','baseline','ls_lp','ls_xl']
    colors  = {'rank':'#58a6ff','lp':'#3fb950','baseline':'#8b949e',
               'ls_lp':'#f78166','ls_xl':'#d2a8ff'}
    labels  = {'rank':'Rank (ML-greedy)','lp':'LP Optimizer','baseline':'Baseline',
               'ls_lp':'LP Long/Short ($3M)','ls_xl':'LP Long/Short XL ($10M/5×)'}
    result  = {}
    total_days = (oos['date'].max() - oos['date'].min()).days / 365.25

    for m in methods:
        sub = oos[oos['method']==m].copy().set_index('date').sort_index()
        net_daily = sub['pnl'].resample('B').sum().fillna(0)
        pnl_only  = sub[sub['type']=='pnl']['pnl'].resample('B').sum().fillna(0)
        gross = float(sub[sub['type']=='pnl']['pnl'].sum())
        tc    = float(sub[sub['type']=='tc']['pnl'].sum())
        net   = gross + tc
        cum   = net_daily.cumsum()
        dd    = float((cum - cum.cummax()).min())
        sh_net   = float((net_daily.mean() / net_daily.std()) * np.sqrt(252)) if net_daily.std() > 0 else 0
        sh_gross = float((pnl_only.mean() / pnl_only.std()) * np.sqrt(252)) if pnl_only.std() > 0 else 0
        win_rate = float((net_daily > 0).sum() / max((net_daily != 0).sum(), 1))
        n_pos    = float(sub[sub['type']=='pnl']['n_pos'].mean())

        ann = sub['pnl'].resample('YE').sum()
        annual = {str(d.year): round(float(v)) for d, v in ann.items()}
        cum_monthly = cum.resample('ME').last().dropna()
        cum_series  = [[str(d.date()), round(float(v))] for d, v in cum_monthly.items()]

        result[m] = {
            'label': labels[m], 'color': colors[m],
            'gross': round(gross), 'tc': round(tc), 'net': round(net),
            'sharpe_net': round(sh_net, 2), 'sharpe_gross': round(sh_gross, 2),
            'max_dd': round(dd), 'win_rate': round(win_rate, 4),
            'n_pos': round(n_pos, 1),
            'annual': annual, 'cum_series': cum_series,
        }

    # Currency stress breakdown
    stress = {}
    for ccy in feat['currency'].unique():
        sub = feat[feat['currency']==ccy]
        stress[ccy] = {
            'stress_up': round(float(sub['stress_up'].mean()), 0),
            'stress_dn': round(float(sub['stress_dn'].mean()), 0),
        }
    data = {'methods': result, 'stress': stress,
            'updated': str(pd.Timestamp.now().date())}

    template = output.read_text(encoding='utf-8')
    import re
    json_str = json.dumps(data, separators=(',',':'))
    repl     = f'const DATA = {json_str};'
    new_html = re.sub(r'const DATA = \{.*?\};', lambda _: repl,
                      template, flags=re.DOTALL)
    if 'const DATA = {' not in new_html:
        log.warning("Could not find DATA placeholder — writing fresh dashboard")
        new_html = template
    output.write_text(new_html, encoding='utf-8')
    log.info("Dashboard written: %s", output)


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ML pipeline for FX vol portfolio")
    parser.add_argument('--skip-features', action='store_true',
                        help='Use existing ml_features.csv instead of rebuilding')
    args = parser.parse_args()

    t0 = time.perf_counter()

    # Step 1: Feature matrix
    if args.skip_features and FEATURES_FILE.exists():
        log.info("Loading existing features from %s", FEATURES_FILE)
        feat = pd.read_csv(FEATURES_FILE, parse_dates=['date'])
    else:
        feat = build_features(DATA_FILE)
        feat.to_csv(FEATURES_FILE, index=False)
        log.info("Features saved to %s (%d rows)", FEATURES_FILE, len(feat))

    # Step 2: Daily P&L lookup
    log.info("Building daily P&L lookup...")
    dpnl = build_daily_pnl(DATA_FILE)
    dpnl.to_csv(DAILY_PNL_FILE, index=False)
    log.info("Daily P&L saved: %d rows", len(dpnl))

    # Step 3: Walk-forward backtest
    feat['ym'] = pd.to_datetime(feat['date'].astype(str)).dt.to_period('M')
    log.info("Running walk-forward backtest (%d OOS windows)...", feat['ym'].nunique())
    oos = run_backtest(feat, dpnl)
    oos.to_csv(OOS_FILE, index=False)
    log.info("OOS results saved: %d records", len(oos))

    # Step 4: Dashboard
    build_dashboard(oos, feat, DASH_FILE)

    # Step 5: Summary
    t1 = time.time()
    log.info("Pipeline done in %.1f s", t1 - t0)
    log.info("=" * 60)
    for m in ['rank','lp','baseline','ls_lp','ls_xl']:
        sub = oos[oos['method'] == m]
        if sub.empty:
            continue
        gross = sub[sub['type'] == 'pnl']['pnl'].sum()
        tc    = sub[sub['type'] == 'tc']['pnl'].sum()
        net   = gross + tc
        wins  = (sub[sub['type'] == 'pnl']['pnl'] > 0).sum()
        n     = (sub['type'] == 'pnl').sum()
        log.info('  %-10s  gross=%s  tc=%s  net=%s  wins=%d/%d',
                 m, f'${gross:+,.0f}', f'${tc:+,.0f}', f'${net:+,.0f}', wins, n)

if __name__ == "__main__":
    main()
