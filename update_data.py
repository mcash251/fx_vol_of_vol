# -*- coding: utf-8 -*-
"""
update_data.py — Extend data.csv from last date through today using new DB schema.

DB tables used:
  sabr_base  : (date, ccy, alpha, beta, rho, nu)            — ATM SABR params
  forwards   : (date, ccy, expiry, T, fwd)                  — forward rates
  sabr_cube  : (date, ccy, pillar, T, alpha, beta, rho, nu) — per-tenor SABR (if available)

Generates rolling 6M options (25D call, 10D call, 25D put, 10D put) created each
month, tracked daily until expiry — matching the structure of the existing data.csv.

Conventions (since 2026-07-08 unit fix, see patch_panel_units_greeks.py):
  - ALL value columns (price, vega, theta_b76, gamma, volga, pnl, hedgepnl,
    totalpnl) are in USD; quote-ccy amounts on USDJPY/USDCAD are converted at
    that day's forward.
  - hedgepnl uses the PREVIOUS day's delta against today's forward move.
  - gamma/volga are real analytic B76 greeks (volga signed, $ per (1% vol)^2).
"""

import sqlite3, warnings
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from datetime import datetime, timedelta
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT     = Path(r"C:\prod\fx")
DATA_CSV = ROOT / "data.csv"
NOTIONAL = 1_000_000

try:
    from config import db_path
except ImportError:
    db_path = str(ROOT / "fx.db")

from sofr_lookup import get_sofr_curve
SOFR = get_sofr_curve()

# ── SABR + B76 helpers ────────────────────────────────────────────────────────
def sabr_vol(alpha, rho, nu, F, K, T, beta=1.0):
    """SABR implied vol (Hagan approximation)."""
    alpha, rho, nu, F, K, T = [float(x) for x in (alpha, rho, nu, F, K, T)]
    T = max(T, 1e-6); alpha = max(alpha, 1e-6)
    if abs(F - K) < 1e-8 * F:                          # ATM
        adj = 1 + ((2 - 3*rho**2)/24 * nu**2) * T
        return alpha * adj
    z   = nu / alpha * np.log(F / K)
    sq  = np.sqrt(max(1 - 2*rho*z + z**2, 1e-12))
    x   = np.log((sq + z - rho) / max(1 - rho, 1e-10))
    adj = 1 + (rho*alpha*nu/4 + (2 - 3*rho**2)*nu**2/24) * T
    return np.clip(alpha * (z / x if abs(x) > 1e-8 else 1.0) * adj, 1e-4, 2.0)

def b76_price(F, K, T, vol, is_call, notional=NOTIONAL):
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*sqT)
    d2  = d1 - vol*sqT
    if is_call:
        return (F*norm.cdf(d1) - K*norm.cdf(d2)) * notional
    else:
        return (K*norm.cdf(-d2) - F*norm.cdf(-d1)) * notional

def b76_delta(F, K, T, vol, is_call):
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*sqT)
    return norm.cdf(d1) if is_call else -norm.cdf(-d1)

def b76_vega(F, K, T, vol, notional=NOTIONAL):
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*np.sqrt(T))
    return F * norm.pdf(d1) * np.sqrt(T) * notional * 0.01

def b76_theta(F, K, T, vol, is_call, notional=NOTIONAL):
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*sqT)
    return -(F * norm.pdf(d1) * vol) / (2*sqT) * notional

def b76_gamma(F, K, T, vol, notional=NOTIONAL):
    """dDelta per 0.01 unit of F, x notional (matches ml_pipeline gamma0)."""
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*sqT)
    return norm.pdf(d1) / (F * vol * sqT) * notional * 0.01

def b76_volga(F, K, T, vol, vega):
    """$ per (1% vol)^2, signed; vega passed in already unit-consistent."""
    T   = max(T, 1e-6); vol = max(vol, 1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(F/K) + 0.5*vol**2*T) / (vol*sqT)
    d2  = d1 - vol*sqT
    return vega * d1 * d2 / vol * 0.01

def find_strike_for_delta(target_delta, F, T, alpha, rho, nu, is_call):
    """Solve for K such that B76_delta(K) ≈ target_delta (unsigned)."""
    sign = 1 if is_call else -1
    def obj(K):
        if K <= 0: return sign - target_delta
        try:
            vol = sabr_vol(alpha, rho, nu, F, K, T)
            return abs(b76_delta(F, K, T, vol, is_call)) - target_delta
        except:
            return sign - target_delta
    try:
        # Search in [0.5*F, 2.0*F]
        lo, hi = 0.3*F, 3.0*F
        if obj(lo) * obj(hi) > 0:
            return F  # fallback to ATM
        return brentq(obj, lo, hi, xtol=1e-6, maxiter=50)
    except:
        return F

# ── Load DB data ──────────────────────────────────────────────────────────────
def load_db():
    conn = sqlite3.connect(db_path)
    print(f"Connected to {db_path}")

    # SABR params (sabr_cube preferred, sabr_base fallback)
    sabr = None
    try:
        sabr = pd.read_sql_query("SELECT * FROM sabr_cube", conn)
        sabr = sabr.rename(columns={'ccy':'currency','pillar':'tenor_label'})
        if 'T' in sabr.columns and 'term' not in sabr.columns:
            sabr = sabr.rename(columns={'T': 'term'})
        print(f"sabr_cube: {len(sabr):,} rows, dates {sabr['date'].min()}–{sabr['date'].max()}")
    except Exception as e:
        print(f"sabr_cube not available: {e}")

    # sabr_base (ATM single-smile)
    try:
        sabr_b = pd.read_sql_query("SELECT * FROM sabr_base", conn)
        sabr_b = sabr_b.rename(columns={'ccy':'currency'})
        print(f"sabr_base: {len(sabr_b):,} rows, dates {sabr_b['date'].min()}–{sabr_b['date'].max()}")
    except Exception as e:
        print(f"sabr_base not available: {e}")
        sabr_b = None

    # Forwards
    fwds = pd.read_sql_query("SELECT * FROM forwards", conn)
    fwds = fwds.rename(columns={'ccy':'currency'})
    print(f"forwards: {len(fwds):,} rows, dates {fwds['date'].min()}–{fwds['date'].max()}")

    # Also load market_vols (has fwd + implied_vol for today's date)
    try:
        mv = pd.read_sql_query("SELECT * FROM market_vols", conn)
        mv = mv.rename(columns={'ccy':'currency'})
        mv['date'] = pd.to_numeric(mv['date'], errors='coerce').astype('Int64')
        mv_dates = mv['date'].dropna().unique()
        print(f"market_vols: {len(mv):,} rows, dates {list(mv_dates)}")
    except Exception:
        mv = pd.DataFrame()

    conn.close()

    # ── Build unified SABR table ───────────────────────────────────────────
    PILLAR_T = [('1M', 1/12), ('2M', 2/12), ('3M', 3/12), ('4M', 4/12), ('6M', 6/12)]

    def expand_base_to_cube(df):
        rows = []
        for _, row in df.iterrows():
            for pil, T in PILLAR_T:
                rows.append({'date': row['date'], 'currency': row['currency'],
                             'tenor_label': pil, 'term': T,
                             'alpha': row['alpha'], 'beta': row.get('beta', 1.0),
                             'rho': row['rho'], 'nu': row['nu']})
        return pd.DataFrame(rows)

    if sabr is not None and sabr_b is not None:
        cube_dates = set(sabr['date'].unique())
        extra = expand_base_to_cube(sabr_b[~sabr_b['date'].isin(cube_dates)])
        if not extra.empty:
            sabr = pd.concat([sabr, extra], ignore_index=True)
    elif sabr is None and sabr_b is not None:
        sabr = expand_base_to_cube(sabr_b)

    # Add fwd data from market_vols (real Bloomberg forwards per ccy/expiry)
    if not mv.empty:
        mv_fwds = mv[['date','currency','expiry','fwd']].copy().dropna(subset=['fwd'])
        mv_fwds['T'] = mv_fwds.apply(lambda r: max(
            (datetime.strptime(str(int(r['expiry'])), '%Y%m%d') -
             datetime.strptime(str(int(r['date'])),   '%Y%m%d')).days / 365.25, 1e-4), axis=1)
        fwds = pd.concat([fwds, mv_fwds[['date','currency','T','fwd']]], ignore_index=True)
        fwds = fwds.drop_duplicates(subset=['date','currency','T'])

    # Real dates = dates that have actual SABR data in the DB
    real_dates = set(sabr['date'].astype(int).unique()) if sabr is not None else set()
    print(f"Real SABR dates in DB: {len(real_dates)} ({min(real_dates) if real_dates else 'n/a'}–{max(real_dates) if real_dates else 'n/a'})")

    return sabr, fwds, real_dates

# ── Build SABR lookup: (date, currency) → {T: {alpha,beta,rho,nu}} ──────────
def build_sabr_lookup(sabr_df):
    """Index SABR params by (date, currency). Each value is {T: params}."""
    lookup = {}
    if sabr_df is None or sabr_df.empty:
        return lookup
    for _, r in sabr_df.iterrows():
        key = (int(r['date']), r['currency'])
        T   = float(r.get('term', r.get('T', 0.5)))
        if key not in lookup:
            lookup[key] = {}
        lookup[key][T] = {
            'alpha': float(r['alpha']),
            'beta':  float(r.get('beta', 1.0)),
            'rho':   float(r['rho']),
            'nu':    float(r['nu']),
        }
    return lookup

# ── Build forwards lookup: (date, currency) → {T: fwd} ──────────────────────
def build_fwd_lookup(fwds_df):
    lookup = {}
    for _, r in fwds_df.iterrows():
        T_col = 'T' if 'T' in r.index else 'term'
        key = (int(r['date']), r['currency'])
        if key not in lookup:
            lookup[key] = {}
        lookup[key][float(r[T_col])] = float(r['fwd'])
    return lookup

def _interp_T(d, T):
    """Interpolate/extrapolate from a {T: value} dict."""
    if not d:
        return None
    Ts  = sorted(d.keys())
    fws = [d[t] for t in Ts]
    return float(np.interp(T, Ts, fws))

def get_fwd_for_T(fwd_dict, T):
    return _interp_T(fwd_dict, T)

def get_sabr_for_T(sabr_lookup, date, currency, T):
    """Return SABR params nearest to T for (date, currency). None if no real data."""
    d = sabr_lookup.get((date, currency))
    if not d:
        return None
    best_T = min(d.keys(), key=lambda t: abs(t - T))
    return d[best_T]

PILLAR_MAP = {'1M': 1/12, '2M': 2/12, '3M': 3/12, '4M': 4/12, '6M': 6/12}

# ── Main update logic ─────────────────────────────────────────────────────────
def update_data():
    # Load existing data
    print(f"\nLoading {DATA_CSV}...")
    existing = pd.read_csv(DATA_CSV)
    last_date = int(existing['dtYMD'].max()) if not existing.empty else 0
    print(f"  {len(existing):,} rows, last date {last_date}")

    # Load DB
    sabr_df, fwds_df, real_dates = load_db()
    sabr_lookup = build_sabr_lookup(sabr_df)
    fwd_lookup  = build_fwd_lookup(fwds_df)

    # Only process dates that have real SABR data AND come after last_date in data.csv
    new_dates = sorted(d for d in real_dates if d > last_date)
    if not new_dates:
        print("No new real-data dates found in sabr_cube. Run fast_backtest.py first.")
        return
    print(f"\nProcessing {len(new_dates)} new dates with real market data: {new_dates[0]} – {new_dates[-1]}")

    CURRENCIES = ['EURUSD', 'AUDUSD', 'GBPUSD', 'USDJPY', 'USDCAD']
    USD_BASE   = {'USDJPY', 'USDCAD'}
    # Delta targets for new options created each month
    DELTA_TARGETS = [(0.25, 'call'), (0.10, 'call'), (0.25, 'put'), (0.10, 'put')]
    SIX_MONTH_T   = 6/12

    # Build set of existing option_ids and their last known prices
    active_opts = (existing.sort_values('dtYMD')
                           .drop_duplicates(subset=['option_id'], keep='last')
                           [['option_id','currency','expiryYMD','strike',
                             'option_type','price','fwd','delta','nextprice','nextfwd']])
    active_opts = active_opts.set_index('option_id').to_dict('index')

    new_rows = []
    prev_prices = {}  # option_id → price on previous date

    # Seed prev_prices from last row of each option in existing data
    for oid, rec in active_opts.items():
        prev_prices[oid] = rec.get('price', 0) or 0

    for dtYMD in new_dates:
        dt_obj = datetime.strptime(str(dtYMD), '%Y%m%d')
        date_rows = []

        for ccy in CURRENCIES:
            is_usd_base = ccy in USD_BASE

            # ── Step 1: compute rows for existing active options ──────────────
            for oid, rec in list(active_opts.items()):
                if rec['currency'] != ccy:
                    continue
                expiry_ymd = int(rec['expiryYMD'])
                if expiry_ymd <= dtYMD:
                    # Option has expired — remove
                    del active_opts[oid]
                    continue

                K     = float(rec['strike']) if pd.notna(rec.get('strike')) else None
                otype = rec['option_type']
                is_c  = (otype == 'call')

                # Days remaining / T
                exp_dt = datetime.strptime(str(expiry_ymd), '%Y%m%d')
                T = max((exp_dt - dt_obj).days / 365.25, 1/252)

                # Get real forward rate for this date
                fds = fwd_lookup.get((dtYMD, ccy), {})
                fwd = get_fwd_for_T(fds, T)
                if fwd is None:
                    continue

                # Get real SABR params for this date
                sp = get_sabr_for_T(sabr_lookup, dtYMD, ccy, T)
                if sp is None:
                    continue
                alpha, rho, nu = sp['alpha'], sp['rho'], sp['nu']

                # Compute strike if missing
                if K is None or np.isnan(K):
                    tgt = 0.25 if '25' in oid else 0.10
                    K   = find_strike_for_delta(tgt, fwd, T, alpha, rho, nu, is_c)
                    active_opts[oid]['strike'] = K

                # Price & greeks — all value columns stored in USD:
                # quote-ccy (JPY/CAD) amounts are converted at today's forward.
                conv  = (1.0 / fwd) if is_usd_base else 1.0
                rd    = SOFR.rate(dtYMD, T)
                vol   = sabr_vol(alpha, rho, nu, fwd, K, T)
                price = b76_price(fwd, K, T, vol, is_c) * conv
                dlt   = b76_delta(fwd, K, T, vol, is_c)
                veg   = b76_vega(fwd, K, T, vol) * conv
                tht   = b76_theta(fwd, K, T, vol, is_c) * conv
                gam   = b76_gamma(fwd, K, T, vol) * conv
                vga   = b76_volga(fwd, K, T, vol, veg)

                prev  = prev_prices.get(oid, price)
                pnl   = price - prev
                # Hedge carried from yesterday: previous day's delta x today's move
                prev_fwd = active_opts[oid].get('_prev_fwd', active_opts[oid].get('fwd', fwd))
                prev_dlt = active_opts[oid].get('_prev_delta', active_opts[oid].get('delta', dlt))
                hpnl  = -prev_dlt * (fwd - prev_fwd) * NOTIONAL * conv
                tpnl  = pnl + hpnl

                active_opts[oid]['price']       = price
                active_opts[oid]['_prev_fwd']   = fwd
                active_opts[oid]['_prev_delta'] = dlt
                prev_prices[oid] = price

                date_rows.append({
                    'currency': ccy, 'dtYMD': dtYMD,
                    'expiryYMD': expiry_ymd,
                    'expiry': exp_dt.strftime('%Y-%m-%d'),
                    'option_type': otype, 'option_id': oid,
                    'term': T, 'nextterm': max(T - 1/252, 0),
                    'strike': K, 'fwd': fwd, 'nextfwd': fwd,
                    'vol': vol, 'nextvol': vol,
                    'domestic_rate': rd, 'next_domestic_rate': rd,
                    'alpha': alpha, 'beta': sp.get('beta', 1.0),
                    'rho': rho, 'nu': nu,
                    'nextalpha': alpha, 'nextbeta': sp.get('beta', 1.0),
                    'nextrho': rho, 'nextnu': nu,
                    'price': price, 'delta': dlt,
                    'gamma': gam, 'vega': veg,
                    'volga': vga, 'theta_b76': tht,
                    'nextprice': price, 'nextdelta': dlt,
                    'nextgamma': gam, 'nextvega': veg,
                    'nextvolga': vga, 'expected_ret': 0.0,
                    'stress_up': 0.0, 'stress_down': 0.0,
                    'pnl': pnl, 'hedgepnl': hpnl, 'totalpnl': tpnl,
                })

            # ── Step 2: create new monthly options (first biz day of each month) ──
            is_first_bday = (dt_obj.day <= 3 and dt_obj.weekday() < 5)
            if is_first_bday:
                # New 6M expiry ≈ 6 months from now (to nearest business day)
                exp_raw = dt_obj + timedelta(days=183)
                # Roll to next Monday if weekend
                while exp_raw.weekday() >= 5:
                    exp_raw += timedelta(days=1)
                exp_ymd = int(exp_raw.strftime('%Y%m%d'))
                T_new   = SIX_MONTH_T

                fds = fwd_lookup.get((dtYMD, ccy), {})
                fwd = get_fwd_for_T(fds, T_new)
                sp  = get_sabr_for_T(sabr_lookup, dtYMD, ccy, T_new)
                if fwd is None or sp is None:
                    continue
                alpha, rho, nu = sp['alpha'], sp['rho'], sp['nu']

                rd_new = SOFR.rate(dtYMD, T_new)
                for tgt_delta, opt_type in DELTA_TARGETS:
                    is_c = (opt_type == 'call')
                    K    = find_strike_for_delta(tgt_delta, fwd, T_new,
                                                 alpha, rho, nu, is_c)
                    K_str = f"{K:.4f}"
                    oid   = f"{ccy}_{exp_ymd}_{K_str}_{'C' if is_c else 'P'}"
                    if oid in active_opts:
                        continue  # already exists

                    conv  = (1.0 / fwd) if is_usd_base else 1.0
                    vol   = sabr_vol(alpha, rho, nu, fwd, K, T_new)
                    price = b76_price(fwd, K, T_new, vol, is_c) * conv
                    dlt   = b76_delta(fwd, K, T_new, vol, is_c)
                    veg   = b76_vega(fwd, K, T_new, vol) * conv
                    tht   = b76_theta(fwd, K, T_new, vol, is_c) * conv
                    gam   = b76_gamma(fwd, K, T_new, vol) * conv
                    vga   = b76_volga(fwd, K, T_new, vol, veg)

                    active_opts[oid] = {
                        'currency': ccy, 'expiryYMD': exp_ymd,
                        'strike': K, 'option_type': opt_type,
                        'price': price, '_prev_fwd': fwd, '_prev_delta': dlt,
                    }
                    prev_prices[oid] = price

                    date_rows.append({
                        'currency': ccy, 'dtYMD': dtYMD,
                        'expiryYMD': exp_ymd,
                        'expiry': exp_raw.strftime('%Y-%m-%d'),
                        'option_type': opt_type, 'option_id': oid,
                        'term': T_new, 'nextterm': T_new - 1/252,
                        'strike': K, 'fwd': fwd, 'nextfwd': fwd,
                        'vol': vol, 'nextvol': vol,
                        'domestic_rate': rd_new, 'next_domestic_rate': rd_new,
                        'alpha': alpha, 'beta': sp.get('beta', 1.0),
                        'rho': rho, 'nu': nu,
                        'nextalpha': alpha, 'nextbeta': sp.get('beta', 1.0),
                        'nextrho': rho, 'nextnu': nu,
                        'price': price, 'delta': dlt,
                        'gamma': gam, 'vega': veg,
                        'volga': vga, 'theta_b76': tht,
                        'nextprice': price, 'nextdelta': dlt,
                        'nextgamma': gam, 'nextvega': veg,
                        'nextvolga': vga, 'expected_ret': 0.0,
                        'stress_up': 0.0, 'stress_down': 0.0,
                        'pnl': 0.0, 'hedgepnl': 0.0, 'totalpnl': 0.0,
                    })

        new_rows.extend(date_rows)
        if dtYMD % 100 == 1 or dtYMD == new_dates[0] or dtYMD == new_dates[-1]:
            print(f"  {dtYMD}: {len(date_rows)} rows for {len(CURRENCIES)} currencies")

    if not new_rows:
        print("No new rows generated — check that sabr_base and forwards have data for the new dates.")
        return

    new_df = pd.DataFrame(new_rows)
    print(f"\nGenerated {len(new_df):,} new rows")

    # Ensure column order matches existing
    for col in existing.columns:
        if col not in new_df.columns:
            new_df[col] = np.nan

    new_df = new_df[existing.columns]
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined.to_csv(DATA_CSV, index=False)
    print(f"Saved {len(combined):,} total rows to {DATA_CSV}")
    print(f"Date range: {combined['dtYMD'].min()} – {combined['dtYMD'].max()}")


if __name__ == '__main__':
    update_data()
