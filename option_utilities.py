# -*- coding: utf-8 -*-
"""
option_utilities.py — Extended utilities for FX Options SABR System
====================================================================

Superset of utilities.py, adding:
  - get_options_from_database()
  - create_bulk_data_cache()
  - get_fwds_from_cache() / get_SABR_cube_from_cache() / get_sofr_from_cache()

All functions from utilities.py are re-exported here so callers only need
to import from this module.
"""

import math
import sqlite3
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta
from pandas.tseries.offsets import BMonthEnd
from scipy.interpolate import interp1d
from scipy.optimize import brentq, minimize
from scipy.stats import norm

warnings.filterwarnings("ignore")

# ── load config paths (with fallback) ─────────────────────────────────────
try:
    from config import db_path, sofr_db_path, TENOR_TERMS, SOFR_TERMS
except ImportError:
    db_path      = r"s:\mcgls\prod\database\fx.db"
    sofr_db_path = r"s:\mcgls\prod\database\sofr_rates.db"
    TENOR_TERMS  = {'1M': 1/12, '2M': 2/12, '3M': 3/12, '4M': 4/12, '6M': 6/12}
    SOFR_TERMS   = [1/12, 2/12, 3/12, 6/12, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]

# ═══════════════════════════════════════════════════════════════════════════
# DATE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def add_month(current_date, num):
    return (current_date + relativedelta(months=num) + BMonthEnd(0))

def adjust_date(date):
    if date.weekday() == 5:
        date = date + relativedelta(days=2)
    elif date.weekday() == 6:
        date = date + relativedelta(days=1)
    return date

def convert_dtYMD_to_datetime(dtYMD):
    return datetime.strptime(str(dtYMD), "%Y%m%d")

def convert_datetime_to_dtYMD(date):
    return int(date.strftime("%Y%m%d"))

def add_dtYMD_to_df(df):
    df['dtYMD'] = df['date'].dt.strftime('%Y%m%d')
    return df

# ═══════════════════════════════════════════════════════════════════════════
# DATABASE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def get_last_dtYMD(table):
    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(f'SELECT MAX(dtYMD) FROM {table}', conn)
        return df.iloc[0, 0]
    finally:
        conn.close()

def get_dates():
    """Return sorted list of business dates.
    Tries each known table in the DB; falls back to pandas bdate_range."""
    conn = sqlite3.connect(db_path)
    try:
        # Discover what tables exist
        tables_df = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)
        available = tables_df['name'].tolist()
        print(f"[get_dates] Tables in DB: {available}")

        # Try tables most likely to have a dtYMD column
        for tbl in ['fwds', 'sabr_parameters', 'fx_options', 'option_data',
                    'vol_surface', 'market_data'] + available:
            if tbl not in available:
                continue
            try:
                dts = pd.read_sql_query(
                    f"SELECT DISTINCT dtYMD FROM {tbl} ORDER BY dtYMD", conn)
                if not dts.empty:
                    print(f"[get_dates] Using table '{tbl}' ({len(dts)} dates)")
                    return dts['dtYMD'].astype(int).tolist()
            except Exception:
                continue

        # Last resort: generate business dates from 2018-01-01 to today
        print("[get_dates] No dtYMD table found — generating from pandas bdate_range")
        dates = pd.bdate_range('2018-01-01', datetime.today().strftime('%Y-%m-%d'))
        return [int(d.strftime('%Y%m%d')) for d in dates]
    finally:
        conn.close()

def get_fwd_dates():
    conn = sqlite3.connect(db_path)
    try:
        dts = pd.read_sql_query("SELECT DISTINCT dtYMD FROM fwds ORDER BY dtYMD", conn)
        return dts['dtYMD'].tolist()
    finally:
        conn.close()

def get_vols_dates():
    conn = sqlite3.connect(db_path)
    try:
        dts = pd.read_sql_query("SELECT DISTINCT dtYMD FROM vols ORDER BY dtYMD", conn)
        return dts['dtYMD'].tolist()
    finally:
        conn.close()

def get_parameter_dates():
    conn = sqlite3.connect(db_path)
    try:
        dts = pd.read_sql_query("SELECT DISTINCT dtYMD FROM sabr_parameters ORDER BY dtYMD", conn)
        return dts['dtYMD'].tolist()
    finally:
        conn.close()

def get_last_date_in_table(path, table):
    conn = sqlite3.connect(path)
    try:
        df = pd.read_sql_query(f"SELECT MAX(dtYMD) FROM {table}", conn)
        dtYMD = df.iloc[0, 0]
        date  = convert_dtYMD_to_datetime(dtYMD)
        return dtYMD, date
    finally:
        conn.close()

def get_options_from_database(path=None):
    """Load all options from the DB, auto-discovering the correct table name."""
    p = path or db_path
    conn = sqlite3.connect(p)
    try:
        tables_df = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn)
        available = tables_df['name'].tolist()

        # Print schema of every table to help debug
        for tbl in available:
            try:
                cols_df = pd.read_sql_query(f"PRAGMA table_info({tbl})", conn)
                n = pd.read_sql_query(f"SELECT COUNT(*) as n FROM {tbl}", conn).iloc[0,0]
                print(f"  {tbl} ({n:,} rows): {cols_df['name'].tolist()}")
            except Exception as e:
                print(f"  {tbl}: error — {e}")

        # Must have 'currency' AND at least one option-specific column
        for tbl in ['market_vols', 'metadata', 'options', 'fx_options',
                    'option_data', 'vol_surface', 'market_data'] + available:
            if tbl not in available:
                continue
            try:
                cols_df = pd.read_sql_query(f"PRAGMA table_info({tbl})", conn)
                cols = cols_df['name'].str.lower().tolist()
                has_currency = 'currency' in cols
                has_option   = any(c in cols for c in ['strike', 'delta', 'vol',
                                                        'expiry', 'expiryymd', 'tenor'])
                if has_currency and has_option:
                    print(f"[get_options_from_database] Using table '{tbl}'")
                    df = pd.read_sql_query(f"SELECT * FROM {tbl}", conn)
                    if 'expiry' in df.columns:
                        df['expiry'] = pd.to_datetime(df['expiry'])
                    return df
            except Exception:
                continue
        raise RuntimeError(f"No options table found in DB. Available tables: {available}")
    finally:
        conn.close()

def get_current_option_portfolio(dtYMD3m, dtYMD6m):
    conn = sqlite3.connect(db_path)
    try:
        query = (f"SELECT * FROM options WHERE expiryYMD > {dtYMD3m} "
                 f"AND expiryYMD < {dtYMD6m}")
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()

# ═══════════════════════════════════════════════════════════════════════════
# TICKER PARSING
# ═══════════════════════════════════════════════════════════════════════════

def parse_tick(tick):
    """Parse e.g. 'EURUSD1M25C' → (currency, delta, tenor, term, option_type)."""
    l = len(tick)
    currency    = tick[:6]
    tenor       = tick[6:8]
    delta       = int(tick[l-3:l-1])
    term        = int(tenor[:-1]) / 12
    option_type = tick[-1]
    return currency, delta, tenor, term, option_type

def parse_tick_fwds(tick):
    """Parse e.g. 'EURUSD1M' → (currency, term). Spot = term 0."""
    currency = tick[:6]
    if len(tick) > 6:
        tenor = tick[6:8]
        term  = int(tenor[:-1]) / 12
    else:
        term = 0.0
    return currency, term

# ═══════════════════════════════════════════════════════════════════════════
# RATE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def get_sofr_rates(dtYMD):
    """Load SOFR rates from database for a given date."""
    _, last_date_ymd = get_last_date_in_table(sofr_db_path, "sofr_rates")
    last_dtYMD = convert_datetime_to_dtYMD(last_date_ymd)
    conn = sqlite3.connect(sofr_db_path)
    try:
        df = pd.read_sql_query(f"SELECT * FROM sofr_rates WHERE dtYMD = {last_dtYMD}", conn)
        for col in ['date', 'dtYMD']:
            if col in df.columns:
                df = df.drop(columns=[col])
        return [df[c].iloc[0] for c in df.columns]
    finally:
        conn.close()

def get_interpolated_sofr_rate(term, terms, rates):
    return float(np.interp(term, terms, rates))

def get_interpolated_sofr_rate2(term: float, df: pd.DataFrame) -> float:
    tmp = df[['term', 'value']].copy()
    tmp['term']  = pd.to_numeric(tmp['term'],  errors='coerce')
    tmp['value'] = pd.to_numeric(tmp['value'], errors='coerce')
    tmp = tmp.dropna(subset=['term', 'value'])
    if tmp.empty:
        raise ValueError("No valid numeric rows in SOFR data")
    tmp = tmp.groupby('term', as_index=False)['value'].mean().sort_values('term')
    if len(tmp) == 1:
        return float(tmp['value'].iloc[0])
    return float(np.interp(term, tmp['term'].to_numpy(), tmp['value'].to_numpy()))

def get_sofr_rate_with_2_lists(terms, rates, target_term):
    return float(np.interp(target_term, terms, rates))

def get_rate_from_rates_with_term(rates, term):
    try:
        return get_sofr_rate_with_2_lists(rates['terms'], rates['rates'], term)
    except Exception:
        return 4.0

def get_rate(rates, dtYMD):
    return get_rate_from_rates_with_term(rates, 1 / 12.0)

# ═══════════════════════════════════════════════════════════════════════════
# FX DATA ACCESS
# ═══════════════════════════════════════════════════════════════════════════

def update_fx_data(dtYMD, conn):
    fwds_raw = pd.read_sql_query(f"SELECT * FROM fwds WHERE dtYMD = {dtYMD}", conn)
    fwds_raw.rename(columns={'value': 'fwd'}, inplace=True)

    vols_raw = pd.read_sql_query(f"SELECT * FROM vols WHERE dtYMD = {dtYMD}", conn)
    vols_raw.rename(columns={'value': 'vol'}, inplace=True)
    return fwds_raw, vols_raw

def get_fwds_with_dtYMD(dtYMD):
    conn = sqlite3.connect(db_path)
    try:
        fwds, _ = update_fx_data(dtYMD, conn)
        fwds[['currency', 'term']] = (
            fwds['ticker'].apply(parse_tick_fwds).apply(pd.Series)
        )
        return fwds
    finally:
        conn.close()

def get_vol_df_with_dtYMD(dtYMD):
    conn = sqlite3.connect(db_path)
    try:
        fwds, vol_df = update_fx_data(dtYMD, conn)
        vol_df['vol'] /= 100
        vol_df[['currency', 'delta', 'tenor', 'term', 'type']] = (
            vol_df['ticker'].apply(parse_tick).apply(pd.Series)
        )
        vol_df['currency_tenor'] = vol_df['currency'] + vol_df['tenor']
        vol_df['forward'] = vol_df['currency_tenor'].map(fwds.set_index('ticker')['fwd'])
        for idx, row in vol_df.iterrows():
            vol_df.at[idx, 'strike'] = get_strike_with_deltas(
                float(row['forward']), float(row['vol']),
                float(row['term']),    float(row['delta']), row['type']
            )
        return vol_df
    finally:
        conn.close()

def get_sabr_parameters_with_dtYMD(dtYMD):
    conn = sqlite3.connect(db_path)
    try:
        fwds, vol_df = update_fx_data(dtYMD, conn)
        vol_df['vol'] /= 100
        vol_df[['currency', 'delta', 'tenor', 'term', 'type']] = (
            vol_df['ticker'].apply(parse_tick).apply(pd.Series)
        )
        vol_df['currency_tenor'] = vol_df['currency'] + vol_df['tenor']
        vol_df['forward'] = vol_df['currency_tenor'].map(fwds.set_index('ticker')['fwd'])
        for idx, row in vol_df.iterrows():
            vol_df.at[idx, 'strike'] = get_strike_with_deltas(
                float(row['forward']), float(row['vol']),
                float(row['term']),    float(row['delta']), row['type']
            )
        return vol_df
    finally:
        conn.close()

# ═══════════════════════════════════════════════════════════════════════════
# STRIKE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def get_strike_with_deltas(f, sigma, t, delta, call_put):
    delta /= 100
    if call_put.lower() in ['call', 'c']:
        sign = 1
    else:
        sign = -1
        delta = delta * -1
    Nd1 = -1 * sign * norm.ppf(sign * delta)
    K = f * math.exp(Nd1 * sigma * math.sqrt(t) + 0.5 * sigma**2 * t)
    return K

def get_strike(f, sigma, t, delta, call_put):
    if call_put.lower() in ['call', 'c']:
        d = 0.5 + (0.5 - delta)
    else:
        d = -1 * delta
    N_inv_d = norm.ppf(d)
    K = f + sigma * f * math.pow(t, 0.5) * N_inv_d
    return K

# ═══════════════════════════════════════════════════════════════════════════
# SABR MODEL
# ═══════════════════════════════════════════════════════════════════════════

def sabr_volatility(alpha, beta, rho, nu, F, K, T):
    try:
        if F == K:
            fk_beta = 1
        else:
            fk_beta = (F * K) ** ((1 - beta) / 2)
        z   = (nu / alpha) * fk_beta * np.log(F / K)
        x_z = np.log((np.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho))
        adj = 1 + ((1 - beta)**2 * alpha**2 / (24 * fk_beta**2)
                   + (2 - 3 * rho**2) * nu**2 / 24) * T
        if z == 0:
            return alpha * fk_beta * adj
        return alpha * (z / x_z) * adj
    except Exception:
        return alpha

def fit_sabr(forward, strikes, vols, time_to_expiry, beta=1.0):
    def loss(params, beta, strikes, vols, F, T):
        alpha, rho, nu = params
        if not (-1 <= rho <= 1 and alpha > 0 and nu > 0):
            return np.inf
        sv = [sabr_volatility(alpha, beta, rho, nu, F, k, T) for k in strikes]
        return np.sum((np.array(sv) - np.array(vols))**2)

    result = minimize(
        loss,
        x0=[0.2, -0.7, 1.1],
        args=(beta, strikes, vols, forward, time_to_expiry),
        bounds=[(1e-6, None), (-1, 1), (0.005, None)],
        method='L-BFGS-B'
    )
    alpha, rho, nu = result.x
    return {'alpha': alpha, 'beta': beta, 'rho': rho, 'nu': nu}

def get_SABR_cube_with_dtYMD(dtYMD):
    vol_df = get_vol_df_with_dtYMD(dtYMD)
    rows = []
    for (currency, term), grp in vol_df.groupby(['currency', 'term']):
        params = fit_sabr(float(grp['forward'].iloc[0]),
                          grp['strike'].values, grp['vol'].values, term)
        if params:
            rows.append({'currency': currency, 'term': term, **params})
    return pd.DataFrame(rows)

def interpolate_sabr_params(sabr_df, currency, term):
    data = sabr_df[sabr_df['currency'] == currency].copy()
    if data.empty:
        raise ValueError(f"No SABR data for currency: {currency}")
    data = data.dropna(subset=['term', 'alpha', 'beta', 'rho', 'nu'])
    if data.empty:
        raise ValueError(f"No valid SABR data for currency: {currency}")
    result = {}
    for param in ['alpha', 'beta', 'rho', 'nu']:
        valid = data[['term', param]].dropna()
        if len(valid) == 1:
            result[param] = float(valid[param].iloc[0])
        else:
            f = interp1d(valid['term'], valid[param],
                         kind='linear', fill_value='extrapolate')
            result[param] = float(f(term))
    return result

def get_sabr_vol(sabr_df, currency, term, F, K):
    params = interpolate_sabr_params(sabr_df, currency, term)
    return sabr_volatility(params['alpha'], params['beta'],
                           params['rho'],   params['nu'], F, K, term)

# ═══════════════════════════════════════════════════════════════════════════
# FORWARD HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def get_forward_with_fwds(fwds, currency, term):
    data = fwds[fwds['currency'] == currency]
    if data.empty:
        raise ValueError(f"No forward data for currency: {currency}")
    max_term = data['term'].max()

    fwd_col = next((c for c in ['forward', 'price', 'fwd'] if c in data.columns), None)
    if fwd_col is None:
        return -1

    if term > max_term:
        row = data[data['term'] == max_term].iloc[0]
        return float(row[fwd_col])

    f = interp1d(data['term'], data[fwd_col], kind='linear', fill_value='extrapolate')
    return float(f(term))

# ═══════════════════════════════════════════════════════════════════════════
# BLACK-SCHOLES + GREEKS
# ═══════════════════════════════════════════════════════════════════════════

def black_scholes_fx(spot, strike, time_to_expiry, volatility,
                     domestic_rate, option_type="call", debug=False):
    for v in [spot, strike, time_to_expiry, volatility, domestic_rate]:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
    try:
        spot, strike = float(spot), float(strike)
        time_to_expiry, volatility = float(time_to_expiry), float(volatility)
        domestic_rate = float(domestic_rate)
    except (ValueError, TypeError):
        return np.nan
    if spot <= 0 or strike <= 0 or time_to_expiry < 0 or volatility < 0:
        return np.nan
    option_type = str(option_type).lower().strip()
    if option_type in ['c', 'call']:
        option_type = "call"
    elif option_type in ['p', 'put']:
        option_type = "put"
    else:
        raise ValueError(f"Invalid option_type: {option_type}")
    denom = volatility * np.sqrt(time_to_expiry)
    if denom == 0:
        d1, d2 = 0.0, 0.0
    else:
        d1 = (np.log(spot / strike) + 0.5 * volatility**2 * time_to_expiry) / denom
        d2 = d1 - denom
    df = np.exp(-domestic_rate * time_to_expiry)
    if option_type == "call":
        price = spot * norm.cdf(d1) - strike * norm.cdf(d2)
    else:
        price = strike * norm.cdf(-d2) - spot * norm.cdf(-d1)
    return price * 1_000_000 * df

def black_scholes_greeks(spot, strike, time_to_expiry, volatility,
                         risk_free_rate_domestic, option_type="call"):
    denom = volatility * np.sqrt(time_to_expiry)
    d1 = (np.log(spot / strike) + 0.5 * volatility**2 * time_to_expiry) / denom if denom else 0
    d2 = d1 - denom
    df = np.exp(-risk_free_rate_domestic * time_to_expiry)
    ot = option_type.lower()
    if ot in ["call", "c"]:
        delta = norm.cdf(d1)
        theta = (-spot * norm.pdf(d1) * volatility / (2 * np.sqrt(time_to_expiry))
                 - risk_free_rate_domestic * strike * norm.cdf(d2)) / 365
    else:
        delta = -norm.cdf(-d1)
        theta = (-spot * norm.pdf(d1) * volatility / (2 * np.sqrt(time_to_expiry))
                 + risk_free_rate_domestic * strike * norm.cdf(-d2)) / 365
    gamma = norm.pdf(d1) / (spot * denom) if denom else 0
    vega  = spot * norm.pdf(d1) * np.sqrt(time_to_expiry)
    volga = d1 * d2 * norm.pdf(d1) * volatility**2
    return {"delta": delta, "gamma": gamma * spot,
            "vega": vega, "theta": theta, "volga": volga}

def calculate_delta(spot, strike, time_to_expiry, volatility, domestic_rate,
                    option_type="call", debug=False):
    chg = 0.01
    pu = black_scholes_fx(spot + chg, strike, time_to_expiry, volatility, domestic_rate, option_type)
    pd_ = black_scholes_fx(spot - chg, strike, time_to_expiry, volatility, domestic_rate, option_type)
    return (pu - pd_) / (2 * chg)

def calculate_gamma(spot, strike, time_to_expiry, volatility, domestic_rate,
                    option_type="call", debug=False):
    chg = 0.01
    pu = black_scholes_fx(spot + chg, strike, time_to_expiry, volatility, domestic_rate, option_type)
    pd_ = black_scholes_fx(spot - chg, strike, time_to_expiry, volatility, domestic_rate, option_type)
    p  = black_scholes_fx(spot,       strike, time_to_expiry, volatility, domestic_rate, option_type)
    return (pu + pd_ - 2 * p) / (chg * chg) * spot

def calculate_vega(spot, strike, time_to_expiry, volatility, domestic_rate,
                   option_type="call", debug=False):
    chg = 0.01
    pu = black_scholes_fx(spot, strike, time_to_expiry, volatility + chg, domestic_rate, option_type)
    pd_ = black_scholes_fx(spot, strike, time_to_expiry, volatility - chg, domestic_rate, option_type)
    return (pu - pd_) / (2 * chg)

def calculate_volga(K, F, r, alpha, beta, rho, nu, T, option_type) -> float:
    try:
        h = 0.1
        vol_up = sabr_volatility(alpha, beta, rho, nu + h, F, K, T)
        vol_dn = sabr_volatility(alpha, beta, rho, nu - h, F, K, T)
        pu = black_scholes_fx(F, K, T, vol_up, r, option_type)
        pd_ = black_scholes_fx(F, K, T, vol_dn, r, option_type)
        return (pu - pd_) / (2 * h)
    except Exception:
        return 0.0

def sabr_volga(F, K, T, alpha, beta, rho, nu, r, option_type, h=1e-2):
    sp = sabr_volatility(alpha, beta, rho, nu + h, F, K, T)
    sm = sabr_volatility(alpha, beta, rho, nu - h, F, K, T)
    pu = black_scholes_fx(F, K, T, sp, r, option_type)
    pm = black_scholes_fx(F, K, T, sm, r, option_type)
    return (pu - pm) / (h * 2)

def implied_volatility(option_price, spot, strike, time_to_expiry,
                       domestic_rate, option_type="call", tol=1e-6, max_iter=100):
    vol = 0.2
    eps = 1e-5
    for _ in range(max_iter):
        price = black_scholes_fx(spot, strike, time_to_expiry, vol, domestic_rate, option_type)
        pu    = black_scholes_fx(spot, strike, time_to_expiry, vol + eps, domestic_rate, option_type)
        pd_   = black_scholes_fx(spot, strike, time_to_expiry, vol - eps, domestic_rate, option_type)
        vega  = (pu - pd_) / (2 * eps)
        diff  = price - option_price
        if abs(diff) < tol:
            return vol
        vol -= diff / vega
    raise ValueError("Implied vol did not converge")

# ═══════════════════════════════════════════════════════════════════════════
# BULK DATA CACHE
# ═══════════════════════════════════════════════════════════════════════════

def _load_sofr_from_db(conn_sofr) -> dict:
    """
    Load the SOFR curve from DB into a {dtYMD: {'rates': [...], 'terms': [...]}} dict.
    Falls back gracefully if sofr DB is unavailable.
    """
    sofr_by_date = {}
    try:
        df = pd.read_sql_query("SELECT * FROM sofr_rates", conn_sofr)
        # Try maturity_date / rate format
        if 'maturity_date' in df.columns and 'rate' in df.columns:
            if 'dtYMD' not in df.columns and 'date' in df.columns:
                df['dtYMD'] = pd.to_datetime(df['date']).dt.strftime('%Y%m%d').astype(int)
            for dtYMD, grp in df.groupby('dtYMD'):
                grp = grp.sort_values('maturity_date')
                ref = pd.to_datetime(grp['date'].iloc[0]) if 'date' in grp.columns else datetime.today()
                grp['term'] = (pd.to_datetime(grp['maturity_date']) - ref).dt.days / 365.0
                rates = grp['rate'].astype(float).tolist()
                terms = grp['term'].tolist()
                sofr_by_date[int(dtYMD)] = {'rates': rates, 'terms': terms}
        else:
            # Wide format: columns are term names
            cols_drop = [c for c in ['date', 'dtYMD', 'index'] if c in df.columns]
            dtYMD_col = df['dtYMD'] if 'dtYMD' in df.columns else None
            df2 = df.drop(columns=cols_drop)
            for i, row in df.iterrows():
                ymd = int(row['dtYMD']) if dtYMD_col is not None else 0
                rates = [float(v) for v in df2.iloc[i].values if not pd.isna(v)]
                terms = SOFR_TERMS[:len(rates)]
                sofr_by_date[ymd] = {'rates': rates, 'terms': terms}
    except Exception:
        pass
    return sofr_by_date


def create_bulk_data_cache(start_date, end_date, precompute_sabr=True):
    """
    Load all market data into memory for fast date-by-date access.

    Supports both old schema (fwds / sabr_parameters) and new schema
    (forwards / sabr_cube).  Whichever tables are present are used.

    Returns a cache dict:
        cache['fwds'][dtYMD]  → DataFrame with columns [currency, term, fwd]
        cache['sabr'][dtYMD]  → DataFrame with columns [currency, term, alpha, beta, rho, nu]
        cache['sofr'][dtYMD]  → dict {'rates': [...], 'terms': [...]}
    """
    print(f"Loading bulk data cache {start_date} → {end_date} ...")
    cache = {'fwds': {}, 'sabr': {}, 'sofr': {}}

    conn = sqlite3.connect(db_path)
    try:
        # Discover available tables
        tables = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table'", conn
        )['name'].tolist()

        # ── Forwards ──────────────────────────────────────────────────────
        if 'fwds' in tables:
            # Old schema: ticker / value / dtYMD
            fwds_all = pd.read_sql_query(
                f"SELECT * FROM fwds WHERE dtYMD BETWEEN {start_date} AND {end_date}", conn
            )
            fwds_all.rename(columns={'value': 'fwd'}, inplace=True)
            fwds_all[['currency', 'term']] = (
                fwds_all['ticker'].apply(parse_tick_fwds).apply(pd.Series)
            )
            for dtYMD, grp in fwds_all.groupby('dtYMD'):
                cache['fwds'][int(dtYMD)] = grp[['currency', 'term', 'fwd']].reset_index(drop=True)

        elif 'forwards' in tables:
            # New schema: date / ccy / expiry / T / fwd
            fwds_all = pd.read_sql_query(
                f"SELECT date, ccy AS currency, T AS term, fwd FROM forwards "
                f"WHERE date BETWEEN {start_date} AND {end_date}", conn
            )
            for dtYMD, grp in fwds_all.groupby('date'):
                cache['fwds'][int(dtYMD)] = grp[['currency', 'term', 'fwd']].reset_index(drop=True)

        print(f"  Loaded forwards for {len(cache['fwds'])} dates")

        # ── SABR parameters ────────────────────────────────────────────────
        if precompute_sabr:
            if 'sabr_parameters' in tables:
                # Old schema
                sabr_all = pd.read_sql_query(
                    f"SELECT * FROM sabr_parameters "
                    f"WHERE dtYMD BETWEEN {start_date} AND {end_date}", conn
                )
                sabr_all['term'] = sabr_all['tenor'].map(TENOR_TERMS)
                for dtYMD, grp in sabr_all.groupby('dtYMD'):
                    cache['sabr'][int(dtYMD)] = grp.reset_index(drop=True)
                print(f"  Loaded pre-fitted SABR (old schema) for {len(cache['sabr'])} dates")

            elif 'sabr_cube' in tables:
                # New schema: date / ccy / pillar / T / alpha / beta / rho / nu
                sabr_all = pd.read_sql_query(
                    f"SELECT date, ccy AS currency, T AS term, "
                    f"alpha, beta, rho, nu FROM sabr_cube "
                    f"WHERE date BETWEEN {start_date} AND {end_date}", conn
                )
                for dtYMD, grp in sabr_all.groupby('date'):
                    cache['sabr'][int(dtYMD)] = grp[['currency', 'term', 'alpha', 'beta', 'rho', 'nu']].reset_index(drop=True)
                print(f"  Loaded pre-fitted SABR (sabr_cube) for {len(cache['sabr'])} dates")

                # Fill gaps from sabr_base (single smile per ccy/date)
                if 'sabr_base' in tables:
                    base_all = pd.read_sql_query(
                        f"SELECT date, ccy AS currency, alpha, beta, rho, nu FROM sabr_base "
                        f"WHERE date BETWEEN {start_date} AND {end_date}", conn
                    )
                    filled = 0
                    for dtYMD, grp in base_all.groupby('date'):
                        if int(dtYMD) not in cache['sabr']:
                            # Expand to standard tenors
                            rows = []
                            for T in [1/12, 2/12, 3/12, 4/12, 6/12]:
                                for _, r in grp.iterrows():
                                    rows.append({'currency': r['currency'], 'term': T,
                                                 'alpha': r['alpha'], 'beta': r.get('beta', 1.0),
                                                 'rho': r['rho'], 'nu': r['nu']})
                            cache['sabr'][int(dtYMD)] = pd.DataFrame(rows)
                            filled += 1
                    if filled:
                        print(f"  Filled {filled} additional dates from sabr_base")

            else:
                print("  No SABR table found (sabr_parameters / sabr_cube)")

    finally:
        conn.close()

    # ── load SOFR ───────────────────────────────────────────────────────────
    try:
        conn_s = sqlite3.connect(sofr_db_path)
        cache['sofr'] = _load_sofr_from_db(conn_s)
        conn_s.close()
        print(f"  Loaded SOFR for {len(cache['sofr'])} dates")
    except Exception as e:
        print(f"  SOFR DB unavailable ({e}) — will use default rate 4.0%")

    print(f"Cache ready: {len(cache['fwds'])} fwd dates, {len(cache['sabr'])} SABR dates")
    return cache


def get_fwds_from_cache(cache, dtYMD):
    """Return forward DataFrame for a given date, or empty DataFrame."""
    return cache['fwds'].get(int(dtYMD), pd.DataFrame())


def get_SABR_cube_from_cache(cache, dtYMD):
    """Return SABR parameter DataFrame for a given date, or empty DataFrame."""
    return cache['sabr'].get(int(dtYMD), pd.DataFrame())


def get_sofr_from_cache(cache, dtYMD):
    """
    Return SOFR rates dict {'rates': [...], 'terms': [...]} for a given date.
    Falls back to the nearest earlier date, then to a flat 4% curve.
    """
    ymd = int(dtYMD)
    if ymd in cache['sofr']:
        return cache['sofr'][ymd]
    # Nearest earlier date
    earlier = [k for k in sorted(cache['sofr'].keys()) if k <= ymd]
    if earlier:
        return cache['sofr'][earlier[-1]]
    # Default flat curve
    return {'rates': [4.0] * len(SOFR_TERMS), 'terms': SOFR_TERMS}
