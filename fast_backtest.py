# -*- coding: utf-8 -*-
"""
fast_backtest.py — SABR Calibration Pipeline
=============================================
Reads new implied-vol data from `market_vols`, calibrates SABR for each
(date, ccy, tenor), and writes the results back to `sabr_cube`, `sabr_base`,
and `forwards` in the local fx.db.

Running this each day ensures the downstream `update_data.py` always has the
SABR parameters it needs to extend data.csv.

DB tables consumed:
  market_vols : (date, ccy, expiry, strike, opt_type, term, fwd, implied_vol)

DB tables produced / extended:
  sabr_cube   : (date, ccy, pillar, T, alpha, beta, rho, nu, sigma_atm)
  sabr_base   : (date, ccy, alpha, beta, rho, nu, domestic_rate)
  forwards    : (date, ccy, expiry, T, fwd)
"""

import sqlite3
import warnings
import numpy as np
import pandas as pd
from datetime import datetime

warnings.filterwarnings("ignore")

try:
    from config import db_path
except ImportError:
    db_path = r"C:\prod\fx\fx.db"

from option_utilities import fit_sabr, sabr_volatility
from sofr_lookup import get_sofr_curve

BETA        = 1.0
MIN_STRIKES = 3        # need at least this many points to calibrate SABR
SOFR        = get_sofr_curve()   # USD rate curve (sofr_rates.db; 4% fallback)


def load_market_vols(conn) -> pd.DataFrame:
    """Load all market_vols rows, parse date and expiry."""
    mv = pd.read_sql_query("SELECT * FROM market_vols", conn)
    mv['date']   = pd.to_numeric(mv['date'],   errors='coerce').astype(int)
    mv['expiry'] = pd.to_numeric(mv['expiry'], errors='coerce').astype(int)
    mv['fwd']         = pd.to_numeric(mv['fwd'],         errors='coerce')
    mv['implied_vol'] = pd.to_numeric(mv['implied_vol'], errors='coerce')
    mv['strike']      = pd.to_numeric(mv['strike'],      errors='coerce')
    mv = mv.dropna(subset=['date', 'ccy', 'expiry', 'fwd', 'implied_vol', 'strike'])
    mv['T'] = mv.apply(lambda r: max(
        (datetime.strptime(str(int(r['expiry'])), '%Y%m%d') -
         datetime.strptime(str(int(r['date'])),   '%Y%m%d')).days / 365.25, 1e-4), axis=1)
    return mv


def already_calibrated_dates(conn) -> set:
    """Dates already present in sabr_cube."""
    try:
        df = pd.read_sql_query("SELECT DISTINCT date FROM sabr_cube", conn)
        return set(df['date'].astype(int).tolist())
    except Exception:
        return set()


def pillar_label(T: float) -> str:
    """Map T (years) to nearest standard pillar label."""
    pillars = [(1/12, '1M'), (2/12, '2M'), (3/12, '3M'), (4/12, '4M'), (6/12, '6M')]
    return min(pillars, key=lambda x: abs(x[0] - T))[1]


def calibrate_and_store(conn, mv: pd.DataFrame, date: int):
    """
    Calibrate SABR for every (ccy, tenor-group) on `date` and write
    results to sabr_cube, sabr_base, and forwards.
    """
    day_data = mv[mv['date'] == date].copy()

    cube_rows  = []
    base_rows  = []
    fwd_rows   = []

    for (ccy, expiry), grp in day_data.groupby(['ccy', 'expiry']):
        grp = grp.dropna(subset=['strike', 'implied_vol', 'fwd'])
        if len(grp) < MIN_STRIKES:
            continue

        T   = float(grp['T'].mean())
        fwd = float(grp['fwd'].mean())

        strikes = grp['strike'].values.astype(float)
        vols    = grp['implied_vol'].values.astype(float)

        try:
            params = fit_sabr(fwd, strikes, vols, T, beta=BETA)
        except Exception:
            # Fallback: ATM vol only
            atm_vol = float(np.interp(fwd, sorted(strikes), vols[np.argsort(strikes)]))
            params  = {'alpha': atm_vol, 'beta': BETA, 'rho': -0.25, 'nu': 0.8}

        sigma_atm = sabr_volatility(params['alpha'], params['beta'],
                                     params['rho'],   params['nu'], fwd, fwd, T)
        pil = pillar_label(T)

        cube_rows.append({
            'date': date, 'ccy': ccy, 'pillar': pil, 'T': T,
            'alpha': params['alpha'], 'beta': params['beta'],
            'rho': params['rho'], 'nu': params['nu'], 'sigma_atm': sigma_atm,
        })
        fwd_rows.append({
            'date': date, 'ccy': ccy, 'expiry': expiry, 'T': T, 'fwd': fwd,
        })

    # sabr_base: median params across tenors for each ccy
    if cube_rows:
        cube_df = pd.DataFrame(cube_rows)
        for ccy, grp in cube_df.groupby('ccy'):
            base_rows.append({
                'date': date, 'ccy': ccy,
                'alpha': float(grp['alpha'].median()),
                'beta':  BETA,
                'rho':   float(grp['rho'].median()),
                'nu':    float(grp['nu'].median()),
                'domestic_rate': SOFR.rate(date, 0.25),
            })

    # Write to DB — deduplicate on unique keys first, then use INSERT OR IGNORE
    def _insert_ignore(df, table, conn):
        if df.empty:
            return
        cols   = ', '.join(df.columns)
        phs    = ', '.join(['?'] * len(df.columns))
        sql    = f"INSERT OR IGNORE INTO {table} ({cols}) VALUES ({phs})"
        conn.executemany(sql, df.values.tolist())

    if cube_rows:
        cube_df = (pd.DataFrame(cube_rows)
                     .drop_duplicates(subset=['date', 'ccy', 'pillar']))
        _insert_ignore(cube_df, 'sabr_cube', conn)

    if base_rows:
        base_df = (pd.DataFrame(base_rows)
                     .drop_duplicates(subset=['date', 'ccy']))
        _insert_ignore(base_df, 'sabr_base', conn)

    if fwd_rows:
        fwd_df = (pd.DataFrame(fwd_rows)
                    .drop_duplicates(subset=['date', 'ccy', 'expiry']))
        _insert_ignore(fwd_df, 'forwards', conn)

    return len(cube_rows)


def main():
    print(f"[fast_backtest] Connected to {db_path}")
    conn = sqlite3.connect(db_path)

    try:
        mv = load_market_vols(conn)
        if mv.empty:
            print("[fast_backtest] market_vols is empty — nothing to calibrate.")
            return

        mv_dates   = set(mv['date'].unique())
        done_dates = already_calibrated_dates(conn)
        new_dates  = sorted(mv_dates - done_dates)

        print(f"[fast_backtest] market_vols dates:  {sorted(mv_dates)}")
        print(f"[fast_backtest] already calibrated: {len(done_dates)} dates")
        print(f"[fast_backtest] new dates to calibrate: {new_dates}")

        if not new_dates:
            print("[fast_backtest] All market_vols dates already in sabr_cube — nothing to do.")
            return

        total = 0
        for date in new_dates:
            n = calibrate_and_store(conn, mv, date)
            print(f"  {date}: {n} pillar rows written to sabr_cube")
            total += n

        conn.commit()
        print(f"[fast_backtest] Done. {total} total sabr_cube rows added for {len(new_dates)} date(s).")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
