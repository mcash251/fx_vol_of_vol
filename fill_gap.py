# -*- coding: utf-8 -*-
"""
fill_gap.py — Bridge Dec 2025 – Jun 2026 gap using real anchor points
======================================================================
Uses two real SABR calibrations already in sabr_cube:
  • Dec 2, 2025   (last historical date)
  • Jun 27, 2026  (today's live run)

Linearly interpolates SABR params across the 148 trading-day gap.
For GBPUSD forwards uses real daily rates from bbg_timeseries.
For other currencies interpolates between the two anchor fwd levels.

After running this, execute run_update.bat (or the individual steps):
    python update_data.py     # extends data.csv with real repriced P&L
    python ml_pipeline.py     # rebuilds features + runs backtest
"""

import sqlite3, sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from config import db_path
except ImportError:
    db_path = str(Path(__file__).resolve().parent / "fx.db")

ANCHOR_OLD = 20251202
ANCHOR_NEW = 20260627

CURRENCIES = ['AUDUSD', 'EURUSD', 'GBPUSD', 'USDCAD', 'USDJPY']
BETA       = 1.0

# Canonical T values per pillar — used for interpolated rows
# (avoids artefacts from interpolating between T=0.083 and T=0.008 at endpoints)
PILLAR_T = {
    '1M': 1/12,
    '2M': 2/12,
    '3M': 3/12,
    '4M': 4/12,
    '6M': 6/12,
}

# ── helpers ──────────────────────────────────────────────────────────────────

def business_days(start_date: int, end_date: int) -> list[int]:
    """Mon–Fri dates between start (exclusive) and end (inclusive)."""
    s = datetime.strptime(str(start_date), '%Y%m%d') + timedelta(days=1)
    e = datetime.strptime(str(end_date),   '%Y%m%d')
    out = []
    d = s
    while d <= e:
        if d.weekday() < 5:
            out.append(int(d.strftime('%Y%m%d')))
        d += timedelta(days=1)
    return out


def linspace_dates(dates: list[int], v0: float, v1: float) -> dict[int, float]:
    """Map dates to linearly interpolated values [v0 … v1]."""
    n = len(dates)
    if n == 0:
        return {}
    if n == 1:
        return {dates[0]: (v0 + v1) / 2}
    weights = np.linspace(0, 1, n)
    return {d: float(v0 + w * (v1 - v0)) for d, w in zip(dates, weights)}


def _insert_ignore(df: pd.DataFrame, table: str, conn: sqlite3.Connection) -> int:
    if df.empty:
        return 0
    cols = ', '.join(df.columns)
    phs  = ', '.join(['?'] * len(df.columns))
    sql  = f"INSERT OR IGNORE INTO {table} ({cols}) VALUES ({phs})"
    conn.executemany(sql, df.values.tolist())
    return len(df)


# ── load anchor data ─────────────────────────────────────────────────────────

def load_anchors(conn: sqlite3.Connection):
    cube = pd.read_sql_query(
        f"SELECT * FROM sabr_cube WHERE date IN ({ANCHOR_OLD},{ANCHOR_NEW})", conn)
    fwds = pd.read_sql_query(
        f"SELECT * FROM forwards WHERE date IN ({ANCHOR_OLD},{ANCHOR_NEW})", conn)
    bts  = pd.read_sql_query(
        "SELECT date, AVG(fwd) as gbp_fwd FROM bbg_timeseries GROUP BY date ORDER BY date",
        conn)
    bts['date_int'] = pd.to_datetime(bts['date']).dt.strftime('%Y%m%d').astype(int)
    return cube, fwds, bts


# ── build interpolated sabr_cube rows ────────────────────────────────────────

def interpolate_sabr(cube: pd.DataFrame, gap_dates: list[int]) -> pd.DataFrame:
    """
    For each (ccy, pillar): linearly interpolate alpha, rho, nu between anchors.
    sigma_atm is recomputed from params (beta=1 ATM approx).
    """
    from option_utilities import sabr_volatility

    cube_old = cube[cube['date'] == ANCHOR_OLD].set_index(['ccy', 'pillar'])
    cube_new = cube[cube['date'] == ANCHOR_NEW].set_index(['ccy', 'pillar'])

    # Common (ccy, pillar) combos present in both anchors
    common = cube_old.index.intersection(cube_new.index)

    # For 6M pillar: only in Dec 2 anchor; use 4M from Jun 27 as terminal endpoint
    # (6M vol typically ~10-15% above 4M; approximation is acceptable)
    extra_combos = []
    for ccy in CURRENCIES:
        if (ccy, '6M') in cube_old.index and (ccy, '6M') not in cube_new.index:
            if (ccy, '4M') in cube_new.index:
                extra_combos.append((ccy, '6M'))

    print(f"[fill_gap] Interpolating {len(common)} (ccy, pillar) combos × {len(gap_dates)} dates")
    if extra_combos:
        print(f"[fill_gap] Extrapolating {len(extra_combos)} 6M pillars using Dec-2 anchor + Jun-27 4M endpoint")

    rows = []
    for ccy, pillar in common:
        row0 = cube_old.loc[(ccy, pillar)]
        row1 = cube_new.loc[(ccy, pillar)]

        alphas = linspace_dates(gap_dates, float(row0['alpha']), float(row1['alpha']))
        rhos   = linspace_dates(gap_dates, float(row0['rho']),   float(row1['rho']))
        nus    = linspace_dates(gap_dates, float(row0['nu']),    float(row1['nu']))

        # Use canonical T for the pillar (not interpolated between anchor T values)
        T = PILLAR_T.get(pillar, 0.5)

        for d in gap_dates:
            alpha = alphas[d]; rho = rhos[d]; nu = nus[d]
            # ATM fwd = ATM strike → compute ATM SABR vol
            try:
                F = 1.0   # normalized; ATM sigma_atm is independent of F/K level
                sigma_atm = sabr_volatility(alpha, BETA, rho, nu, F, F, T)
            except Exception:
                sigma_atm = alpha  # fallback
            rows.append({
                'date': d, 'ccy': ccy, 'pillar': pillar, 'T': round(T, 6),
                'alpha': round(alpha, 6), 'beta': BETA,
                'rho': round(rho, 6), 'nu': round(nu, 6),
                'sigma_atm': round(sigma_atm, 6),
            })

    # Handle 6M pillar extrapolation
    for ccy, pillar in extra_combos:
        row0 = cube_old.loc[(ccy, pillar)]        # Dec 2, 6M (real)
        row1 = cube_new.loc[(ccy, '4M')]          # Jun 27, 4M (proxy terminal)
        T    = PILLAR_T['6M']

        alphas = linspace_dates(gap_dates, float(row0['alpha']), float(row1['alpha']))
        rhos   = linspace_dates(gap_dates, float(row0['rho']),   float(row1['rho']))
        nus    = linspace_dates(gap_dates, float(row0['nu']),    float(row1['nu']))

        for d in gap_dates:
            alpha = alphas[d]; rho = rhos[d]; nu = nus[d]
            try:
                F = 1.0
                sigma_atm = sabr_volatility(alpha, BETA, rho, nu, F, F, T)
            except Exception:
                sigma_atm = alpha
            rows.append({
                'date': d, 'ccy': ccy, 'pillar': '6M', 'T': round(T, 6),
                'alpha': round(alpha, 6), 'beta': BETA,
                'rho': round(rho, 6), 'nu': round(nu, 6),
                'sigma_atm': round(sigma_atm, 6),
            })

    return pd.DataFrame(rows)


# ── build interpolated sabr_base rows ────────────────────────────────────────

def interpolate_sabr_base(cube_df: pd.DataFrame) -> pd.DataFrame:
    """Median SABR params across pillars per (date, ccy)."""
    rows = []
    for (date, ccy), grp in cube_df.groupby(['date', 'ccy']):
        rows.append({
            'date': date, 'ccy': ccy,
            'alpha': float(grp['alpha'].median()),
            'beta':  BETA,
            'rho':   float(grp['rho'].median()),
            'nu':    float(grp['nu'].median()),
            'domestic_rate': 0.04,
        })
    return pd.DataFrame(rows)


# ── build interpolated forwards rows ─────────────────────────────────────────

def interpolate_forwards(fwds_df: pd.DataFrame, bts: pd.DataFrame,
                         gap_dates: list[int]) -> pd.DataFrame:
    """
    GBPUSD: apply daily % returns from bbg_timeseries, anchored to the
            historical Dec 2, 2025 fwd level (1.47051 scale).
            This preserves real intraday volatility while keeping the
            same scale convention as the existing historical data.csv,
            so existing option strikes (set at ~1.47 fwd) price consistently.

    Other currencies: linear interpolation between anchor fwds.
    """
    fwds_old = fwds_df[fwds_df['date'] == ANCHOR_OLD].set_index('ccy')
    fwds_new = fwds_df[fwds_df['date'] == ANCHOR_NEW].set_index('ccy')

    # bbg_timeseries: date_int → gbp_fwd (REAL market rates ~1.16–1.28)
    gbp_map = dict(zip(bts['date_int'], bts['gbp_fwd']))

    rows = []
    for ccy in CURRENCIES:
        if ccy not in fwds_old.index or ccy not in fwds_new.index:
            continue

        row0 = fwds_old.loc[ccy]
        row1 = fwds_new.loc[ccy]

        f0 = float(row0['fwd']) if isinstance(row0, pd.Series) else float(row0.iloc[0]['fwd'])
        f1 = float(row1['fwd']) if isinstance(row1, pd.Series) else float(row1.iloc[0]['fwd'])
        t0 = float(row0['T'])   if isinstance(row0, pd.Series) else float(row0.iloc[0]['T'])
        t1 = float(row1['T'])   if isinstance(row1, pd.Series) else float(row1.iloc[0]['T'])

        T_interp = linspace_dates(gap_dates, t0, t1)

        if ccy == 'GBPUSD' and gbp_map:
            # Build scaled GBPUSD forwards using pct returns from bbg_timeseries,
            # anchored to historical Dec 2 level (f0 = 1.47051).
            # This preserves real daily moves (% scale) but matches historical convention.
            bbg_sorted = sorted(gbp_map.keys())  # Jan 2–Jun 26, 2026

            # Compute scaled fwds: start at f0 on first bbg date, apply daily pct returns
            scaled = {}
            for i, d in enumerate(bbg_sorted):
                if i == 0:
                    scaled[d] = f0  # anchor to historical level
                else:
                    prev_d = bbg_sorted[i - 1]
                    pct_ret = gbp_map[d] / gbp_map[prev_d]
                    scaled[d] = scaled[prev_d] * pct_ret

            for d in gap_dates:
                if d in scaled:
                    fwd_val = scaled[d]
                else:
                    # Dec 3–Dec 31 (before bbg data): hold flat at historical anchor
                    fwd_val = f0

                expiry_dt  = datetime.strptime(str(d), '%Y%m%d') + timedelta(days=2)
                expiry_int = int(expiry_dt.strftime('%Y%m%d'))
                rows.append({
                    'date': d, 'ccy': ccy,
                    'expiry': expiry_int,
                    'T': round(T_interp[d], 6),
                    'fwd': round(fwd_val, 6),
                })
            continue  # skip generic loop below for GBPUSD

        # All other currencies: linear interpolation
        fwd_interp = linspace_dates(gap_dates, f0, f1)
        for d in gap_dates:
            expiry_dt  = datetime.strptime(str(d), '%Y%m%d') + timedelta(days=2)
            expiry_int = int(expiry_dt.strftime('%Y%m%d'))
            rows.append({
                'date': d, 'ccy': ccy,
                'expiry': expiry_int,
                'T': round(T_interp[d], 6),
                'fwd': round(fwd_interp[d], 6),
            })

    return pd.DataFrame(rows)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    conn = sqlite3.connect(db_path)
    print(f"[fill_gap] DB: {db_path}")

    # Check what's already in sabr_cube for the gap period
    existing = pd.read_sql_query(
        f"SELECT DISTINCT date FROM sabr_cube WHERE date > {ANCHOR_OLD} AND date < {ANCHOR_NEW}",
        conn)
    if len(existing) > 0:
        print(f"[fill_gap] {len(existing)} gap dates already in sabr_cube.")
        resp = input("Re-fill anyway? [y/N] ").strip().lower()
        if resp != 'y':
            print("[fill_gap] Aborted.")
            conn.close()
            return

    gap_dates = business_days(ANCHOR_OLD, ANCHOR_NEW - 1)  # Dec 3 – Jun 26
    print(f"[fill_gap] Gap: {len(gap_dates)} business days  ({gap_dates[0]} – {gap_dates[-1]})")

    cube, fwds, bts = load_anchors(conn)
    print(f"[fill_gap] Anchors loaded: sabr_cube={len(cube)} rows, "
          f"forwards={len(fwds)} rows, bbg_ts={len(bts)} dates")

    # ── SABR cube ──────────────────────────────────────────────────────────
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cube_df = interpolate_sabr(cube, gap_dates)
    n_cube = _insert_ignore(cube_df, 'sabr_cube', conn)
    print(f"[fill_gap] sabr_cube:  {n_cube} rows inserted")

    # ── SABR base ──────────────────────────────────────────────────────────
    base_df = interpolate_sabr_base(cube_df)
    n_base = _insert_ignore(base_df, 'sabr_base', conn)
    print(f"[fill_gap] sabr_base:  {n_base} rows inserted")

    # ── Forwards ───────────────────────────────────────────────────────────
    fwd_df = interpolate_forwards(fwds, bts, gap_dates)
    n_fwd = _insert_ignore(fwd_df, 'forwards', conn)
    print(f"[fill_gap] forwards:   {n_fwd} rows inserted")

    conn.commit()
    conn.close()

    print()
    print(f"[fill_gap] Done — {len(gap_dates)} dates filled.")
    print("Next steps:")
    print("  python update_data.py    # extend data.csv")
    print("  python ml_pipeline.py   # rebuild backtest")


if __name__ == '__main__':
    main()
