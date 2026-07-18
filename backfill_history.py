# -*- coding: utf-8 -*-
"""
backfill_history.py — Bloomberg BDH Historical Backfill
========================================================
One-time script to fill the gap in market_vols (and downstream sabr_cube,
forwards) for Dec 3 2025 – Jun 26 2026.

Requires Bloomberg Terminal to be running with xbbg installed.

Pipeline after running this script:
    python fast_backtest.py     # calibrates SABR from new market_vols rows
    python update_data.py       # extends data.csv with real repriced P&L
    python ml_pipeline.py       # rebuilds features + backtest through Jun 2026

Usage:
    python backfill_history.py
    python backfill_history.py --start 2025-12-03 --end 2026-06-26
"""

from __future__ import annotations

import argparse
import math
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import db_path, spots

try:
    from xbbg import blp
    BLOOMBERG_LIVE = True
except ImportError:
    BLOOMBERG_LIVE = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_START = "2025-12-03"
DEFAULT_END   = "2026-06-26"
BETA          = 1.0

# Tenor label → years (for SABR term)
TENOR_TERMS = {
    "1M": 1 / 12,
    "2M": 2 / 12,
    "3M": 3 / 12,
    "4M": 4 / 12,
    "6M": 6 / 12,
}

# Tenor label → approximate calendar days to expiry
TENOR_DAYS = {
    "1M":  30,
    "2M":  61,
    "3M":  91,
    "4M": 122,
    "6M": 183,
}

# Forward-point pip factors: Bloomberg quotes in pips
PIP_FACTOR = {
    "USDJPY": 100.0,
    "USDCAD": 10000.0,
}
DEFAULT_PIP = 10000.0

# Bloomberg ticker templates — standard FX vol-surface conventions.
# Verified via BDH 2018-2026: the old "{ccy}{tn}V/RR/BF" forms all fuzzy-resolve
# to the forward-points ticker and return identical (wrong) values.
SPOT_T = "{ccy} BGN Curncy"
FWD_T  = "{ccy}{tn} BGN Curncy"     # forward points (pips)
ATM_T  = "{ccy}V{tn} BGN Curncy"    # ATM vol (percent)
RR25_T = "{ccy}25R{tn} BGN Curncy"  # 25-delta risk reversal
BF25_T = "{ccy}25B{tn} BGN Curncy"  # 25-delta butterfly
RR10_T = "{ccy}10R{tn} BGN Curncy"  # 10-delta risk reversal
BF10_T = "{ccy}10B{tn} BGN Curncy"  # 10-delta butterfly


# ---------------------------------------------------------------------------
# Delta → strike
# ---------------------------------------------------------------------------

def delta_to_strike(fwd: float, vol: float, T: float,
                    delta_pct: float, opt_type: str) -> float:
    """Black-76 delta inversion (no discounting, premium-unadjusted)."""
    delta = delta_pct / 100.0
    if opt_type.upper() == "C":
        sign = 1
    else:
        sign = -1
        delta = -delta
    # N(d1) = sign * delta  →  d1 = sign * N^{-1}(sign * delta)
    Nd1 = -sign * norm.ppf(sign * delta)
    return fwd * math.exp(Nd1 * vol * math.sqrt(T) + 0.5 * vol ** 2 * T)


# ---------------------------------------------------------------------------
# Ticker registry
# ---------------------------------------------------------------------------

def _all_tickers() -> dict[tuple, str]:
    """Map (ccy, tenor, field) → Bloomberg ticker string."""
    tickers: dict[tuple, str] = {}
    for ccy in spots:
        tickers[(ccy, None, "spot")] = SPOT_T.format(ccy=ccy)
        for tn in TENOR_TERMS:
            tickers[(ccy, tn, "fwd")]  = FWD_T.format(ccy=ccy, tn=tn)
            tickers[(ccy, tn, "atm")]  = ATM_T.format(ccy=ccy, tn=tn)
            tickers[(ccy, tn, "rr25")] = RR25_T.format(ccy=ccy, tn=tn)
            tickers[(ccy, tn, "bf25")] = BF25_T.format(ccy=ccy, tn=tn)
            tickers[(ccy, tn, "rr10")] = RR10_T.format(ccy=ccy, tn=tn)
            tickers[(ccy, tn, "bf10")] = BF10_T.format(ccy=ccy, tn=tn)
    return tickers


# ---------------------------------------------------------------------------
# Bloomberg pull
# ---------------------------------------------------------------------------

def pull_bdh(start: str, end: str) -> pd.DataFrame:
    """
    Pull PX_LAST for every ticker over [start, end].
    Returns a DataFrame with DatetimeIndex and ticker strings as columns.
    """
    registry = _all_tickers()
    all_tickers = sorted(set(registry.values()))
    print(f"[backfill] Requesting {len(all_tickers)} tickers  {start} → {end}")

    # xbbg.bdh returns MultiIndex columns: (ticker, field)
    # Only returns actual trading days — weekends/holidays are skipped automatically
    raw = blp.bdh(
        tickers=all_tickers,
        flds=["PX_LAST"],
        start_date=start,
        end_date=end,
    )
    if raw.empty:
        return pd.DataFrame()

    # Flatten to single-level columns
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    raw.index = pd.to_datetime(raw.index)
    return raw


# ---------------------------------------------------------------------------
# Convert BDH data → market_vols rows
# ---------------------------------------------------------------------------

def _get(df: pd.DataFrame, date, ticker: str) -> float:
    """Safe lookup; return nan if ticker missing or value is nan."""
    if ticker not in df.columns:
        return float("nan")
    v = df.at[date, ticker]
    return float("nan") if pd.isna(v) else float(v)


def build_market_vols(bdh_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (date, ccy, tenor) in bdh_df, produce 5 market_vols rows:
        10D put, 25D put, ATM (50 call), 25D call, 10D call.
    """
    registry  = _all_tickers()
    today_str = datetime.today().strftime("%Y-%m-%d")
    rows      = []
    skipped   = 0

    for date in bdh_df.index:
        date_int = int(date.strftime("%Y%m%d"))

        for ccy in spots:
            pf   = PIP_FACTOR.get(ccy, DEFAULT_PIP)
            spot = _get(bdh_df, date, registry[(ccy, None, "spot")])
            if math.isnan(spot):
                skipped += 1
                continue

            for tn, T in TENOR_TERMS.items():
                fwd_pts = _get(bdh_df, date, registry[(ccy, tn, "fwd")])
                atm_raw = _get(bdh_df, date, registry[(ccy, tn, "atm")])

                if math.isnan(fwd_pts) or math.isnan(atm_raw) or atm_raw <= 0:
                    skipped += 1
                    continue

                fwd  = spot + fwd_pts / pf
                atm  = atm_raw  / 100.0  # Bloomberg delivers in percent

                rr25 = _get(bdh_df, date, registry[(ccy, tn, "rr25")]) / 100.0
                bf25 = _get(bdh_df, date, registry[(ccy, tn, "bf25")]) / 100.0
                rr10 = _get(bdh_df, date, registry[(ccy, tn, "rr10")]) / 100.0
                bf10 = _get(bdh_df, date, registry[(ccy, tn, "bf10")]) / 100.0

                # Replace NaN RR/BF with 0 (flat smile assumption)
                rr25 = 0.0 if math.isnan(rr25) else rr25
                bf25 = 0.0 if math.isnan(bf25) else bf25
                rr10 = 0.0 if math.isnan(rr10) else rr10
                bf10 = 0.0 if math.isnan(bf10) else bf10

                # Standard FX vol surface quotes → individual implied vols
                vol_points = [
                    (10,  "put",  atm - rr10 / 2 + bf10),
                    (25,  "put",  atm - rr25 / 2 + bf25),
                    (50,  "call", atm),                    # ATM (same for C/P)
                    (25,  "call", atm + rr25 / 2 + bf25),
                    (10,  "call", atm + rr10 / 2 + bf10),
                ]

                expiry_dt  = date + timedelta(days=TENOR_DAYS[tn])
                expiry_int = int(expiry_dt.strftime("%Y%m%d"))

                for delta_pct, opt_type, vol in vol_points:
                    if vol <= 0.001:          # discard degenerate vols
                        continue
                    try:
                        strike = delta_to_strike(fwd, vol, T, delta_pct, opt_type[0])
                        if not math.isfinite(strike) or strike <= 0:
                            continue
                    except Exception:
                        continue

                    rows.append({
                        "date":        date_int,
                        "ccy":         ccy,
                        "expiry":      expiry_int,
                        "strike":      round(strike, 6),
                        "opt_type":    opt_type,
                        "term":        round(T, 6),
                        "fwd":         round(fwd, 6),
                        "implied_vol": round(vol, 6),
                        "delta":       float(delta_pct) if opt_type == "call" else float(-delta_pct),
                        "source":      "bloomberg_bdh",
                        "loaded_at":   today_str,
                    })

    print(f"[backfill] Built {len(rows)} market_vols rows  ({skipped} ccy/tenor combos skipped).")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def already_loaded(conn: sqlite3.Connection) -> set[int]:
    try:
        df = pd.read_sql_query("SELECT DISTINCT date FROM market_vols", conn)
        return set(df["date"].astype(int).tolist())
    except Exception:
        return set()


def insert_market_vols(df: pd.DataFrame, conn: sqlite3.Connection) -> int:
    if df.empty:
        return 0
    cols = ", ".join(df.columns)
    phs  = ", ".join(["?"] * len(df.columns))
    sql  = f"INSERT OR IGNORE INTO market_vols ({cols}) VALUES ({phs})"
    conn.executemany(sql, df.values.tolist())
    return len(df)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Bloomberg historical backfill into market_vols")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   default=DEFAULT_END,   help="End date   YYYY-MM-DD")
    args = parser.parse_args()

    if not BLOOMBERG_LIVE:
        print("[backfill] ERROR: xbbg not found or Bloomberg Terminal not running.")
        print("           Install: pip install xbbg")
        print("           Then start Bloomberg Terminal and retry.")
        sys.exit(1)

    conn  = sqlite3.connect(db_path)
    done  = already_loaded(conn)
    print(f"[backfill] Dates already in market_vols: {len(done)}")

    # Pull from Bloomberg
    bdh_df = pull_bdh(args.start, args.end)
    if bdh_df.empty:
        print("[backfill] No data returned from Bloomberg — check Terminal connection.")
        conn.close()
        sys.exit(1)

    print(f"[backfill] Bloomberg returned {len(bdh_df)} trading days.")

    # Filter to only genuinely new dates
    bdh_df = bdh_df[[
        int(d.strftime("%Y%m%d")) not in done
        for d in bdh_df.index
    ]]
    if bdh_df.empty:
        print("[backfill] All dates already loaded — nothing to do.")
        conn.close()
        return

    print(f"[backfill] Processing {len(bdh_df)} new dates "
          f"({bdh_df.index[0].date()} → {bdh_df.index[-1].date()})...")

    # Convert to market_vols rows
    mv = build_market_vols(bdh_df)
    if mv.empty:
        print("[backfill] No valid rows produced — verify tickers / Bloomberg connection.")
        conn.close()
        sys.exit(1)

    # Write
    n = insert_market_vols(mv, conn)
    conn.commit()
    conn.close()

    print(f"[backfill] Done. {n} rows written to market_vols.")
    print()
    print("Next steps:")
    print("  1. python fast_backtest.py    # calibrate SABR → sabr_cube / forwards")
    print("  2. python update_data.py      # extend data.csv with real P&L")
    print("  3. python ml_pipeline.py      # rebuild ML features + backtest")
    print("  OR just run:  run_update.bat")


if __name__ == "__main__":
    main()
