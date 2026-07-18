# -*- coding: utf-8 -*-
"""
backfill_sofr.py — Replace placeholder rates in sofr_rates.db with real USD OIS
================================================================================
sofr_rates.db shipped with a flat 4% placeholder on every date. This script
pulls the real USD short-rate curve from Bloomberg and rewrites the table:

  - SOFR OIS   : USOSFRA..F BGN Curncy  (1M..6M)  — preferred
  - Fed Funds OIS: USSOA..F BGN Curncy  (1M..6M)  — fallback where SOFR OIS
    history is missing (SOFR OIS is thin before ~2019; FF OIS differs by bps)

It then propagates the real rates into existing derived data:
  1. fx.db sabr_base.domestic_rate  (per date, 3M node)
  2. data.csv domestic_rate / next_domestic_rate columns (per row term)

Requires Bloomberg Terminal running with xbbg installed.

Usage:
    python backfill_sofr.py
    python backfill_sofr.py --start 2018-01-01 --end 2026-06-27

Afterwards rerun:
    python compute_expected_returns.py   # expected_ret with real discounting
    python main.py                       # LP backtest
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import sofr_db_path, db_path

try:
    from xbbg import blp
    BLOOMBERG_LIVE = True
except ImportError:
    BLOOMBERG_LIVE = False

DEFAULT_START = "2018-01-01"
DEFAULT_END   = datetime.today().strftime("%Y-%m-%d")

# tenor letter → years  (Bloomberg OIS suffix convention: A=1M .. F=6M)
TENORS = {"A": 1/12, "B": 2/12, "C": 3/12, "D": 4/12, "E": 5/12, "F": 6/12}

SOFR_T = "USOSFR{x} BGN Curncy"   # SOFR OIS
FF_T   = "USSO{x} BGN Curncy"     # Fed Funds OIS (fallback)


def pull_rates(start: str, end: str) -> pd.DataFrame:
    """Return long DataFrame: date (YYYY-MM-DD), term (years), rate (decimal)."""
    sofr = {SOFR_T.format(x=x): T for x, T in TENORS.items()}
    ff   = {FF_T.format(x=x):   T for x, T in TENORS.items()}
    tickers = list(sofr) + list(ff)
    print(f"[sofr] Requesting {len(tickers)} tickers  {start} -> {end}")
    raw = blp.bdh(tickers=tickers, flds=["PX_LAST"], start_date=start, end_date=end)
    if raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    raw.index = pd.to_datetime(raw.index)

    rows = []
    for date, r in raw.iterrows():
        for x, T in TENORS.items():
            v = r.get(SOFR_T.format(x=x))
            if pd.isna(v):
                v = r.get(FF_T.format(x=x))       # FF OIS fallback
            if pd.isna(v):
                continue
            rows.append({"date": date.strftime("%Y-%m-%d"),
                         "term": round(T, 6),
                         "rate": round(float(v) / 100.0, 6)})   # % → decimal
    return pd.DataFrame(rows)


def propagate(conn_fx: sqlite3.Connection, curve_df: pd.DataFrame) -> None:
    """Push real rates into sabr_base.domestic_rate and data.csv rate columns."""
    from sofr_lookup import SofrCurve
    curve = SofrCurve()   # reads the freshly written sofr_rates.db

    # 1. sabr_base: one rate per date (3M node)
    dates = [r[0] for r in conn_fx.execute("SELECT DISTINCT date FROM sabr_base")]
    conn_fx.executemany(
        "UPDATE sabr_base SET domestic_rate = ? WHERE date = ?",
        [(curve.rate(int(d), 0.25), d) for d in dates],
    )
    conn_fx.commit()
    print(f"[sofr] sabr_base.domestic_rate updated for {len(dates)} dates")

    # 2. data.csv: per-row rate at (date, term)
    data_csv = Path(__file__).resolve().parent / "data.csv"
    if data_csv.exists():
        df = pd.read_csv(data_csv)
        uniq = df[["dtYMD", "term"]].drop_duplicates()
        uniq["_r"] = [curve.rate(int(d), float(t))
                      for d, t in zip(uniq["dtYMD"], uniq["term"])]
        df = df.merge(uniq, on=["dtYMD", "term"], how="left")
        df["domestic_rate"] = df["_r"].fillna(df["domestic_rate"])
        df["next_domestic_rate"] = df["domestic_rate"]
        df.drop(columns=["_r"]).to_csv(data_csv, index=False)
        print(f"[sofr] data.csv domestic_rate updated ({len(df):,} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Real USD OIS rates into sofr_rates.db")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end",   default=DEFAULT_END)
    args = parser.parse_args()

    if not BLOOMBERG_LIVE:
        print("[sofr] ERROR: xbbg not available — start Bloomberg Terminal and retry.")
        sys.exit(1)

    rates = pull_rates(args.start, args.end)
    if rates.empty:
        print("[sofr] No data returned — check Terminal connection.")
        sys.exit(1)
    n_dates = rates["date"].nunique()
    print(f"[sofr] Got {len(rates)} curve points across {n_dates} dates "
          f"({rates['date'].min()} -> {rates['date'].max()})")

    # Backup then rewrite the table
    bak = sofr_db_path + ".bak_synthetic"
    if not Path(bak).exists():
        shutil.copy2(sofr_db_path, bak)
        print(f"[sofr] Backup written: {bak}")

    conn = sqlite3.connect(sofr_db_path)
    conn.execute("DELETE FROM sofr_rates")
    rates.to_sql("sofr_rates", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()
    print(f"[sofr] sofr_rates rewritten: {len(rates)} rows")

    conn_fx = sqlite3.connect(db_path)
    propagate(conn_fx, rates)
    conn_fx.close()

    print()
    print("Next steps:")
    print("  1. python compute_expected_returns.py   # refresh expected_ret in data.csv")
    print("  2. python main.py                       # rerun LP backtest")


if __name__ == "__main__":
    main()
