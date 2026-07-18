# -*- coding: utf-8 -*-
"""
live_data.py -- Bloomberg live data fetcher using xbbg
=======================================================
Fetches spots, forward points, vol surface (ATM/RR/BF), and SOFR rates
for the current business day and writes them into fx.db.

Requires: xbbg, blpapi, Bloomberg Terminal running locally.

Usage
-----
    python live_data.py                  # fetch today
    python live_data.py --date 2026-06-26  # fetch specific date
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from xbbg import blp
    BLOOMBERG_LIVE = True
except ImportError:
    BLOOMBERG_LIVE = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    db_path, sofr_db_path, spots, fwd_tenors, expiries,
    TENOR_TERMS, SOFR_TERMS,
)
from logger import get_logger

log = get_logger("live_data")

# ---------------------------------------------------------------------------
# Ticker templates
# ---------------------------------------------------------------------------
SPOT_TICKER = "{ccy} BGN Curncy"
FWD_TICKER  = "{ccy}{tenor}F BGN Curncy"
ATM_TICKER  = "{ccy}{tenor}V BGN Curncy"
RR25_TICKER = "{ccy}{tenor}RR BGN Curncy"
BF25_TICKER = "{ccy}{tenor}BF BGN Curncy"
RR10_TICKER = "{ccy}{tenor}RR10 BGN Curncy"
BF10_TICKER = "{ccy}{tenor}BF10 BGN Curncy"

SOFR_TICKERS = {
    "1M":  "SOFRRATE Index",
    "3M":  "SOFR3M Index",
    "6M":  "SOFR6M Index",
    "1Y":  "SOFR1Y Index",
    "2Y":  "SOFR2Y Curncy",
    "5Y":  "SOFR5Y Curncy",
    "10Y": "SOFR10Y Curncy",
}

# ---------------------------------------------------------------------------
# Bloomberg fetchers
# ---------------------------------------------------------------------------

def _bdp(tickers: list[str], field: str = "PX_LAST") -> dict[str, float]:
    """Single-field snapshot for a list of tickers."""
    if not BLOOMBERG_LIVE:
        raise RuntimeError("xbbg/blpapi not available")
    try:
        df = blp.bdp(tickers=tickers, flds=[field])
        return {t: float(df.loc[t, field]) for t in tickers if t in df.index}
    except Exception as exc:
        log.warning("BDP failed for %s: %s", tickers[:3], exc)
        return {}


def fetch_spots(trade_date: str) -> pd.DataFrame:
    """Fetch BGN composite spot rates for all currency pairs."""
    tickers = [SPOT_TICKER.format(ccy=c) for c in spots]
    raw = _bdp(tickers)
    rows = []
    for ccy in spots:
        t = SPOT_TICKER.format(ccy=ccy)
        if t in raw:
            rows.append({"date": trade_date, "currency": ccy, "spot": raw[t]})
    return pd.DataFrame(rows)


def fetch_forwards(trade_date: str) -> pd.DataFrame:
    """Fetch outright forward rates (spot + fwd points / pip_factor) per tenor."""
    tickers = [FWD_TICKER.format(ccy=c, tenor=tn)
               for c in spots for tn in fwd_tenors]
    spot_tickers = [SPOT_TICKER.format(ccy=c) for c in spots]
    raw_fwd = _bdp(tickers)
    raw_spot = _bdp(spot_tickers)

    # JPY uses 2 dp (100 pips = 1), others use 4 dp (10000 pips = 1)
    pip_factor = {"USDJPY": 100.0, "USDCAD": 10000.0}

    rows = []
    for ccy in spots:
        spot = raw_spot.get(SPOT_TICKER.format(ccy=ccy), float("nan"))
        pf = pip_factor.get(ccy, 10000.0)
        for tn in fwd_tenors:
            t = FWD_TICKER.format(ccy=ccy, tenor=tn)
            fwd_pts = raw_fwd.get(t, float("nan"))
            fwd_rate = spot + fwd_pts / pf if not (
                np.isnan(spot) or np.isnan(fwd_pts)
            ) else float("nan")
            rows.append({
                "date": trade_date,
                "ticker": t,
                "fwd": fwd_rate,
                "currency": ccy,
                "term": TENOR_TERMS.get(tn, float("nan")),
            })
    return pd.DataFrame(rows)


def fetch_vols(trade_date: str) -> pd.DataFrame:
    """Fetch ATM, 25d RR/BF, 10d RR/BF for all pairs and tenors."""
    rows = []
    for ccy in spots:
        for tn in expiries:
            def t(tmpl): return tmpl.format(ccy=ccy, tenor=tn)
            tickers = [t(ATM_TICKER), t(RR25_TICKER), t(BF25_TICKER),
                       t(RR10_TICKER), t(BF10_TICKER)]
            raw = _bdp(tickers)
            rows.append({
                "date": trade_date,
                "currency": ccy,
                "tenor": tn,
                "term": TENOR_TERMS.get(tn, float("nan")),
                "atm":  raw.get(t(ATM_TICKER),  float("nan")) / 100.0,
                "rr25": raw.get(t(RR25_TICKER), float("nan")) / 100.0,
                "bf25": raw.get(t(BF25_TICKER), float("nan")) / 100.0,
                "rr10": raw.get(t(RR10_TICKER), float("nan")) / 100.0,
                "bf10": raw.get(t(BF10_TICKER), float("nan")) / 100.0,
            })
    return pd.DataFrame(rows)


def fetch_sofr(trade_date: str) -> pd.DataFrame:
    """Fetch SOFR curve nodes."""
    tickers = list(SOFR_TICKERS.values())
    raw = _bdp(tickers)
    rows = []
    for label, ticker in SOFR_TICKERS.items():
        rate = raw.get(ticker, float("nan"))
        if not np.isnan(rate):
            rows.append({
                "date": trade_date,
                "tenor": label,
                "rate": rate / 100.0,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# DB writers
# ---------------------------------------------------------------------------

def write_to_db(fwds: pd.DataFrame, vols: pd.DataFrame,
                sofr: pd.DataFrame, db: str = db_path) -> None:
    con = sqlite3.connect(db)
    try:
        # Delete today's stale rows before inserting
        trade_date = fwds["date"].iloc[0] if len(fwds) else None
        if trade_date:
            con.execute("DELETE FROM fwds WHERE date = ?", (trade_date,))
            con.execute("DELETE FROM vols  WHERE date = ?", (trade_date,))
        fwds.to_sql("fwds", con, if_exists="append", index=False)
        vols.to_sql("vols", con, if_exists="append", index=False)

        # SOFR into its own db
        sofr_con = sqlite3.connect(sofr_db_path)
        if trade_date:
            sofr_con.execute("DELETE FROM sofr_rates WHERE date = ?", (trade_date,))
        sofr.to_sql("sofr_rates", sofr_con, if_exists="append", index=False)
        sofr_con.commit()
        sofr_con.close()

        con.commit()
        log.info("Wrote %d fwd rows, %d vol rows, %d SOFR rows for %s",
                 len(fwds), len(vols), len(sofr), trade_date)
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(trade_date: str | None = None) -> bool:
    if trade_date is None:
        trade_date = date.today().strftime("%Y-%m-%d")

    log.info("=== live_data.py  date=%s ===", trade_date)

    if not BLOOMBERG_LIVE:
        log.error("xbbg not installed or Bloomberg Terminal not running. "
                  "Install with: pip install xbbg")
        return False

    fwds = fetch_forwards(trade_date)
    vols = fetch_vols(trade_date)
    sofr = fetch_sofr(trade_date)

    if fwds.empty or vols.empty:
        log.error("No data returned from Bloomberg — check Terminal connection")
        return False

    write_to_db(fwds, vols, sofr)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bloomberg live data fetch")
    parser.add_argument("--date", default=None, help="Trade date YYYY-MM-DD")
    args = parser.parse_args()
    success = run(args.date)
    sys.exit(0 if success else 1)
