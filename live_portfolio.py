# -*- coding: utf-8 -*-
"""
live_portfolio.py -- Daily portfolio valuation and delta hedging
================================================================
Loads live option positions from fx.db, revalues them using today's
SABR parameters and forwards, computes delta hedges, and writes hedge
orders + updated valuations back to the database.

Usage
-----
    python live_portfolio.py
    python live_portfolio.py --date 2026-06-27 --dry-run
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import db_path, TENOR_TERMS
from option_utilities import (
    get_SABR_cube_from_cache,
    get_fwds_from_cache,
    get_sofr_from_cache,
    create_bulk_data_cache,
    interpolate_sabr_params,
    get_sofr_rates,
)
from fxoption import FX_Option
from logger import get_logger

log = get_logger("live_portfolio")

NOTIONAL = 1_000_000


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def load_positions(db: str = db_path) -> pd.DataFrame:
    """Load all open option positions from the options table."""
    con = sqlite3.connect(db)
    try:
        df = pd.read_sql(
            "SELECT * FROM options WHERE position != 0", con
        )
    except Exception:
        df = pd.DataFrame()
    con.close()
    return df


def load_prior_valuations(trade_date: str, db: str = db_path) -> pd.DataFrame:
    """Load yesterday's valuations for P&L attribution."""
    con = sqlite3.connect(db)
    try:
        df = pd.read_sql(
            "SELECT * FROM daily_valuations WHERE date < ? ORDER BY date DESC",
            con, params=(trade_date,)
        )
        # Keep only the most recent prior row per option_id
        df = df.sort_values("date").groupby("option_id").last().reset_index()
    except Exception:
        df = pd.DataFrame()
    con.close()
    return df


def ensure_valuation_table(db: str = db_path) -> None:
    con = sqlite3.connect(db)
    con.execute("""
        CREATE TABLE IF NOT EXISTS daily_valuations (
            date        TEXT NOT NULL,
            option_id   TEXT NOT NULL,
            currency    TEXT,
            option_type TEXT,
            strike      REAL,
            expiry      TEXT,
            position    REAL,
            term        REAL,
            forward     REAL,
            vol         REAL,
            price       REAL,
            delta_f     REAL,
            gamma_f     REAL,
            vega        REAL,
            theta_b76   REAL,
            volga       REAL,
            mv          REAL,
            delta_hedge REAL,
            PRIMARY KEY (date, option_id)
        )
    """)
    con.execute("""
        CREATE TABLE IF NOT EXISTS hedge_orders (
            date        TEXT NOT NULL,
            currency    TEXT NOT NULL,
            net_delta   REAL,
            hedge_notl  REAL,
            direction   TEXT,
            PRIMARY KEY (date, currency)
        )
    """)
    con.commit()
    con.close()


def write_valuations(rows: list[dict], trade_date: str,
                     db: str = db_path) -> None:
    con = sqlite3.connect(db)
    con.execute("DELETE FROM daily_valuations WHERE date = ?", (trade_date,))
    pd.DataFrame(rows).to_sql("daily_valuations", con,
                               if_exists="append", index=False)
    con.commit()
    con.close()


def write_hedges(hedge_orders: dict[str, float],
                 trade_date: str, db: str = db_path) -> None:
    con = sqlite3.connect(db)
    con.execute("DELETE FROM hedge_orders WHERE date = ?", (trade_date,))
    rows = []
    for ccy, net_delta in hedge_orders.items():
        notl = net_delta * NOTIONAL
        rows.append({
            "date": trade_date,
            "currency": ccy,
            "net_delta": round(net_delta, 6),
            "hedge_notl": round(notl, 2),
            "direction": "BUY" if net_delta > 0 else "SELL",
        })
    pd.DataFrame(rows).to_sql("hedge_orders", con,
                               if_exists="append", index=False)
    con.commit()
    con.close()


# ---------------------------------------------------------------------------
# Valuation engine
# ---------------------------------------------------------------------------

def value_position(row: pd.Series, fwds_df: pd.DataFrame,
                   sabr_df: pd.DataFrame, sofr: dict,
                   trade_date: str) -> dict:
    """Revalue one option position using current market data."""
    ccy         = row["currency"]
    opt_type    = row["option_type"]
    strike      = float(row["strike"])
    expiry_str  = str(row["expiry"])
    position    = float(row["position"])

    expiry_dt = datetime.strptime(expiry_str, "%Y-%m-%d").date()
    today_dt  = datetime.strptime(trade_date, "%Y-%m-%d").date()
    term      = max((expiry_dt - today_dt).days / 365.0, 1.0 / 252)

    # Get forward for this term
    fwd_row = fwds_df[fwds_df["currency"] == ccy]
    if fwd_row.empty:
        return {}
    from scipy.interpolate import interp1d
    terms = fwd_row["term"].values
    fwds_ = fwd_row["fwd"].values
    try:
        fwd = float(np.interp(term, terms, fwds_))
    except Exception:
        fwd = float(fwds_[0])

    # Get SABR params interpolated at this term
    ccy_sabr = sabr_df[sabr_df["currency"] == ccy]
    if ccy_sabr.empty:
        return {}
    params = interpolate_sabr_params(ccy_sabr, term)
    if params is None:
        return {}
    alpha, beta, rho, nu = params

    # SOFR rate interpolated at term
    sofr_rates_ = sofr.get("rates", [0.04])
    sofr_terms_ = sofr.get("terms", [0.5])
    r = float(np.interp(term, sofr_terms_, sofr_rates_))

    # Compute SABR vol at strike
    from option_utilities import sabr_volatility
    vol = sabr_volatility(alpha, beta, rho, nu, fwd, strike, term)
    if np.isnan(vol) or vol <= 0:
        vol = float(ccy_sabr["alpha"].mean())  # fallback: use ATM approx

    opt = FX_Option(fwd, strike, term, vol, r, opt_type)
    greeks = opt.price()
    volga  = opt.get_volga_sabr(alpha, beta, rho, nu)

    mv          = greeks["price"] * position
    delta_hedge = -greeks["delta_f"] * position  # hedge = sell delta

    return {
        "date":        trade_date,
        "option_id":   row["option_id"],
        "currency":    ccy,
        "option_type": opt_type,
        "strike":      strike,
        "expiry":      expiry_str,
        "position":    position,
        "term":        round(term, 4),
        "forward":     round(fwd, 6),
        "vol":         round(vol, 6),
        "price":       round(greeks["price"], 2),
        "delta_f":     round(greeks["delta_f"], 6),
        "gamma_f":     round(greeks["gamma_f"], 4),
        "vega":        round(greeks["vega"], 2),
        "theta_b76":   round(greeks["theta_b76"], 2),
        "volga":       round(volga, 4),
        "mv":          round(mv, 2),
        "delta_hedge": round(delta_hedge, 6),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(trade_date: str | None = None, dry_run: bool = False) -> pd.DataFrame:
    if trade_date is None:
        trade_date = date.today().strftime("%Y-%m-%d")

    dtYMD = trade_date.replace("-", "")
    log.info("=== live_portfolio.py  date=%s  dry_run=%s ===", trade_date, dry_run)

    ensure_valuation_table()
    positions = load_positions()
    if positions.empty:
        log.warning("No open positions found in fx.db options table.")
        return pd.DataFrame()

    log.info("Loaded %d open positions", len(positions))

    # Build data cache for today
    cache = create_bulk_data_cache(
        start_date=datetime.strptime(trade_date, "%Y-%m-%d"),
        end_date=datetime.strptime(trade_date, "%Y-%m-%d"),
        precompute_sabr=True,
    )

    fwds_df = get_fwds_from_cache(cache, dtYMD)
    sabr_df = get_SABR_cube_from_cache(cache, dtYMD)
    sofr    = get_sofr_from_cache(cache, dtYMD)

    if fwds_df is None or fwds_df.empty:
        log.error("No forward data for %s — did live_data.py run?", trade_date)
        return pd.DataFrame()

    # Value each position
    valuation_rows = []
    for _, row in positions.iterrows():
        v = value_position(row, fwds_df, sabr_df, sofr, trade_date)
        if v:
            valuation_rows.append(v)

    val_df = pd.DataFrame(valuation_rows)
    if val_df.empty:
        log.error("Valuation returned no results")
        return pd.DataFrame()

    # Aggregate delta hedges by currency
    hedge_orders = {}
    for ccy, grp in val_df.groupby("currency"):
        net_delta = float(grp["delta_hedge"].sum())
        hedge_orders[ccy] = net_delta
        log.info("  %s  net_delta=%.4f  hedge_notl=$%,.0f  %s",
                 ccy, net_delta, abs(net_delta * NOTIONAL),
                 "BUY" if net_delta > 0 else "SELL")

    if not dry_run:
        write_valuations(valuation_rows, trade_date)
        write_hedges(hedge_orders, trade_date)
        log.info("Valuations and hedge orders written to db")
    else:
        log.info("[DRY RUN] No writes performed")

    # Summary
    total_mv    = val_df["mv"].sum()
    total_theta = val_df["theta_b76"].sum() * val_df["position"].sum()
    total_vega  = val_df["vega"].sum()
    log.info("Portfolio summary: MV=$%,.0f  theta=$%,.0f/day  vega=$%,.0f",
             total_mv, total_theta, total_vega)

    return val_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Portfolio valuation and delta hedge")
    parser.add_argument("--date", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.date, args.dry_run)
