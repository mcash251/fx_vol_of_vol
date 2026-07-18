# -*- coding: utf-8 -*-
"""
option_comparison.py -- Bloomberg vs SABR/Black-76 option price comparison
===========================================================================
Supports two CSV input formats:

  1. SECURITY_ID format (bberg_fx_options.csv):
       PORTFOLIO NAME | SECURITY_ID                      | QUANTITY
       Decode  : "EURUSD 07/31/2026 1.217 C Curncy"
       Ticker  : the SECURITY_ID field itself

  2. BOP ticker format (gbp_option_tickers.csv):
       ticker
       BOP0023365P
       Bloomberg ticker = "{ticker} Curncy"
       All metadata (expiry, strike, type, ccy) fetched via BDP.

Workflow
--------
  1. Load CSV → build Bloomberg tickers
  2. BDP  : fetch FXOPT_PREMIUM, FXOPT_VOL, OPT_EXPIRE_DT,
            OPT_STRIKE_PX, OPT_PUT_CALL, CRNCY  (all fields for BOP tickers)
  3. BDH  : historical FXOPT_PREMIUM on expiry date for expired options
  4. SABR + Black-76 -> our computed premium
  5. Compare and write HTML report + CSV

Usage
-----
    python option_comparison.py                              # today, bberg_fx_options.csv
    python option_comparison.py --csv gbp_option_tickers.csv # use portfolio tickers
    python option_comparison.py --date 2026-06-27            # specific date
    python option_comparison.py --demo                       # offline (simulated BBG)
    python option_comparison.py --live-only                  # skip expired
    python option_comparison.py --ccy EURUSD GBPUSD          # filter currencies
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import json
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import db_path, TENOR_TERMS
from logger import get_logger
from fxoption import FX_Option

try:
    from option_utilities import (
        sabr_volatility,
        interpolate_sabr_params,
        get_forward_with_fwds,
    )
except ImportError:
    from utilities import sabr_volatility, interpolate_sabr_params, get_forward_with_fwds

try:
    from xbbg import blp
    BBG_LIVE = True
except Exception:
    BBG_LIVE = False

log = get_logger("option_comparison")
NOTIONAL   = 1_000_000
CSV_PATH   = ROOT / "bberg_fx_options.csv"
REPORT_DIR = ROOT  # write reports alongside the script

# Bloomberg fields — price + metadata (needed for BOP tickers which carry no inline info)
BDP_FIELDS = [
    "FXOPT_PREMIUM",      # option premium (% of notional, domestic ccy)
    "FXOPT_VOL",          # Bloomberg implied vol (%)
    "OPT_PUT_CALL",       # "Call" / "Put"  (or 1/0 depending on security type)
    "OPT_STRIKE_PX",      # strike price
    "OPT_EXPIRE_DT",      # expiry date
    "CRNCY",              # base currency  e.g. "GBP" → GBPUSD
    "FXOPT_DELTA",        # delta
]
BDH_FIELD  = "FXOPT_PREMIUM"

# Currency pair lookup: BBG base ccy → our 6-char pair (USD-quoted pairs)
_CCY_TO_PAIR = {
    "GBP": "GBPUSD", "EUR": "EURUSD", "AUD": "AUDUSD",
    "JPY": "USDJPY", "CAD": "USDCAD",
    # full pair already → pass through
    "GBPUSD": "GBPUSD", "EURUSD": "EURUSD", "AUDUSD": "AUDUSD",
    "USDJPY": "USDJPY", "USDCAD": "USDCAD",
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. CSV loaders — auto-detect format from columns
# ──────────────────────────────────────────────────────────────────────────────

def load_options(path: Path) -> pd.DataFrame:
    """
    Detect CSV format and return a normalised DataFrame with columns:
      SECURITY_ID, bbg_ticker, currency, expiry (MM/DD/YYYY),
      expiry_dt, strike, opt_type
    For BOP ticker CSVs the option metadata columns will be empty (NaN)
    until filled by fetch_bdp_metadata().
    """
    df = pd.read_csv(path)
    cols = [c.lower().strip() for c in df.columns]

    if "security_id" in cols:
        return _parse_security_id_csv(df)
    elif "ticker" in cols:
        return _parse_bop_ticker_csv(df)
    else:
        raise ValueError(f"Unrecognised CSV columns: {df.columns.tolist()}")


def _parse_security_id_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Old format: PORTFOLIO NAME | SECURITY_ID | QUANTITY"""
    parsed = df["SECURITY_ID"].str.extract(
        r"(?P<currency>\w+)\s+(?P<expiry>\d{2}/\d{2}/\d{4})\s+"
        r"(?P<strike>[\d.]+)\s+(?P<raw_type>[CP])\s+Curncy"
    )
    df["bbg_ticker"] = df["SECURITY_ID"]
    df["currency"]   = parsed["currency"]
    df["expiry"]     = parsed["expiry"]
    df["strike"]     = parsed["strike"].astype(float)
    df["opt_type"]   = parsed["raw_type"].map({"C": "call", "P": "put"})
    df["expiry_dt"]  = pd.to_datetime(df["expiry"], format="%m/%d/%Y")
    df["metadata_from_bbg"] = False
    return df


def _parse_bop_ticker_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    New format: single 'ticker' column (BOP ids).
    Bloomberg ticker = ticker + ' Curncy'.
    Option metadata (strike / expiry / type / ccy) will be populated
    by fetch_bdp_metadata() once we have a Bloomberg connection.
    """
    df = df.rename(columns={c: c.strip() for c in df.columns})
    df["SECURITY_ID"]       = df["ticker"]
    df["bbg_ticker"]        = df["ticker"].str.strip() + " Curncy"
    # Metadata placeholders — filled by BDP
    df["currency"]          = np.nan
    df["expiry"]            = np.nan
    df["strike"]            = np.nan
    df["opt_type"]          = np.nan
    df["expiry_dt"]         = pd.NaT
    df["metadata_from_bbg"] = True   # flag: need BDP to get full details
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2. Bloomberg data fetchers
# ──────────────────────────────────────────────────────────────────────────────

def fetch_bdp(tickers: list[str]) -> pd.DataFrame:
    """BDP snapshot — price + metadata for FX option tickers."""
    log.info("BDP: fetching %d tickers ...", len(tickers))
    try:
        df = blp.bdp(tickers=tickers, flds=BDP_FIELDS)
        df.columns = [c.lower() for c in df.columns]
        log.info("BDP returned %d rows, cols=%s", len(df), df.columns.tolist())
        return df
    except Exception as exc:
        log.error("BDP failed: %s", exc)
        return pd.DataFrame()


def fetch_bdp_metadata(opts: pd.DataFrame) -> pd.DataFrame:
    """
    For BOP-format tickers (metadata_from_bbg=True), call BDP to get
    expiry, strike, put/call, and currency pair, then fill those columns.
    Returns the updated opts DataFrame.
    """
    mask = opts["metadata_from_bbg"] == True
    if not mask.any():
        return opts

    tickers = opts.loc[mask, "bbg_ticker"].tolist()
    log.info("BDP metadata fetch for %d BOP tickers ...", len(tickers))

    bdp = fetch_bdp(tickers)
    if bdp.empty:
        log.warning("BDP returned nothing — metadata unavailable for BOP tickers")
        return opts

    for tk in tickers:
        if tk not in bdp.index:
            continue
        row   = bdp.loc[tk]
        idx   = opts.index[opts["bbg_ticker"] == tk]

        # Expiry
        exp_raw = row.get("opt_expire_dt", None)
        if exp_raw is not None and str(exp_raw) not in ("nan", "NaT", ""):
            try:
                exp_dt = pd.to_datetime(str(exp_raw))
                opts.loc[idx, "expiry_dt"] = exp_dt
                opts.loc[idx, "expiry"]    = exp_dt.strftime("%m/%d/%Y")
            except Exception:
                pass

        # Strike
        strike_raw = row.get("opt_strike_px", None)
        if strike_raw is not None and str(strike_raw) != "nan":
            try:
                opts.loc[idx, "strike"] = float(strike_raw)
            except Exception:
                pass

        # Put/Call — Bloomberg returns "Call", "Put", 1, or 0
        pc_raw = str(row.get("opt_put_call", "")).strip().lower()
        if pc_raw in ("call", "1", "1.0"):
            opts.loc[idx, "opt_type"] = "call"
        elif pc_raw in ("put", "0", "0.0"):
            opts.loc[idx, "opt_type"] = "put"

        # Currency pair
        crncy_raw = str(row.get("crncy", "")).strip().upper()
        pair = _CCY_TO_PAIR.get(crncy_raw)
        if pair:
            opts.loc[idx, "currency"] = pair

        # Bloomberg premium — store while we're here
        prem = row.get("fxopt_premium", None)
        if prem is not None and str(prem) != "nan":
            opts.loc[idx, "bbg_premium_pct"] = float(prem)

        fvol = row.get("fxopt_vol", None)
        if fvol is not None and str(fvol) != "nan":
            opts.loc[idx, "bbg_vol"] = float(fvol) / 100.0

    # After filling, recompute is_live if expiry_dt was missing
    filled = opts["expiry_dt"].notna()
    if filled.any():
        # fill term; is_live already set later in run()
        pass

    return opts


def fetch_bdh_on_date(tickers: list[str], ref_date: str) -> pd.DataFrame:
    """
    BDH to get FXOPT_PREMIUM on a specific historical date.
    ref_date format: 'YYYY-MM-DD'
    """
    log.info("BDH: %d tickers on %s ...", len(tickers), ref_date)
    try:
        dt = datetime.strptime(ref_date, "%Y-%m-%d")
        df = blp.bdh(
            tickers=tickers,
            flds=[BDH_FIELD],
            start_date=dt,
            end_date=dt,
        )
        # blp.bdh returns MultiIndex columns -> flatten
        if isinstance(df.columns, pd.MultiIndex):
            df = df.xs(BDH_FIELD, axis=1, level=1, drop_level=True)
        df.columns.name = None
        log.info("BDH returned shape %s", df.shape)
        return df
    except Exception as exc:
        log.error("BDH failed: %s", exc)
        return pd.DataFrame()


# ──────────────────────────────────────────────────────────────────────────────
# 3. Market data from fx.db (for our SABR pricing)
# ──────────────────────────────────────────────────────────────────────────────

def load_market_data(val_date: str, db: str = db_path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load forwards, SABR params, and SOFR for val_date from fx.db."""
    con = sqlite3.connect(db)
    ymd = val_date.replace("-", "")

    try:
        fwds = pd.read_sql(
            "SELECT * FROM fwds WHERE date = ?", con, params=(val_date,)
        )
    except Exception:
        fwds = pd.DataFrame()

    try:
        sabr = pd.read_sql(
            "SELECT * FROM sabr_parameters WHERE date = ?", con, params=(val_date,)
        )
    except Exception:
        sabr = pd.DataFrame()

    con.close()

    # SOFR from sofr_rates db (flat fallback)
    try:
        from config import sofr_db_path
        scon = sqlite3.connect(sofr_db_path)
        sofr_df = pd.read_sql(
            "SELECT * FROM sofr_rates WHERE date = ? ORDER BY tenor",
            scon, params=(val_date,)
        )
        scon.close()
        sofr = {"rates": sofr_df["rate"].tolist(), "terms": sofr_df["term"].tolist()} \
               if not sofr_df.empty else {}
    except Exception:
        sofr = {}

    if not sofr:
        # flat 4% curve fallback
        sofr = {"rates": [0.04] * 10,
                "terms": [1/12, 2/12, 3/12, 6/12, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]}

    return fwds, sabr, sofr


# ──────────────────────────────────────────────────────────────────────────────
# 4. SABR + Black-76 pricing engine
# ──────────────────────────────────────────────────────────────────────────────

def get_forward(fwds: pd.DataFrame, ccy: str, term: float) -> float | None:
    sub = fwds[fwds["currency"] == ccy]
    if sub.empty:
        return None
    return float(np.interp(term, sub["term"].values, sub["fwd"].values))


def get_sofr_rate(sofr: dict, term: float) -> float:
    if not sofr.get("terms"):
        return 0.04
    return float(np.interp(term, sofr["terms"], sofr["rates"]))


def price_option_sabr(
    ccy: str, strike: float, expiry_dt: datetime,
    opt_type: str, val_date: datetime,
    fwds: pd.DataFrame, sabr: pd.DataFrame, sofr: dict,
) -> dict:
    """
    Price one option using our SABR vol + Black-76.
    Returns dict with: vol, fwd, rate, price_pct, price_$, delta, vega, theta
    """
    term = max((expiry_dt - val_date).days / 365.0, 1e-5)

    fwd = get_forward(fwds, ccy, term)
    if fwd is None:
        return {"error": "no_forward"}

    r = get_sofr_rate(sofr, term)

    # Interpolate SABR params
    ccy_sabr = sabr[sabr["currency"] == ccy]
    if ccy_sabr.empty:
        return {"error": "no_sabr"}

    try:
        params = interpolate_sabr_params(sabr, ccy, term)
        alpha = params["alpha"]; beta = params["beta"]
        rho   = params["rho"];   nu   = params["nu"]
    except Exception:
        # fallback: nearest available tenor
        ccy_sabr_sorted = ccy_sabr.sort_values("tenor")
        row = ccy_sabr_sorted.iloc[0]
        alpha, beta, rho, nu = (row["alpha"], row["beta"],
                                row["rho"],   row["nu"])
    vol = sabr_volatility(alpha, beta, rho, nu, fwd, strike, term)

    if not (0.001 < vol < 2.0):
        return {"error": f"vol_out_of_range:{vol:.4f}"}

    opt  = FX_Option(fwd, strike, term, vol, r, opt_type)
    g    = opt.price()

    # Premium as % of notional (standard Bloomberg quoting convention)
    price_pct = g["price"] / NOTIONAL * 100.0

    return {
        "fwd":       round(fwd, 6),
        "vol":       round(vol, 6),
        "rate":      round(r, 6),
        "term":      round(term, 6),
        "price_$":   round(g["price"], 4),
        "price_pct": round(price_pct, 6),
        "delta":     round(g["delta_f"], 6),
        "vega":      round(g["vega"], 4),
        "theta":     round(g["theta_b76"], 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5. Demo mode — synthetic Bloomberg prices (for offline use)
# ──────────────────────────────────────────────────────────────────────────────

def generate_demo_bbg_prices(options: pd.DataFrame, our_prices: pd.DataFrame) -> pd.Series:
    """
    Simulate Bloomberg prices = our prices + realistic model differences.
    Bloomberg typically differs due to:
      - slightly different vol interpolation
      - holiday calendars in day-count
      - discrete vs continuous discount conventions
    Modelled as: bbg = ours * (1 + N(0, 0.02)) + N(0, 0.0001)
    """
    np.random.seed(42)
    n = len(our_prices)
    rel_noise = np.random.normal(0, 0.018, n)   # ~1.8% relative vol-model difference
    abs_noise = np.random.normal(0, 0.00005, n) # tiny absolute noise
    bbg = our_prices["price_pct"].values * (1 + rel_noise) + abs_noise
    bbg = np.maximum(bbg, 0)   # premiums >= 0
    # Add a few systematic outliers (wrong settlement convention, etc.)
    outlier_mask = np.random.random(n) < 0.03
    bbg[outlier_mask] *= np.random.uniform(0.5, 1.5, outlier_mask.sum())
    return pd.Series(bbg, index=our_prices.index, name="bbg_premium_pct")


# ──────────────────────────────────────────────────────────────────────────────
# 6. Main comparison engine
# ──────────────────────────────────────────────────────────────────────────────

def run(
    val_date: str | None = None,
    demo: bool = False,
    live_only: bool = False,
    currencies: list[str] | None = None,
    csv_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:

    val_date  = val_date or date.today().strftime("%Y-%m-%d")
    val_dt    = datetime.strptime(val_date, "%Y-%m-%d")
    csv_path  = csv_path or CSV_PATH
    is_bop    = False   # filled below

    log.info("=== option_comparison.py  val_date=%s  demo=%s  csv=%s ===",
             val_date, demo, csv_path.name)

    # ── Load options ─────────────────────────────────────────────────────────
    opts = load_options(csv_path)
    is_bop = bool(opts["metadata_from_bbg"].any())
    if "bbg_premium_pct" not in opts.columns:
        opts["bbg_premium_pct"] = np.nan
    if "bbg_vol" not in opts.columns:
        opts["bbg_vol"] = np.nan

    # ── Step A: for BOP tickers, fetch all metadata from Bloomberg first ─────
    if is_bop:
        log.info("BOP ticker mode — fetching option metadata via BDP ...")
        if not demo and BBG_LIVE:
            opts = fetch_bdp_metadata(opts)
            # Drop rows where we still have no expiry (Bloomberg returned nothing)
            before = len(opts)
            opts = opts[opts["expiry_dt"].notna()].copy()
            log.info("Metadata populated: %d/%d tickers resolved", len(opts), before)
        else:
            # Demo mode: generate plausible GBPUSD option parameters
            log.warning("Demo mode — generating synthetic GBPUSD option details")
            opts = _demo_bop_metadata(opts, val_dt)

    # ── Compute time and live flag ────────────────────────────────────────────
    opts["expiry_dt"] = pd.to_datetime(opts["expiry_dt"])
    opts["term"]    = (opts["expiry_dt"] - val_dt).dt.total_seconds() / (365.25 * 86400)
    opts["is_live"] = opts["expiry_dt"] > val_dt

    if live_only:
        opts = opts[opts["is_live"]].copy()
        log.info("live_only: %d options", len(opts))
    if currencies:
        opts = opts[opts["currency"].isin(currencies)].copy()
        log.info("currency filter %s: %d options", currencies, len(opts))

    log.info("Total options: %d  (live=%d  expired=%d)",
             len(opts), opts["is_live"].sum(), (~opts["is_live"]).sum())

    # ── Load market data from fx.db ──────────────────────────────────────────
    fwds, sabr, sofr = load_market_data(val_date)
    if fwds.empty or sabr.empty:
        log.warning("No market data in fx.db for %s — using synthetic fallback", val_date)
        fwds, sabr, sofr = _synthetic_market_data(val_date, opts)

    # ── Price all options with SABR + Black-76 ───────────────────────────────
    log.info("Pricing %d live options with SABR+Black76 ...",
             int(opts["is_live"].sum()))
    results = []
    for _, row in opts.iterrows():
        if not row["is_live"]:
            results.append({"price_$": 0.0, "price_pct": 0.0,
                            "vol": np.nan, "fwd": np.nan, "error": "expired"})
            continue
        r = price_option_sabr(
            row["currency"], row["strike"], row["expiry_dt"],
            row["opt_type"], val_dt, fwds, sabr, sofr,
        )
        results.append(r)

    res_df = pd.DataFrame(results, index=opts.index)
    opts = pd.concat([opts, res_df], axis=1)

    # ── Step B: fetch Bloomberg PRICES (for non-BOP or supplementary) ────────
    if not demo and BBG_LIVE:
        live_tickers    = opts.loc[opts["is_live"], "bbg_ticker"].tolist()
        expired_tickers = opts.loc[~opts["is_live"], "bbg_ticker"].tolist()

        if is_bop:
            # BOP: BDP already ran in Step A and wrote bbg_premium_pct.
            # Re-fetch any missing prices now (defensive).
            missing_price = opts["is_live"] & opts["bbg_premium_pct"].isna()
            if missing_price.any():
                tks = opts.loc[missing_price, "bbg_ticker"].tolist()
                log.info("Re-fetching BDP prices for %d tickers ...", len(tks))
                bdp2 = fetch_bdp(tks)
                if not bdp2.empty and "fxopt_premium" in bdp2.columns:
                    for tk in tks:
                        if tk in bdp2.index:
                            opts.loc[opts["bbg_ticker"] == tk, "bbg_premium_pct"] = \
                                float(bdp2.loc[tk, "fxopt_premium"])
        else:
            # SECURITY_ID format: live options → BDP price
            if live_tickers:
                bdp_df = fetch_bdp(live_tickers)
                if not bdp_df.empty:
                    if "fxopt_premium" in bdp_df.columns:
                        for tk in live_tickers:
                            if tk in bdp_df.index:
                                opts.loc[opts["bbg_ticker"] == tk, "bbg_premium_pct"] = \
                                    float(bdp_df.loc[tk, "fxopt_premium"])
                    if "fxopt_vol" in bdp_df.columns:
                        for tk in live_tickers:
                            if tk in bdp_df.index:
                                opts.loc[opts["bbg_ticker"] == tk, "bbg_vol"] = \
                                    float(bdp_df.loc[tk, "fxopt_vol"]) / 100.0

            # Expired options → BDH on expiry date
            if expired_tickers and "expiry" in opts.columns:
                for exp_date, grp in opts[~opts["is_live"]].groupby("expiry"):
                    try:
                        exp_ymd = datetime.strptime(str(exp_date), "%m/%d/%Y").strftime("%Y-%m-%d")
                    except ValueError:
                        continue
                    tks = grp["bbg_ticker"].tolist()
                    bdh = fetch_bdh_on_date(tks, exp_ymd)
                    if not bdh.empty:
                        for tk in tks:
                            if tk in bdh.columns:
                                v = float(bdh[tk].iloc[0]) if len(bdh) else np.nan
                                opts.loc[opts["bbg_ticker"] == tk, "bbg_premium_pct"] = v

    else:
        # ── Demo / offline mode ──────────────────────────────────────────────
        if not BBG_LIVE:
            log.warning("xbbg not available — running in demo mode")
        # Only fill where we don't already have bbg_premium_pct (BOP demo fills above)
        missing = opts["bbg_premium_pct"].isna()
        if missing.any():
            sim = generate_demo_bbg_prices(opts[missing], opts[missing])
            opts.loc[missing, "bbg_premium_pct"] = sim.values
        if "bbg_vol" not in opts.columns or opts["bbg_vol"].isna().all():
            opts["bbg_vol"] = opts["vol"] * (1 + np.random.normal(0, 0.015, len(opts)))

    # ── Compute comparison metrics ────────────────────────────────────────────
    live = opts[
        opts["is_live"]
        & opts["price_pct"].notna()
        & opts["bbg_premium_pct"].notna()
    ].copy()
    live["diff_pct"]    = live["price_pct"] - live["bbg_premium_pct"]
    live["diff_rel"]    = live["diff_pct"] / live["bbg_premium_pct"].replace(0, np.nan) * 100
    live["diff_$"]      = live["diff_pct"] / 100 * NOTIONAL
    live["vol_diff_bp"] = (live["vol"].fillna(0) - live["bbg_vol"].fillna(0)) * 10000

    # ── Build HTML report ─────────────────────────────────────────────────────
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem    = csv_path.stem
    out     = output_path or REPORT_DIR / f"comparison_{stem}_{val_date.replace('-','')}.html"
    html    = _build_html(opts, live, val_date, demo or not BBG_LIVE, csv_path.name)
    out.write_text(html, encoding="utf-8")
    log.info("Report: %s", out)

    # ── Save comparison CSV ───────────────────────────────────────────────────
    csv_out   = ROOT / f"comparison_{stem}_{val_date.replace('-','')}.csv"
    save_cols = ["SECURITY_ID", "bbg_ticker", "currency", "expiry", "strike",
                 "opt_type", "is_live", "term", "fwd", "vol",
                 "price_pct", "bbg_premium_pct", "diff_pct", "diff_$", "diff_rel"]
    save_cols = [c for c in save_cols if c in live.columns]
    live[save_cols].to_csv(csv_out, index=False)
    log.info("Comparison CSV: %s  (%d rows)", csv_out, len(live))

    return out


# ──────────────────────────────────────────────────────────────────────────────
# 7. Synthetic market data (fallback when fx.db has no data for val_date)
# ──────────────────────────────────────────────────────────────────────────────

def _demo_bop_metadata(opts: pd.DataFrame, val_dt: datetime) -> pd.DataFrame:
    """
    Offline fallback: assign plausible GBPUSD option parameters to BOP tickers.
    Uses today's approximate GBPUSD spot and realistic strikes / expiries.
    """
    np.random.seed(7)
    n      = len(opts)
    spot   = 1.2720   # approximate GBPUSD

    # Spread expiries across 1M–6M from val_date
    tenors_days = np.linspace(30, 180, n).astype(int)
    expiries    = [val_dt + pd.Timedelta(days=int(d)) for d in tenors_days]

    # Strikes: random spread around spot (±5%)
    strikes = spot * (1 + np.random.uniform(-0.05, 0.05, n))
    strikes = np.round(strikes, 4)

    # Alternate call / put
    types = ["call" if i % 2 == 0 else "put" for i in range(n)]

    opts = opts.copy()
    opts["currency"]  = "GBPUSD"
    opts["expiry_dt"] = pd.to_datetime(expiries)
    opts["expiry"]    = opts["expiry_dt"].dt.strftime("%m/%d/%Y")
    opts["strike"]    = strikes
    opts["opt_type"]  = types
    return opts


_SPOT_APPROX = {
    "EURUSD": 1.0850, "AUDUSD": 0.6510, "GBPUSD": 1.2720,
    "USDJPY": 149.50, "USDCAD": 1.3600,
}
_ATM_VOL_APPROX = {
    "EURUSD": 0.072, "AUDUSD": 0.090, "GBPUSD": 0.080,
    "USDJPY": 0.088, "USDCAD": 0.075,
}

def _synthetic_market_data(val_date: str, opts: pd.DataFrame):
    """Build plausible fwds and SABR params when db has no data."""
    tenors     = [1/12, 2/12, 3/12, 6/12]
    tenor_lbls = ["1M", "2M", "3M", "6M"]
    fwd_rows, sabr_rows = [], []
    for ccy, spot in _SPOT_APPROX.items():
        for lbl, term in zip(tenor_lbls, tenors):
            carry = 0.002 * term  # small carry adjustment
            fwd_rows.append({"date": val_date, "ticker": f"{ccy}{lbl}F",
                             "fwd": round(spot * (1 + carry), 6),
                             "currency": ccy, "term": term})
            atm = _ATM_VOL_APPROX.get(ccy, 0.08)
            sabr_rows.append({
                "date": val_date, "currency": ccy, "tenor": lbl,
                "alpha": atm * 0.9, "beta": 1.0,
                "rho": -0.1 + np.random.uniform(-0.05, 0.05),
                "nu":  0.35 + np.random.uniform(-0.05, 0.05),
            })
    fwds = pd.DataFrame(fwd_rows)
    sabr = pd.DataFrame(sabr_rows)
    sofr = {"rates": [0.052, 0.051, 0.050, 0.048, 0.045],
            "terms": [1/12, 3/12, 6/12, 1.0, 2.0]}
    return fwds, sabr, sofr


# ──────────────────────────────────────────────────────────────────────────────
# 8. HTML report builder
# ──────────────────────────────────────────────────────────────────────────────


# ──────────────────────────────────────────────────────────────────────────────
# 8. HTML report builder
# ──────────────────────────────────────────────────────────────────────────────

def _build_html(all_opts: pd.DataFrame, live: pd.DataFrame,
                val_date: str, is_demo: bool,
                source_file: str = "bberg_fx_options.csv") -> str:

    n_live   = int(all_opts["is_live"].sum())
    n_priced = int(live["price_pct"].notna().sum() if not live.empty else 0)
    mean_err = float(live["diff_pct"].mean())  if not live.empty else 0.0
    std_err  = float(live["diff_pct"].std())   if not live.empty else 0.0
    rmse     = float(((live["diff_pct"]**2).mean())**0.5) if not live.empty else 0.0
    pct_w2bp = float((live["diff_pct"].abs() < 0.02).mean() * 100) if not live.empty else 0.0
    max_diff = float(live["diff_pct"].abs().max()) if not live.empty else 0.0

    ccy_stats = []
    for ccy, grp in live.groupby("currency"):
        ccy_stats.append({
            "ccy":       ccy,
            "n":         len(grp),
            "mean_err":  round(float(grp["diff_pct"].mean()), 5),
            "std_err":   round(float(grp["diff_pct"].std()),  5),
            "rmse":      round(float(((grp["diff_pct"]**2).mean())**0.5), 5),
            "max_abs":   round(float(grp["diff_pct"].abs().max()), 5),
            "pct_w2bp":  round(float((grp["diff_pct"].abs() < 0.02).mean() * 100), 1),
        })

    scatter_df = live[["price_pct","bbg_premium_pct","currency","opt_type",
                        "strike","expiry"]].dropna().head(500)
    scatter_data = [
        {"x": round(float(r["bbg_premium_pct"]), 5),
         "y": round(float(r["price_pct"]), 5),
         "c": r["currency"], "t": r["opt_type"],
         "s": r["strike"],   "e": r["expiry"]}
        for _, r in scatter_df.iterrows()
    ]

    err_vals = live["diff_pct"].dropna().values
    if len(err_vals):
        hist_counts, hist_edges = np.histogram(err_vals, bins=40)
        hist_labels = [round(float((hist_edges[i]+hist_edges[i+1])/2), 5)
                       for i in range(len(hist_counts))]
        hist_data   = [int(c) for c in hist_counts]
        hist_colors = ["rgba(220,38,38,.7)" if hist_labels[i] < 0
                       else "rgba(22,101,52,.7)"
                       for i in range(len(hist_labels))]
    else:
        hist_labels = hist_data = hist_colors = []

    ccy_colors = {
        "EURUSD": "#166534", "AUDUSD": "#0369a1",
        "GBPUSD": "#7c3aed", "USDJPY": "#d97706", "USDCAD": "#991b1b",
    }

    top_diff_html = ""
    if not live.empty:
        top20 = live.nlargest(20, "diff_pct", keep="all").round(6)
        for _, r in top20[["SECURITY_ID","price_pct","bbg_premium_pct",
                            "diff_pct","diff_$","vol"]].iterrows():
            col = "#166534" if r["diff_pct"] >= 0 else "#991b1b"
            vol_str = f"{r['vol']:.4f}" if not np.isnan(r["vol"]) else "—"
            top_diff_html += (
                f"<tr><td style='font-size:12px'>{r['SECURITY_ID']}</td>"
                f"<td>{r['price_pct']:.5f}%</td>"
                f"<td>{r['bbg_premium_pct']:.5f}%</td>"
                f"<td style='color:{col};font-weight:600'>{r['diff_pct']:+.5f}%</td>"
                f"<td style='color:{col}'>${r['diff_$']:+,.1f}</td>"
                f"<td>{vol_str}</td></tr>"
            )

    ccy_tbl_rows = ""
    for r in ccy_stats:
        col = "#166534" if r["mean_err"] >= 0 else "#991b1b"
        cc  = ccy_colors.get(r["ccy"], "#333")
        ccy_tbl_rows += (
            f"<tr><td><strong style='color:{cc}'>{r['ccy']}</strong></td>"
            f"<td>{r['n']}</td>"
            f"<td style='color:{col}'>{r['mean_err']:+.5f}%</td>"
            f"<td>{r['std_err']:.5f}%</td>"
            f"<td>{r['rmse']:.5f}%</td>"
            f"<td>{r['max_abs']:.5f}%</td>"
            f"<td>{r['pct_w2bp']:.1f}%</td></tr>"
        )

    demo_banner = ""
    if is_demo:
        demo_banner = (
            '<div style="background:#fffbf0;border:1px solid #f59e0b;border-radius:8px;'
            'padding:10px 16px;margin-bottom:18px;font-size:13px;color:#92400e">'
            '<strong>Demo mode:</strong> Bloomberg prices are simulated '
            '(our SABR price + realistic noise). Connect Bloomberg Terminal '
            'and remove <code>--demo</code> for live data.</div>'
        )

    mean_col = "#166534" if mean_err >= 0 else "#991b1b"

    # --- assemble HTML without f-string for the JS section ---
    scatter_js = json.dumps(scatter_data)
    ccy_col_js = json.dumps(ccy_colors)
    hist_lbl_js = json.dumps(hist_labels)
    hist_dat_js = json.dumps(hist_data)
    hist_clr_js = json.dumps(hist_colors)

    html  = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bloomberg vs SABR — {source_file} — {val_date}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
     background:#f8f7f5;color:#1a1a1a;font-size:14px;line-height:1.5}}
header{{background:#1a1a1a;color:#fff;padding:14px 28px;display:flex;
        justify-content:space-between;align-items:center}}
header h1{{font-size:17px;font-weight:600}}
header .meta{{font-size:12px;color:#aaa}}
.main{{max-width:1100px;margin:0 auto;padding:24px}}
.kpi-grid{{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px}}
.kpi{{background:#fff;border:1px solid #e5e3df;border-radius:8px;padding:11px 14px}}
.kpi .label{{font-size:10px;color:#888;font-weight:600;text-transform:uppercase;letter-spacing:.05em}}
.kpi .value{{font-size:20px;font-weight:600;margin-top:3px}}
.kpi .sub{{font-size:10px;color:#aaa;margin-top:1px}}
.panel{{background:#fff;border:1px solid #e5e3df;border-radius:8px;padding:16px 20px;margin-bottom:16px}}
.panel h2{{font-size:14px;font-weight:600;color:#111;margin-bottom:12px;
           padding-bottom:8px;border-bottom:1px solid #eee}}
.two-col{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th{{background:#f3f2ef;padding:7px 8px;text-align:left;font-weight:600;color:#555;
    border-bottom:1px solid #ddd;font-size:11px;text-transform:uppercase}}
td{{padding:6px 8px;border-bottom:1px solid #f0f0f0}}
tr:hover td{{background:#fafafa}}
.chart-wrap{{position:relative;height:260px}}
code{{background:#f3f2ef;padding:1px 5px;border-radius:3px;font-size:12px}}
.note{{font-size:11px;color:#aaa;margin-top:8px;font-style:italic}}
footer{{text-align:center;font-size:11px;color:#aaa;padding:20px}}
</style>
</head>
<body>
<header>
  <h1>Bloomberg vs SABR/Black-76 — {source_file}</h1>
  <div class="meta">Valuation date: <strong style="color:#fff">{val_date}</strong>
    &nbsp;|&nbsp; {n_priced} options compared</div>
</header>

<div class="main">
{demo_banner}

<div class="kpi-grid">
  <div class="kpi">
    <div class="label">Live options</div>
    <div class="value">{n_priced:,}</div>
    <div class="sub">of {n_live} total</div>
  </div>
  <div class="kpi">
    <div class="label">Mean error</div>
    <div class="value" style="color:{mean_col}">{mean_err:+.4f}%</div>
    <div class="sub">our − Bloomberg</div>
  </div>
  <div class="kpi">
    <div class="label">Error std dev</div>
    <div class="value">{std_err:.4f}%</div>
    <div class="sub">of notional</div>
  </div>
  <div class="kpi">
    <div class="label">RMSE</div>
    <div class="value">{rmse:.4f}%</div>
    <div class="sub">root mean sq error</div>
  </div>
  <div class="kpi">
    <div class="label">Within 2bp</div>
    <div class="value">{pct_w2bp:.1f}%</div>
    <div class="sub">options matching</div>
  </div>
  <div class="kpi">
    <div class="label">Max |error|</div>
    <div class="value">{max_diff:.4f}%</div>
    <div class="sub">worst single option</div>
  </div>
</div>

<div class="two-col">
<div class="panel">
  <h2>Scatter — our price vs Bloomberg price (% notional)</h2>
  <div class="chart-wrap"><canvas id="scatterChart"></canvas></div>
  <p class="note">Points on the diagonal = perfect match. Colour = currency.</p>
</div>
<div class="panel">
  <h2>Error distribution — our minus Bloomberg (% notional)</h2>
  <div class="chart-wrap"><canvas id="histChart"></canvas></div>
  <p class="note">Green = we price higher; red = we price lower than Bloomberg.</p>
</div>
</div>

<div class="panel">
  <h2>Per-currency summary</h2>
  <table>
    <thead><tr>
      <th>Currency</th><th>Options</th><th>Mean error %</th>
      <th>Std dev %</th><th>RMSE %</th><th>Max |error| %</th><th>Within 2bp</th>
    </tr></thead>
    <tbody>{ccy_tbl_rows}</tbody>
  </table>
</div>

<div class="panel">
  <h2>Largest differences — top 20 by error</h2>
  <table>
    <thead><tr>
      <th>Security</th><th>Our price %</th><th>BBG price %</th>
      <th>Diff %</th><th>Diff $</th><th>Our SABR vol</th>
    </tr></thead>
    <tbody>{top_diff_html}</tbody>
  </table>
  <p class="note">Common causes: SABR interpolation at non-standard tenors,
  different holiday calendars, Bloomberg settlement conventions,
  stale SABR calibration.</p>
</div>

<div class="panel" style="background:#eff6ff;border-color:#bfdbfe">
  <h2 style="color:#1e40af">Methodology</h2>
  <p style="color:#1e3a8a;font-size:13px;line-height:1.8">
    <strong>Our model:</strong> SABR (beta=1, log-normal) calibrated to ATM +
    10Δ/25Δ RR/BF quotes per date×currency×tenor via L-BFGS-B.
    Vols linearly interpolated in time. Black-76 with SOFR discounting, $1M notional.
    Premium quoted as % of notional.<br>
    <strong>Bloomberg:</strong> OVML pricer with BGN composite vol surface,
    act/365 FX day-count, FX-adjusted delta conventions.<br>
    <strong>Expected range:</strong> 1–5 bp ATM; up to 20 bp deep OTM wings.
  </p>
</div>
</div>
<footer>FX Options SABR System &nbsp;|&nbsp; {source_file} &nbsp;|&nbsp; {val_date}</footer>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
"""
    # JS data injection (plain string to avoid f-string brace conflicts)
    html += "var SCATTER=" + scatter_js + ";\n"
    html += "var CCY_COLORS=" + ccy_col_js + ";\n"
    html += "var HIST_LABELS=" + hist_lbl_js + ";\n"
    html += "var HIST_DATA=" + hist_dat_js + ";\n"
    html += "var HIST_COLORS=" + hist_clr_js + ";\n"
    html += r"""
var byColor={};
SCATTER.forEach(function(p){
  var c=CCY_COLORS[p.c]||'#888';
  if(!byColor[p.c]) byColor[p.c]={label:p.c,data:[],
    backgroundColor:c+'99',pointRadius:4,pointHoverRadius:6};
  byColor[p.c].data.push({x:p.x,y:p.y,label:p.c+' '+p.e+' K='+p.s+' '+p.t});
});
var allX=SCATTER.map(function(p){return p.x;});
var minV=Math.min.apply(null,allX),maxV=Math.max.apply(null,allX);
var diagDs={label:'Perfect match',data:[{x:minV,y:minV},{x:maxV,y:maxV}],
  type:'line',borderColor:'rgba(0,0,0,.25)',borderWidth:1.5,
  borderDash:[4,4],pointRadius:0,fill:false,order:0};

new Chart(document.getElementById('scatterChart'),{
  type:'scatter',
  data:{datasets:[diagDs].concat(Object.values(byColor))},
  options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{position:'bottom',labels:{boxWidth:10,font:{size:11}}},
             tooltip:{callbacks:{label:function(ctx){
               var p=ctx.raw;
               return p.label?p.label+' BBG:'+p.x.toFixed(4)+'% Ours:'+p.y.toFixed(4)+'%':null;
             }}}},
    scales:{
      x:{title:{display:true,text:'Bloomberg premium (%)',font:{size:11}},
         ticks:{color:'#888'},grid:{color:'rgba(0,0,0,.05)'}},
      y:{title:{display:true,text:'Our premium (%)',font:{size:11}},
         ticks:{color:'#888'},grid:{color:'rgba(0,0,0,.05)'}}
    }}
});

new Chart(document.getElementById('histChart'),{
  type:'bar',
  data:{labels:HIST_LABELS,datasets:[{
    label:'Count',data:HIST_DATA,backgroundColor:HIST_COLORS,
    borderWidth:0,categoryPercentage:1.0,barPercentage:1.0}]},
  options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{display:false},
             tooltip:{callbacks:{
               title:function(items){return 'Error: '+items[0].label+'%';},
               label:function(i){return i.raw+' options';}}}},
    scales:{
      x:{ticks:{maxTicksLimit:8,color:'#888'},grid:{display:false},
         title:{display:true,text:'Our price minus Bloomberg (%)',font:{size:11}}},
      y:{ticks:{color:'#888'},grid:{color:'rgba(0,0,0,.05)'},
         title:{display:true,text:'Count',font:{size:11}}}
    }}
});
</script>
</body></html>"""
    return html


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Bloomberg vs SABR option price comparison"
    )
    parser.add_argument(
        "--csv", default=None,
        help="Input CSV path (default: bberg_fx_options.csv). "
             "Use gbp_option_tickers.csv for BOP-format tickers."
    )
    parser.add_argument("--date",      default=None,         help="Valuation date YYYY-MM-DD")
    parser.add_argument("--demo",      action="store_true",  help="Run without Bloomberg (simulated prices)")
    parser.add_argument("--live-only", action="store_true",  help="Skip expired options")
    parser.add_argument("--ccy",       nargs="+",            help="Filter currencies e.g. EURUSD GBPUSD")
    args = parser.parse_args()

    csv_file = Path(args.csv) if args.csv else CSV_PATH
    if not csv_file.is_absolute():
        csv_file = ROOT / csv_file   # relative → resolve from script dir

    out = run(
        val_date   = args.date,
        demo       = args.demo,
        live_only  = getattr(args, "live_only", False),
        currencies = args.ccy,
        csv_path   = csv_file,
    )
    print(f"Report: {out}")
