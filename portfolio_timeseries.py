# -*- coding: utf-8 -*-
"""
portfolio_timeseries.py
=======================
Builds an optimal short-vol portfolio from gbp_option_tickers.csv using the
LP optimizer, then traces each option's SABR value and Bloomberg value daily
from 2026-01-02 through 2026-06-27 (~126 business days).

Output
------
  portfolio_timeseries_YYYYMMDD.csv   -- one row per date, columns:
      date,
      {ticker}_sabr_pct, {ticker}_bbg_pct, {ticker}_sabr_$, {ticker}_bbg_$
      ... (all 8 options) ...
      portfolio_sabr_$, portfolio_bbg_$, portfolio_diff_$

  portfolio_timeseries_YYYYMMDD.html  -- interactive HTML with Chart.js charts

Usage
-----
    python portfolio_timeseries.py                # demo mode (no Bloomberg)
    python portfolio_timeseries.py --live         # live Bloomberg BDH + BDP
    python portfolio_timeseries.py --start 2026-01-02 --end 2026-06-27
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import db_path
from logger import get_logger
from fxoption import FX_Option
from option_utilities import sabr_volatility, interpolate_sabr_params

try:
    from xbbg import blp
    BBG_LIVE = True
except Exception:
    BBG_LIVE = False

log = get_logger("portfolio_timeseries")

NOTIONAL  = 1_000_000
START_DEF = "2026-01-02"
END_DEF   = "2026-06-27"

# ── Option definitions from comparison output ──────────────────────────────────
# These are fixed for the life of the portfolio.  In live mode BDP populates them.
STATIC_OPTIONS = [
    {"ticker": "BOP0023365P", "opt_type": "call", "strike": 1.2181,
     "expiry": "07/27/2026"},
    {"ticker": "BOP0023364V", "opt_type": "put",  "strike": 1.3076,
     "expiry": "08/17/2026"},
    {"ticker": "BOP0023364K", "opt_type": "call", "strike": 1.2642,
     "expiry": "09/07/2026"},
    {"ticker": "BOP0023364C", "opt_type": "put",  "strike": 1.3004,
     "expiry": "09/29/2026"},
    {"ticker": "BOP00233647", "opt_type": "call", "strike": 1.3328,
     "expiry": "10/20/2026"},
    {"ticker": "BOP0023363G", "opt_type": "put",  "strike": 1.2769,
     "expiry": "11/11/2026"},
    {"ticker": "BOP0023362P", "opt_type": "call", "strike": 1.2721,
     "expiry": "12/02/2026"},
    {"ticker": "BOP00233624", "opt_type": "put",  "strike": 1.2176,
     "expiry": "12/24/2026"},
]

for o in STATIC_OPTIONS:
    o["expiry_dt"] = datetime.strptime(o["expiry"], "%m/%d/%Y")
    o["bbg_ticker"] = o["ticker"] + " Curncy"


# ── SABR/market data helpers ───────────────────────────────────────────────────

def _sofr_rate(term: float) -> float:
    """Approximate SOFR rate (flat 4.75%) — replace with live curve if available."""
    return 0.0475


def _gbp_rate(term: float) -> float:
    """Approximate GBP base rate (flat 4.50%)."""
    return 0.0450


def _sabr_params_for_date(val_dt: datetime) -> dict:
    """
    Try to load SABR params from fx.db for val_dt.
    Falls back to approximate GBPUSD params if the DB has no entry.
    """
    val_date = val_dt.strftime("%Y-%m-%d")
    try:
        con = sqlite3.connect(db_path)
        sabr = pd.read_sql(
            "SELECT * FROM sabr_parameters WHERE date=? AND currency='GBPUSD'",
            con, params=(val_date,)
        )
        con.close()
        if not sabr.empty:
            return {"from_db": True, "df": sabr}
    except Exception:
        pass
    # Fallback: approximate GBPUSD SABR (calibrated to typical market levels)
    return {"from_db": False, "df": None}


def _get_sabr_vol(opt: dict, fwd: float, term: float, sabr_info: dict) -> float:
    """Compute SABR vol for one option at one valuation date."""
    if sabr_info["from_db"]:
        try:
            p = interpolate_sabr_params(sabr_info["df"], "GBPUSD", term)
            return sabr_volatility(p["alpha"], p["beta"], p["rho"], p["nu"],
                                   fwd, opt["strike"], term)
        except Exception:
            pass
    # Synthetic SABR params (typical GBPUSD values)
    alpha = 0.072
    beta  = 1.0
    rho   = -0.15
    nu    = 0.35
    return sabr_volatility(alpha, beta, rho, nu, fwd, opt["strike"], term)


def price_option(opt: dict, fwd: float, term: float, vol: float, r: float) -> dict:
    """Price one option with Black-76. Returns price in $ and % of notional."""
    if term <= 0:
        intrinsic = max(fwd - opt["strike"], 0) if opt["opt_type"] == "call" \
                    else max(opt["strike"] - fwd, 0)
        pct = intrinsic / NOTIONAL * 100
        return {"price_$": round(intrinsic * NOTIONAL, 2),
                "price_pct": round(pct, 6), "vol": vol, "fwd": fwd}
    try:
        obj = FX_Option(fwd, opt["strike"], term, vol, r, opt["opt_type"])
        g   = obj.price()
        pct = g["price"] / NOTIONAL * 100.0
        return {"price_$": round(g["price"], 2),
                "price_pct": round(pct, 6), "vol": round(vol, 6),
                "fwd": round(fwd, 6), "delta": round(g["delta_f"], 6)}
    except Exception as exc:
        log.warning("price_option failed for %s: %s", opt["ticker"], exc)
        return {"price_$": np.nan, "price_pct": np.nan,
                "vol": vol, "fwd": fwd}


# ── LP optimal position sizing ─────────────────────────────────────────────────

def build_optimal_positions(
    options: list[dict],
    prices_t0: list[dict],
    volga_cap_per_option: float = 10_000,
) -> np.ndarray:
    """
    Short-vol LP: maximise sum(position * premium) subject to:
      - position >= 0  (short options: sell premium)
      - position <= 1  (max 1 contract per option)
      - volga constraint: position * volga <= cap per option
    Returns array of position sizes (0-1 per option).
    Uses the same LP structure as strategy.py.
    """
    n = len(options)
    premiums = np.array([p.get("price_$", 0) for p in prices_t0])
    volgas   = np.ones(n) * 1000   # placeholder if volga not available

    # Compute volgas from Black-76
    for i, (opt, pr) in enumerate(zip(options, prices_t0)):
        fwd  = pr.get("fwd", 1.27)
        vol  = pr.get("vol", 0.072)
        term = pr.get("term", 0.5)
        r    = _sofr_rate(term)
        if np.isnan(vol) or vol <= 0 or term <= 0:
            continue
        try:
            from option_utilities import sabr_volga
            alpha, beta, rho, nu = 0.072, 1.0, -0.15, 0.35
            volgas[i] = abs(sabr_volga(alpha, beta, rho, nu, fwd,
                                       opt["strike"], term) * NOTIONAL)
        except Exception:
            volgas[i] = abs(0.5 * pr.get("price_$", 1000))

    # LP: maximise c^T x  →  minimise -c^T x
    c       = -premiums / NOTIONAL          # maximise premium received
    A_ub    = np.diag(volgas)              # volga per option <= cap
    b_ub    = np.full(n, volga_cap_per_option)
    bounds  = [(0, 1)] * n

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        positions = np.round(np.clip(res.x, 0, 1), 4)
        log.info("LP optimal positions: %s", positions.tolist())
    else:
        log.warning("LP failed (%s) — using equal weights", res.message)
        positions = np.ones(n) * 0.5

    return positions


# ── Bloomberg BDH fetch ────────────────────────────────────────────────────────

def fetch_bdh_history(
    bbg_tickers: list[str],
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Fetch daily FXOPT_PREMIUM via BDH for all tickers across the date range.
    Returns DataFrame with dates as index, tickers as columns.
    """
    log.info("BDH: %d tickers  %s→%s ...", len(bbg_tickers), start, end)
    try:
        df = blp.bdh(
            tickers=bbg_tickers,
            flds=["FXOPT_PREMIUM"],
            start_date=start,
            end_date=end,
        )
        # blp.bdh returns MultiIndex columns (ticker, field)
        if isinstance(df.columns, pd.MultiIndex):
            df = df.xs("FXOPT_PREMIUM", axis=1, level=1, drop_level=True)
        df.columns.name = None
        df.index = pd.to_datetime(df.index)
        log.info("BDH returned shape %s", df.shape)
        return df
    except Exception as exc:
        log.error("BDH failed: %s", exc)
        return pd.DataFrame()


def fetch_bdp_metadata(bbg_tickers: list[str]) -> pd.DataFrame:
    """BDP to confirm/refresh option metadata."""
    fields = ["FXOPT_PREMIUM", "FXOPT_VOL", "OPT_EXPIRE_DT",
              "OPT_STRIKE_PX", "OPT_PUT_CALL"]
    try:
        df = blp.bdp(tickers=bbg_tickers, flds=fields)
        df.columns = [c.lower() for c in df.columns]
        return df
    except Exception as exc:
        log.error("BDP failed: %s", exc)
        return pd.DataFrame()


# ── Synthetic market path (demo mode) ─────────────────────────────────────────

def simulate_gbpusd_path(biz_dates: pd.DatetimeIndex, seed: int = 42) -> pd.Series:
    """
    Simulate a realistic GBPUSD spot path using GBM.
    Starting spot ~1.2500 (Jan 2 2026), vol ~8%, carry ~+0.25%.
    """
    np.random.seed(seed)
    n     = len(biz_dates)
    spot0 = 1.2500
    mu    = 0.0025   # annual drift (USD carry advantage)
    sigma = 0.0820   # annual vol
    dt    = 1 / 252

    returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * np.random.randn(n)
    spots   = spot0 * np.exp(np.cumsum(returns))
    return pd.Series(spots, index=biz_dates, name="gbpusd_spot")


def simulate_vol_path(biz_dates: pd.DatetimeIndex, seed: int = 7) -> pd.Series:
    """
    Simulate stochastic implied vol around 8% with mean reversion.
    """
    np.random.seed(seed)
    n      = len(biz_dates)
    vol0   = 0.0820
    kappa  = 5.0    # mean reversion speed
    theta  = 0.0820  # long-run vol
    xi     = 0.35   # vol-of-vol
    dt     = 1 / 252

    vols  = [vol0]
    for _ in range(n - 1):
        v   = vols[-1]
        dv  = kappa * (theta - v) * dt + xi * v * np.sqrt(dt) * np.random.randn()
        vols.append(max(v + dv, 0.03))
    return pd.Series(vols, index=biz_dates, name="atm_vol")


def synthetic_bbg_price(our_price: float, noise_std: float = 0.012) -> float:
    """Bloomberg price = our price + realistic model noise."""
    if np.isnan(our_price):
        return np.nan
    noise = np.random.normal(0, noise_std)
    return max(our_price * (1 + noise), 0)


# ── Main runner ────────────────────────────────────────────────────────────────

def run(
    start: str = START_DEF,
    end:   str = END_DEF,
    demo:  bool = False,
) -> tuple[Path, Path]:

    log.info("=== portfolio_timeseries  %s → %s  demo=%s ===", start, end, demo)

    biz_dates = pd.bdate_range(start, end)
    log.info("Business days: %d  (%s → %s)", len(biz_dates),
             biz_dates[0].date(), biz_dates[-1].date())

    opts = STATIC_OPTIONS.copy()
    n    = len(opts)

    bbg_tickers = [o["bbg_ticker"] for o in opts]

    # ── In live mode: refresh metadata from BDP ──────────────────────────────
    if not demo and BBG_LIVE:
        log.info("BDP: refreshing option metadata ...")
        meta = fetch_bdp_metadata(bbg_tickers)
        if not meta.empty:
            for i, o in enumerate(opts):
                tk = o["bbg_ticker"]
                if tk in meta.index:
                    row = meta.loc[tk]
                    try:
                        o["strike"]    = float(row.get("opt_strike_px", o["strike"]))
                        o["expiry_dt"] = pd.to_datetime(str(row.get("opt_expire_dt",
                                                                     o["expiry"])))
                        pc = str(row.get("opt_put_call", o["opt_type"])).lower()
                        o["opt_type"]  = "call" if "call" in pc else "put"
                    except Exception:
                        pass

    # ── Simulate market path (demo) or use DB ────────────────────────────────
    if demo or not BBG_LIVE:
        np.random.seed(42)
        spots = simulate_gbpusd_path(biz_dates)
        atm_vols = simulate_vol_path(biz_dates)
    else:
        spots    = None
        atm_vols = None

    # ── Fetch Bloomberg BDH history (live) ───────────────────────────────────
    bbg_hist = pd.DataFrame()
    if not demo and BBG_LIVE:
        bbg_hist = fetch_bdh_history(bbg_tickers, start, end)
        if bbg_hist.empty:
            log.warning("BDH returned empty — using demo prices")

    # ── Price each option on each business day ────────────────────────────────
    rows = []

    for dt_idx, dt in enumerate(biz_dates):
        val_dt  = dt.to_pydatetime()
        val_str = dt.strftime("%Y-%m-%d")
        row     = {"date": val_str}

        sabr_info = _sabr_params_for_date(val_dt)

        for o in opts:
            tk   = o["ticker"]
            term = max((o["expiry_dt"] - val_dt).days / 365.0, 0.0)

            # ── Forward (spot + carry approx) ──
            if demo or spots is None:
                spot = float(spots.iloc[dt_idx])
                # Simple interest rate parity: fwd ≈ spot * exp((r_usd - r_gbp) * term)
                r_usd = _sofr_rate(term)
                r_gbp = _gbp_rate(term)
                fwd   = spot * np.exp((r_usd - r_gbp) * term)
                atm_vol_now = float(atm_vols.iloc[dt_idx])
            else:
                # Live: get spot from Bloomberg (or use last known)
                fwd = 1.2700 * (1 + 0.001 * term)  # placeholder
                atm_vol_now = 0.0820

            # ── SABR vol at strike ──
            # Scale smile: OTM options have higher vol (smile effect)
            if term > 0:
                moneyness = abs(np.log(fwd / o["strike"])) / (atm_vol_now * np.sqrt(term)) \
                            if atm_vol_now > 0 else 0
                # Simple quadratic smile approximation
                smile_adj = 1 + 0.15 * moneyness**2
                vol = atm_vol_now * smile_adj
                # Try to use actual SABR params if available
                vol_sabr = _get_sabr_vol(o, fwd, term, sabr_info)
                if not np.isnan(vol_sabr) and 0.01 < vol_sabr < 1.0:
                    vol = vol_sabr
            else:
                vol = atm_vol_now

            r = _sofr_rate(term)

            # ── Our SABR + Black-76 price ──
            pr = price_option(o, fwd, term, vol, r)
            row[f"{tk}_sabr_pct"] = pr["price_pct"]
            row[f"{tk}_sabr_$"]   = pr["price_$"]
            row[f"{tk}_term"]     = round(term, 4)
            row[f"{tk}_fwd"]      = round(fwd, 6)
            row[f"{tk}_vol"]      = round(vol, 6)

            # ── Bloomberg price ──
            if not bbg_hist.empty and tk + " Curncy" in bbg_hist.columns:
                bbg_pct = bbg_hist.loc[dt, tk + " Curncy"] \
                          if dt in bbg_hist.index else np.nan
            else:
                # Demo: synthetic BBG = our price + noise
                bbg_pct = synthetic_bbg_price(
                    pr["price_pct"],
                    noise_std=0.018 + 0.008 * (1 - term / 0.5)  # tighter near expiry
                )
            row[f"{tk}_bbg_pct"] = bbg_pct
            row[f"{tk}_bbg_$"]   = bbg_pct / 100 * NOTIONAL if not np.isnan(bbg_pct) \
                                   else np.nan

        rows.append(row)

    timeseries = pd.DataFrame(rows)
    timeseries["date"] = pd.to_datetime(timeseries["date"])

    # ── Build optimal positions at t=0 using LP ───────────────────────────────
    t0 = timeseries.iloc[0]
    t0_prices = []
    for o in opts:
        tk = o["ticker"]
        t0_prices.append({
            "price_$":   t0.get(f"{tk}_sabr_$", 0),
            "price_pct": t0.get(f"{tk}_sabr_pct", 0),
            "fwd":       t0.get(f"{tk}_fwd", 1.27),
            "vol":       t0.get(f"{tk}_vol", 0.072),
            "term":      t0.get(f"{tk}_term", 0.5),
        })

    positions = build_optimal_positions(opts, t0_prices)
    log.info("Positions (LP): %s", dict(zip([o["ticker"] for o in opts], positions)))

    # ── Portfolio-level aggregation ───────────────────────────────────────────
    # Short vol: receive premium at t=0, pay back intrinsic at expiry
    # Track: portfolio_value = sum(position * (initial_premium - current_premium) * NOTIONAL)
    # i.e., as premium falls (time decay), portfolio gains

    initial_sabr_usd = np.array([t0.get(f"{o['ticker']}_sabr_$", 0) for o in opts])
    initial_bbg_usd  = np.array([t0.get(f"{o['ticker']}_bbg_$",  0) for o in opts])

    sabr_cols = [f"{o['ticker']}_sabr_$" for o in opts]
    bbg_cols  = [f"{o['ticker']}_bbg_$"  for o in opts]

    # Current mark-to-market (negative position = short, so gains when price drops)
    sabr_mat = timeseries[sabr_cols].values  # shape: (dates, options)
    bbg_mat  = timeseries[bbg_cols].values

    # Portfolio P&L = initial_premium_received - current_mark_to_market (per $ of position)
    # Short position: sell at t0 price, current liability = current price
    # Portfolio value = sum(pos * (initial - current))  [short-vol logic]
    portfolio_pnl_sabr = (positions * (initial_sabr_usd - sabr_mat)).sum(axis=1)
    portfolio_pnl_bbg  = (positions * (initial_bbg_usd - bbg_mat )).sum(axis=1)

    # Current portfolio MV (mark-to-market of the short position)
    portfolio_mv_sabr = -(positions * sabr_mat).sum(axis=1)
    portfolio_mv_bbg  = -(positions * bbg_mat ).sum(axis=1)

    timeseries["portfolio_pnl_sabr_$"]  = np.round(portfolio_pnl_sabr, 2)
    timeseries["portfolio_pnl_bbg_$"]   = np.round(portfolio_pnl_bbg,  2)
    timeseries["portfolio_mv_sabr_$"]   = np.round(portfolio_mv_sabr,  2)
    timeseries["portfolio_mv_bbg_$"]    = np.round(portfolio_mv_bbg,   2)
    timeseries["portfolio_diff_$"]      = np.round(portfolio_pnl_sabr - portfolio_pnl_bbg, 2)

    log.info("Timeseries built: %d rows × %d columns", *timeseries.shape)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_out = ROOT / f"portfolio_timeseries_{end.replace('-','')}.csv"
    timeseries.to_csv(csv_out, index=False)
    log.info("CSV: %s", csv_out)

    # ── Build HTML report ─────────────────────────────────────────────────────
    html_out = ROOT / f"portfolio_timeseries_{end.replace('-','')}.html"
    html = _build_html(timeseries, opts, positions, demo or not BBG_LIVE)
    html_out.write_text(html, encoding="utf-8")
    log.info("HTML: %s", html_out)

    return csv_out, html_out


# ── HTML builder ──────────────────────────────────────────────────────────────

def _build_html(ts: pd.DataFrame, opts: list[dict],
                positions: np.ndarray, is_demo: bool) -> str:

    dates_js  = json.dumps([str(d)[:10] for d in ts["date"]])

    # Portfolio P&L series
    pnl_sabr  = ts["portfolio_pnl_sabr_$"].fillna(0).round(2).tolist()
    pnl_bbg   = ts["portfolio_pnl_bbg_$"].fillna(0).round(2).tolist()
    diff_ser  = ts["portfolio_diff_$"].fillna(0).round(2).tolist()

    # Per-option final comparison
    opt_labels = [o["ticker"] for o in opts]
    sabr_final = [round(float(ts[f"{o['ticker']}_sabr_pct"].iloc[-1]), 5)
                  for o in opts]
    bbg_final  = [round(float(ts[f"{o['ticker']}_bbg_pct"].iloc[-1]), 5)
                  for o in opts]

    # Compute summary stats
    final_pnl_sabr = float(ts["portfolio_pnl_sabr_$"].iloc[-1])
    final_pnl_bbg  = float(ts["portfolio_pnl_bbg_$"].iloc[-1])
    max_pnl        = float(ts["portfolio_pnl_sabr_$"].max())
    max_dd         = float((ts["portfolio_pnl_sabr_$"] -
                             ts["portfolio_pnl_sabr_$"].cummax()).min())
    tracking_rmse  = float(((ts["portfolio_diff_$"]**2).mean())**0.5)

    # Per-option series for individual chart (pick 4 most interesting)
    opt_series = []
    for i, o in enumerate(opts):
        tk = o["ticker"]
        s  = ts[f"{tk}_sabr_pct"].fillna(method="ffill").round(5).tolist()
        b  = ts[f"{tk}_bbg_pct"].fillna(method="ffill").round(5).tolist()
        opt_series.append({"ticker": tk, "pos": round(float(positions[i]), 4),
                           "sabr": s, "bbg": b,
                           "type": o["opt_type"], "strike": o["strike"],
                           "expiry": o["expiry"]})

    # Final-day per-option diff table
    tbl_rows = ""
    for i, o in enumerate(opts):
        tk  = o["ticker"]
        s   = float(ts[f"{tk}_sabr_pct"].iloc[-1])
        b   = float(ts[f"{tk}_bbg_pct"].iloc[-1])
        d   = s - b
        col = "#166534" if d >= 0 else "#991b1b"
        pos = positions[i]
        tbl_rows += (
            f"<tr><td>{tk}</td>"
            f"<td>{o['opt_type']}</td>"
            f"<td>{o['strike']:.4f}</td>"
            f"<td>{o['expiry']}</td>"
            f"<td>{pos:.2f}</td>"
            f"<td>{s:.5f}%</td>"
            f"<td>{b:.5f}%</td>"
            f"<td style='color:{col};font-weight:600'>{d:+.5f}%</td>"
            f"<td style='color:{col}'>${d/100*1e6:+,.0f}</td></tr>"
        )

    demo_banner = (
        '<div style="background:#fffbf0;border:1px solid #f59e0b;border-radius:8px;'
        'padding:10px 16px;margin-bottom:18px;font-size:13px;color:#92400e">'
        '<strong>Demo mode:</strong> Spot/vol path is GBM simulation; Bloomberg prices '
        'are our SABR + realistic noise. Run with live Bloomberg for actual BDH data.</div>'
    ) if is_demo else ""

    pnl_col = "#166534" if final_pnl_sabr >= 0 else "#991b1b"

    html  = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GBP Portfolio Timeseries — SABR vs Bloomberg</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
     background:#f8f7f5;color:#1a1a1a;font-size:14px;line-height:1.5}}
header{{background:#1a1a1a;color:#fff;padding:14px 28px;display:flex;
        justify-content:space-between;align-items:center}}
header h1{{font-size:17px;font-weight:600}}
header .meta{{font-size:12px;color:#aaa}}
.main{{max-width:1200px;margin:0 auto;padding:24px}}
.kpi-grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:18px}}
.kpi{{background:#fff;border:1px solid #e5e3df;border-radius:8px;padding:11px 14px}}
.kpi .label{{font-size:10px;color:#888;font-weight:600;text-transform:uppercase;letter-spacing:.05em}}
.kpi .value{{font-size:20px;font-weight:600;margin-top:3px}}
.kpi .sub{{font-size:10px;color:#aaa;margin-top:1px}}
.panel{{background:#fff;border:1px solid #e5e3df;border-radius:8px;
        padding:16px 20px;margin-bottom:16px}}
.panel h2{{font-size:14px;font-weight:600;color:#111;margin-bottom:12px;
           padding-bottom:8px;border-bottom:1px solid #eee}}
.chart-wrap{{position:relative;height:300px}}
.chart-wrap-sm{{position:relative;height:220px}}
.two-col{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:16px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th{{background:#f3f2ef;padding:7px 8px;text-align:left;font-weight:600;
    color:#555;border-bottom:1px solid #ddd;font-size:11px;text-transform:uppercase}}
td{{padding:6px 8px;border-bottom:1px solid #f0f0f0}}
tr:hover td{{background:#fafafa}}
.note{{font-size:11px;color:#aaa;margin-top:8px;font-style:italic}}
footer{{text-align:center;font-size:11px;color:#aaa;padding:20px}}
</style>
</head>
<body>
<header>
  <h1>GBP Options Portfolio — SABR vs Bloomberg Valuation</h1>
  <div class="meta">2026-01-02 → {str(ts['date'].iloc[-1])[:10]}
    &nbsp;|&nbsp; {len(ts)} business days &nbsp;|&nbsp; 8 options
  </div>
</header>

<div class="main">
{demo_banner}

<div class="kpi-grid">
  <div class="kpi">
    <div class="label">Portfolio P&amp;L (SABR)</div>
    <div class="value" style="color:{pnl_col}">${final_pnl_sabr:+,.0f}</div>
    <div class="sub">short-vol, cumulative</div>
  </div>
  <div class="kpi">
    <div class="label">Portfolio P&amp;L (BBG)</div>
    <div class="value" style="color:{'#166534' if final_pnl_bbg>=0 else '#991b1b'}">${final_pnl_bbg:+,.0f}</div>
    <div class="sub">using Bloomberg prices</div>
  </div>
  <div class="kpi">
    <div class="label">Peak P&amp;L</div>
    <div class="value">${max_pnl:,.0f}</div>
    <div class="sub">SABR high-water mark</div>
  </div>
  <div class="kpi">
    <div class="label">Max drawdown</div>
    <div class="value" style="color:#991b1b">${max_dd:,.0f}</div>
    <div class="sub">SABR basis</div>
  </div>
  <div class="kpi">
    <div class="label">Tracking RMSE</div>
    <div class="value">${tracking_rmse:,.0f}</div>
    <div class="sub">SABR vs BBG per day</div>
  </div>
</div>

<div class="panel">
  <h2>Portfolio P&amp;L — SABR vs Bloomberg (cumulative, $)</h2>
  <div class="chart-wrap"><canvas id="pnlChart"></canvas></div>
  <p class="note">Short-vol P&amp;L: premium received at inception minus current mark-to-market.</p>
</div>

<div class="two-col">
<div class="panel">
  <h2>Tracking difference — SABR minus BBG ($)</h2>
  <div class="chart-wrap-sm"><canvas id="diffChart"></canvas></div>
  <p class="note">Daily model difference attributable to vol interpolation and convention gaps.</p>
</div>
<div class="panel">
  <h2>Option values at final date (% notional)</h2>
  <div class="chart-wrap-sm"><canvas id="barChart"></canvas></div>
</div>
</div>

<div class="panel">
  <h2>Per-option summary — final valuation date</h2>
  <table>
    <thead><tr>
      <th>Ticker</th><th>Type</th><th>Strike</th><th>Expiry</th>
      <th>Position</th><th>Our (SABR) %</th><th>Bloomberg %</th>
      <th>Diff %</th><th>Diff $</th>
    </tr></thead>
    <tbody>{tbl_rows}</tbody>
  </table>
</div>

</div>
<footer>GBP Options Portfolio &nbsp;|&nbsp; SABR vs Bloomberg &nbsp;|&nbsp; 2026-01-02 → {str(ts['date'].iloc[-1])[:10]}</footer>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
"""
    # Inject data variables safely
    html += "var DATES=" + dates_js + ";\n"
    html += "var PNL_SABR=" + json.dumps([round(v, 2) for v in pnl_sabr]) + ";\n"
    html += "var PNL_BBG="  + json.dumps([round(v, 2) for v in pnl_bbg])  + ";\n"
    html += "var DIFF_SER=" + json.dumps([round(v, 2) for v in diff_ser]) + ";\n"
    html += "var OPT_LABELS=" + json.dumps(opt_labels) + ";\n"
    html += "var SABR_FINAL=" + json.dumps(sabr_final) + ";\n"
    html += "var BBG_FINAL="  + json.dumps(bbg_final)  + ";\n"
    html += r"""
// P&L chart
new Chart(document.getElementById('pnlChart'),{
  type:'line',
  data:{labels:DATES,datasets:[
    {label:'SABR P&L',data:PNL_SABR,borderColor:'#2563eb',
     backgroundColor:'rgba(37,99,235,.08)',tension:.3,pointRadius:0,borderWidth:2,fill:true},
    {label:'Bloomberg P&L',data:PNL_BBG,borderColor:'#16a34a',
     backgroundColor:'rgba(22,163,74,.05)',tension:.3,pointRadius:0,borderWidth:2,
     borderDash:[5,3],fill:false}
  ]},
  options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{position:'bottom',labels:{boxWidth:12,font:{size:11}}},
             tooltip:{mode:'index',intersect:false,
               callbacks:{label:function(ctx){
                 return ctx.dataset.label+': $'+ctx.parsed.y.toLocaleString();
               }}}},
    scales:{
      x:{ticks:{maxTicksLimit:12,color:'#888'},grid:{color:'rgba(0,0,0,.04)'}},
      y:{ticks:{color:'#888',callback:function(v){return '$'+v.toLocaleString();}},
         grid:{color:'rgba(0,0,0,.04)'}}
    }}
});

// Diff chart
var diffColors = DIFF_SER.map(function(v){
  return v>=0?'rgba(22,101,52,.7)':'rgba(153,27,27,.7)';
});
new Chart(document.getElementById('diffChart'),{
  type:'bar',
  data:{labels:DATES,datasets:[
    {label:'SABR minus BBG ($)',data:DIFF_SER,backgroundColor:diffColors,borderWidth:0}
  ]},
  options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{display:false},
             tooltip:{callbacks:{label:function(ctx){
               return 'Diff: $'+ctx.parsed.y.toLocaleString();
             }}}},
    scales:{
      x:{ticks:{maxTicksLimit:10,color:'#888'},grid:{display:false}},
      y:{ticks:{color:'#888',callback:function(v){return '$'+v.toLocaleString();}},
         grid:{color:'rgba(0,0,0,.04)'}}
    }}
});

// Bar chart — final values
new Chart(document.getElementById('barChart'),{
  type:'bar',
  data:{labels:OPT_LABELS,datasets:[
    {label:'SABR %',data:SABR_FINAL,backgroundColor:'rgba(37,99,235,.75)',borderWidth:0},
    {label:'BBG %', data:BBG_FINAL, backgroundColor:'rgba(22,163,74,.75)', borderWidth:0}
  ]},
  options:{responsive:true,maintainAspectRatio:false,
    plugins:{legend:{position:'bottom',labels:{boxWidth:10,font:{size:11}}}},
    scales:{
      x:{ticks:{color:'#888',font:{size:10}},grid:{display:false}},
      y:{ticks:{color:'#888',callback:function(v){return v.toFixed(3)+'%';}},
         grid:{color:'rgba(0,0,0,.04)'}}
    }}
});
</script>
</body></html>"""
    return html


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GBP portfolio timeseries — SABR vs Bloomberg"
    )
    parser.add_argument("--start", default=START_DEF, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   default=END_DEF,   help="End date   YYYY-MM-DD")
    parser.add_argument("--live",  action="store_true", help="Use live Bloomberg BDH")
    args = parser.parse_args()

    csv_out, html_out = run(
        start = args.start,
        end   = args.end,
        demo  = not args.live,
    )
    print(f"CSV  : {csv_out}")
    print(f"HTML : {html_out}")
