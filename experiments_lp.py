# -*- coding: utf-8 -*-
"""
experiments_lp.py — LP strategy experiment wave (2026-07-08)
=============================================================
Run on the corrected panel (post patch_panel_units_greeks.py). Three questions:

A. Rebalance frequency: does slower turnover (66/88d) beat 44d once costs bind?
B. Tx-cost sensitivity: at what cost level does theta_44d break even?
C. Regime filter: does a vol-risk-premium (VRP) timing signal — hold short-vol
   only when 6M implied ATM vol exceeds trailing realized forward vol — turn
   the flat gross edge into a net edge?  Signal is lagged 1 day (no lookahead);
   evaluated at rebalance dates; going flat pays the unwind tx cost.

Outputs: backtests/experiments_lp.csv + printed table.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import src.backtest as bt
from src.strategy import optimize

WARMUP = "2019-01-01"
RV_WIN = 21          # days for realized fwd vol
OBJ    = "theta"


# ── VRP signal from fx.db (6M pillar, per ccy) ───────────────────────────────
def build_vrp() -> pd.DataFrame:
    """DataFrame indexed by Date, columns = ccy, values = lag-1 VRP (imp - rv)."""
    try:
        from config import db_path
    except ImportError:
        db_path = str(ROOT / "fx.db")
    conn = sqlite3.connect(db_path)
    cube = pd.read_sql_query(
        "SELECT date, ccy, sigma_atm FROM sabr_cube WHERE pillar='6M'", conn)
    fwds = pd.read_sql_query(
        "SELECT date, ccy, T, fwd FROM forwards WHERE T > 0.4 AND T < 0.6", conn)
    conn.close()

    cube["Date"] = pd.to_datetime(cube["date"].astype(str), format="%Y%m%d")
    fwds["Date"] = pd.to_datetime(fwds["date"].astype(str), format="%Y%m%d")
    imp = cube.pivot_table(index="Date", columns="ccy", values="sigma_atm",
                           aggfunc="median").sort_index()
    fwd = fwds.pivot_table(index="Date", columns="ccy", values="fwd",
                           aggfunc="median").sort_index()
    rv = np.log(fwd).diff().rolling(RV_WIN).std() * np.sqrt(bt.ANN)
    vrp = (imp - rv).shift(1)          # lag 1 day: today's decision uses yesterday's VRP
    return vrp


# ── signal-aware per-ccy runner (mirrors bt._run_ccy) ────────────────────────
def _run_ccy_sig(ccy_df, objective, rebal_days, volga_max, sig_on: pd.Series):
    dates = sorted(ccy_df["Date"].unique())
    if not dates:
        return pd.Series(dtype=float)
    cur_pos, days_left, recs = {}, 0, []
    for date in dates:
        all_day = ccy_df[ccy_df["Date"] == date]
        tc = 0.0
        if days_left <= 0:
            on = bool(sig_on.get(date, False))
            if on:
                entry = all_day[(all_day["term"] > bt.TERM_LO)
                                & (all_day["term"] <= bt.TERM_HI)]
                if len(entry) >= 4:
                    new_pos, _ = optimize(entry, objective=objective,
                                          per_ccy_volga_max=volga_max)
                    if new_pos:
                        tc = bt._tx_cost(new_pos, cur_pos, all_day)
                        cur_pos = new_pos
                        days_left = rebal_days
            else:
                if cur_pos:                       # unwind, stay flat
                    tc = bt._tx_cost({}, cur_pos, all_day)
                    cur_pos = {}
                days_left = rebal_days            # re-check at next rebal date
        if cur_pos:
            oid_pnl = all_day.set_index("option_id")["totalpnl"]
            day_pnl = sum(pos * float(oid_pnl.get(oid, 0.0))
                          for oid, pos in cur_pos.items())
        else:
            day_pnl = 0.0
        recs.append({"Date": date, "pnl": day_pnl - tc})
        days_left -= 1
    return pd.DataFrame(recs).set_index("Date")["pnl"]


def _combine(ccy_pnls: dict) -> pd.Series:
    """Per-ccy 90d vol scaling to $1M target, then sum (mirrors bt.run_single)."""
    out = {}
    for ccy, ser in ccy_pnls.items():
        if ser.empty:
            continue
        scales = np.zeros(len(ser))
        for i in range(bt.ROLLING_WINDOW, len(ser)):
            w = ser.iloc[i - bt.ROLLING_WINDOW:i].std()
            if w > 0:
                scales[i] = bt.TARGET_ANN_VOL / (w * np.sqrt(bt.ANN))
        out[ccy] = ser * pd.Series(scales, index=ser.index)
    if not out:
        return pd.Series(dtype=float)
    return pd.DataFrame(out).fillna(0).sum(axis=1)


def run_signal(df, rebal_days, sig: pd.DataFrame, volga_max=bt.PER_CCY_VOLGA):
    ccy_pnls = {}
    for ccy in bt.CURRENCIES:
        ccy_df = df[df["currency"] == ccy]
        s = sig[ccy].astype(bool) if ccy in sig.columns else pd.Series(dtype=bool)
        ccy_pnls[ccy] = _run_ccy_sig(ccy_df, OBJ, rebal_days, volga_max, s)
    return _combine(ccy_pnls)


def metrics(pnl, label):
    active = pnl[pnl.index >= WARMUP]
    return bt._metrics(active[active != 0], label=label)


def main():
    print("Loading data.csv ...")
    df = bt._prep(pd.read_csv(ROOT / "data.csv"))
    print(f"  {len(df):,} rows")

    rows = []

    # ── A. rebalance sweep (theta objective, default costs) ─────────────────
    for rebal in [22, 44, 66, 88]:
        pnl = bt.run_single(df, OBJ, rebal)
        rows.append(metrics(pnl, f"A_rebal_{rebal}d"))
        print(f"  A: rebal {rebal}d done  Sharpe={rows[-1].get('sharpe')}")

    # ── B. tx-cost sensitivity at 44d ────────────────────────────────────────
    tx0 = bt.TX_COST
    for tx in [0.0, 0.025, 0.05, 0.075, 0.10]:
        bt.TX_COST = tx
        pnl = bt.run_single(df, OBJ, 44)
        rows.append(metrics(pnl, f"B_tx_{tx:.3f}"))
        print(f"  B: tx {tx:.3f} done  Sharpe={rows[-1].get('sharpe')}")
    bt.TX_COST = tx0

    # ── C. VRP regime filter at 44d ──────────────────────────────────────────
    vrp = build_vrp()
    med252 = vrp.rolling(252, min_periods=126).median()
    variants = {
        "C_vrp_gt0":      vrp > 0,
        "C_vrp_gt_med":   vrp > med252,
        "C_vrp_lt0_inv":  vrp < 0,     # sanity inverse
    }
    for name, sig in variants.items():
        pnl = run_signal(df, 44, sig)
        m = metrics(pnl, name)
        m["days_on_frac"] = round(float(sig[bt.CURRENCIES].mean().mean()), 3)
        rows.append(m)
        print(f"  C: {name} done  Sharpe={m.get('sharpe')}")

    res = pd.DataFrame(rows)
    out = ROOT / "backtests" / "experiments_lp.csv"
    res.to_csv(out, index=False)
    print(f"\nWrote {out}\n")
    cols = ["label", "sharpe", "calmar", "ann_return_$", "ann_vol_$",
            "max_dd_$", "win_rate", "days_on_frac"]
    print(res[[c for c in cols if c in res.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
