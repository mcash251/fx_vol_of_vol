# -*- coding: utf-8 -*-
"""
patch_panel_units_greeks.py — one-time migration of data.csv (run 2026-07-08)
==============================================================================
Fixes three defects in the option panel produced by the 2026-07-07 rebuild:

1. UNIT MIX on USD-base pairs (USDJPY, USDCAD): price/vega/theta_b76/pnl were
   stored in quote currency (JPY, CAD) while hedgepnl was already USD, so
   totalpnl added JPY option P&L to USD hedge P&L — the delta hedge was
   effectively absent for USDJPY (~100x too small). After this patch ALL value
   columns are USD (quote-ccy amounts divided by that row's forward).

2. HEDGE LOOKAHEAD: hedgepnl used today's delta against today's forward move
   (-delta_t * dF_t). That flips the holder's gamma P&L sign, letting short
   positions collect both theta AND gamma. Recomputed as -delta_{t-1} * dF_t
   per option (first observation per option = 0).

3. ZERO GREEKS: gamma and volga columns were hardcoded 0, which made the LP's
   volga budget constraint a no-op (it sold the max cap of every option).
   Filled analytically from the stored per-row SABR vol:
     gamma = phi(d1)/(F*sig*sqrt(T)) * NOTIONAL * 0.01        [USD-adjusted]
     volga = vega_usd * d1*d2/sig * 0.01     [$ per (1% vol)^2, signed]
   (conventions match ml_pipeline.py's gamma0/volga0.)

pnl for ALL pairs is recomputed as diff of USD price within option_id — for
USD-quote pairs this reproduces the stored value; for USD-base pairs it is the
fix. totalpnl = pnl + hedgepnl. expected_ret is untouched (it was computed
independently in USD by compute_expected_returns.py).

A backup is written to data.csv.bak_pre_greekfix before overwriting.
"""

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT      = Path(r"C:\prod\fx")
DATA_CSV  = ROOT / "data.csv"
BACKUP    = ROOT / "data.csv.bak_pre_greekfix"
NOTIONAL  = 1_000_000
USD_BASE  = {"USDJPY", "USDCAD"}


def main():
    t0 = time.time()
    if not BACKUP.exists():
        print(f"Backing up {DATA_CSV.name} -> {BACKUP.name} ...")
        shutil.copy2(DATA_CSV, BACKUP)

    print("Loading data.csv ...")
    df = pd.read_csv(DATA_CSV)
    n0 = len(df)
    print(f"  {n0:,} rows")

    # Drop exact duplicate (option_id, dtYMD) marks — they double-count P&L
    df = df.drop_duplicates(subset=["option_id", "dtYMD"], keep="first")
    if len(df) != n0:
        print(f"  dropped {n0 - len(df):,} duplicate (option_id, dtYMD) rows")

    df = df.sort_values(["option_id", "dtYMD"]).reset_index(drop=True)

    ub   = df["currency"].isin(USD_BASE).values
    F    = df["fwd"].values.astype(float)
    conv = np.where(ub, 1.0 / np.maximum(F, 1e-10), 1.0)

    # ── 1. quote-ccy → USD ──────────────────────────────────────────────────
    before = df.loc[ub, ["price", "vega"]].mean()
    for col in ["price", "vega", "theta_b76", "nextprice", "nextvega"]:
        df[col] = df[col].values * conv
    print(f"  USD conversion applied to {int(ub.sum()):,} USD-base rows "
          f"(mean price {before['price']:,.0f} -> {df.loc[ub,'price'].mean():,.0f})")

    # ── 2. pnl / hedgepnl / totalpnl ────────────────────────────────────────
    g = df.groupby("option_id", sort=False)
    df["pnl"] = g["price"].diff().fillna(0.0)
    dF        = g["fwd"].diff().fillna(0.0).values
    delta_lag = g["delta"].shift(1).fillna(0.0).values
    df["hedgepnl"] = -delta_lag * dF * NOTIONAL * conv
    df["totalpnl"] = df["pnl"] + df["hedgepnl"]

    # ── 3. gamma / volga from stored SABR vol ───────────────────────────────
    K   = df["strike"].values.astype(float).clip(1e-10)
    T   = df["term"].values.astype(float).clip(1e-4)
    sig = df["vol"].values.astype(float).clip(1e-4)
    sqT = np.sqrt(T)
    d1  = (np.log(np.maximum(F, 1e-10) / K) + 0.5 * sig**2 * T) / (sig * sqT)
    d2  = d1 - sig * sqT

    gamma = norm.pdf(d1) / (np.maximum(F, 1e-10) * sig * sqT) * NOTIONAL * 0.01 * conv
    volga = df["vega"].values * d1 * d2 / sig * 0.01   # vega already USD

    df["gamma"], df["nextgamma"] = gamma, gamma
    df["volga"], df["nextvolga"] = volga, volga

    # ── save ────────────────────────────────────────────────────────────────
    df = df.sort_values(["dtYMD", "currency", "option_id"]).reset_index(drop=True)
    df.to_csv(DATA_CSV, index=False)
    print(f"Saved {len(df):,} rows -> {DATA_CSV}  ({time.time()-t0:.0f}s)")

    # ── sanity report ───────────────────────────────────────────────────────
    print("\n=== Sanity: per-currency medians (nonzero-totalpnl rows) ===")
    act = df[df["totalpnl"] != 0]
    rep = act.groupby("currency").agg(
        price=("price", "median"), vega=("vega", "median"),
        volga=("volga", "median"), gamma=("gamma", "median"),
        pnl_sd=("totalpnl", "std"))
    print(rep.round(2).to_string())
    print(f"\n|volga| > $1/pt^2: {(df['volga'].abs() > 1).mean():.1%} of rows "
          f"(LP constraint will bind)")


if __name__ == "__main__":
    main()
