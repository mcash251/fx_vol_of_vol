# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 17:21:03 2026

@author: mc922
"""

"""

main.py â€” FX 6M options strategy entry point.

 

Reads data.csv (precomputed by update_backtest_data.py), runs all 6 walk-forward

combinations (3 objectives Ã— 2 rebalance periods), prints a comparison table,

and writes standard outputs.

 

Outputs

-------

  backtests/fx_{combo}_daily_pnl.csv   â€” daily P&L for each of 6 combos

  backtests/fx_comparison.csv          â€” side-by-side metrics table

  C:/prod/backtests/fx_daily_pnl.csv   â€” best combo (by Sharpe)

  C:/prod/backtests/fx_summary.csv     â€” best combo metrics

 

Usage

-----

    python main.py                              # default volga_max=50000

    python main.py --volga-max 30000            # override per-portfolio volga target

    python main.py --warmup 2020-01-01          # override warmup cutoff for metrics

"""

import argparse

import json

import sys

from pathlib import Path

 

import numpy as np

import pandas as pd

 

ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:

    sys.path.insert(0, str(ROOT))

 

from logger import get_logger

from src.backtest import (

    ANN,

    PER_CCY_VOLGA,

    run_all,

    summarise,

)

 

log = get_logger(__name__)

 

CSV_PATH      = ROOT / "data.csv"

LOCAL_OUT_DIR = ROOT / "backtests"

GLOBAL_OUT    = Path(r"C:\prod\backtests")

WARMUP_DATE   = "2019-01-01"   # skip rolling-window burn-in period for metrics

 

 

def main(volga_max: float = PER_CCY_VOLGA, warmup: str = WARMUP_DATE) -> None:

    log.info("=== FX 6M Options Strategy ===")

    log.info("Loading %s ...", CSV_PATH)

 

    df_raw = pd.read_csv(CSV_PATH)

    log.info("Loaded %d rows, %d columns; dates %s to %s",

             len(df_raw), len(df_raw.columns),

             str(df_raw["dtYMD"].min()), str(df_raw["dtYMD"].max()))

 

    log.info("Running 6 combos (3 objectives Ã— 2 rebalance periods) ...")

    results = run_all(df_raw, volga_max=volga_max, log=log)

 

    # â”€â”€ Metrics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    summary = summarise(results, warmup_date=warmup)

 

    log.info("\n%s", "=" * 72)

    log.info("COMBO COMPARISON  (post-warmup: %s)", warmup)

    log.info("%-25s %8s %8s %15s %15s %8s",

             "combo", "Sharpe", "Calmar", "AnnRet$", "MaxDD$", "WinRate")

    log.info("-" * 80)

    for _, row in summary.iterrows():

        log.info("%-25s %8.2f %8.2f %15s %15s %8.3f",

                 row.get("label", ""), row.get("sharpe", 0), row.get("calmar", 0),

                 f"${row.get('ann_return_$', 0):>12,.0f}",

                 f"${row.get('max_dd_$', 0):>12,.0f}",

                 row.get("win_rate", 0))

    log.info("=" * 72)

 

    # Best combo by Sharpe

    best_label = summary.iloc[0]["label"]

    best_pnl   = results[best_label]

    log.info("Best combo: %s  (Sharpe=%.2f  Calmar=%.2f)",

             best_label, summary.iloc[0]["sharpe"], summary.iloc[0]["calmar"])

 

    # â”€â”€ Write outputs â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    LOCAL_OUT_DIR.mkdir(parents=True, exist_ok=True)

    GLOBAL_OUT.mkdir(parents=True, exist_ok=True)

 

    # Per-combo daily P&L

    for combo, pnl in results.items():

        if pnl.empty:

            continue

        cum = pnl.cumsum()

        out = pd.DataFrame({

            "date":           pnl.index.date,

            "pnl_net":        np.round(pnl.values, 2),

            "cumulative_pnl": np.round(cum.values, 2),

        })

        path = LOCAL_OUT_DIR / f"fx_{combo}_daily_pnl.csv"

        out.to_csv(path, index=False)

        log.info("Wrote %s", path)

 

    # Comparison table

    comp_path = LOCAL_OUT_DIR / "fx_comparison.csv"

    summary.to_csv(comp_path, index=False)

    log.info("Wrote %s", comp_path)

 

    # Best combo â†’ global backtests dir

    if not best_pnl.empty:

        cum = best_pnl.cumsum()

        global_pnl = pd.DataFrame({

            "date":           best_pnl.index.date,

            "pnl_gross":      np.round(best_pnl.values, 2),

            "pnl_net":        np.round(best_pnl.values, 2),

            "tx_cost":        0.0,

            "cumulative_pnl": np.round(cum.values, 2),

        })

        global_pnl.to_csv(GLOBAL_OUT / "fx_daily_pnl.csv", index=False)

 

        # Summary with metadata

        best_metrics = summary.iloc[0].to_dict()

        best_metrics["source_combo"]  = best_label

        best_metrics["volga_max_total"] = volga_max * 5  # 5 currencies

        best_metrics["per_ccy_volga"]   = volga_max

        summary_df = pd.DataFrame([best_metrics])

        summary_df.to_csv(GLOBAL_OUT / "fx_summary.csv", index=False)

 

        log.info("Wrote %s", GLOBAL_OUT / "fx_daily_pnl.csv")

        log.info("Wrote %s", GLOBAL_OUT / "fx_summary.csv")

 

    log.info("=== Done ===")

 

 

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--volga-max", type=float, default=PER_CCY_VOLGA,

        help=f"Per-currency short-volga target (default {PER_CCY_VOLGA}; "

             f"total = 5 Ã— this value)"

    )

    parser.add_argument(

        "--warmup", default=WARMUP_DATE,

        help=f"Warmup cutoff date for metrics (default {WARMUP_DATE})"

    )

    args = parser.parse_args()

    main(volga_max=args.volga_max, warmup=args.warmup)

 

    # --- Publish to canonical leaderboard (C:\prod\strategies\) ---

    try:

        import sys as _sys

        _sys.path.insert(0, r"C:\prod\scripts")

        from publish_backtest import publish_from_central_summary

        publish_from_central_summary("fx")

    except Exception as _e:

        print(f"[publish_backtest] skipped: {_e}")

