# -*- coding: utf-8 -*-
"""
pipeline.py — Production orchestrator for FX Options SABR Trading System
=========================================================================

Runs the full pipeline in order:
  1. get_data.py     — Incremental Bloomberg data fetch
  2. fit_data.py     — Incremental SABR calibration
  3. fast_backtest.py — Option valuation + daily P&L generation (data.csv)
  4. main.py         — Original walk-forward backtest + strategy results
  5. ml_pipeline.py  — XGBoost ML walk-forward + ml_portfolio_backtest.html

Usage
-----
  python pipeline.py                        # full run, default settings
  python pipeline.py --skip-data            # skip Bloomberg fetch (use existing data)
  python pipeline.py --skip-fit             # skip SABR calibration
  python pipeline.py --skip-valuation       # skip option valuation (use existing data.csv)
  python pipeline.py --skip-ml             # skip ML pipeline
  python pipeline.py --volga-max 30000      # override per-currency volga target
  python pipeline.py --warmup 2020-01-01    # override warmup cutoff for metrics

Scheduling (Windows Task Scheduler)
-------------------------------------
  Run daily after market close (e.g. 18:00 ET):
    python C:\prod\fx\pipeline.py >> C:\prod\logs\fx_pipeline.log 2>&1
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
LOG_DIR = Path(r"C:\prod\logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── Logging ────────────────────────────────────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    log_file = LOG_DIR / f"fx_pipeline_{datetime.now().strftime('%Y%m%d')}.log"
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(name)


log = get_logger("pipeline")


# ── Step runners ───────────────────────────────────────────────────────────

def step_get_data() -> bool:
    """Step 1: Fetch Bloomberg data incrementally."""
    log.info("=" * 70)
    log.info("STEP 1 — Bloomberg Data Fetch (get_data.py)")
    log.info("=" * 70)
    t0 = time.perf_counter()
    try:
        from get_data import get_incremental_data, csv_to_sqlite_incremental
        from config import fwd_directory, vol_directory, spots, fwd_tenors

        got_data, fwds, vols = get_incremental_data(
            fwd_directory, vol_directory, spots, fwd_tenors
        )

        if got_data:
            fn1 = fwd_directory + "fx_pxs.csv"
            fn2 = vol_directory + "vol_matrix.csv"
            ok1 = csv_to_sqlite_incremental(fn1, "fwds")
            ok2 = csv_to_sqlite_incremental(fn2, "vols")
            if ok1 and ok2:
                log.info("Step 1 complete  (%.1fs)", time.perf_counter() - t0)
                return True
            else:
                log.error("Step 1: DB update failed (fwds=%s, vols=%s)", ok1, ok2)
                return False
        else:
            log.error("Step 1: Data fetch returned failure flag")
            return False

    except Exception:
        log.error("Step 1 FAILED:\n%s", traceback.format_exc())
        return False


def step_fit_sabr() -> bool:
    """Step 2: Fit SABR parameters for any missing dates."""
    log.info("=" * 70)
    log.info("STEP 2 — SABR Calibration (fit_data.py)")
    log.info("=" * 70)
    t0 = time.perf_counter()
    try:
        from fit_data import fit_sabr_incremental, update_sabr_database

        new_params = fit_sabr_incremental()
        if new_params is not None and not new_params.empty:
            update_sabr_database(new_params)
            log.info(
                "Step 2 complete: %d new parameter rows  (%.1fs)",
                len(new_params),
                time.perf_counter() - t0,
            )
        else:
            log.info("Step 2: No new dates to calibrate  (%.1fs)", time.perf_counter() - t0)
        return True

    except Exception:
        log.error("Step 2 FAILED:\n%s", traceback.format_exc())
        return False


def step_valuation() -> bool:
    """Step 3: Price all options and compute delta-hedged P&L → data.csv."""
    log.info("=" * 70)
    log.info("STEP 3 — Option Valuation Loop (fast_backtest.py)")
    log.info("=" * 70)
    t0 = time.perf_counter()
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, str(ROOT / "fast_backtest.py")],
            capture_output=False,
            check=True,
        )
        log.info("Step 3 complete  (%.1fs)", time.perf_counter() - t0)
        return True

    except subprocess.CalledProcessError as e:
        log.error("Step 3 FAILED with return code %d", e.returncode)
        return False
    except Exception:
        log.error("Step 3 FAILED:\n%s", traceback.format_exc())
        return False


def step_ml_pipeline() -> bool:
    """Step 5: XGBoost ML walk-forward → ml_portfolio_backtest.html."""
    log.info("=" * 70)
    log.info("STEP 5 — ML Walk-Forward Pipeline (ml_pipeline.py)")
    log.info("=" * 70)
    t0 = time.perf_counter()
    try:
        import subprocess
        result = subprocess.run(
            [sys.executable, str(ROOT / "ml_pipeline.py")],
            capture_output=False,
            check=True,
        )
        log.info("Step 5 complete  (%.1fs)", time.perf_counter() - t0)
        return True
    except subprocess.CalledProcessError as e:
        log.error("Step 5 FAILED with return code %d", e.returncode)
        return False
    except Exception:
        log.error("Step 5 FAILED:\n%s", traceback.format_exc())
        return False


def step_backtest(volga_max: float, warmup: str) -> bool:
    """Step 4: Walk-forward backtest → results + metrics."""
    log.info("=" * 70)
    log.info("STEP 4 — Walk-Forward Backtest (main.py)")
    log.info("=" * 70)
    t0 = time.perf_counter()
    try:
        import pandas as pd
        from src.backtest import PER_CCY_VOLGA, run_all, summarise

        csv_path = ROOT / "data.csv"
        if not csv_path.exists():
            log.error("Step 4: data.csv not found at %s — run step 3 first", csv_path)
            return False

        df_raw = pd.read_csv(csv_path)
        log.info(
            "Loaded %d rows, %d columns; dates %s to %s",
            len(df_raw), len(df_raw.columns),
            str(df_raw["dtYMD"].min()), str(df_raw["dtYMD"].max()),
        )

        log.info("Running 6 combos (3 objectives × 2 rebal periods)...")
        results = run_all(df_raw, volga_max=volga_max, log=log)

        summary = summarise(results, warmup_date=warmup)

        # ── Print table ────────────────────────────────────────────────────
        log.info("")
        log.info("COMBO COMPARISON  (post-warmup: %s)", warmup)
        log.info("%-25s %8s %8s %15s %15s %8s",
                 "combo", "Sharpe", "Calmar", "AnnRet$", "MaxDD$", "WinRate")
        log.info("-" * 80)
        for _, row in summary.iterrows():
            log.info(
                "%-25s %8.2f %8.2f %15s %15s %8.3f",
                row.get("label", ""),
                row.get("sharpe", 0),
                row.get("calmar", 0),
                f"${row.get('ann_return_$', 0):>12,.0f}",
                f"${row.get('max_dd_$', 0):>12,.0f}",
                row.get("win_rate", 0),
            )
        log.info("=" * 72)

        best_label = summary.iloc[0]["label"]
        log.info(
            "Best combo: %s  (Sharpe=%.2f  Calmar=%.2f)",
            best_label, summary.iloc[0]["sharpe"], summary.iloc[0]["calmar"],
        )

        # ── Write outputs ──────────────────────────────────────────────────
        import numpy as np

        local_out = ROOT / "backtests"
        global_out = Path(r"C:\prod\backtests")
        local_out.mkdir(parents=True, exist_ok=True)
        global_out.mkdir(parents=True, exist_ok=True)

        for combo, pnl in results.items():
            if pnl.empty:
                continue
            cum = pnl.cumsum()
            out = pd.DataFrame({
                "date":           pnl.index.date,
                "pnl_net":        np.round(pnl.values, 2),
                "cumulative_pnl": np.round(cum.values, 2),
            })
            out.to_csv(local_out / f"fx_{combo}_daily_pnl.csv", index=False)

        summary.to_csv(local_out / "fx_comparison.csv", index=False)

        best_pnl = results[best_label]
        if not best_pnl.empty:
            cum = best_pnl.cumsum()
            global_pnl = pd.DataFrame({
                "date":           best_pnl.index.date,
                "pnl_gross":      np.round(best_pnl.values, 2),
                "pnl_net":        np.round(best_pnl.values, 2),
                "tx_cost":        0.0,
                "cumulative_pnl": np.round(cum.values, 2),
            })
            global_pnl.to_csv(global_out / "fx_daily_pnl.csv", index=False)

            best_metrics = summary.iloc[0].to_dict()
            best_metrics["source_combo"]      = best_label
            best_metrics["volga_max_total"]   = volga_max * 5
            best_metrics["per_ccy_volga"]     = volga_max
            best_metrics["run_timestamp"]     = datetime.now().isoformat()
            pd.DataFrame([best_metrics]).to_csv(global_out / "fx_summary.csv", index=False)

        log.info("Step 4 complete  (%.1fs)", time.perf_counter() - t0)
        return True

    except Exception:
        log.error("Step 4 FAILED:\n%s", traceback.format_exc())
        return False


# ── Main ───────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="FX Options SABR Trading System — Production Pipeline"
    )
    parser.add_argument("--skip-data",      action="store_true", help="Skip Bloomberg data fetch")
    parser.add_argument("--skip-fit",       action="store_true", help="Skip SABR calibration")
    parser.add_argument("--skip-valuation", action="store_true", help="Skip option valuation (reuse data.csv)")
    parser.add_argument("--skip-ml",        action="store_true", help="Skip ML pipeline (skip ml_pipeline.py)")
    parser.add_argument("--volga-max",      type=float, default=10_000,
                        help="Per-currency volga target (default 10000; total = 5 × this)")
    parser.add_argument("--warmup",         default="2019-01-01",
                        help="Warmup cutoff date for metrics (default 2019-01-01)")
    args = parser.parse_args()

    wall_start = time.perf_counter()
    run_date   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log.info("╔══════════════════════════════════════════════════════════════════╗")
    log.info("║   FX Options SABR Trading System — Production Pipeline          ║")
    log.info("╠══════════════════════════════════════════════════════════════════╣")
    log.info("║  Run date    : %-51s║", run_date)
    log.info("║  Volga max   : %-51s║", f"${args.volga_max:,.0f} per CCY  (total ${args.volga_max*5:,.0f})")
    log.info("║  Warmup from : %-51s║", args.warmup)
    log.info("╚══════════════════════════════════════════════════════════════════╝")

    steps = [
        ("Bloomberg fetch",  step_get_data,                              args.skip_data),
        ("SABR calibration", step_fit_sabr,                              args.skip_fit),
        ("Option valuation", step_valuation,                             args.skip_valuation),
        ("Walk-fwd backtest",lambda: step_backtest(args.volga_max, args.warmup), False),
        ("ML pipeline",      step_ml_pipeline,                           args.skip_ml),
    ]

    for step_name, fn, skip in steps:
        if skip:
            log.info("-- SKIPPED: %s --", step_name)
            continue
        ok = fn()
        if not ok:
            log.error("Pipeline aborted at step: %s", step_name)
            log.info("Total elapsed: %.1fs", time.perf_counter() - wall_start)
            return 1

    elapsed = time.perf_counter() - wall_start
    log.info("")
    log.info("╔══════════════════════════════════════════════════════════════════╗")
    log.info("║   PIPELINE COMPLETE — all steps succeeded                       ║")
    log.info("║   Total elapsed: %-49s║", f"{elapsed:.1f}s")
    log.info("╚══════════════════════════════════════════════════════════════════╝")
    return 0


if __name__ == "__main__":
    sys.exit(main())
