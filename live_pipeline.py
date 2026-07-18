# -*- coding: utf-8 -*-
"""
live_pipeline.py -- Daily production pipeline orchestrator
==========================================================
Chains all live steps into one command:
    1. fetch Bloomberg data          (live_data.py)
    2. calibrate SABR                (fit_data.py)
    3. value portfolio + delta hedge (live_portfolio.py)
    4. generate HTML risk/P&L report (risk_report.py)

Usage
-----
    python live_pipeline.py                        # full run, today
    python live_pipeline.py --date 2026-06-27      # specific date
    python live_pipeline.py --skip-data            # skip Bloomberg fetch
    python live_pipeline.py --skip-fit             # skip SABR re-calibration
    python live_pipeline.py --dry-run              # value + report, no DB writes
    python live_pipeline.py --open-report          # auto-open report in browser

Windows Task Scheduler (daily 07:30)
-------------------------------------
    Action : python C:\\prod\\fx\\live_pipeline.py
    Start in: C:\\prod\\fx
    Schedule: Daily, 07:30
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import webbrowser
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import get_logger

log = get_logger("live_pipeline")

STEPS = ["data", "fit", "portfolio", "report"]


def _banner(msg: str) -> None:
    log.info("=" * 60)
    log.info("  %s", msg)
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Step runners
# ---------------------------------------------------------------------------

def step_data(trade_date: str) -> bool:
    _banner(f"Step 1/4 — Bloomberg data fetch  [{trade_date}]")
    try:
        import live_data
        ok = live_data.run(trade_date)
        if ok:
            log.info("Data fetch complete.")
        else:
            log.error("Data fetch failed — check Bloomberg Terminal connection.")
        return ok
    except Exception as exc:
        log.error("live_data exception: %s", exc)
        return False


def step_fit(trade_date: str) -> bool:
    _banner(f"Step 2/4 — SABR calibration  [{trade_date}]")
    try:
        import fit_data
        fit_data.fit_sabr_incremental()
        fit_data.update_sabr_database()
        log.info("SABR calibration complete.")
        return True
    except ImportError:
        # run as subprocess fallback
        result = subprocess.run(
            [sys.executable, "fit_data.py"],
            cwd=str(Path(__file__).parent),
            capture_output=True, text=True,
        )
        if result.returncode == 0:
            log.info("SABR calibration complete (subprocess).")
            return True
        log.error("fit_data.py failed:\n%s", result.stderr[-2000:])
        return False
    except Exception as exc:
        log.error("fit_data exception: %s", exc)
        return False


def step_portfolio(trade_date: str, dry_run: bool = False) -> bool:
    _banner(f"Step 3/4 — Portfolio valuation + delta hedge  [{trade_date}]")
    try:
        import live_portfolio
        val_df = live_portfolio.run(trade_date, dry_run=dry_run)
        if val_df is not None and not val_df.empty:
            log.info("Portfolio valuation complete: %d positions", len(val_df))
            return True
        log.warning("Portfolio valuation returned empty result.")
        return False
    except Exception as exc:
        log.error("live_portfolio exception: %s", exc)
        return False


def step_report(trade_date: str) -> str | None:
    _banner(f"Step 4/4 — Risk / P&L report  [{trade_date}]")
    try:
        import risk_report
        path = risk_report.run(trade_date)
        log.info("Report written: %s", path)
        return path
    except Exception as exc:
        log.error("risk_report exception: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="FX Options SABR — daily live pipeline"
    )
    parser.add_argument("--date",        default=None,   help="Trade date YYYY-MM-DD")
    parser.add_argument("--skip-data",   action="store_true", help="Skip Bloomberg data fetch")
    parser.add_argument("--skip-fit",    action="store_true", help="Skip SABR calibration")
    parser.add_argument("--dry-run",     action="store_true", help="No DB writes")
    parser.add_argument("--open-report", action="store_true", help="Open report in browser")
    args = parser.parse_args()

    trade_date = args.date or date.today().strftime("%Y-%m-%d")

    _banner(f"FX Options SABR — Live Pipeline  {trade_date}")
    log.info("dry_run=%s  skip_data=%s  skip_fit=%s",
             args.dry_run, args.skip_data, args.skip_fit)

    # Step 1: Bloomberg data
    if not args.skip_data:
        if not step_data(trade_date):
            log.error("Pipeline aborted at step 1 (data).")
            return 1
    else:
        log.info("Skipping data fetch (--skip-data)")

    # Step 2: SABR calibration
    if not args.skip_fit:
        if not step_fit(trade_date):
            log.warning("SABR calibration failed — continuing with prior params.")
    else:
        log.info("Skipping SABR calibration (--skip-fit)")

    # Step 3: Portfolio valuation + hedges
    if not step_portfolio(trade_date, dry_run=args.dry_run):
        log.warning("Portfolio step failed — report may be empty.")

    # Step 4: Risk report
    report_path = step_report(trade_date)

    _banner("Pipeline complete")
    if report_path:
        log.info("Report: %s", report_path)
        if args.open_report:
            try:
                webbrowser.open(f"file:///{report_path}")
            except Exception:
                pass

    return 0


if __name__ == "__main__":
    sys.exit(main())
