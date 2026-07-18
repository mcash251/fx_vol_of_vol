---
type: Pipeline Step
title: Production pipeline orchestrator
description: pipeline.py — unified daily runner that chains data fetch, SABR calibration, option valuation, and backtest into a single CLI command with per-step skip flags and structured logging.
resource: file://C:/prod/fx/pipeline.py
tags: [pipeline, production, orchestrator, daily, cli, logging]
timestamp: 2026-06-27T00:00:00Z
---

# Production pipeline orchestrator

## Script

`pipeline.py` — top-level entry point for daily production runs.

## Usage

```bash
# Full run
python pipeline.py

# Skip expensive steps already completed today
python pipeline.py --skip-data --skip-fit

# Override parameters
python pipeline.py --volga-max 15000 --warmup 2020-01-01
```

## CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `--skip-data` | False | Skip Bloomberg data fetch |
| `--skip-fit` | False | Skip SABR calibration |
| `--skip-valuation` | False | Skip fast_backtest.py valuation |
| `--volga-max` | 10000 | Per-currency SABR volga budget |
| `--warmup` | 2019-01-01 | Warmup cutoff for metric computation |

## Step sequence

```
step_get_data()       →  get_data.py: fetch Bloomberg, write fwds/vols tables
step_fit_sabr()       →  fit_data.py: calibrate SABR, write sabr_parameters
step_valuation()      →  fast_backtest.py: price options, write data.csv
step_backtest()       →  backtest.run_all() + summarise(), write CSVs
```

Each step returns True on success; pipeline aborts on failure.

## Logging

Writes to two destinations simultaneously:
- stdout (console)
- `C:\prod\logs\fx_pipeline_YYYYMMDD.log`

Uses `logger.py` → `get_logger("fx_pipeline")`.

## Outputs

| File | Description |
|------|-------------|
| `data.csv` | Daily option valuations (229k+ rows) |
| `backtest_results.csv` | Summary metrics — all 6 combos |
| `backtests/fx_{combo}_daily_pnl.csv` | Per-combo daily P&L series |
| `C:\prod\logs\fx_pipeline_*.log` | Structured run log |

## Windows Task Scheduler

To run daily at 7:30 AM:

```
Action: python C:\prod\fx\pipeline.py
Start in: C:\prod\fx
Schedule: Daily, 07:30
```
