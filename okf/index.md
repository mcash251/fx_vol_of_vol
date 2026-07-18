---
type: Bundle Index
title: FX Options SABR Trading System
description: Open Knowledge Format index for a short-volatility FX options strategy using SABR model calibration, Black-76 pricing, LP portfolio optimisation, and walk-forward backtesting across five G10 currency pairs.
resource: file://C:/prod/fx
tags: [fx, options, sabr, short-vol, backtest, bloomberg, python]
timestamp: 2026-06-27T00:00:00Z
---

# FX Options SABR Trading System — Knowledge Bundle

This bundle documents the strategy, models, data pipeline, and backtest results for a short-volatility FX options system trading EURUSD, AUDUSD, GBPUSD, USDJPY, and USDCAD.

## Bundle map

| Concept | Type | Description |
|---------|------|-------------|
| [strategy](strategy.md) | Strategy | Overall short-vol strategy design and parameters |
| [models/sabr_model](models/sabr_model.md) | Model | SABR stochastic vol model (β=1, log-normal backbone) |
| [models/black76](models/black76.md) | Model | Black-76 option pricing (forward as underlying) |
| [pipeline/data_ingestion](pipeline/data_ingestion.md) | Pipeline Step | Bloomberg BGN data fetch and SQLite storage |
| [pipeline/sabr_calibration](pipeline/sabr_calibration.md) | Pipeline Step | Incremental SABR calibration per date × currency × tenor |
| [pipeline/valuation](pipeline/valuation.md) | Pipeline Step | Daily option pricing and Greeks computation |
| [pipeline/backtest](pipeline/backtest.md) | Pipeline Step | Walk-forward backtester — 6 strategy combinations |
| [pipeline/production](pipeline/production.md) | Pipeline Step | pipeline.py — end-to-end daily orchestrator |
| [data/fx_database](data/fx_database.md) | Data Asset | SQLite schema: fwds, vols, sabr_parameters, options |
| [data/data_csv](data/data_csv.md) | Data Asset | data.csv — daily option valuations (229k rows) |
| [risk/vol_scaling](risk/vol_scaling.md) | Risk Control | Rolling 90-day vol scaling to $1M annual target |
| [risk/lp_optimizer](risk/lp_optimizer.md) | Risk Control | Volga-constrained LP optimiser (scipy HiGHS) |
| [results/backtest_results](results/backtest_results.md) | Results | Walk-forward performance metrics — all 6 combos |

## Run order

```
get_data.py  →  fit_data.py  →  fast_backtest.py  →  main.py
```

Or via the unified orchestrator:

```
python pipeline.py
```

## Quick stats (synthetic backtest 2021–2025)

- Best combo: `premium_22d` — Sharpe 14.72, Calmar 56.46, Ann return $47.7M
- All 6 combos profitable; 22-day rebal outperforms 44-day across all objectives
- Day win rate: 88–89% (typical for delta-hedged short-vol)
