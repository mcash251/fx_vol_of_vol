---
type: Pipeline Step
title: Walk-forward backtester
description: backtest.py runs all 6 (objective × rebalance period) strategy combinations in a walk-forward simulation. Per-currency LP optimisation at each rebalance, rolling vol-scaling, transaction costs. Outputs per-combo daily P&L CSVs.
resource: file://C:/prod/fx/backtest.py
tags: [backtest, walk-forward, lp, portfolio, fx, options, pipeline]
timestamp: 2026-06-27T00:00:00Z
---

# Walk-forward backtester

## Script

`backtest.py` — core engine. Entry point: `main.py`.

## Combo grid

```
OBJECTIVES    = ["theta", "premium", "expected_ret"]
REBAL_PERIODS = [22, 44]   # trading days ≈ 1M and 2M
# → 6 combinations total
```

## Walk-forward logic (per currency)

```
for each date in sorted(dates):
    if days_left <= 0:
        entry = options with term ∈ (0.33, 0.55)
        if len(entry) >= 4:
            new_pos = LP_optimise(entry, objective, volga_max=10_000)
            tx_cost = Σ |Δpos| × |vega| × 0.075
            cur_pos = new_pos
            days_left = rebal_period

    daily_pnl = Σ pos_i × totalpnl_i − tx_cost
    days_left -= 1
```

## Vol scaling

After computing the raw per-currency P&L series:

```python
for i in range(90, len(series)):
    window_std = series[i-90:i].std()
    scale[i]   = 1_000_000 / (window_std × sqrt(252))
scaled_series = series × scale
```

The 5 scaled currency streams are then summed into the portfolio series.

## Output files

- `backtests/fx_{combo}_daily_pnl.csv` — per-combo daily P&L
- `backtest_results.csv` — summary metrics table

## Key functions

| Function | Description |
|----------|-------------|
| `_prep(df)` | Add Date and option_id columns |
| `_tx_cost(new_pos, cur_pos, day)` | Compute transaction cost |
| `_metrics(pnl, label)` | Sharpe, Calmar, Sortino, win rate, max DD |
| `_run_ccy(ccy_df, obj, rebal, vmax)` | Single-currency walk-forward loop |
| `run_single(df, obj, rebal, vmax)` | All currencies + vol scaling → portfolio series |
| `run_all(df, vmax)` | All 6 combos → dict of series |
| `summarise(results, warmup_date)` | Post-warmup metrics DataFrame |

## Dependencies

- `data.csv` — output of `fast_backtest.py`
- `src/strategy.py` — `optimize()` LP function
