---
type: Data Asset
title: data.csv — daily option valuations
description: 229,620-row flat file produced by fast_backtest.py. One row per (date, option) pair covering all active options across 5 currencies. Contains full Greek and P&L columns. Primary input to the backtester.
resource: file://C:/prod/fx/data.csv
tags: [data, options, greeks, pnl, csv, valuation]
timestamp: 2026-06-27T00:00:00Z
---

# data.csv — daily option valuations

## Location

`C:\prod\fx\data.csv`  
Produced by `fast_backtest.py`, consumed by `backtest.py` via `main.py`.

## Schema

| Column | Type | Description |
|--------|------|-------------|
| `dtYMD` | int | Valuation date (YYYYMMDD) |
| `expiryYMD` | int | Option expiry (YYYYMMDD) |
| `currency` | str | EURUSD / AUDUSD / GBPUSD / USDJPY / USDCAD |
| `option_type` | str | call / put |
| `strike` | float | Strike rate |
| `term` | float | Time to expiry (years) |
| `forward` | float | Forward rate at valuation date |
| `vol` | float | SABR-implied vol (decimal) |
| `sofr_rate` | float | SOFR discount rate (decimal) |
| `price` | float | Black-76 price ($) |
| `delta_f` | float | Forward delta |
| `gamma_f` | float | Forward gamma ($/rate²) |
| `vega` | float | Vega ($/1% vol move) |
| `theta_b76` | float | Daily theta ($/day) |
| `volga` | float | SABR volga ($/vol-of-vol unit) |
| `expected_ret` | float | Expected holding-period P&L ($) |
| `stress_up` | float | 2σ upward stress P&L ($) |
| `stress_dn` | float | 2σ downward stress P&L ($) |
| `totalpnl` | float | Delta-hedged daily P&L ($) |
| `option_id` | str | `{ccy}_{expiryYMD}_{strike}_{type}` |

## Coverage

- Date range: 2018-01-03 → 2025-12-02 (2,065 unique dates)
- Options issued every 22 business days, 4 strikes per currency per issuance
- Active window: approximately 130 business days per option
- Rows: 229,620

## Partitioning for backtest

The backtester filters by `currency` and `term` (time to expiry). Entry filter: `term ∈ (0.33, 0.55)` selects options with approximately 4–6.6 months remaining.
