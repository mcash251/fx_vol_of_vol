---
type: Pipeline Step
title: Daily option valuation
description: fast_backtest.py prices all active options for every date using SABR-implied vol + Black-76. Computes delta, gamma, vega, volga, theta, expected return, and stress P&L. Outputs data.csv (229,620 rows).
resource: file://C:/prod/fx/fast_backtest.py
tags: [valuation, black76, sabr, greeks, pipeline, data]
timestamp: 2026-06-27T00:00:00Z
---

# Daily option valuation

## Script

`fast_backtest.py` — iterates over all (date, currency) pairs and prices each active option.

## Option universe

Options are issued every 22 business days with 4 strikes per currency per issuance date:
- 25Δ call
- 25Δ put
- 10Δ call
- 10Δ put

An option is "active" from issuance until its expiry date (approximately 6 months later).

## Computation per option-day

1. Look up SABR parameters for the option's (currency, tenor) from cache.
2. Get the forward rate via `get_forward_with_fwds()` (linear interpolation of forward points).
3. Get SOFR rate for discounting.
4. Compute SABR-implied vol at the option's strike via `sabr_volatility()`.
5. Price and compute Greeks with `FX_Option.price()` (Black-76).
6. Compute SABR volga via `FX_Option.get_volga_sabr()`.
7. Compute expected return via `FX_Option.get_expected_return()`.
8. Compute 2-sigma stress returns (up and down).
9. Compute `totalpnl = option_pnl − delta_f × ΔForward × NOTIONAL`.

## Output: `data.csv`

229,620 rows × 40 columns. Key columns:

| Column | Description |
|--------|-------------|
| `dtYMD` | Valuation date (YYYYMMDD integer) |
| `expiryYMD` | Option expiry date |
| `currency` | EURUSD / AUDUSD / GBPUSD / USDJPY / USDCAD |
| `option_type` | call / put |
| `strike` | Strike rate |
| `term` | Time to expiry in years |
| `price` | Black-76 option price ($) |
| `delta_f` | Forward delta |
| `gamma_f` | Forward gamma |
| `vega` | Vega ($/1% vol) |
| `theta_b76` | Daily theta ($) |
| `volga` | SABR volga ($/vol-of-vol unit) |
| `expected_ret` | Expected holding P&L ($) |
| `stress_up` | 2-sigma up stress P&L ($) |
| `stress_dn` | 2-sigma down stress P&L ($) |
| `totalpnl` | Delta-hedged daily P&L ($) |

## Performance

Vectorised NumPy/SciPy implementation. Processes 229k rows in under 60 seconds. Uses `create_bulk_data_cache()` from `option_utilities.py` to pre-load all SABR params and forward curves into memory.
