---
type: Strategy
title: Short-volatility FX options strategy
description: Systematically sells delta-hedged FX options across five G10 pairs, selecting positions via LP optimisation against a SABR volga budget, with rolling vol-scaling to a $1M annual P&L volatility target.
resource: file://C:/prod/fx/backtest.py
tags: [fx, options, short-vol, delta-hedge, sabr, g10]
timestamp: 2026-06-27T00:00:00Z
---

# Short-volatility FX options strategy

## Thesis

Implied volatility in G10 FX options consistently trades above realised volatility. Selling delta-hedged options (collecting theta and the vol premium) generates positive carry while SABR volga limits exposure to vol-of-vol tail events.

## Universe

| Parameter | Value |
|-----------|-------|
| Currencies | EURUSD, AUDUSD, GBPUSD, USDJPY, USDCAD |
| Option type | European vanilla calls and puts |
| Strikes | 10Δ call/put, 25Δ call/put |
| Tenor at entry | 4–6.6 months (term ∈ (0.33, 0.55)) |
| Notional | $1,000,000 per contract |
| Data source | Bloomberg BGN Curncy composite |

## Position construction

At each rebalance date (every 22 or 44 trading days) the LP optimiser selects short positions per currency to maximise the chosen objective subject to a per-currency SABR volga cap of $10,000. Positions are expressed as negative units (short = sold).

## Objectives tested

| Label | Objective column | Description |
|-------|-----------------|-------------|
| `theta` | `theta_b76` | Maximise daily theta collected |
| `premium` | `price` | Maximise total premium received |
| `expected_ret` | `expected_ret` | Maximise expected holding-period P&L |

## Daily P&L

```
daily_pnl = sum(position_i × totalpnl_i) − transaction_cost
totalpnl   = option_pnl − delta × ΔForward   (delta hedge included)
tx_cost    = |Δposition| × |vega| × 0.075
```

## Vol scaling

Each currency stream is independently scaled via a 90-day rolling window so its annualised P&L volatility targets $1,000,000. Scaled streams are then summed into the portfolio series.

## Key parameters

| Parameter | Value |
|-----------|-------|
| `PER_CCY_VOLGA` | $10,000 |
| `ROLLING_WINDOW` | 90 days |
| `TARGET_ANN_VOL` | $1,000,000 |
| `TX_COST` | 0.075 (× |Δpos| × |vega|) |
| `TERM_LO / TERM_HI` | 0.33 / 0.55 |

## Risks

- **Vol spike risk**: large, rapid vol moves cause gamma losses that exceed theta collected. Volga constraint limits but does not eliminate this.
- **Correlation risk**: simultaneous drawdowns across all 5 currencies during risk-off events (e.g. COVID, GFC).
- **Liquidity**: bid-offer spreads widen in stressed markets; `TX_COST` is a flat proxy.
- **Synthetic data caveat**: backtest results use GBM-simulated data; real Bloomberg data will show lower Sharpe and more pronounced drawdowns.
