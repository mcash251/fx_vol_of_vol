---
type: Risk Control
title: Rolling volatility scaling
description: Per-currency rolling 90-day P&L volatility normalisation targeting $1,000,000 annual P&L standard deviation. Applied after the walk-forward loop, before portfolio aggregation. Prevents any one currency from dominating risk.
resource: file://C:/prod/fx/backtest.py
tags: [risk, vol-scaling, position-sizing, portfolio, fx]
timestamp: 2026-06-27T00:00:00Z
---

# Rolling volatility scaling

## Purpose

Short-vol strategies have very different P&L volatility regimes across currencies and through time. Without scaling, high-vol periods or high-vol currencies dominate the portfolio P&L in ways that make the Sharpe unstable and concentration risk large.

## Mechanism

For each currency P&L series after the walk-forward loop:

```python
scales = np.zeros(len(series))
for i in range(90, len(series)):
    window_std = series[i-90:i].std()           # daily std over trailing 90 days
    if window_std > 0:
        scales[i] = 1_000_000 / (window_std * sqrt(252))

scaled = series * scales
```

The scale factor converts the raw series so its annualised standard deviation (= daily std × √252) equals $1,000,000.

## Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `ROLLING_WINDOW` | 90 days | Trailing lookback |
| `TARGET_ANN_VOL` | $1,000,000 | Annual P&L vol target per currency |
| `ANN` | 252 | Trading days per year |

## Warmup period

The first 90 trading days of each currency series have `scale = 0` (no positions sized). The `summarise()` function applies an additional user-specified warmup date (default `2019-01-01`) to exclude data before the SABR and vol-scaling estimators have stabilised.

## Portfolio aggregation

After per-currency scaling, the 5 streams are summed:

```python
portfolio = DataFrame(ccy_pnls).fillna(0).sum(axis=1)
```

The portfolio's total annual P&L vol target is therefore approximately 5 × $1M = $5M (assuming low cross-currency correlation, which is approximate — during risk-off events correlations spike).
