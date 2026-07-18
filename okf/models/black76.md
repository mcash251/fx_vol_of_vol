---
type: Model
title: Black-76 option pricing model
description: European FX option pricing using Black-76 (forward as underlying). Notional $1,000,000 per contract. Greeks include forward delta, gamma, vega, and daily theta.
resource: file://C:/prod/fx/fxoption.py
tags: [black76, options, pricing, greeks, fx, model]
timestamp: 2026-06-27T00:00:00Z
---

# Black-76 option pricing model

## Pricing formula

Black-76 treats the forward rate F as the underlying. For a European call/put with strike K, time to expiry T, discount factor df = e^(−rT):

```
d1 = [ln(F/K) + 0.5·σ²·T] / (σ·√T)
d2 = d1 − σ·√T

Call price = df · [F·N(d1) − K·N(d2)] · NOTIONAL
Put  price = df · [K·N(−d2) − F·N(−d1)] · NOTIONAL
```

NOTIONAL = $1,000,000 per contract.

## Greeks

| Greek | Formula | Unit |
|-------|---------|------|
| Forward delta δ_F | ±df·N(±d1) | dimensionless |
| Gamma Γ_F | df·N'(d1) / (F·σ·√T) · NOTIONAL | $/rate² |
| Vega | F·df·N'(d1)·√T·NOTIONAL·0.01 | $/1% vol move |
| Theta θ_B76 | −F·N'(d1)·σ/(2√T)·df − r·K·N(±d2)·df (×NOTIONAL/365) | $/day |

## Implementation

`FX_Option` class in `fxoption.py`:

```python
opt = FX_Option(forward=1.0850, strike=1.1000, time_to_expiry=0.5,
                volatility=0.08, domestic_rate=0.04, option_type='call')
result = opt.price()
# returns: {'price', 'delta_f', 'gamma_f', 'vega', 'theta_b76'}
```

- Rate auto-detection: values > 1.0 treated as percent (e.g. 4.0 → 0.04).
- Results cached in `opt._cache` after first call.

## Delta hedging

The portfolio P&L already reflects a daily delta hedge:

```
totalpnl = option_pnl_overnight − delta_f × ΔForward × NOTIONAL
```

This is pre-computed per option row in `fast_backtest.py` and stored in `data.csv`.

## Stress scenarios

`FX_Option` provides two stress methods:

```python
opt.get_stress_return_up(n_sigma=2.0)    # forward +2σ
opt.get_stress_return_down(n_sigma=2.0)  # forward -2σ
```

where the move is exp(±n_sigma × σ × √T) − 1.
