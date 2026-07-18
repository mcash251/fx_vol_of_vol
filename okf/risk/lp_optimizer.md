---
type: Risk Control
title: Volga-constrained LP portfolio optimiser
description: scipy linprog (HiGHS backend) selects short option positions per currency to maximise a chosen objective (theta / premium / expected return) subject to a per-currency SABR volga cap of $10,000. Falls back to greedy rank-and-fill on solver failure.
resource: file://C:/prod/fx/src/strategy.py
tags: [lp, optimisation, volga, portfolio, risk, scipy, highs]
timestamp: 2026-06-27T00:00:00Z
---

# Volga-constrained LP portfolio optimiser

## File

`src/strategy.py` — `optimize(entry, objective, per_ccy_volga_max)`

## Problem formulation

Decision variables: x_i ≥ 0 = units sold of option i (actual position = −x_i)

```
Minimise:   c^T x                     (c = −|obj_val| for theta/premium,
                                        c = obj_val for expected_ret)
Subject to: Σ volga_i × x_i ≤ V_max  (volga budget constraint)
            0 ≤ x_i ≤ cap_i           (per-option capacity)

where:
    V_max  = 10,000  (PER_CCY_VOLGA)
    cap_i  = min(V_max / (2 × volga_i), 50)
```

## Why volga?

Volga (sensitivity of option price to vol-of-vol ν) measures exposure to sudden, large moves in implied volatility. Capping total SABR volga per currency limits the portfolio's vulnerability to vol spikes, which are the primary tail risk for short-vol strategies.

## Objective mapping

| `objective` arg | Column used | Direction |
|----------------|-------------|-----------|
| `"theta"` | `theta_b76` | maximise |
| `"premium"` | `price` | maximise |
| `"expected_ret"` | `expected_ret` | maximise (most-negative = best for seller) |

## Column fallback

`_pick_col()` iterates through candidate column names in order: `["theta_b76", "theta"]` for theta, `["price"]` for premium. Returns the first name found in the DataFrame.

## Greedy fallback

If scipy linprog fails or is unavailable:
1. Sort options by c_i ascending (most attractive first).
2. Greedily assign max capacity until volga budget exhausted.

## Return value

```python
positions = {option_id: -quantity, ...}   # negative = short
meta      = {"status": "lp_success", "n_positions": N,
             "volga_used": float, "obj_value": float}
```

## Input requirements

- Minimum 2 options in `entry` DataFrame.
- Columns required: `option_id`, `volga`, and the objective column.
- Filters out options with `volga ≤ 1.0` unless fewer than 2 remain after filtering.
