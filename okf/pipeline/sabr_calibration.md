---
type: Pipeline Step
title: SABR calibration
description: Incremental per-date SABR calibration across all currencies and tenors. Fits alpha, rho, nu (beta fixed at 1.0) via L-BFGS-B minimisation of squared vol errors across the ATM + 10Δ/25Δ strike grid.
resource: file://C:/prod/fx/fit_data.py
tags: [sabr, calibration, lbfgsb, pipeline, volatility, fx]
timestamp: 2026-06-27T00:00:00Z
---

# SABR calibration

## Script

`fit_data.py` — incremental: skips (date, currency, tenor) rows already in `sabr_parameters`.

## Key functions

### `fit_sabr_incremental()`

For each unprocessed (date, currency, tenor):
1. Load vol surface from `vols` table.
2. Convert RR/BF → individual delta vol quotes.
3. Recover strikes from delta using Newton's method via `get_strike_with_deltas()`.
4. Minimise sum of squared residuals (model vol − market vol)² across 5 points with L-BFGS-B.
5. Bounds: α ∈ (0.001, 5), ρ ∈ (−0.999, 0.999), ν ∈ (0.001, 5).

### `update_sabr_database()`

Appends calibrated parameters to `sabr_parameters` table (no overwrite, incremental).

## Vol surface conversion

| Market quote | Conversion |
|-------------|-----------|
| ATM | σ_ATM directly |
| 25Δ RR = σ_call_25 − σ_put_25 | σ_call_25 = ATM + RR25/2 + BF25 |
| 25Δ BF = (σ_call_25 + σ_put_25)/2 − ATM | σ_put_25 = ATM − RR25/2 + BF25 |
| 10Δ same pattern | same pattern with RR10, BF10 |

## Output table

```sql
CREATE TABLE sabr_parameters (
    date     TEXT,
    currency TEXT,
    tenor    TEXT,
    alpha    REAL,
    beta     REAL,    -- always 1.0
    rho      REAL,
    nu       REAL,
    PRIMARY KEY (date, currency, tenor)
);
```

## Dependencies

- `from config import *` — db_path, spots, fwd_tenors
- `from option_utilities import *` — sabr_volatility, fit_sabr, get_strike_with_deltas
