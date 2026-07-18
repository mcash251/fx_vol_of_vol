---
type: Model
title: SABR stochastic volatility model
description: Stochastic Alpha Beta Rho model calibrated per currency × tenor × date to the FX vol surface (ATM, 10Δ/25Δ risk reversals and butterflies). Beta fixed at 1.0 for log-normal backbone standard in FX markets.
resource: file://C:/prod/fx/utilities.py
tags: [sabr, volatility, calibration, fx, options, model]
timestamp: 2026-06-27T00:00:00Z
---

# SABR stochastic volatility model

## Formula

The SABR model (Hagan et al. 2002) gives implied Black vol σ_B for a forward F at strike K and time T:

```
σ_B(F,K) = α / [FK]^((1-β)/2) · z/χ(z) · [1 + ((1-β)²/24·α²/(FK)^(1-β) + ρβνα/4·(FK)^((1-β)/2) + (2-3ρ²)/24·ν²)·T]

where:
  z    = ν/α · (FK)^((1-β)/2) · ln(F/K)
  χ(z) = ln{[√(1-2ρz+z²) + z - ρ] / (1-ρ)}
```

**ATM approximation** (F ≈ K):

```
σ_ATM = α/F^(1-β) · [1 + ((1-β)²/24·α²/F^(2-2β) + ρβνα/4/F^(1-β) + (2-3ρ²)/24·ν²)·T]
```

## Parameters

| Parameter | Symbol | Range | Fixed? |
|-----------|--------|-------|--------|
| Initial vol | α (alpha) | > 0 | No — calibrated |
| CEV exponent | β (beta) | [0,1] | **Yes — fixed at 1.0** |
| Vol-spot correlation | ρ (rho) | (-1,1) | No — calibrated |
| Vol of vol | ν (nu) | > 0 | No — calibrated |

β=1 (log-normal backbone) is the FX market convention: forward prices are log-normally distributed under the risk-neutral measure.

## Calibration

Implemented in `fit_data.py` via `fit_sabr()` in `utilities.py`:

1. For each (date, currency, tenor) triplet, extract the vol surface from `vols` table: ATM, 25Δ RR, 25Δ BF, 10Δ RR, 10Δ BF.
2. Convert RR/BF quotes to 25Δ call, 25Δ put, 10Δ call, 10Δ put vols.
3. Recover the corresponding strikes using delta-matching (Newton's method).
4. Minimise squared vol error across the 5 strike/vol pairs using L-BFGS-B with bounds: α ∈ (0.001, 5), ρ ∈ (-0.999, 0.999), ν ∈ (0.001, 5).
5. Store (alpha, beta, rho, nu) in `sabr_parameters` table.

## Outputs stored

```sql
sabr_parameters(date TEXT, currency TEXT, tenor TEXT,
                alpha REAL, beta REAL, rho REAL, nu REAL)
```

## Volga

SABR volga (sensitivity to ν) is computed via central finite difference for each option, used as the LP constraint:

```python
volga = (price(nu+h) - price(nu-h)) / (2*h)   # h = 0.10
```

See `FX_Option.get_volga_sabr()` in `fxoption.py`.

## Interpolation

For option tenors not exactly matching calibrated tenors, `interpolate_sabr_params()` linearly interpolates (α, ρ, ν) in time between the two nearest calibrated tenors.
