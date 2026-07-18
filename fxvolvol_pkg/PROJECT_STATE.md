# FX Vol-of-Vol Strategy — Project State (handoff)

## Objective
Portfolio of FX vanilla options, short implied vol-of-vol (SABR nu) vs realized
vol-of-vol, delta/gamma/vega neutral. Backtest in Python with realistic FX vol
bid/ask costs. Rebalancing: delta daily, other greeks on threshold breach.

## Confirmed design (user-elicited)
- Sell implied vol-of-vol (short volga); vanillas only.
- Per pair: short wing strangle at belly T1 (volga source) + long ATM straddle T1
  (vega kill) + ATM straddle T0 (gamma kill) + optional risk reversal T1 (vanna
  kill — recommendation to be made from data). Weights solved exactly, scaled to
  $5k volga per vol-pt^2 per pair. Wings held to expiry-5bd; greeks re-trued on
  breach (>25% of inception strangle vega) using cheap ATM legs only.
- Signal: implied nu (belly) - realized VoV (63d ann. std of log changes of the
  belly-tenor ATM) > gap_min. Tenors/wings (25d vs 10d)/gap_min decided by grid.
- Costs: interbank package spreads (VOL_WIDTH in engine.py), wings 1.5x (25d) or
  2.0x (10d); forwards 0.5bp.

## Code (all validated)
- sabr.py       Hagan lognormal SABR (beta=1), robust multi-start calibration.
                Passes 40-case round-trip stress test.
- engine.py     Pricing, numerical greeks (delta/cashgamma/vega/volga/vanna),
                neutral portfolio construction, threshold re-truing, expiry cash
                settlement, cost attribution (c_open/c_retrue/c_unwind/c_delta),
                backtest_pair(), perf_stats().
- db_loader.py  Loads team fx.db (sabr_cube/forwards/market_vols/bbg_timeseries),
                DATA-QUALITY GATE classifying each date static/glide/market,
                build_calib() feeds cube params straight into the engine.
- market.py     CSV loader + synthetic generator (demo only; user requires real data).
- run_study.py  Grid study runner (tenors x wings x gap filter), vanna
                hedged-vs-open comparison, charts. Currently wired for CSV input;
                needs ~10 lines to switch input to db_loader (next step).

## Database status (updated 2026-07-08 — REAL DATA)
- The synthetic-cube diagnosis below is RESOLVED: fx.db was rebuilt 2026-07-07
  with real Bloomberg history (276,875 surface quotes, 2018-2026), and the
  quality gate now passes with 2,206 majority-market days per pair
  (2018-01-15..2026-06-27). Historical context: the original cube was static
  placeholders to 2025-12-03 + an interpolated glide to 2026-06-27, and 0 days
  classified as market — that blocker is gone.
- Note: SABR nu vs realized VoV of T-tenor implieds differ by a mean-reversion
  damping factor — do not compare raw.

## Study results (real data, 2026-07-08)
- run_study.py wired to fx.db (pass the .db path; CSV kept as fallback).
  db_loader.build_calib fills missing pillar ATMs from the interpolated surface
  (5 date-ccy gaps in the cube crashed the engine otherwise).
- Grid (12 configs, vanna open): ALL 1M and 3M belly configs negative (gamma-
  hedge churn dominates). Best: 6M belly / 1M hedge / 10d wings / gap>0.2,
  Sharpe +0.05 — flat.
- VANNA RECOMMENDATION (was open item): HEDGE IT. The 25d RR overlay lifts the
  best config to Sharpe +0.40, net +$85k/yr per $10M/pair, maxDD -$539k.
- Per-pair (vanna open): GBPUSD +0.43, AUDUSD +0.36, USDCAD +0.17,
  EURUSD -0.06, USDJPY -0.09.
- gap_min barely binds at 6M belly (implied nu >> realized VoV nearly always);
  z-score entry is the meaningful filter — see exp_volvol_z.py wave 2
  (vanna-hedged re-rank + z_entry sweep -> z_sweep_results.csv).

## Remaining
1. options_utilities.py (user's own pricing lib) — never received; wire engine
   to it if provided.
2. Costs use interbank package spreads (VOL_WIDTH); validate vs actual fills
   before sizing up.

## How to run
- python run_study.py C:/prod/fx/fx.db   (real data; quality gate applied)
- python run_study.py your_data.csv      (schema: date,pair,tenor,spot,fwd,atm,rr25,bf25)
- python exp_volvol_z.py                 (wave 2: vanna-hedged re-rank + z sweep)
- engine.backtest_pair(None, T1='6M', T0='1M', wing_delta=0.10, gap_min=0.2,
    hedge_vanna=True, calib=build_calib(db, pair, quality=q))
