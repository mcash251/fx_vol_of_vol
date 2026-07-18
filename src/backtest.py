from __future__ import annotations
# -*- coding: utf-8 -*-
"""
Created on Sat Jun 27 17:18:35 2026 @author: mc922

src/backtest.py — walk-forward backtester for the 6M FX options strategy.

 

Strategy logic

--------------

â€¢ Universe    : 6M options only â€” selected by term âˆˆ (TERM_LO, TERM_HI) at entry

â€¢ At rebalance: LP-optimise per currency â†’ positions are locked in by option_id

â€¢ Each day     : portfolio P&L = Î£ pos_i Ã— totalpnl_i

                 (totalpnl already includes daily delta hedge:

                  totalpnl = option_pnl âˆ’ delta Ã— Î”forward)

â€¢ After rebal  : positions carry forward by option_id; no term re-filter

â€¢ Vol-scaling  : per-currency rolling 90-day window â†’ TARGET_ANN_VOL = $1M

 

Tests all 6 combinations:

    objectives Ã— rebal_periods  =  3 Ã— 2  =  6 runs

"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.strategy import optimize

 

# â”€â”€ Universe / filter â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

CURRENCIES     = ["AUDUSD", "EURUSD", "GBPUSD", "USDCAD", "USDJPY"]

TERM_LO        = 0.33    # minimum term at rebalance entry  (â‰ˆ 4.0M)

TERM_HI        = 0.55    # maximum term at rebalance entry  (â‰ˆ 6.6M)

 

# â”€â”€ Combo grid â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

OBJECTIVES     = ["theta", "premium", "expected_ret"]

REBAL_PERIODS  = [22, 44]          # trading days â‰ˆ 1M and 2M

 

# â”€â”€ Portfolio parameters â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

PER_CCY_VOLGA  = 10_000            # per-currency target â†’ total = 5 Ã— 10k = 50k

ROLLING_WINDOW = 90                # days for per-currency vol-scaling

TARGET_ANN_VOL = 1_000_000         # target annual vol in dollars

ANN            = 252

TX_COST        = 0.075             # transaction cost per |Î”pos| Ã— |vega|

 

 

# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

 

def _prep(df_raw: pd.DataFrame) -> pd.DataFrame:

    """Add Date and option_id columns if missing."""

    df = df_raw.copy()

    if "Date" not in df.columns:

        df["Date"] = pd.to_datetime(df["dtYMD"].astype(str), format="%Y%m%d")

    if "option_id" not in df.columns:

        df["option_id"] = (

            df["currency"].astype(str) + "_"

            + df["expiryYMD"].astype(str) + "_"

            + df["strike"].astype(str) + "_"

            + df["option_type"].astype(str)

        )

    return df

 

 

def _tx_cost(new_pos: dict, cur_pos: dict, day_data: pd.DataFrame) -> float:

    vega_map = day_data.set_index("option_id")["vega"].to_dict()

    all_ids  = set(new_pos) | set(cur_pos)

    cost = sum(

        abs(new_pos.get(oid, 0.0) - cur_pos.get(oid, 0.0))

        * abs(vega_map.get(oid, 0.0))

        * TX_COST

        for oid in all_ids

    )

    return cost

 

 

def _metrics(pnl: pd.Series, label: str = "") -> dict:

    p = pnl.dropna()

    p = p[p != 0]

    if len(p) < 2:

        return {"label": label}

    ann_ret = float(p.mean() * ANN)

    ann_vol = float(p.std(ddof=1) * np.sqrt(ANN))

    sharpe  = ann_ret / ann_vol if ann_vol > 0 else 0.0

    cum     = p.cumsum()

    mdd     = float((cum - cum.cummax()).min())

    calmar  = ann_ret / abs(mdd) if mdd < 0 else 0.0

    monthly = p.resample("ME").sum()

    down    = monthly[monthly < 0]

    sortino_vol = float(down.std(ddof=1) * np.sqrt(12)) if len(down) > 1 else 0.0

    sortino = (float(monthly.mean() * 12)) / sortino_vol if sortino_vol > 0 else 0.0

    return {

        "label":        label,

        "start_date":   str(p.index[0].date()),

        "end_date":     str(p.index[-1].date()),

        "n_days":       len(p),

        "sharpe":       round(sharpe,  4),

        "calmar":       round(calmar,  4),

        "sortino":      round(sortino, 4),

        "ann_return_$": round(ann_ret, 2),

        "ann_vol_$":    round(ann_vol, 2),

        "max_dd_$":     round(mdd,     2),

        "total_pnl_$":  round(float(p.sum()), 2),

        "win_rate":     round(float((p > 0).mean()), 4),

    }

 

 

# â”€â”€ Per-currency single-combo backtest â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

 

def _run_ccy(

    ccy_df:     pd.DataFrame,

    objective:  str,

    rebal_days: int,

    volga_max:  float,

) -> pd.Series:

    """

    Walk-forward backtest for one currency.

    Returns an unscaled daily P&L Series indexed by Date.

    """

    dates = sorted(ccy_df["Date"].unique())

    if not dates:

        return pd.Series(dtype=float)

 

    cur_pos:   dict[str, float] = {}

    days_left: int = 0          # triggers rebalance on day 1

    pnl_recs:  list[dict] = []

 

    for date in dates:

        all_day = ccy_df[ccy_df["Date"] == date]

        tc      = 0.0

 

        # â”€â”€ Rebalance â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

        if days_left <= 0:

            entry = all_day[

                (all_day["term"] > TERM_LO) & (all_day["term"] <= TERM_HI)

            ]

            if len(entry) >= 4:

                new_pos, _ = optimize(

                    entry,

                    objective=objective,

                    per_ccy_volga_max=volga_max,

                )

                if new_pos:

                    tc        = _tx_cost(new_pos, cur_pos, all_day)

                    cur_pos   = new_pos

                    days_left = rebal_days

 

        # â”€â”€ Daily P&L  (totalpnl already includes delta hedge) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

        if cur_pos:

            oid_pnl = all_day.set_index("option_id")["totalpnl"]

            day_pnl = sum(

                pos * float(oid_pnl.get(oid, 0.0))

                for oid, pos in cur_pos.items()

            )

        else:

            day_pnl = 0.0

 

        pnl_recs.append({"Date": date, "pnl": day_pnl - tc})

        days_left -= 1

 

    return pd.DataFrame(pnl_recs).set_index("Date")["pnl"]

 

 

def run_single(

    df_raw:     pd.DataFrame,

    objective:  str,

    rebal_days: int,

    volga_max:  float = PER_CCY_VOLGA,

) -> pd.Series:

    """

    Walk-forward backtest across all 5 currencies for one (objective, rebal) combo.

 

    Each currency is scaled independently to TARGET_ANN_VOL via a 90-day rolling

    window, then summed into a combined portfolio series.

 

    Returns daily portfolio P&L Series.

    """

    df = _prep(df_raw)

    ccy_pnls: dict[str, pd.Series] = {}

 

    for ccy in CURRENCIES:

        ccy_df   = df[df["currency"] == ccy]

        unit_ser = _run_ccy(ccy_df, objective, rebal_days, volga_max)

        if unit_ser.empty:

            continue

 

        # Rolling vol-scaling

        scales = np.zeros(len(unit_ser))

        for i in range(ROLLING_WINDOW, len(unit_ser)):

            w = unit_ser.iloc[i - ROLLING_WINDOW:i].std()

            if w > 0:

                scales[i] = TARGET_ANN_VOL / (w * np.sqrt(ANN))

 

        scale_ser    = pd.Series(scales, index=unit_ser.index)

        ccy_pnls[ccy] = unit_ser * scale_ser

 

    if not ccy_pnls:

        return pd.Series(dtype=float)

 

    combined = pd.DataFrame(ccy_pnls).fillna(0).sum(axis=1)

    return combined

 

 

def run_all(

    df_raw:    pd.DataFrame,

    volga_max: float = PER_CCY_VOLGA,

    log=None,

) -> dict[str, pd.Series]:

    """

    Run all 6 (objective Ã— rebal_period) combinations.

 

    Returns

    -------

    results : {combo_name: daily_pnl_series}

              combo_name format: '{objective}_{rebal_days}d'

    """

    results: dict[str, pd.Series] = {}

    for obj in OBJECTIVES:

        for rebal in REBAL_PERIODS:

            name = f"{obj}_{rebal}d"

            if log:

                log.info("  Running combo: %s", name)

            else:

                print(f"  Running {name}...")

            results[name] = run_single(df_raw, obj, rebal, volga_max)

    return results

 

 

def summarise(results: dict[str, pd.Series], warmup_date: str = "2019-01-01") -> pd.DataFrame:

    """

    Compute performance metrics for each combo (post-warmup only).

    Returns a DataFrame with one row per combo, sorted by Sharpe desc.

    """

    rows = []

    for name, pnl in results.items():

        active = pnl[pnl.index >= warmup_date] if warmup_date else pnl

        m = _metrics(active[active != 0], label=name)

        rows.append(m)

    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)

    return df