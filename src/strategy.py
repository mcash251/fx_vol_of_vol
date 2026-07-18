# -*- coding: utf-8 -*-
"""
src/strategy.py — LP portfolio optimizer for the FX Options SABR Strategy
==========================================================================

optimize(entry, objective, per_ccy_volga_max)
---------------------------------------------
Selects short (sold) option positions for a single currency to:
  - Maximize the chosen objective (theta collected, premium received, expected return)
  - Subject to: total SABR volga exposure ≤ per_ccy_volga_max

The LP is solved with scipy linprog (HiGHS backend).
Falls back to a greedy rank-and-fill approach if the LP fails.

Position convention
-------------------
  pos > 0  → long  (bought the option)
  pos < 0  → short (sold the option)   ← this strategy is short-vol

The returned dict maps option_id → signed position size (float).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── column name aliases ────────────────────────────────────────────────────
_OBJ_COL = {
    "theta":        ["theta_b76", "theta"],
    "premium":      ["price"],
    "expected_ret": ["expected_ret"],
}

_MAX_UNITS_PER_OPTION = 50.0   # hard cap to avoid concentration


def _pick_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def optimize(
    entry: pd.DataFrame,
    objective: str,
    per_ccy_volga_max: float,
) -> tuple[dict[str, float], dict]:
    """
    Run the short-vol LP optimisation for one currency on one rebalance day.

    Parameters
    ----------
    entry            : DataFrame filtered to eligible options (term in range, one CCY)
    objective        : "theta" | "premium" | "expected_ret"
    per_ccy_volga_max: max $ SABR volga to carry short (e.g. 10 000)

    Returns
    -------
    positions : {option_id: signed_position}   (negative = short)
    meta      : diagnostic dict
    """
    if entry.empty or len(entry) < 2:
        return {}, {"status": "insufficient_options", "n": len(entry)}

    # ── resolve objective column ───────────────────────────────────────────
    obj_col = _pick_col(entry, _OBJ_COL.get(objective, [objective]))
    if obj_col is None:
        return {}, {"status": f"objective_col_not_found: {objective}"}

    # ── ensure option_id column ────────────────────────────────────────────
    if "option_id" not in entry.columns:
        entry = entry.copy()
        entry["option_id"] = (
            entry["currency"].astype(str) + "_"
            + entry.get("expiryYMD", pd.Series(["0"] * len(entry))).astype(str) + "_"
            + entry["strike"].astype(str) + "_"
            + entry.get("option_type", pd.Series(["x"] * len(entry))).astype(str)
        )

    ids      = entry["option_id"].values
    obj_vals = entry[obj_col].fillna(0.0).values.astype(float)
    volga    = np.abs(entry["volga"].fillna(0.0).values.astype(float))

    # Guard: skip options with negligible volga (avoids degenerate LP)
    mask = volga > 1.0
    if mask.sum() < 2:
        mask = np.ones(len(ids), dtype=bool)

    ids      = ids[mask]
    obj_vals = obj_vals[mask]
    volga    = volga[mask]
    n        = len(ids)

    # ── objective vector for short positions ───────────────────────────────
    # Decision variables x_i ≥ 0 = units sold (actual position = -x_i).
    #
    # theta / premium:  maximise sum(x_i * |obj_val|)  → minimise -|obj_val|
    # expected_ret:     seller gains when holder loses  → minimise obj_val
    #                   (if holder's expected_ret > 0, seller loses; pick options
    #                    with most negative expected_ret from holder's perspective)
    if objective in ("theta", "premium"):
        c = -np.abs(obj_vals)
    else:                          # expected_ret
        c = obj_vals               # minimise = pick most-negative expected return for holder

    # ── per-option capacity: cap so no single option exceeds half the budget ─
    max_cap = per_ccy_volga_max / (2.0 * np.maximum(volga, 1e-6))
    max_cap = np.minimum(max_cap, _MAX_UNITS_PER_OPTION)

    # ── try scipy linprog (HiGHS) ──────────────────────────────────────────
    positions: dict[str, float] = {}
    meta: dict = {}

    try:
        from scipy.optimize import linprog

        A_ub = volga.reshape(1, -1)
        b_ub = np.array([float(per_ccy_volga_max)])
        bounds = [(0.0, float(m)) for m in max_cap]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

        if res.success and res.x is not None:
            for i, oid in enumerate(ids):
                qty = float(res.x[i])
                if qty > 1e-3:
                    positions[oid] = -qty          # short = negative
            meta = {
                "status":       "lp_success",
                "n_positions":  len(positions),
                "volga_used":   float(np.dot(volga, np.maximum(res.x, 0))),
                "obj_value":    float(-res.fun),
            }
            return positions, meta

        meta["lp_message"] = getattr(res, "message", "unknown")

    except Exception as e:
        meta["lp_error"] = str(e)

    # ── greedy fallback ────────────────────────────────────────────────────
    order          = np.argsort(c)      # most attractive options first
    remaining      = float(per_ccy_volga_max)
    positions      = {}

    for i in order:
        if remaining <= 0:
            break
        v = volga[i]
        if v <= 0:
            continue
        qty = min(remaining / v, float(max_cap[i]))
        if qty >= 0.01:
            positions[ids[i]] = -qty
            remaining -= qty * v

    meta.update({
        "status":      "greedy_fallback",
        "n_positions": len(positions),
        "volga_used":  float(per_ccy_volga_max - remaining),
    })
    return positions, meta
