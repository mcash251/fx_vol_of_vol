# -*- coding: utf-8 -*-
"""
sofr_lookup.py — USD rate curve lookup from sofr_rates.db
==========================================================
Single source for the domestic (USD) rate used across the pipeline,
replacing the hardcoded 4%.

    from sofr_lookup import get_sofr_curve
    curve = get_sofr_curve()
    r = curve.rate(20240102, 0.5)   # rate for date 2024-01-02, term 0.5y

Lookup: linear interpolation in term, nearest available date (prior
preferred). Falls back to DEFAULT_RATE if the DB is missing or empty.

NOTE: sofr_rates.db shipped with flat 0.04 placeholder rates. Run
backfill_sofr.py (needs Bloomberg Terminal) to load the real curve.
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_right

import numpy as np
import pandas as pd

DEFAULT_RATE = 0.04

try:
    from config import sofr_db_path
except ImportError:
    sofr_db_path = r"C:\prod\fx\sofr_rates.db"


class SofrCurve:
    def __init__(self, db_path: str = sofr_db_path):
        self._dates: list[int] = []
        self._curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        try:
            conn = sqlite3.connect(db_path)
            df = pd.read_sql_query("SELECT date, term, rate FROM sofr_rates", conn)
            conn.close()
        except Exception:
            return
        if df.empty:
            return
        # date stored as TEXT 'YYYY-MM-DD' → int YYYYMMDD
        df["dtYMD"] = (
            pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y%m%d").astype(float)
        )
        df = df.dropna(subset=["dtYMD", "term", "rate"])
        df["dtYMD"] = df["dtYMD"].astype(int)
        for dt, g in df.groupby("dtYMD"):
            g = g.sort_values("term")
            self._curves[int(dt)] = (g["term"].values.astype(float),
                                     g["rate"].values.astype(float))
        self._dates = sorted(self._curves)

    def rate(self, dtYMD: int, T: float) -> float:
        """USD rate for date dtYMD (int YYYYMMDD) at term T (years)."""
        if not self._dates:
            return DEFAULT_RATE
        dtYMD = int(dtYMD)
        # nearest date at or before dtYMD; else the earliest available
        i = bisect_right(self._dates, dtYMD) - 1
        key = self._dates[max(i, 0)]
        terms, rates = self._curves[key]
        return float(np.interp(T, terms, rates))


_CURVE: SofrCurve | None = None


def get_sofr_curve() -> SofrCurve:
    """Cached module-level curve (loads sofr_rates.db once per process)."""
    global _CURVE
    if _CURVE is None:
        _CURVE = SofrCurve()
    return _CURVE
