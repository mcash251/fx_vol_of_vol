"""Loader for the team's fx.db (sabr_cube / forwards / market_vols / bbg_timeseries).

Provides:
  load_db(path)              -> dict of raw frames
  data_quality(cube)         -> per (pair, pillar) classification of each date:
                                'static' | 'glide' (interpolated mark) | 'market'
  build_calib(db, pair, ...) -> (dates, surfaces, atm_by_tenor) compatible with
                                engine.backtest_pair(calib=...), using cube params
                                directly (no re-calibration needed).

Data-quality logic: real vol marks move most days with roughly sign-random daily
changes of order 0.5-5% (log). Static placeholders never move; interpolated
glides move in tiny, highly sign-persistent steps.
"""
import sqlite3

import numpy as np
import pandas as pd

import sabr
from engine import Surface

PILLARS = ["1M", "2M", "3M", "6M"]
PILLAR_T = {"1M": 1 / 12, "2M": 2 / 12, "3M": 0.25, "6M": 0.5}


def load_db(path):
    con = sqlite3.connect(path)
    out = {
        "cube": pd.read_sql("SELECT * FROM sabr_cube", con),
        "forwards": pd.read_sql("SELECT * FROM forwards", con),
        "market_vols": pd.read_sql("SELECT * FROM market_vols", con),
        "bbg": pd.read_sql("SELECT * FROM bbg_timeseries", con),
    }
    for k in ("cube", "forwards"):
        out[k]["d"] = pd.to_datetime(out[k]["date"].astype(str))
    con.close()
    return out


def _classify(series, win=21):
    """Rolling classification of a mark series: static / glide / market."""
    dl = np.log(series).diff()
    move = dl.abs() > 1e-9
    med_abs = dl.abs().rolling(win, min_periods=win // 2).median()
    # sign persistence of nonzero moves
    sgn = np.sign(dl).replace(0, np.nan)
    persist = (sgn == sgn.shift()).rolling(win, min_periods=win // 2).mean()
    frac_moving = move.rolling(win, min_periods=win // 2).mean()
    cls = pd.Series("static", index=series.index)
    is_glide = (frac_moving > 0.5) & ((med_abs < 0.004) | (persist > 0.85))
    is_mkt = (frac_moving > 0.5) & (med_abs >= 0.004) & (persist <= 0.85)
    cls[is_glide] = "glide"
    cls[is_mkt] = "market"
    return cls


def data_quality(cube):
    """DataFrame: date x (pair, pillar) -> classification, plus summary print."""
    rows = {}
    for (pair, pil), g in cube.groupby(["ccy", "pillar"]):
        if pil not in PILLARS:
            continue
        g = g.sort_values("d").set_index("d")
        rows[(pair, pil)] = _classify(g["sigma_atm"])
    q = pd.DataFrame(rows)
    return q


def quality_summary(q):
    counts = q.apply(pd.Series.value_counts).T.fillna(0).astype(int)
    frac_market_by_day = (q == "market").mean(axis=1)
    market_days = frac_market_by_day[frac_market_by_day > 0.5]
    window = (market_days.index.min(), market_days.index.max()) if len(market_days) else (None, None)
    return counts, len(market_days), window


def build_calib(db, pair, start=None, end=None, quality=None, require="market"):
    """Build engine-compatible calib tuple straight from the cube (params given).

    quality: optional data_quality frame; if provided, only dates where the
    majority of this pair's pillars are classified `require` are included.
    """
    cube = db["cube"]
    fwd = db["forwards"]
    g = cube[(cube.ccy == pair) & (cube.pillar.isin(PILLARS))].copy()
    if start:
        g = g[g.d >= start]
    if end:
        g = g[g.d <= end]
    if quality is not None:
        cols = [(pair, p) for p in PILLARS if (pair, p) in quality.columns]
        ok_days = quality[cols].eq(require).mean(axis=1) > 0.5
        g = g[g.d.isin(ok_days[ok_days].index)]

    fw = fwd[fwd.ccy == pair].sort_values(["d", "T"])
    fw_by_day = {d: (gg["T"].values, gg["fwd"].values) for d, gg in fw.groupby("d")}

    dates, surfs, atm = [], {}, {}
    for d, gg in g.sort_values(["d", "T"]).groupby("d"):
        gg = gg.drop_duplicates("pillar")
        if len(gg) < 3:
            continue
        Ts = gg["T"].values
        params = gg[["alpha", "rho", "nu"]].values
        if d in fw_by_day:
            fT, fv = fw_by_day[d]
            F = float(np.interp(1 / 12, fT, fv))
        else:
            F = np.nan
        if not np.isfinite(F):
            continue
        surfs[d] = Surface(F, Ts, params)
        atm[d] = {p: float(v) for p, v in zip(gg["pillar"], gg["sigma_atm"])}
        # fill any missing pillar ATM from the interpolated surface so the
        # engine's atm1m[d][T1] lookup never KeyErrors (5 date-ccy gaps in cube)
        for p in PILLARS:
            if p not in atm[d]:
                a, r, n = surfs[d].p(PILLAR_T[p])
                atm[d][p] = float(sabr.atm_vol(PILLAR_T[p], a, r, n))
        dates.append(d)
    return np.array(dates), surfs, atm
