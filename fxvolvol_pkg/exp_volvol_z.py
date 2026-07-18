# -*- coding: utf-8 -*-
"""
exp_volvol_z.py — vol-of-vol wave 2 (2026-07-08)
=================================================
The grid ranked configs with vanna OPEN; the vanna comparison then showed the
RR overlay lifts the best config from Sharpe +0.05 to +0.40. Two follow-ups:

1. Re-rank the leading configs WITH the vanna hedge on.
2. Sweep the z-score entry filter (gap vs its trailing 1y distribution) on the
   winner — the raw gap_min filter barely binds at the 6M belly.

Output: z_sweep_results.csv, per_pair_best.csv
"""
import numpy as np
import pandas as pd

from db_loader import load_db, data_quality, build_calib
from engine import backtest_pair, perf_stats

DB = r"C:\prod\fx\fx.db"

print("Loading fx.db + quality gate ...")
db = load_db(DB)
q = data_quality(db["cube"])
pairs = sorted(db["cube"].ccy.unique())
calibs = {pr: build_calib(db, pr, quality=q, require="market") for pr in pairs}
print(f"pairs: {pairs}")


def run_port(T1, wd, gm, z, label):
    pnls = {}
    for pr in pairs:
        pnls[pr] = backtest_pair(None, T1=T1, T0="1M", wing_delta=wd, gap_min=gm,
                                 hedge_vanna=True, z_entry=z, calib=calibs[pr])
    idx = sorted(set().union(*[x.index for x in pnls.values()]))
    port = sum(r["pnl"].reindex(idx, fill_value=0) for r in pnls.values())
    s = perf_stats(port)
    in_pos = float(np.mean([r["in_pos"].mean() for r in pnls.values()]))
    row = {"label": label, "T1": T1, "wing": wd, "gap_min": gm,
           "z_entry": "None" if z is None else z,
           **{k: round(float(v), 3) for k, v in s.items()},
           "in_pos_frac": round(in_pos, 3)}
    print("  " + str(row))
    return row, pnls, port


rows = []

# ── 1. vanna-hedged re-rank of leading configs ───────────────────────────────
for (T1, wd, gm) in [("6M", 0.10, 0.2), ("6M", 0.25, 0.0), ("3M", 0.10, 0.2)]:
    r, _, _ = run_port(T1, wd, gm, None, f"vh_{T1}_{int(wd*100)}d_gap{gm}")
    rows.append(r)

# ── 2. z-entry sweep on the grid winner ──────────────────────────────────────
best = None
for z in [0.0, 0.5, 1.0]:
    r, pnls, port = run_port("6M", 0.10, 0.2, z, f"z_{z}")
    rows.append(r)
    if best is None or r["sharpe"] > best[0]["sharpe"]:
        best = (r, pnls)

res = pd.DataFrame(rows)
res.to_csv("z_sweep_results.csv", index=False)
print("\nSaved z_sweep_results.csv")
print(res.to_string(index=False))

per_pair = pd.DataFrame({pr: perf_stats(r["pnl"]) for pr, r in best[1].items()}).T.round(2)
per_pair.to_csv("per_pair_best.csv")
print(f"\nPer-pair for best ({best[0]['label']}):")
print(per_pair.to_string())
print("DONE")
