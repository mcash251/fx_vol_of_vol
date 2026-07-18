"""Full study: short SABR-nu vs realized vol-of-vol across FX pairs.

Usage:
    python run_study.py                       # synthetic demo data
    python run_study.py your_database.csv     # CSV (see market.load_database)
    python run_study.py C:/prod/fx/fx.db      # team fx.db (sabr_cube params used
                                              # directly; data-quality gate applied)
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from multiprocessing import Pool

from engine import backtest_pair, calibrate_pair, perf_stats
from market import generate_synthetic, load_database

warnings.filterwarnings("ignore")

GRID = [(T1, T0, wd, gm)
        for (T1, T0) in [("1M", "1W"), ("3M", "1M"), ("6M", "1M")]
        for wd in (0.25, 0.10)
        for gm in (0.0, 0.20)]


def _calib_one(args):
    pair, df_pair = args
    fn = f"calib_{pair}.pkl"
    if os.path.exists(fn):
        return pair, pickle.load(open(fn, "rb"))
    c = calibrate_pair(df_pair)
    pickle.dump(c, open(fn, "wb"))
    return pair, c


def main():
    df, data_label = None, "SYNTHETIC DEMO DATA"
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".db"):
        # fx.db path: use cube SABR params directly, gated on data quality
        from db_loader import load_db, data_quality, quality_summary, build_calib
        db = load_db(sys.argv[1])
        q = data_quality(db["cube"])
        counts, n_market_days, window = quality_summary(q)
        print("Data-quality classification (days per class, by pair/pillar):")
        print(counts.to_string())
        print(f"Majority-market days: {n_market_days}  window: {window[0]} -> {window[1]}")
        if n_market_days < 60:
            print("FATAL: <60 market-quality days — an honest backtest cannot run.")
            sys.exit(1)
        pairs = sorted(db["cube"].ccy.unique())
        calibs = {pr: build_calib(db, pr, quality=q, require="market") for pr in pairs}
        for pr in pairs:
            print(f"  {pr}: {len(calibs[pr][0])} market-quality days in calib")
        data_label = f"fx.db REAL DATA ({window[0]:%Y-%m-%d} -> {window[1]:%Y-%m-%d})"
    else:
        if len(sys.argv) > 1:
            df = load_database(sys.argv[1])
            print(f"Loaded user database: {sys.argv[1]}")
            data_label = sys.argv[1]
        elif os.path.exists("synthetic_surfaces.csv"):
            df = pd.read_csv("synthetic_surfaces.csv", parse_dates=["date"])
        else:
            df, _ = generate_synthetic(n_years=8, seed=7)
            df.to_csv("synthetic_surfaces.csv", index=False)
        if df is not None and data_label == "SYNTHETIC DEMO DATA":
            print("Using synthetic demonstration data (attach your DB extract for real results)")

        pairs = sorted(df.pair.unique())
        with Pool(min(len(pairs), 6)) as p:
            calibs = dict(p.map(_calib_one, [(pr, df[df.pair == pr]) for pr in pairs]))
        print("SABR calibration done for all pairs")

    print(f"Pairs: {pairs}")

    def _df_pair(pr):
        return df[df.pair == pr] if df is not None else None

    # ---- grid search ----
    rows, results = [], {}
    for (T1, T0, wd, gm) in GRID:
        pair_pnls = {}
        for pr in pairs:
            r = backtest_pair(_df_pair(pr), T1=T1, T0=T0, wing_delta=wd,
                              gap_min=gm, calib=calibs[pr])
            pair_pnls[pr] = r
        port = sum(r["pnl"].reindex(sorted(set().union(*[x.index for x in pair_pnls.values()])), fill_value=0)
                   for r in pair_pnls.values())
        s = perf_stats(port)
        rows.append({"belly": T1, "gamma_hedge": T0, "wing": f"{int(wd*100)}d",
                     "gap_min": gm, **{k: round(v, 2) for k, v in s.items()}})
        results[(T1, T0, wd, gm)] = (pair_pnls, port)
        print(f"  {T1}/{T0} {int(wd*100)}d gap>{gm}: portfolio Sharpe {s['sharpe']:+.2f}, "
              f"net ${s['ann_pnl_$']:,.0f}/yr")
    grid_df = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    grid_df.to_csv("grid_results.csv", index=False)
    best_key = max(results, key=lambda k: perf_stats(results[k][1])["sharpe"])
    T1b, T0b, wdb, gmb = best_key
    print(f"\nBEST CONFIG: belly {T1b}, gamma hedge {T0b}, {int(wdb*100)}d wings, gap_min {gmb}")

    # ---- vanna comparison on best config ----
    vanna_res = {}
    for hv in (False, True):
        pair_pnls = {pr: backtest_pair(_df_pair(pr), T1=T1b, T0=T0b, wing_delta=wdb,
                                       gap_min=gmb, hedge_vanna=hv, calib=calibs[pr])
                     for pr in pairs}
        idx = sorted(set().union(*[x.index for x in pair_pnls.values()]))
        port = sum(r["pnl"].reindex(idx, fill_value=0) for r in pair_pnls.values())
        vanna_res[hv] = (pair_pnls, port, perf_stats(port))
        print(f"  vanna {'hedged' if hv else 'open  '}: Sharpe {vanna_res[hv][2]['sharpe']:+.2f}, "
              f"net ${vanna_res[hv][2]['ann_pnl_$']:,.0f}/yr, "
              f"maxDD ${vanna_res[hv][2]['max_dd_$']:,.0f}")

    hv_best = max(vanna_res, key=lambda k: vanna_res[k][2]["sharpe"])
    pair_pnls, port, stats = vanna_res[hv_best]

    # ---- per-pair table ----
    per_pair = pd.DataFrame({pr: perf_stats(r["pnl"]) for pr, r in pair_pnls.items()}).T.round(2)
    per_pair.to_csv("per_pair_results.csv")
    print("\nPer-pair (best config):")
    print(per_pair.to_string())

    # ---- charts ----
    fig, axes = plt.subplots(3, 2, figsize=(15, 14))
    fig.suptitle(f"Short FX Vol-of-Vol (SABR nu) | belly {T1b}, gamma hedge {T0b}, "
                 f"{int(wdb*100)}d wings, gap>{gmb}, vanna "
                 f"{'hedged' if hv_best else 'open'} | {data_label}",
                 fontsize=12, fontweight="bold")

    ax = axes[0, 0]
    for pr, r in pair_pnls.items():
        ax.plot(r.index, r["pnl"].cumsum() / 1e3, lw=0.9, label=pr)
    ax.plot(port.index, port.cumsum() / 1e3, "k", lw=2.2, label="PORTFOLIO")
    ax.set_title(f"Cumulative P&L ($k) | portfolio Sharpe {stats['sharpe']:.2f}")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    r0 = pair_pnls[pairs[0]]
    ax.plot(r0.index, r0["nu_imp"], lw=0.9, label="implied nu (belly)")
    ax.plot(r0.index, r0["rv_vov"], lw=0.9, label="realized VoV (belly ATM)")
    ax.fill_between(r0.index, r0["nu_imp"], r0["rv_vov"],
                    where=r0["nu_imp"] > r0["rv_vov"], alpha=0.25, color="g")
    ax.set_title(f"{pairs[0]}: implied vs realized vol-of-vol (the edge)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    for col, c in [("vega", "tab:blue"), ("cash_gamma", "tab:orange"), ("vanna", "tab:green")]:
        ax.plot(r0.index, r0[col] / 1e3, lw=0.7, label=col, color=c)
    ax.plot(r0.index, r0["volga"] / 1e3, lw=0.9, label="volga (the position)", color="tab:red")
    ax.set_title(f"{pairs[0]}: residual greeks ($k) — neutrality check")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    gm0 = grid_df[grid_df.gap_min == gmb]
    labels = gm0.apply(lambda r: f"{r.belly}/{r.gamma_hedge}\n{r.wing}", axis=1)
    colors = ["tab:green" if s > 0 else "tab:red" for s in gm0.sharpe]
    ax.bar(range(len(gm0)), gm0.sharpe, color=colors)
    ax.set_xticks(range(len(gm0))); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title(f"Tenor/wing grid: portfolio Sharpe (gap>{gmb})"); ax.grid(alpha=0.3, axis="y")

    ax = axes[2, 0]
    costs = pd.DataFrame({pr: {"open (wings)": r.c_open.mean() * 252,
                               "re-true (ATM)": r.c_retrue.mean() * 252,
                               "unwind": r.c_unwind.mean() * 252,
                               "delta hedge": r.c_delta.mean() * 252,
                               "gross P&L": r.gross_pnl.mean() * 252}
                          for pr, r in pair_pnls.items()}).T / 1e3
    costs[["open (wings)", "re-true (ATM)", "unwind", "delta hedge"]].plot(
        kind="bar", stacked=True, ax=ax, colormap="Reds_r")
    ax.plot(range(len(costs)), costs["gross P&L"], "k^", ms=9, label="gross P&L")
    ax.set_title("Annual cost attribution vs gross P&L ($k/yr)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3, axis="y")
    ax.tick_params(axis="x", rotation=45)

    ax = axes[2, 1]
    for hv, lab, c in [(False, "vanna open", "tab:blue"), (True, "vanna hedged (RR overlay)", "tab:orange")]:
        p = vanna_res[hv][1]
        ax.plot(p.index, p.cumsum() / 1e3, lw=1.4, color=c,
                label=f"{lab} (Sharpe {vanna_res[hv][2]['sharpe']:.2f})")
    ax.set_title("Vanna treatment comparison — portfolio P&L ($k)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("study_results.png", dpi=130, bbox_inches="tight")
    print("\nSaved: study_results.png, grid_results.csv, per_pair_results.csv")


if __name__ == "__main__":
    main()
