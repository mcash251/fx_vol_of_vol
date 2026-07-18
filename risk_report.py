# -*- coding: utf-8 -*-
"""
risk_report.py -- Daily HTML Risk / P&L Report Generator
=========================================================
Reads today's and yesterday's valuations from fx.db, computes P&L
attribution, and writes a self-contained HTML report to:
    C:\\prod\\reports\\risk_YYYYMMDD.html

Usage
-----
    python risk_report.py
    python risk_report.py --date 2026-06-27
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import db_path
from logger import get_logger

log = get_logger("risk_report")
REPORT_DIR = Path(r"C:\prod\reports")

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _sql(query: str, params=(), db: str = db_path) -> pd.DataFrame:
    con = sqlite3.connect(db)
    df = pd.read_sql(query, con, params=params)
    con.close()
    return df


def load_today(trade_date: str) -> pd.DataFrame:
    return _sql("SELECT * FROM daily_valuations WHERE date = ?", (trade_date,))


def load_prior(trade_date: str) -> pd.DataFrame:
    return _sql(
        "SELECT * FROM daily_valuations WHERE date < ? ORDER BY date DESC",
        (trade_date,)
    )


def load_hedges(trade_date: str) -> pd.DataFrame:
    try:
        return _sql("SELECT * FROM hedge_orders WHERE date = ?", (trade_date,))
    except Exception:
        return pd.DataFrame()


def load_historical_pnl(n_days: int = 90, db: str = db_path) -> pd.DataFrame:
    """Load daily portfolio P&L for the trailing n_days."""
    try:
        return _sql(
            "SELECT date, SUM(daily_pnl) AS pnl FROM daily_pnl_log "
            "GROUP BY date ORDER BY date DESC LIMIT ?", (n_days,)
        )
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# P&L Attribution
# ---------------------------------------------------------------------------

def compute_pnl(today: pd.DataFrame, prior: pd.DataFrame) -> dict:
    """
    Decompose P&L into:
      theta P&L  = theta_b76 * 1 day * position
      delta P&L  = delta_f * (forward_today - forward_prior) * NOTIONAL * position
      vega P&L   = vega * (vol_today - vol_prior) * 100 * position  [per 1% vol]
      residual   = total MV change - (theta + delta + vega)
    """
    if today.empty or prior.empty:
        return {}

    today_idx  = today.set_index("option_id")
    prior_idx  = prior.set_index("option_id")
    common_ids = today_idx.index.intersection(prior_idx.index)

    if len(common_ids) == 0:
        return {}

    t = today_idx.loc[common_ids]
    p = prior_idx.loc[common_ids]

    pos       = t["position"]
    theta_pnl = (t["theta_b76"] * pos).sum()
    delta_pnl = (t["delta_f"] * (t["forward"] - p["forward"]) * 1_000_000 * pos).sum()
    vega_pnl  = (t["vega"] * (t["vol"] - p["vol"]) * 100 * pos).sum()
    total_mv  = (t["mv"] - p["mv"]).sum()
    residual  = total_mv - theta_pnl - delta_pnl - vega_pnl

    return {
        "total_pnl":  round(float(total_mv), 2),
        "theta_pnl":  round(float(theta_pnl), 2),
        "delta_pnl":  round(float(delta_pnl), 2),
        "vega_pnl":   round(float(vega_pnl), 2),
        "residual":   round(float(residual), 2),
    }


def per_currency_summary(today: pd.DataFrame, prior: pd.DataFrame) -> pd.DataFrame:
    """Greeks and P&L summarised by currency."""
    if today.empty:
        return pd.DataFrame()

    today_idx = today.set_index("option_id")
    prior_idx = prior.set_index("option_id") if not prior.empty else None

    rows = []
    for ccy, grp in today.groupby("currency"):
        oids = grp["option_id"].values
        t = today_idx.loc[today_idx.index.isin(oids)]
        pos = t["position"]
        p_grp = prior_idx.loc[prior_idx.index.isin(oids)] if prior_idx is not None else pd.DataFrame()

        mv_today = (t["mv"]).sum()
        mv_prior = (p_grp["mv"]).sum() if not p_grp.empty else 0.0
        daily_pnl = mv_today - mv_prior

        rows.append({
            "currency":   ccy,
            "positions":  int(len(t)),
            "mv_$":       round(float(mv_today), 0),
            "daily_pnl_$":round(float(daily_pnl), 0),
            "net_delta":  round(float((t["delta_f"] * pos).sum()), 4),
            "net_gamma_$":round(float((t["gamma_f"] * pos).sum()), 0),
            "net_vega_$": round(float((t["vega"] * pos).sum()), 0),
            "net_theta_$":round(float((t["theta_b76"] * pos).sum()), 0),
            "net_volga_$":round(float((t["volga"] * pos).sum()), 0),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# HTML generator
# ---------------------------------------------------------------------------

def _color(v: float, good_positive: bool = True) -> str:
    if v > 0:
        return "#166534" if good_positive else "#991b1b"
    elif v < 0:
        return "#991b1b" if good_positive else "#166534"
    return "#374151"


def _fmt(v: float, prefix: str = "$") -> str:
    sign = "-" if v < 0 else ""
    return f"{sign}{prefix}{abs(v):,.0f}"


def generate_html(trade_date: str, today: pd.DataFrame,
                  prior: pd.DataFrame, hedges: pd.DataFrame,
                  hist_pnl: pd.DataFrame) -> str:

    pnl      = compute_pnl(today, prior)
    ccy_df   = per_currency_summary(today, prior)

    total_mv    = float(today["mv"].sum()) if not today.empty else 0.0
    total_theta = float((today["theta_b76"] * today["position"]).sum()) if not today.empty else 0.0
    total_vega  = float((today["vega"] * today["position"]).sum()) if not today.empty else 0.0
    total_pnl   = pnl.get("total_pnl", 0.0)
    n_positions = len(today)

    # Cumulative P&L chart data (from hist_pnl)
    if not hist_pnl.empty:
        hist_sorted = hist_pnl.sort_values("date")
        chart_labels = list(hist_sorted["date"].values[-60:])
        chart_pnl    = [round(float(v), 0) for v in hist_sorted["pnl"].cumsum().values[-60:]]
    else:
        chart_labels = []
        chart_pnl    = []

    # Attribution bar data
    attr_labels = ["Theta", "Delta", "Vega", "Residual"]
    attr_values = [
        pnl.get("theta_pnl", 0.0),
        pnl.get("delta_pnl", 0.0),
        pnl.get("vega_pnl", 0.0),
        pnl.get("residual", 0.0),
    ]
    attr_colors = ["#166534" if v >= 0 else "#991b1b" for v in attr_values]

    def ccy_table_rows(df: pd.DataFrame) -> str:
        if df.empty:
            return "<tr><td colspan=9 style='text-align:center;color:#999'>No data</td></tr>"
        rows = ""
        for _, r in df.iterrows():
            dp  = r["daily_pnl_$"]
            col = _color(dp)
            rows += (
                f"<tr>"
                f"<td><strong>{r['currency']}</strong></td>"
                f"<td>{r['positions']}</td>"
                f"<td>{_fmt(r['mv_$'])}</td>"
                f"<td style='color:{col};font-weight:600'>{_fmt(dp)}</td>"
                f"<td>{r['net_delta']:.4f}</td>"
                f"<td>{_fmt(r['net_gamma_$'])}</td>"
                f"<td>{_fmt(r['net_vega_$'])}</td>"
                f"<td>{_fmt(r['net_theta_$'])}</td>"
                f"<td>{_fmt(r['net_volga_$'])}</td>"
                f"</tr>"
            )
        return rows

    def hedge_table_rows(df: pd.DataFrame) -> str:
        if df.empty:
            return "<tr><td colspan=4 style='text-align:center;color:#999'>No hedges today</td></tr>"
        rows = ""
        for _, r in df.iterrows():
            dir_color = "#166534" if r["direction"] == "BUY" else "#991b1b"
            rows += (
                f"<tr>"
                f"<td><strong>{r['currency']}</strong></td>"
                f"<td>{r['net_delta']:.5f}</td>"
                f"<td>{_fmt(r['hedge_notl'])}</td>"
                f"<td style='color:{dir_color};font-weight:700'>{r['direction']}</td>"
                f"</tr>"
            )
        return rows

    pnl_color = _color(total_pnl)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>FX Options Risk/P&L Report — {trade_date}</title>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;
      background:#f8f7f5;color:#1a1a1a;font-size:14px;line-height:1.5}}
header{{background:#1a1a1a;color:#fff;padding:16px 28px;display:flex;
        justify-content:space-between;align-items:center}}
header h1{{font-size:18px;font-weight:600}}
header .meta{{font-size:12px;color:#aaa}}
.main{{max-width:1100px;margin:0 auto;padding:24px}}
.kpi-grid{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin-bottom:24px}}
.kpi{{background:#fff;border:1px solid #e5e3df;border-radius:8px;padding:14px 16px}}
.kpi .label{{font-size:11px;color:#888;font-weight:500;text-transform:uppercase;letter-spacing:.04em}}
.kpi .value{{font-size:24px;font-weight:600;margin-top:4px}}
.kpi .sub{{font-size:11px;color:#aaa;margin-top:2px}}
.panel{{background:#fff;border:1px solid #e5e3df;border-radius:8px;padding:18px 20px;margin-bottom:18px}}
.panel h2{{font-size:14px;font-weight:600;color:#333;margin-bottom:14px;
           padding-bottom:10px;border-bottom:1px solid #eee;letter-spacing:.02em}}
.two-col{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th{{background:#f3f2ef;padding:7px 10px;text-align:right;font-weight:600;
    color:#555;border-bottom:1px solid #ddd;font-size:11px;text-transform:uppercase}}
th:first-child{{text-align:left}}
td{{padding:7px 10px;border-bottom:1px solid #f0f0f0;text-align:right}}
td:first-child{{text-align:left}}
tr:hover td{{background:#fafafa}}
.attr-bar{{display:flex;align-items:center;gap:10px;margin-bottom:8px}}
.attr-label{{width:70px;font-size:13px;color:#555}}
.bar-wrap{{flex:1;background:#f0f0f0;border-radius:4px;height:20px;overflow:hidden}}
.bar-fill{{height:100%;border-radius:4px;display:flex;align-items:center;
           padding-left:6px;font-size:11px;font-weight:600;color:#fff;min-width:2px}}
.attr-val{{width:90px;text-align:right;font-size:13px;font-weight:600}}
.chart-wrap{{position:relative;height:200px}}
footer{{text-align:center;font-size:11px;color:#aaa;padding:20px;margin-top:8px}}
</style>
</head>
<body>
<header>
  <h1>FX Options SABR — Daily Risk / P&amp;L Report</h1>
  <div class="meta">Trade date: <strong style="color:#fff">{trade_date}</strong> &nbsp;|&nbsp; Generated {datetime.now().strftime("%H:%M:%S")}</div>
</header>

<div class="main">

<div class="kpi-grid">
  <div class="kpi">
    <div class="label">Daily P&amp;L</div>
    <div class="value" style="color:{pnl_color}">{_fmt(total_pnl)}</div>
    <div class="sub">vs prior close</div>
  </div>
  <div class="kpi">
    <div class="label">Portfolio MV</div>
    <div class="value">{_fmt(total_mv)}</div>
    <div class="sub">mark-to-market</div>
  </div>
  <div class="kpi">
    <div class="label">Daily Theta</div>
    <div class="value" style="color:#166534">{_fmt(total_theta)}</div>
    <div class="sub">per day carry</div>
  </div>
  <div class="kpi">
    <div class="label">Net Vega</div>
    <div class="value">{_fmt(total_vega)}</div>
    <div class="sub">per 1% vol move</div>
  </div>
  <div class="kpi">
    <div class="label">Open Positions</div>
    <div class="value">{n_positions}</div>
    <div class="sub">across 5 CCY</div>
  </div>
</div>

<div class="two-col">
<div class="panel">
  <h2>P&amp;L Attribution</h2>
  {''.join(f'''
  <div class="attr-bar">
    <div class="attr-label">{lbl}</div>
    <div class="bar-wrap">
      <div class="bar-fill" style="width:{min(abs(v)/max(max(abs(x) for x in attr_values),1)*100,100):.1f}%;background:{c}">
      </div>
    </div>
    <div class="attr-val" style="color:{_color(v)}">{_fmt(v)}</div>
  </div>''' for lbl, v, c in zip(attr_labels, attr_values, attr_colors))}
  <div style="margin-top:12px;font-size:12px;color:#888">
    Total = Theta + Delta + Vega + Residual
    = <strong style="color:{pnl_color}">{_fmt(total_pnl)}</strong>
  </div>
</div>

<div class="panel">
  <h2>Delta Hedge Orders</h2>
  <table>
    <thead><tr>
      <th style="text-align:left">Currency</th>
      <th>Net Delta</th>
      <th>Notional</th>
      <th>Action</th>
    </tr></thead>
    <tbody>{hedge_table_rows(hedges)}</tbody>
  </table>
  <p style="font-size:11px;color:#aaa;margin-top:10px">
    Hedge = sell portfolio delta in spot/forward market
  </p>
</div>
</div>

<div class="panel">
  <h2>Per-Currency Breakdown</h2>
  <table>
    <thead><tr>
      <th style="text-align:left">Currency</th>
      <th>Positions</th>
      <th>MV</th>
      <th>Daily P&amp;L</th>
      <th>Net Delta</th>
      <th>Net Gamma</th>
      <th>Net Vega</th>
      <th>Net Theta</th>
      <th>Net Volga</th>
    </tr></thead>
    <tbody>{ccy_table_rows(ccy_df)}</tbody>
  </table>
</div>

<div class="panel">
  <h2>Cumulative P&amp;L — trailing 60 days</h2>
  <div class="chart-wrap">
    <canvas id="pnlChart" role="img" aria-label="Cumulative P&L chart over trailing 60 days"></canvas>
  </div>
</div>

</div>

<footer>FX Options SABR System &nbsp;|&nbsp; {trade_date} &nbsp;|&nbsp; Confidential</footer>

<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>
<script>
var labels = {chart_labels};
var pnlData = {chart_pnl};
if(typeof Chart !== 'undefined' && labels.length > 0) {{
  new Chart(document.getElementById('pnlChart'), {{
    type: 'line',
    data: {{
      labels: labels,
      datasets: [{{
        label: 'Cumulative P&L',
        data: pnlData,
        borderColor: '#166534',
        backgroundColor: 'rgba(22,101,52,.08)',
        borderWidth: 2,
        fill: true,
        tension: 0.3,
        pointRadius: 0,
      }}]
    }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        x: {{ ticks: {{ maxTicksLimit: 8, color: '#888' }},
               grid: {{ color: 'rgba(0,0,0,.05)' }} }},
        y: {{ ticks: {{ callback: v => '$' + (v/1000).toFixed(0) + 'K', color: '#888' }},
               grid: {{ color: 'rgba(0,0,0,.05)' }} }}
      }}
    }}
  }});
}} else {{
  document.getElementById('pnlChart').parentElement.innerHTML =
    '<p style="text-align:center;color:#aaa;padding:60px 0">No historical P&L data available yet</p>';
}}
</script>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(trade_date: str | None = None) -> str:
    if trade_date is None:
        trade_date = date.today().strftime("%Y-%m-%d")

    log.info("=== risk_report.py  date=%s ===", trade_date)

    try:
        today_val = load_today(trade_date)
        prior_val = load_prior(trade_date)
        hedges    = load_hedges(trade_date)
        hist_pnl  = load_historical_pnl()
    except Exception as exc:
        log.error("DB read failed: %s", exc)
        today_val = prior_val = hedges = hist_pnl = pd.DataFrame()

    html = generate_html(trade_date, today_val, prior_val, hedges, hist_pnl)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"risk_{trade_date.replace('-','')}.html"
    out.write_text(html, encoding="utf-8")
    log.info("Report written: %s", out)
    return str(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate daily HTML risk/P&L report")
    parser.add_argument("--date", default=None)
    args = parser.parse_args()
    path = run(args.date)
    print(f"Report: {path}")
