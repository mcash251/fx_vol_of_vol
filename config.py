# -*- coding: utf-8 -*-
"""
config.py — Central configuration for the FX Options SABR Trading System
=========================================================================
Adjust paths here to match your environment before running any script.
"""

from datetime import datetime

# ── Database paths ─────────────────────────────────────────────────────────
db_path       = r"C:\prod\fx\fx.db"
sofr_db_path  = r"C:\prod\fx\sofr_rates.db"

# ── CSV data directories (must end with backslash) ─────────────────────────
fwd_directory = r"C:\prod\fx\data\fwd" + "\\"
vol_directory = r"C:\prod\fx\data\vol" + "\\"

# ── Universe ────────────────────────────────────────────────────────────────
spots = ['EURUSD', 'AUDUSD', 'GBPUSD', 'USDJPY', 'USDCAD']

# Bloomberg ticker suffixes for forward tenors
fwd_tenors  = ['1M', '2M', '3M', '4M', '6M']
fwd_points  = ['1M', '2M', '3M', '4M', '6M']   # forward-points ticker suffixes
expiries    = ['1M', '2M', '3M', '4M', '6M']   # vol surface expiry labels

# ── Date range for full history pull ────────────────────────────────────────
start_date = datetime(2018, 1, 1)
end_date   = datetime(2025, 12, 31)

# ── SABR calibration ────────────────────────────────────────────────────────
SABR_BETA = 1.0   # fixed (log-normal backbone, standard for FX)

# ── Term mappings (tenor label → years) ─────────────────────────────────────
TENOR_TERMS = {
    '1M': 1 / 12,
    '2M': 2 / 12,
    '3M': 3 / 12,
    '4M': 4 / 12,
    '6M': 6 / 12,
    '9M': 9 / 12,
    '1Y': 1.0,
    '2Y': 2.0,
}

# ── SOFR curve term nodes (years) ────────────────────────────────────────────
SOFR_TERMS = [1/12, 2/12, 3/12, 6/12, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]

# ── Strategy / backtest defaults ─────────────────────────────────────────────
DEFAULT_VOLGA_MAX  = 10_000    # per-currency volga target ($)
DEFAULT_WARMUP     = "2019-01-01"
DEFAULT_REBAL_DAYS = 22        # ~1 month
TARGET_ANN_VOL     = 1_000_000 # target annual P&L volatility ($)
ROLLING_WINDOW     = 90        # days for vol scaling
TX_COST            = 0.075     # transaction cost coefficient
