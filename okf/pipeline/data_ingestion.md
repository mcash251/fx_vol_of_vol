---
type: Pipeline Step
title: Bloomberg data ingestion
description: Incremental Bloomberg BGN data fetch for FX spots, forward points (1M–6M), and vol surface quotes (ATM, 10Δ/25Δ RR/BF). Saves to CSV files and fx.db SQLite tables fwds and vols.
resource: file://C:/prod/fx/get_data.py
tags: [bloomberg, data, ingestion, fx, sqlite, pipeline]
timestamp: 2026-06-27T00:00:00Z
---

# Bloomberg data ingestion

## Script

`get_data.py` — incremental fetcher. Only processes dates not already present in the database.

## Bloomberg tickers

### Spots

| Currency | BGN ticker |
|----------|-----------|
| EURUSD | EURUSD BGN Curncy |
| AUDUSD | AUDUSD BGN Curncy |
| GBPUSD | GBPUSD BGN Curncy |
| USDJPY | USDJPY BGN Curncy |
| USDCAD | USDCAD BGN Curncy |

### Forward points (1M–6M)

Pattern: `{CCY}{TENOR}F BGN Curncy`  (e.g. `EURUSD1MF BGN Curncy`)

### Vol surface

| Ticker pattern | Quote type |
|---------------|-----------|
| `{CCY}{TENOR}V BGN Curncy` | ATM vol |
| `{CCY}{TENOR}RR BGN Curncy` | 25Δ risk reversal |
| `{CCY}{TENOR}BF BGN Curncy` | 25Δ butterfly |
| `{CCY}{TENOR}RR10 BGN Curncy` | 10Δ risk reversal |
| `{CCY}{TENOR}BF10 BGN Curncy` | 10Δ butterfly |

Tenors: 1M, 2M, 3M, 4M, 6M.

## Output tables

### `fwds` table

```sql
CREATE TABLE fwds (
    date     TEXT,
    ticker   TEXT,
    fwd      REAL,
    currency TEXT,
    term     REAL
);
```

### `vols` table

```sql
CREATE TABLE vols (
    date     TEXT,
    currency TEXT,
    tenor    TEXT,
    term     REAL,
    atm      REAL,
    rr25     REAL,
    bf25     REAL,
    rr10     REAL,
    bf10     REAL
);
```

## Configuration

Paths and universe defined in `config.py`:

```python
db_path       = r"s:\mcgls\prod\database\fx.db"
fwd_directory = r"s:\mcgls\prod\data\fwd\\"
vol_directory = r"s:\mcgls\prod\data\vol\\"
spots         = ['EURUSD','AUDUSD','GBPUSD','USDJPY','USDCAD']
fwd_tenors    = ['1M','2M','3M','4M','6M']
start_date    = datetime(2018, 1, 1)
end_date      = datetime(2025, 12, 31)
```

## SOFR rates

`get_sofr_rates()` in `utilities.py` fetches SOFR curve from `sofr_rates.db` for use as the domestic discount rate in Black-76. Falls back to a flat 4% curve if unavailable.
