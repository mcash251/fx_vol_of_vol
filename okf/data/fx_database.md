---
type: Data Asset
title: FX options SQLite database (fx.db)
description: Central SQLite database storing Bloomberg FX market data and SABR calibration results. Tables: fwds (forward rates), vols (vol surface quotes), sabr_parameters (calibrated SABR params), options (live options).
resource: file://s:/mcgls/prod/database/fx.db
tags: [sqlite, database, fx, sabr, forwards, volatility, data]
timestamp: 2026-06-27T00:00:00Z
---

# FX options SQLite database

## Location

Production: `s:\mcgls\prod\database\fx.db`  
Configured via `config.py → db_path`

## Tables

### `fwds` — forward rates

```sql
CREATE TABLE fwds (
    date     TEXT NOT NULL,   -- YYYY-MM-DD
    ticker   TEXT NOT NULL,   -- e.g. 'EURUSD1MF BGN Curncy'
    fwd      REAL,            -- forward rate (spot + fwd points / pip factor)
    currency TEXT,            -- e.g. 'EURUSD'
    term     REAL             -- years (e.g. 0.0833 for 1M)
);
```

### `vols` — volatility surface

```sql
CREATE TABLE vols (
    date     TEXT NOT NULL,
    currency TEXT NOT NULL,
    tenor    TEXT NOT NULL,   -- '1M','2M','3M','4M','6M'
    term     REAL,
    atm      REAL,            -- ATM vol (decimal, e.g. 0.072)
    rr25     REAL,            -- 25-delta risk reversal
    bf25     REAL,            -- 25-delta butterfly
    rr10     REAL,            -- 10-delta risk reversal
    bf10     REAL             -- 10-delta butterfly
);
```

### `sabr_parameters` — calibrated SABR

```sql
CREATE TABLE sabr_parameters (
    date     TEXT NOT NULL,
    currency TEXT NOT NULL,
    tenor    TEXT NOT NULL,
    alpha    REAL,
    beta     REAL,            -- always 1.0
    rho      REAL,
    nu       REAL,
    PRIMARY KEY (date, currency, tenor)
);
```

### `options` — live option positions (production use)

```sql
CREATE TABLE options (
    option_id   TEXT PRIMARY KEY,
    currency    TEXT,
    option_type TEXT,
    strike      REAL,
    expiry      TEXT,
    open_date   TEXT,
    position    REAL          -- signed units (negative = short)
);
```

## Access pattern

All scripts use `option_utilities.create_bulk_data_cache()` to load required date ranges into memory as dictionaries keyed by date string (`YYYYMMDD`), avoiding repeated SQLite round-trips during the hot valuation loop.
