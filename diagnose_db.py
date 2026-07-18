# -*- coding: utf-8 -*-
"""diagnose_db.py — Print the schema and sample rows of every table in fx.db"""
import sqlite3, pandas as pd
from config import db_path

print(f"DB path: {db_path}\n")
conn = sqlite3.connect(db_path)

tables = pd.read_sql_query(
    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn
)['name'].tolist()
print(f"Tables: {tables}\n{'='*60}")

for tbl in tables:
    cols = pd.read_sql_query(f"PRAGMA table_info({tbl})", conn)
    n    = pd.read_sql_query(f"SELECT COUNT(*) as n FROM {tbl}", conn).iloc[0,0]
    print(f"\nTABLE: {tbl}  ({n:,} rows)")
    print(f"  Columns: {cols['name'].tolist()}")
    try:
        sample = pd.read_sql_query(f"SELECT * FROM {tbl} LIMIT 2", conn)
        print(f"  Sample:\n{sample.to_string(index=False)}")
    except Exception as e:
        print(f"  (couldn't read sample: {e})")

conn.close()
print("\nDone.")
