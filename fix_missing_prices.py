"""
Downloads missing price history for stuck alerts and inserts into StockPriceHistory.
Then recomputes outcomes.
"""
import warnings
warnings.filterwarnings("ignore")

import pyodbc
import yfinance as yf
import pandas as pd
from datetime import date, timedelta
from backend.engine.config import SQL_CONN_STR
from backend.engine.db import compute_and_update_outcomes

STUCK = [
    ("CTRA", date(2026, 5, 6)),
    ("KSTR", date(2026, 5, 20)),
    ("DASH", date(2026, 5, 20)),
    ("VST",  date(2026, 5, 20)),
    ("FSLR", date(2026, 5, 21)),
    ("KVYO", date(2026, 5, 21)),
    ("GFS",  date(2026, 5, 21)),
]

# Need prices from signal_date to today
symbols   = list(set(s for s, _ in STUCK))
start     = min(d for _, d in STUCK) - timedelta(days=5)
end       = date.today()

print(f"Downloading {symbols} from {start} to {end}...")
raw = yf.download(symbols, start=str(start), end=str(end),
                  auto_adjust=True, progress=False)

if raw.empty:
    print("ERROR: yfinance returned no data.")
    exit(1)

# Reshape to long format
close  = raw["Close"]  if "Close"  in raw.columns else raw.xs("Close",  axis=1, level=0)
volume = raw["Volume"] if "Volume" in raw.columns else raw.xs("Volume", axis=1, level=0)

rows = []
for sym in symbols:
    if sym not in close.columns:
        print(f"  WARNING: {sym} not in yfinance response")
        continue
    for dt, c in close[sym].dropna().items():
        v = volume[sym].get(dt, 0)
        rows.append((sym, dt.date(), float(c), int(v) if not pd.isna(v) else 0))

print(f"Downloaded {len(rows)} price rows. Inserting into StockPriceHistory...")

upsert = """
MERGE StockPriceHistory AS target
USING (SELECT ? AS Symbol, ? AS PriceDate) AS src
    ON target.Symbol = src.Symbol AND target.PriceDate = src.PriceDate
WHEN NOT MATCHED THEN
    INSERT (Symbol, PriceDate, ClosePrice, Volume)
    VALUES (?, ?, ?, ?);
"""

conn = pyodbc.connect(SQL_CONN_STR)
cur  = conn.cursor()
inserted = 0
for sym, dt, c, v in rows:
    try:
        cur.execute(upsert, [sym, str(dt), sym, str(dt), c, v])
        inserted += 1
    except Exception as e:
        print(f"  Skip {sym} {dt}: {e}")

conn.commit()
conn.close()
print(f"Inserted {inserted} rows.")

print("Recomputing outcomes...")
n = compute_and_update_outcomes()
print(f"Done — {n} outcomes updated.")
