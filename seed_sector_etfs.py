"""
Seed StockPriceHistory with OHLC data for all 11 SPDR sector ETFs.
Backfills from 2026-03-06 to today.
Safe to re-run — uses MERGE (no duplicates).

Usage:
    python seed_sector_etfs.py
"""
import sys
import time

import pyodbc
import yfinance as yf

from datetime import date
from dotenv import load_dotenv
load_dotenv()

from backend.engine.config import SQL_CONN_STR

SECTOR_ETFS = [
    ("XLK",  "Information Technology"),
    ("XLV",  "Health Care"),
    ("XLY",  "Consumer Discretionary"),
    ("XLF",  "Financials"),
    ("XLE",  "Energy"),
    ("XLI",  "Industrials"),
    ("XLC",  "Communication Services"),
    ("XLB",  "Materials"),
    ("XLP",  "Consumer Staples"),
    ("XLRE", "Real Estate"),
    ("XLU",  "Utilities"),
]

FROM_DATE = date(2026, 3, 6)
TO_DATE   = date.today()


def fetch_ohlcv(symbol: str) -> list[dict]:
    """Fetch daily OHLCV from Yahoo Finance (free, full history)."""
    ticker = yf.Ticker(symbol)
    df = ticker.history(
        start=FROM_DATE.isoformat(),
        end=TO_DATE.isoformat(),
        interval="1d",
        auto_adjust=True,
    )
    if df.empty:
        return []

    rows = []
    for dt, row in df.iterrows():
        rows.append({
            "symbol":     symbol,
            "price_date": dt.date().isoformat(),
            "open":       round(float(row["Open"]),   4),
            "high":       round(float(row["High"]),   4),
            "low":        round(float(row["Low"]),    4),
            "close":      round(float(row["Close"]),  4),
            "volume":     int(row["Volume"]),
        })
    return rows


def insert_rows(rows: list[dict]) -> int:
    """
    MERGE rows into StockPriceHistory.
    Only inserts new rows — skips dates that already exist.
    HV20 and AvgIV are left NULL (nullable columns — computed separately).
    """
    if not rows:
        return 0

    sql = """
        MERGE StockPriceHistory AS target
        USING (SELECT ? AS Symbol, CAST(? AS DATE) AS PriceDate) AS src
              ON  target.Symbol    = src.Symbol
              AND target.PriceDate = src.PriceDate
        WHEN NOT MATCHED THEN
            INSERT (Symbol, PriceDate, OpenPrice, HighPrice, LowPrice, ClosePrice, Volume)
            VALUES (?, CAST(? AS DATE), ?, ?, ?, ?, ?);
    """
    conn     = pyodbc.connect(SQL_CONN_STR)
    cur      = conn.cursor()
    inserted = 0
    for r in rows:
        cur.execute(
            sql,
            r["symbol"], r["price_date"],   # USING source keys
            r["symbol"], r["price_date"],   # INSERT values
            r["open"],   r["high"],
            r["low"],    r["close"],
            r["volume"],
        )
        inserted += cur.rowcount
    conn.commit()
    conn.close()
    return inserted


def verify(symbol: str) -> tuple[int, str, str]:
    """Return (row_count, min_date, max_date) for a symbol in StockPriceHistory."""
    sql = """
        SELECT COUNT(*), MIN(PriceDate), MAX(PriceDate)
        FROM StockPriceHistory
        WHERE Symbol = ?
    """
    with pyodbc.connect(SQL_CONN_STR) as conn:
        row = conn.cursor().execute(sql, symbol).fetchone()
    return int(row[0]), str(row[1])[:10], str(row[2])[:10]


if __name__ == "__main__":
    print(f"Seeding 11 sector ETFs: {FROM_DATE} → {TO_DATE}\n")
    print(f"  {'ETF':<6}  {'Sector':<28}  {'Fetched':>7}  {'Inserted':>8}  {'DB Range'}")
    print(f"  {'─'*6}  {'─'*28}  {'─'*7}  {'─'*8}  {'─'*25}")

    total_inserted = 0

    for symbol, sector in SECTOR_ETFS:
        try:
            rows     = fetch_ohlcv(symbol)
            n        = insert_rows(rows)
            count, mn, mx = verify(symbol)
            total_inserted += n
            print(f"  {symbol:<6}  {sector:<28}  {len(rows):>7}  {n:>8}  {mn} → {mx}")
        except Exception as e:
            print(f"  {symbol:<6}  {sector:<28}  ERROR: {e}")

        time.sleep(0.5)   # stay within Finnhub 60 req/min free-tier limit

    print(f"\n  Total new rows inserted: {total_inserted}")
    print("  Done. Verify with: SELECT Symbol, COUNT(*), MIN(PriceDate), MAX(PriceDate)")
    print("        FROM StockPriceHistory WHERE Symbol IN ('XLK','XLV','XLY',...)")
    print("        GROUP BY Symbol ORDER BY Symbol")
