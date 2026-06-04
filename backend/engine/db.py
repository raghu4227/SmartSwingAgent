"""
SmartSwingAgent — SQL Server data access layer
Pulls from BestOptions and StockPriceHistory tables.
"""

import logging
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import pyodbc

from .config import SQL_CONN_STR, PRICE_HISTORY_DAYS, MIN_STOCK_PRICE, MIN_AVG_VOLUME

logger = logging.getLogger(__name__)


@contextmanager
def get_conn():
    conn = pyodbc.connect(SQL_CONN_STR, timeout=30)
    try:
        yield conn
    finally:
        conn.close()


# ── Universe ──────────────────────────────────────────────────────────────────

def get_universe(as_of: Optional[date] = None) -> pd.DataFrame:
    """
    Distinct symbols from BestOptions that meet minimum price/volume filters.
    Returns DataFrame with columns: Symbol, StockPrice, RelativeVolume, DaysToEarnings
    """
    as_of = as_of or date.today()
    sql = """
        SELECT
            b.Symbol,
            b.StockPrice,
            b.RelativeVolume,
            b.DaysToEarnings,
            b.PutCallRatio,
            b.StockChange,
            b.OptionDate
        FROM BestOptions b
        INNER JOIN (
            SELECT Symbol, MAX(OptionDate) AS MaxDate
            FROM BestOptions
            WHERE OptionDate <= ?
            GROUP BY Symbol
        ) latest ON b.Symbol = latest.Symbol AND b.OptionDate = latest.MaxDate
        WHERE b.StockPrice >= ?
        ORDER BY b.Symbol
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[as_of, MIN_STOCK_PRICE])
    logger.info(f"Universe: {len(df)} symbols as of {as_of}")
    return df


# ── Options features ──────────────────────────────────────────────────────────

def get_options_features(symbols: list[str], as_of: Optional[date] = None,
                         lookback_days: int = 252) -> pd.DataFrame:
    """
    Aggregate options metrics per symbol for scoring.
    Returns one row per symbol with IV Rank, GEX, Put/Call trend, OI sweep flag.
    """
    as_of   = as_of or date.today()
    start   = as_of - timedelta(days=lookback_days)
    sym_csv = ",".join(f"'{s}'" for s in symbols)

    sql = f"""
        WITH base AS (
            SELECT
                Symbol,
                OptionDate,
                ImpliedVolatility,
                Gamma,
                OpenInterest,
                StockPrice,
                OptionType,
                PutCallRatio,
                RelativeVolume,
                DaysToEarnings,
                Delta,
                StrikePrice
            FROM BestOptions
            WHERE Symbol IN ({sym_csv})
              AND OptionDate BETWEEN ? AND ?
        ),

        -- IV Rank: where is today's avg IV vs 52-week range
        iv_stats AS (
            SELECT
                Symbol,
                MIN(ImpliedVolatility)  AS iv_52w_low,
                MAX(ImpliedVolatility)  AS iv_52w_high,
                AVG(ImpliedVolatility)  AS iv_52w_avg
            FROM base
            GROUP BY Symbol
        ),
        iv_today AS (
            SELECT Symbol, AVG(ImpliedVolatility) AS iv_today
            FROM base
            WHERE OptionDate = ?
            GROUP BY Symbol
        ),

        -- GEX: Gamma Exposure = SUM(Gamma * OI * 100 * StockPrice^2) per symbol
        -- Positive GEX = dealers long gamma (stabilizing), Negative = dealers short gamma (amplifying)
        gex AS (
            SELECT
                Symbol,
                SUM(
                    CASE WHEN OptionType = 'call'
                         THEN  Gamma * OpenInterest * 100 * StockPrice * StockPrice
                         ELSE -Gamma * OpenInterest * 100 * StockPrice * StockPrice
                    END
                ) / 1e9 AS gex_billions   -- in $B
            FROM base
            WHERE OptionDate = ?
            GROUP BY Symbol
        ),

        -- Put/Call ratio trend: is it falling (bullish)?
        pcr_trend AS (
            SELECT
                Symbol,
                AVG(CASE WHEN OptionDate >= DATEADD(day, -5, ?) THEN PutCallRatio END)  AS pcr_5d,
                AVG(CASE WHEN OptionDate >= DATEADD(day,-10, ?) THEN PutCallRatio END)  AS pcr_10d
            FROM base
            GROUP BY Symbol
        ),

        -- OI sweep: did call OI jump >50% vs 5-day avg? (institutional positioning)
        oi_sweep AS (
            SELECT
                b1.Symbol,
                MAX(CASE
                    WHEN b1.OptionType = 'call'
                     AND b1.OpenInterest > 1.5 * (
                            SELECT AVG(b2.OpenInterest)
                            FROM base b2
                            WHERE b2.Symbol = b1.Symbol
                              AND b2.OptionType = 'call'
                              AND b2.OptionDate BETWEEN DATEADD(day,-5,?) AND DATEADD(day,-1,?)
                         )
                    THEN 1 ELSE 0 END
                ) AS oi_sweep_flag
            FROM base b1
            WHERE b1.OptionDate = ?
            GROUP BY b1.Symbol
        ),

        -- Latest day data
        latest AS (
            SELECT
                Symbol,
                MAX(RelativeVolume)  AS rel_volume,
                MAX(DaysToEarnings)  AS days_to_earnings,
                AVG(StockPrice)      AS stock_price
            FROM base
            WHERE OptionDate = ?
            GROUP BY Symbol
        )

        SELECT
            l.Symbol,
            l.stock_price,
            l.rel_volume,
            l.days_to_earnings,
            -- IV Rank (0-100): low = IV compressed = breakout fuel
            CASE WHEN (iv_s.iv_52w_high - iv_s.iv_52w_low) > 0
                 THEN 100.0 * (iv_t.iv_today - iv_s.iv_52w_low)
                            / (iv_s.iv_52w_high - iv_s.iv_52w_low)
                 ELSE 50 END                        AS iv_rank,
            iv_t.iv_today,
            iv_s.iv_52w_avg,
            g.gex_billions,
            p.pcr_5d,
            p.pcr_10d,
            -- PCR falling = bullish (institutions buying calls)
            CASE WHEN p.pcr_5d < p.pcr_10d THEN 1 ELSE 0 END AS pcr_falling,
            ISNULL(o.oi_sweep_flag, 0)              AS oi_sweep_flag,
            -- earnings risk flag
            CASE WHEN l.days_to_earnings BETWEEN 0 AND 7 THEN 1 ELSE 0 END AS earnings_imminent
        FROM latest l
        LEFT JOIN iv_stats  iv_s ON iv_s.Symbol = l.Symbol
        LEFT JOIN iv_today  iv_t ON iv_t.Symbol = l.Symbol
        LEFT JOIN gex       g    ON g.Symbol    = l.Symbol
        LEFT JOIN pcr_trend p    ON p.Symbol    = l.Symbol
        LEFT JOIN oi_sweep  o    ON o.Symbol    = l.Symbol
    """
    params = [start, as_of,   # base window
              as_of, as_of,   # iv_today, gex
              as_of, as_of,   # pcr_trend (×2)
              as_of, as_of, as_of,  # oi_sweep (×3)
              as_of]          # latest

    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=params)
    return df.set_index("Symbol")


# ── Price features ────────────────────────────────────────────────────────────

def get_price_features(symbols: list[str], as_of: Optional[date] = None,
                       lookback_days: int = 252) -> pd.DataFrame:
    """
    Technical features from StockPriceHistory.
    Returns one row per symbol: OBV slope, VPT slope, RS vs SPY,
    HV20 contraction, volume expansion, 52W position, SMA positions.
    """
    as_of   = as_of or date.today()
    start   = as_of - timedelta(days=lookback_days)
    sym_csv = ",".join(f"'{s}'" for s in symbols) + ",'SPY'"

    sql = f"""
        SELECT Symbol, PriceDate, ClosePrice, Volume, HV20, AvgIV
        FROM StockPriceHistory
        WHERE Symbol IN ({sym_csv})
          AND PriceDate BETWEEN ? AND ?
        ORDER BY Symbol, PriceDate
    """
    with get_conn() as conn:
        raw = pd.read_sql(sql, conn, params=[start, as_of],
                          parse_dates=["PriceDate"])

    if raw.empty:
        return pd.DataFrame()

    # Compute features in Python (avoids complex SQL window functions)
    results = []
    spy = raw[raw.Symbol == "SPY"].set_index("PriceDate")["ClosePrice"]

    for sym, grp in raw[raw.Symbol != "SPY"].groupby("Symbol"):
        g = grp.set_index("PriceDate").sort_index()
        if len(g) < PRICE_HISTORY_DAYS:
            continue

        close  = g["ClosePrice"]
        volume = g["Volume"].fillna(0)
        hv20   = g["HV20"]

        # ── OBV (On-Balance Volume) ─────────────────────────────────────────
        price_chg = close.diff()
        obv_daily = volume.where(price_chg > 0, -volume).where(price_chg != 0, 0)
        obv = obv_daily.cumsum()
        obv_slope_5  = (obv.iloc[-1] - obv.iloc[-6])  / (obv.abs().mean() + 1e-9)
        obv_slope_10 = (obv.iloc[-1] - obv.iloc[-11]) / (obv.abs().mean() + 1e-9)

        # ── VPT (Volume Price Trend) ────────────────────────────────────────
        vpt = (volume * price_chg / (close.shift(1) + 1e-9)).cumsum()
        vpt_slope = (vpt.iloc[-1] - vpt.iloc[-6]) / (vpt.abs().mean() + 1e-9)

        # ── Relative Strength vs SPY (20-day) ──────────────────────────────
        common = spy.index.intersection(g.index)
        if len(common) >= 20:
            rs = (close.loc[common] / close.loc[common].iloc[0]) / \
                 (spy.loc[common]   / spy.loc[common].iloc[0])
            rs_slope = (rs.iloc[-1] - rs.iloc[-20]) / 20.0
        else:
            rs_slope = 0.0

        # ── HV20 Contraction ────────────────────────────────────────────────
        hv20_now = hv20.iloc[-1] if not hv20.empty else None
        hv20_avg = hv20.tail(30).mean()
        hv20_contraction = (
            1.0 if (hv20_now and hv20_avg and hv20_now < hv20_avg * 0.85)
            else 0.0
        )

        # ── Volume Expansion ────────────────────────────────────────────────
        vol_avg20  = volume.tail(20).mean()
        vol_today  = volume.iloc[-1]
        vol_expansion = vol_today / (vol_avg20 + 1e-9)

        # ── 52-Week Position ────────────────────────────────────────────────
        w52_high = close.tail(252).max()
        w52_low  = close.tail(252).min()
        w52_pos  = (close.iloc[-1] - w52_low) / (w52_high - w52_low + 1e-9)
        dist_from_52w_high = (w52_high - close.iloc[-1]) / (w52_high + 1e-9)

        # ── SMA Positions ───────────────────────────────────────────────────
        sma20  = close.tail(20).mean()
        sma50  = close.tail(50).mean()
        sma200 = close.tail(200).mean() if len(close) >= 200 else None
        price_vs_sma20  = close.iloc[-1] / sma20  - 1
        price_vs_sma50  = close.iloc[-1] / sma50  - 1
        price_vs_sma200 = (close.iloc[-1] / sma200 - 1) if sma200 else 0.0

        # ── 1-Month Return ──────────────────────────────────────────────────
        ret_1m = (close.iloc[-1] / close.iloc[-21] - 1) if len(close) >= 21 else 0.0
        ret_5d = (close.iloc[-1] / close.iloc[-6]  - 1) if len(close) >= 6  else 0.0

        results.append({
            "Symbol":             sym,
            "close":              close.iloc[-1],
            "obv_slope_5":        obv_slope_5,
            "obv_slope_10":       obv_slope_10,
            "vpt_slope":          vpt_slope,
            "rs_slope":           rs_slope,
            "hv20":               hv20_now,
            "hv20_avg30":         hv20_avg,
            "hv20_contraction":   hv20_contraction,
            "vol_expansion":      vol_expansion,
            "w52_position":       w52_pos,
            "dist_52w_high":      dist_from_52w_high,
            "price_vs_sma20":     price_vs_sma20,
            "price_vs_sma50":     price_vs_sma50,
            "price_vs_sma200":    price_vs_sma200,
            "ret_1m":             ret_1m,
            "ret_5d":             ret_5d,
        })

    df = pd.DataFrame(results).set_index("Symbol")
    logger.info(f"Price features computed for {len(df)} symbols")
    return df


# ── ATR ───────────────────────────────────────────────────────────────────────

def get_atr(symbol: str, period: int = 14, as_of: Optional[date] = None) -> float:
    """Compute ATR(14) for stop/target calculation."""
    as_of = as_of or date.today()
    start = as_of - timedelta(days=period * 3)
    sql = """
        SELECT PriceDate, ClosePrice
        FROM StockPriceHistory
        WHERE Symbol = ? AND PriceDate BETWEEN ? AND ?
        ORDER BY PriceDate DESC
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[symbol, start, as_of],
                         parse_dates=["PriceDate"])
    if len(df) < period + 1:
        return df["ClosePrice"].std() if not df.empty else 0.0

    df = df.sort_values("PriceDate")
    tr = df["ClosePrice"].diff().abs()   # simplified TR using close-to-close
    return tr.tail(period).mean()


# ── Historical outcomes (for ML training + RAG) ───────────────────────────────

def get_historical_outcomes(lookback_days: int = 365) -> pd.DataFrame:
    """
    Returns historical alert-like rows with forward 10-day return.
    Used for ML training and seeding the RAG knowledge base.
    Pulls from BestOptions on days where RelativeVolume was high (proxy for alert days).
    """
    cutoff = date.today() - timedelta(days=lookback_days)
    sql = """
        SELECT
            b.Symbol,
            b.OptionDate                                         AS signal_date,
            b.StockPrice                                         AS entry_price,
            b.RelativeVolume,
            b.ImpliedVolatility,
            b.PutCallRatio,
            b.DaysToEarnings,
            -- Forward return: close 10 trading days later
            p10.ClosePrice                                       AS price_10d,
            CASE WHEN p10.ClosePrice > b.StockPrice * 1.03
                 THEN 1 ELSE 0 END                               AS win_label
        FROM BestOptions b
        -- Join to get price 10 trading days out (approximate as 14 calendar days)
        LEFT JOIN StockPriceHistory p10
               ON p10.Symbol    = b.Symbol
              AND p10.PriceDate = (
                    SELECT MIN(PriceDate)
                    FROM StockPriceHistory
                    WHERE Symbol   = b.Symbol
                      AND PriceDate > DATEADD(day, 13, b.OptionDate)
                 )
        WHERE b.OptionDate >= ?
          AND b.RelativeVolume >= 1.5       -- only high-volume days (proxy for signal)
          AND b.StockPrice    >= 10
          AND p10.ClosePrice  IS NOT NULL   -- exclude if no forward data yet
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[cutoff])
    df["forward_return"] = (df["price_10d"] - df["entry_price"]) / df["entry_price"]
    logger.info(f"Historical outcomes: {len(df)} rows, win rate={df['win_label'].mean():.1%}")
    return df
