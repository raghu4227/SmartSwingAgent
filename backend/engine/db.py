"""
SmartSwingAgent — SQL Server data access layer
Pulls from BestOptions and StockPriceHistory tables.
"""

import logging
import warnings
from contextlib import contextmanager
from datetime import date, timedelta
from typing import Optional

import pandas as pd
import pyodbc

# Suppress pandas SQLAlchemy deprecation warning — pyodbc works fine
warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")

from .config import SQL_CONN_STR, PRICE_HISTORY_DAYS, MIN_STOCK_PRICE, MIN_AVG_VOLUME, T2_WIN_THRESHOLD

logger = logging.getLogger(__name__)


@contextmanager
def get_conn():
    conn = pyodbc.connect(SQL_CONN_STR, timeout=30)
    try:
        yield conn
    finally:
        conn.close()


# ── Universe ──────────────────────────────────────────────────────────────────

def _last_business_day(d: date) -> date:
    """Most recent weekday on or before d."""
    while d.weekday() >= 5:   # 5=Sat, 6=Sun
        d -= timedelta(days=1)
    return d


def get_universe(as_of: Optional[date] = None) -> pd.DataFrame:
    """
    Distinct symbols from BestOptions that meet minimum price/volume filters.
    Returns DataFrame with columns: Symbol, price_raw (actual close), StockPrice (options-date),
    RelativeVolume, DaysToEarnings, OptionDate.

    FRESHNESS RULE:
    - If as_of is a business day, BestOptions MUST have data for that exact date.
      If today's data hasn't been loaded yet, returns empty → pipeline marks stale.
    - If as_of is a weekend/holiday, uses the previous business day's data (valid).

    This prevents using yesterday's options data to generate alerts dated today.
    """
    as_of = as_of or date.today()

    # What date should BestOptions have data for?
    expected_date = _last_business_day(as_of)

    # Check the most recent OptionDate actually in BestOptions
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT MAX(OptionDate) FROM BestOptions WHERE OptionDate <= ?", as_of)
        row = cur.fetchone()
        max_option_date = row[0] if row and row[0] else None

    if max_option_date is None:
        logger.warning(f"BestOptions is empty for as_of={as_of} — no universe")
        return pd.DataFrame()

    max_option_date = max_option_date.date() if hasattr(max_option_date, "date") else max_option_date

    # Allow up to 4 calendar days gap to handle market holidays (Good Friday = 4-day weekend)
    # and single holidays (Memorial Day, Labor Day, etc.) without false-positive stale warnings.
    # For a normal missed weekday the data-health banner will flag it so the user can act.
    gap_days = (expected_date - max_option_date).days
    if gap_days > 4:
        logger.warning(
            f"BestOptions most recent date is {max_option_date}, "
            f"expected {expected_date} for as_of={as_of} ({gap_days}d gap). "
            f"Data not yet loaded for this date — returning empty universe."
        )
        return pd.DataFrame()

    sql = """
        SELECT
            b.Symbol,
            -- Actual close price from StockPriceHistory is the authoritative entry price.
            -- Falls back to BestOptions.StockPrice only if no price history row exists.
            ISNULL(s.ClosePrice, b.StockPrice) AS price_raw,
            b.StockPrice                        AS options_stock_price,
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
        -- Join actual close price for as_of date (most recent available)
        LEFT JOIN (
            SELECT Symbol, ClosePrice
            FROM StockPriceHistory s2
            INNER JOIN (
                SELECT Symbol AS sym, MAX(PriceDate) AS MaxPriceDate
                FROM StockPriceHistory
                WHERE PriceDate <= ?
                GROUP BY Symbol
            ) sp ON sp.sym = s2.Symbol AND s2.PriceDate = sp.MaxPriceDate
        ) s ON s.Symbol = b.Symbol
        WHERE ISNULL(s.ClosePrice, b.StockPrice) >= ?
          -- Only use options data that matches the expected date (no stale fallback on business days)
          AND b.OptionDate = ?
        ORDER BY b.Symbol
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[as_of, as_of, MIN_STOCK_PRICE, expected_date])
    df = df.drop_duplicates(subset=["Symbol"], keep="first")
    logger.info(f"Universe: {len(df)} symbols as of {as_of} (options date: {expected_date})")
    return df


# ── Options features ──────────────────────────────────────────────────────────

def get_options_features(symbols: list[str], as_of: Optional[date] = None,
                         lookback_days: int = 252,
                         symbols_filter: Optional[list] = None) -> pd.DataFrame:
    """
    Aggregate options metrics per symbol for scoring.
    Returns one row per symbol with IV Rank, GEX, Put/Call trend, OI sweep flag.
    """
    as_of   = as_of or date.today()
    start   = as_of - timedelta(days=lookback_days)
    # Use symbols_filter if provided (training mode) — much smaller set
    target  = symbols_filter if symbols_filter else symbols
    sym_csv = ",".join(f"'{s}'" for s in target)

    # Per-symbol latest-date approach: each symbol uses its own MAX(OptionDate) ≤ as_of.
    # This correctly handles weekends, market holidays, and partial data loads
    # (e.g., if as_of=Sunday and only 11 symbols have Sunday data, the other symbols
    # still get their Friday data instead of being dropped from the universe).
    sql = f"""
        WITH base AS (
            SELECT
                Symbol, OptionDate, ImpliedVolatility,
                Gamma, OpenInterest, StockPrice,
                OptionType, PutCallRatio, RelativeVolume, DaysToEarnings
            FROM BestOptions
            WHERE Symbol IN ({sym_csv})
              AND OptionDate BETWEEN ? AND ?
        ),
        sym_latest AS (
            -- Per-symbol most recent date (handles weekends/holidays/partial loads)
            SELECT Symbol, MAX(OptionDate) AS latest_date
            FROM base GROUP BY Symbol
        ),
        iv_stats AS (
            SELECT Symbol,
                MIN(ImpliedVolatility) AS iv_52w_low,
                MAX(ImpliedVolatility) AS iv_52w_high,
                AVG(ImpliedVolatility) AS iv_52w_avg
            FROM base GROUP BY Symbol
        ),
        iv_today AS (
            SELECT b.Symbol, AVG(b.ImpliedVolatility) AS iv_today
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol AND b.OptionDate = sl.latest_date
            GROUP BY b.Symbol
        ),
        gex AS (
            SELECT b.Symbol,
                SUM(CASE WHEN b.OptionType = 'call'
                         THEN  b.Gamma * b.OpenInterest * 100 * b.StockPrice * b.StockPrice
                         ELSE -b.Gamma * b.OpenInterest * 100 * b.StockPrice * b.StockPrice
                    END) / 1e9 AS gex_billions
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol AND b.OptionDate = sl.latest_date
            GROUP BY b.Symbol
        ),
        pcr_trend AS (
            SELECT b.Symbol,
                AVG(CASE WHEN b.OptionDate >= DATEADD(day,  -5, sl.latest_date) THEN b.PutCallRatio END) AS pcr_5d,
                AVG(CASE WHEN b.OptionDate >= DATEADD(day, -10, sl.latest_date) THEN b.PutCallRatio END) AS pcr_10d
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol
            GROUP BY b.Symbol
        ),
        -- IV call/put spread (Cremers & Weinbaum 2010)
        iv_by_type AS (
            SELECT b.Symbol,
                AVG(CASE WHEN b.OptionType = 'call' THEN b.ImpliedVolatility END) AS iv_call,
                AVG(CASE WHEN b.OptionType = 'put'  THEN b.ImpliedVolatility END) AS iv_put
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol AND b.OptionDate = sl.latest_date
            GROUP BY b.Symbol
        ),
        -- OI sweep: rewritten without correlated subquery (much faster)
        oi_avg AS (
            SELECT b.Symbol, AVG(b.OpenInterest) AS avg_call_oi_5d
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol
            WHERE b.OptionType = 'call'
              AND b.OptionDate BETWEEN DATEADD(day,-5,sl.latest_date) AND DATEADD(day,-1,sl.latest_date)
            GROUP BY b.Symbol
        ),
        oi_sweep AS (
            SELECT b.Symbol,
                MAX(CASE WHEN b.OptionType = 'call'
                          AND b.OpenInterest > 1.5 * ISNULL(a.avg_call_oi_5d, 0)
                         THEN 1 ELSE 0 END) AS oi_sweep_flag
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol AND b.OptionDate = sl.latest_date
            LEFT JOIN oi_avg a ON a.Symbol = b.Symbol
            GROUP BY b.Symbol
        ),
        latest AS (
            SELECT b.Symbol,
                MAX(b.RelativeVolume) AS rel_volume,
                MAX(b.DaysToEarnings) AS days_to_earnings,
                AVG(b.StockPrice)     AS stock_price
            FROM base b
            JOIN sym_latest sl ON sl.Symbol = b.Symbol AND b.OptionDate = sl.latest_date
            GROUP BY b.Symbol
        )
        SELECT
            l.Symbol, l.stock_price, l.rel_volume, l.days_to_earnings,
            CASE WHEN (iv_s.iv_52w_high - iv_s.iv_52w_low) > 0
                 THEN 100.0 * (iv_t.iv_today - iv_s.iv_52w_low)
                            / (iv_s.iv_52w_high - iv_s.iv_52w_low)
                 ELSE 50 END AS iv_rank,
            iv_t.iv_today, iv_s.iv_52w_avg,
            g.gex_billions, p.pcr_5d, p.pcr_10d,
            CASE WHEN p.pcr_5d < p.pcr_10d THEN 1 ELSE 0 END AS pcr_falling,
            ISNULL(o.oi_sweep_flag, 0) AS oi_sweep_flag,
            CASE WHEN l.days_to_earnings BETWEEN 0 AND 7 THEN 1 ELSE 0 END AS earnings_imminent,
            ISNULL(ibt.iv_call, 0) - ISNULL(ibt.iv_put, 0) AS iv_call_put_spread
        FROM latest l
        LEFT JOIN iv_stats  iv_s ON iv_s.Symbol = l.Symbol
        LEFT JOIN iv_today  iv_t ON iv_t.Symbol = l.Symbol
        LEFT JOIN gex       g    ON g.Symbol    = l.Symbol
        LEFT JOIN pcr_trend p    ON p.Symbol    = l.Symbol
        LEFT JOIN oi_sweep  o    ON o.Symbol    = l.Symbol
        LEFT JOIN iv_by_type ibt ON ibt.Symbol  = l.Symbol
    """
    params = [start, as_of]   # base window only — per-symbol dates handle the rest

    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=params)
    return df.set_index("Symbol")


# ── Price features ────────────────────────────────────────────────────────────

def get_price_features(symbols: list[str], as_of: Optional[date] = None,
                       lookback_days: int = 252,
                       symbols_filter: Optional[list] = None) -> pd.DataFrame:
    """
    Technical features from StockPriceHistory.
    Returns one row per symbol: OBV slope, VPT slope, RS vs SPY,
    HV20 contraction, volume expansion, 52W position, SMA positions.
    """
    as_of   = as_of or date.today()
    start   = as_of - timedelta(days=lookback_days)
    # Use symbols_filter if provided (training mode)
    target  = symbols_filter if symbols_filter else symbols
    sym_csv = ",".join(f"'{s}'" for s in target) + ",'SPY','VIX','^VIX','$VIX'"

    sql = f"""
        SELECT Symbol, PriceDate, ClosePrice, Volume, HV20, AvgIV,
               HighPrice, LowPrice, OpenPrice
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

    # VIX slope — market-level fear direction (same for all stocks on this date)
    vix_raw = raw[raw.Symbol.isin(["VIX", "^VIX", "$VIX"])].set_index("PriceDate")["ClosePrice"].sort_index()
    vix_slope_5d = 0.0
    if len(vix_raw) >= 6:
        vix_slope_5d = float((vix_raw.iloc[-1] - vix_raw.iloc[-6]) / 5.0)

    for sym, grp in raw[raw.Symbol.isin(["SPY","VIX","^VIX","$VIX"]) == False].groupby("Symbol"):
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

        # ── Returns ─────────────────────────────────────────────────────────
        ret_1d = (close.iloc[-1] / close.iloc[-2]  - 1) if len(close) >= 2  else 0.0
        ret_1m = (close.iloc[-1] / close.iloc[-22] - 1) if len(close) >= 22 else 0.0  # 21 trading days = 1 month
        ret_5d = (close.iloc[-1] / close.iloc[-6]  - 1) if len(close) >= 6  else 0.0

        # ── 3-Month Return (63-day momentum, Jegadeesh & Titman) ────────────
        ret_3m = (close.iloc[-1] / close.iloc[-64] - 1) if len(close) >= 64 else 0.0

        # ── Bollinger Band Width (squeeze indicator) ─────────────────────────
        sma20_bb = close.tail(20).mean()
        std20_bb = close.tail(20).std()
        upper_bb = sma20_bb + 2 * std20_bb
        lower_bb = sma20_bb - 2 * std20_bb
        bb_width = (upper_bb - lower_bb) / (sma20_bb + 1e-9)

        # ── OHLC-based features (True Range, candle shape, ATR14) ────────────
        high   = g["HighPrice"].ffill()
        low    = g["LowPrice"].ffill()
        open_  = g["OpenPrice"].ffill()

        # True daily range as % of close (daily volatility signal)
        range_pct = 0.0
        atr14_true = 0.0
        upper_shadow = 0.0
        lower_shadow = 0.0
        candle_body  = 0.0
        atr14_ratio  = 1.0   # today's range vs 14-day ATR (expansion/contraction)

        if high.notna().sum() >= 5 and low.notna().sum() >= 5:
            h = high.dropna()
            l = low.dropna()
            c = close.loc[h.index]
            prev_c = c.shift(1).dropna()
            aligned_h = h.loc[prev_c.index]
            aligned_l = l.loc[prev_c.index]
            tr_series = pd.Series(
                [max(float(ah)-float(al), abs(float(ah)-float(pc)), abs(float(al)-float(pc)))
                 for ah, al, pc in zip(aligned_h, aligned_l, prev_c)],
                index=prev_c.index
            )
            if len(tr_series) >= 14:
                atr14_true = float(tr_series.tail(14).mean())
            # Today's range
            last_h = float(h.iloc[-1]) if not h.empty else 0
            last_l = float(l.iloc[-1]) if not l.empty else 0
            last_c = float(close.iloc[-1])
            range_pct = (last_h - last_l) / (last_c + 1e-9)
            if atr14_true > 0:
                atr14_ratio = (last_h - last_l) / atr14_true

            # Candle shadows (sentiment: upper shadow = selling pressure, lower = buying)
            if open_.notna().sum() >= 1:
                last_o = float(open_.iloc[-1])
                body_top    = max(last_o, last_c)
                body_bottom = min(last_o, last_c)
                candle_body  = (body_top - body_bottom) / (last_c + 1e-9)
                upper_shadow = (last_h - body_top)    / (last_c + 1e-9)
                lower_shadow = (body_bottom - last_l) / (last_c + 1e-9)

        # ── BAB proxy (Betting Against Beta) — Frazzini & Pedersen 2014 ─────
        # bab_score = 1.0 (low beta < 0.8), 0.5 (neutral), 0.0 (high beta > 1.2)
        bab_score = 0.5
        common60 = spy.index.intersection(g.index)
        if len(common60) >= 60:
            spy_ret60 = spy.loc[common60].pct_change().tail(60).dropna()
            stk_ret60 = close.loc[common60].pct_change().tail(60).dropna()
            aligned   = spy_ret60.index.intersection(stk_ret60.index)
            if len(aligned) >= 40:
                s60, p60 = stk_ret60.loc[aligned], spy_ret60.loc[aligned]
                spy_var  = float(p60.var())
                if spy_var > 1e-9:
                    beta_60d = float(s60.cov(p60) / spy_var)
                    bab_score = 1.0 if beta_60d < 0.8 else (0.5 if beta_60d < 1.2 else 0.0)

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
            "ret_1d":             ret_1d,
            "ret_1m":             ret_1m,
            "ret_5d":             ret_5d,
            "ret_3m":             ret_3m,
            "bb_width":           bb_width,
            # OHLC-based
            "range_pct":          range_pct,
            "atr14_true":         atr14_true,
            "atr14_ratio":        atr14_ratio,
            "upper_shadow":       upper_shadow,
            "lower_shadow":       lower_shadow,
            "candle_body":        candle_body,
            # New features #48-51
            "bab_score":          bab_score,
            "vix_slope_5d":       vix_slope_5d,   # market-level, same for all
        })

    df = pd.DataFrame(results).set_index("Symbol")
    logger.info(f"Price features computed for {len(df)} symbols")
    return df


# ── ATR ───────────────────────────────────────────────────────────────────────

def get_atr(symbol: str, period: int = 14, as_of: Optional[date] = None) -> float:
    """
    Compute ATR(14) using Wilder's smoothed True Range.
    True Range = max(H-L, |H-prevC|, |L-prevC|).
    Wilder smoothing: ATR_t = (ATR_{t-1} × (N-1) + TR_t) / N
    Falls back to HV20-based estimate if OHLC unavailable, then close-diff.
    """
    import math
    as_of = as_of or date.today()
    # Fetch enough bars to seed Wilder's smoother: need period bars for seed + period more to smooth
    start = as_of - timedelta(days=period * 5)
    sql = """
        SELECT PriceDate, ClosePrice, HighPrice, LowPrice, HV20
        FROM StockPriceHistory
        WHERE Symbol = ? AND PriceDate BETWEEN ? AND ?
        ORDER BY PriceDate
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[symbol, start, as_of],
                         parse_dates=["PriceDate"])
    if df.empty:
        return 0.0

    # Primary: Wilder's smoothed ATR14 using OHLC
    ohlc = df.dropna(subset=["HighPrice", "LowPrice"]).copy()
    if len(ohlc) >= period + 1:
        prev_c = ohlc["ClosePrice"].shift(1)
        ohlc["TR"] = pd.concat([
            ohlc["HighPrice"].astype(float) - ohlc["LowPrice"].astype(float),
            (ohlc["HighPrice"].astype(float) - prev_c.astype(float)).abs(),
            (ohlc["LowPrice"].astype(float)  - prev_c.astype(float)).abs(),
        ], axis=1).max(axis=1)
        tr = ohlc["TR"].dropna().values
        if len(tr) >= period:
            # Seed: simple mean of first N bars
            atr = tr[:period].mean()
            # Wilder smoothing over remaining bars
            for t in tr[period:]:
                atr = (atr * (period - 1) + t) / period
            return round(float(atr), 4)

    # Fallback 1: HV20-based estimate (scale factor corrects close-only underestimation)
    hv20 = df["HV20"].dropna()
    if not hv20.empty and float(hv20.iloc[-1]) > 0:
        close_last = float(df["ClosePrice"].iloc[-1])
        hv_val     = float(hv20.iloc[-1])
        return round(close_last * (hv_val / 100.0) / math.sqrt(252) * 1.44, 4)

    # Fallback 2: close-to-close diff
    if len(df) < period + 1:
        return float(df["ClosePrice"].std()) if not df.empty else 0.0
    return float(df["ClosePrice"].diff().abs().tail(period).mean())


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
    # Multi-label targets
    df["t1_label"] = (df["forward_return"] > 0.03).astype(int)  # 3% threshold
    df["t2_label"] = (df["forward_return"] > 0.06).astype(int)  # 6% threshold (T2)
    df["win_label"] = df["t1_label"]   # backward compat alias
    logger.info(f"Historical outcomes: {len(df)} rows, T1 win rate={df['t1_label'].mean():.1%}, T2 win rate={df['t2_label'].mean():.1%}")
    return df


# ── AlertHistory table ────────────────────────────────────────────────────────

def create_alert_history_table():
    """Create AlertHistory table if it doesn't exist."""
    ddl = """
    IF NOT EXISTS (
        SELECT 1 FROM INFORMATION_SCHEMA.TABLES
        WHERE TABLE_NAME = 'AlertHistory'
    )
    BEGIN
        CREATE TABLE AlertHistory (
            id              INT IDENTITY(1,1) PRIMARY KEY,
            signal_date     DATE          NOT NULL,
            symbol          NVARCHAR(20)  NOT NULL,
            regime          NVARCHAR(20),
            entry_price     DECIMAL(10,4),
            stop_loss       DECIMAL(10,4),
            target1         DECIMAL(10,4),
            target2         DECIMAL(10,4),
            target3         DECIMAL(10,4),
            atr14           DECIMAL(10,4),
            risk_reward     DECIMAL(6,3),
            ml_win_prob     DECIMAL(6,4),
            conviction      DECIMAL(5,1),
            combined_score  DECIMAL(6,4),
            entry_tier      NVARCHAR(50),
            thesis          NVARCHAR(MAX),
            -- RAG aggregate fields
            rag_win_rate    DECIMAL(6,4)   NULL,
            rag_avg_return  DECIMAL(8,4)   NULL,
            rag_best        DECIMAL(8,4)   NULL,
            rag_worst       DECIMAL(8,4)   NULL,
            rag_matches     INT            NULL,
            -- T2 model probability (6% target)
            t2_prob             DECIMAL(6,4)   NULL,
            -- Outcome fields (populated by compute_outcomes)
            exit_price          DECIMAL(10,4)  NULL,
            exit_date           DATE           NULL,
            forward_return_10d  DECIMAL(8,4)   NULL,
            win_label           BIT            NULL,
            stop_hit            BIT            NULL,
            target_hit          TINYINT        NULL,
            days_held           INT            NULL,
            created_at      DATETIME DEFAULT GETDATE(),
            CONSTRAINT UQ_AlertHistory UNIQUE (signal_date, symbol)
        )
    END
    """
    # Migrate: add columns that didn't exist in earlier versions
    migrations = [
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='rag_win_rate')  ALTER TABLE AlertHistory ADD rag_win_rate   DECIMAL(6,4) NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='rag_avg_return') ALTER TABLE AlertHistory ADD rag_avg_return DECIMAL(8,4) NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='rag_best')       ALTER TABLE AlertHistory ADD rag_best       DECIMAL(8,4) NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='rag_worst')      ALTER TABLE AlertHistory ADD rag_worst      DECIMAL(8,4) NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='rag_matches')    ALTER TABLE AlertHistory ADD rag_matches    INT NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='t2_prob')        ALTER TABLE AlertHistory ADD t2_prob        DECIMAL(6,4) NULL",
        # Bear model: direction column + updated unique constraint
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='direction')    ALTER TABLE AlertHistory ADD direction    NVARCHAR(10)   NOT NULL DEFAULT 'LONG'",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='sector_name')   ALTER TABLE AlertHistory ADD sector_name  NVARCHAR(100)  NULL",
        "IF NOT EXISTS (SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS WHERE TABLE_NAME='AlertHistory' AND COLUMN_NAME='sector_signal') ALTER TABLE AlertHistory ADD sector_signal NVARCHAR(50)   NULL",
        # Drop old unique constraint (signal_date, symbol) and replace with (signal_date, symbol, direction)
        # so both a LONG and a SHORT alert can exist for the same symbol on the same day
        """
        IF EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.TABLE_CONSTRAINTS
            WHERE TABLE_NAME='AlertHistory' AND CONSTRAINT_NAME='UQ_AlertHistory'
        )
        AND NOT EXISTS (
            SELECT 1 FROM INFORMATION_SCHEMA.CONSTRAINT_COLUMN_USAGE
            WHERE TABLE_NAME='AlertHistory' AND CONSTRAINT_NAME='UQ_AlertHistory' AND COLUMN_NAME='direction'
        )
        BEGIN
            ALTER TABLE AlertHistory DROP CONSTRAINT UQ_AlertHistory;
            ALTER TABLE AlertHistory ADD CONSTRAINT UQ_AlertHistory UNIQUE (signal_date, symbol, direction);
        END
        """,
    ]
    with get_conn() as conn:
        conn.execute(ddl)
        for m in migrations:
            conn.execute(m)
        conn.commit()
    logger.info("AlertHistory table ready.")


def save_alerts(alerts: list[dict], as_of: date):
    """
    Upsert a list of alert dicts into AlertHistory.
    Uses MERGE so re-running the same date is idempotent.
    """
    if not alerts:
        return

    sql = """
    MERGE AlertHistory AS target
    USING (SELECT ? AS signal_date, ? AS symbol, ? AS direction) AS src
        ON target.signal_date = src.signal_date
       AND target.symbol      = src.symbol
       AND target.direction   = src.direction
    WHEN MATCHED THEN UPDATE SET
        regime         = ?,
        entry_price    = ?,
        stop_loss      = ?,
        target1        = ?,
        target2        = ?,
        target3        = ?,
        atr14          = ?,
        risk_reward    = ?,
        ml_win_prob    = ?,
        conviction     = ?,
        combined_score = ?,
        entry_tier     = ?,
        thesis         = ?,
        rag_win_rate   = ?,
        rag_avg_return = ?,
        rag_best       = ?,
        rag_worst      = ?,
        rag_matches    = ?,
        t2_prob        = ?,
        sector_name    = ?,
        sector_signal  = ?
    WHEN NOT MATCHED THEN INSERT
        (signal_date, symbol, direction, regime, entry_price, stop_loss, target1,
         target2, target3, atr14, risk_reward, ml_win_prob, conviction,
         combined_score, entry_tier, thesis,
         rag_win_rate, rag_avg_return, rag_best, rag_worst, rag_matches, t2_prob,
         sector_name, sector_signal)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """
    with get_conn() as conn:
        for a in alerts:
            direction = a.get("direction", "LONG")
            common = [
                a.get("regime", ""),
                a.get("entry_price"),
                a.get("stop_loss")  or a.get("stop_price"),
                a.get("target1")    or a.get("t1_price"),
                a.get("target2")    or a.get("t2_price"),
                a.get("target3")    or a.get("t3_price"),
                a.get("atr14"),
                a.get("risk_reward"),
                a.get("ml_win_prob"),
                a.get("conviction"),
                a.get("combined_score"),
                a.get("entry_tier", ""),
                (a.get("thesis") or a.get("llm_thesis", ""))[:4000],
                a.get("rag_win_rate"),
                a.get("rag_avg_return"),
                a.get("rag_best"),
                a.get("rag_worst"),
                a.get("rag_matches"),
                a.get("t2_prob"),
                a.get("sector_name", "") or "",
                a.get("sector_signal", "") or "",
            ]
            vals = ([str(as_of), a["symbol"], direction] + common +
                    [str(as_of), a["symbol"], direction] + common)
            conn.execute(sql, vals)
        conn.commit()
    logger.info(f"Saved {len(alerts)} alerts for {as_of} to AlertHistory.")


def compute_and_update_outcomes():
    """
    Day-by-day intraday outcome resolution using OHLC data.

    For each pending AlertHistory row:
    - Walks forward day-by-day through OHLC prices
    - LONG: stop hit if LowPrice <= stop_loss; T1 hit if HighPrice >= target1
    - SHORT: stop hit if HighPrice >= stop_loss; T1 hit if LowPrice <= target1
    - First event wins (stop OR target, whichever day comes first)
    - Time-stop at day 10: exit at close price, win = close > entry (LONG) or < entry (SHORT)

    Falls back to close-only logic if OHLC unavailable for that period.
    Only processes rows where signal_date is at least 10 trading days ago (14 calendar).
    """
    fetch_sql = """
        SELECT id, signal_date, symbol, entry_price, stop_loss, target1,
               ISNULL(direction, 'LONG') AS direction
        FROM AlertHistory
        WHERE win_label IS NULL
          AND signal_date <= DATEADD(day, -14, GETDATE())
    """
    ohlc_sql = """
        SELECT PriceDate, OpenPrice, HighPrice, LowPrice, ClosePrice
        FROM StockPriceHistory
        WHERE Symbol = ?
          AND PriceDate > ?
          AND PriceDate <= DATEADD(day, 20, ?)
        ORDER BY PriceDate ASC
    """
    update_sql = """
        UPDATE AlertHistory SET
            exit_price         = ?,
            exit_date          = ?,
            forward_return_10d = ?,
            win_label          = ?,
            stop_hit           = ?,
            target_hit         = ?,
            days_held          = ?
        WHERE id = ?
    """
    with get_conn() as conn:
        pending = pd.read_sql(fetch_sql, conn)
        if pending.empty:
            logger.info("No pending outcomes to compute.")
            return 0

        updated = 0
        for _, row in pending.iterrows():
            try:
                entry = float(row["entry_price"]) if row["entry_price"] else None
                stop  = float(row["stop_loss"])   if row["stop_loss"]  else None
                t1    = float(row["target1"])      if row["target1"]    else None
                if not entry or entry == 0:
                    continue

                direction  = row.get("direction", "LONG")
                sig_date   = str(row["signal_date"])

                prices = pd.read_sql(ohlc_sql, conn,
                                     params=[row["symbol"], sig_date, sig_date],
                                     parse_dates=["PriceDate"])

                if prices.empty:
                    continue

                # Limit to first 10 trading days
                prices = prices.head(10)
                has_ohlc = prices["HighPrice"].notna().any()

                exit_price  = None
                exit_date   = None
                stop_hit    = 0
                target_hit  = 0
                days_held   = len(prices)

                for day_n, day in enumerate(prices.itertuples(), start=1):
                    close = float(day.ClosePrice)
                    high  = float(day.HighPrice)  if has_ohlc and day.HighPrice == day.HighPrice else close
                    low   = float(day.LowPrice)   if has_ohlc and day.LowPrice  == day.LowPrice  else close
                    pdate = str(day.PriceDate)[:10]

                    if direction == "SHORT":
                        # Stop: price rises above stop_loss
                        if stop and high >= stop:
                            exit_price, exit_date = stop, pdate
                            stop_hit, days_held   = 1, day_n
                            break
                        # T1: price falls to target1
                        if t1 and low <= t1:
                            exit_price, exit_date = t1, pdate
                            target_hit, days_held = 1, day_n
                            break
                    else:  # LONG
                        # Stop: price falls below stop_loss
                        if stop and low <= stop:
                            exit_price, exit_date = stop, pdate
                            stop_hit, days_held   = 1, day_n
                            break
                        # T1: price rises to target1
                        if t1 and high >= t1:
                            exit_price, exit_date = t1, pdate
                            target_hit, days_held = 1, day_n
                            break
                else:
                    # Time-stop: use day-10 close
                    last = prices.iloc[-1]
                    exit_price = float(last["ClosePrice"])
                    exit_date  = str(last["PriceDate"])[:10]

                if exit_price is None:
                    continue

                fwd_ret = (exit_price - entry) / entry
                if direction == "SHORT":
                    fwd_ret = -fwd_ret   # negative return = stock fell = positive for short P&L
                    win = 1 if (target_hit or (not stop_hit and exit_price < entry)) else 0
                else:
                    win = 1 if (target_hit or (not stop_hit and exit_price > entry)) else 0

                conn.execute(update_sql, [
                    round(exit_price, 4), exit_date,
                    round((float(prices.iloc[-1]["ClosePrice"]) - entry) / entry, 4),  # true 10d return
                    win, stop_hit, target_hit, int(days_held), int(row["id"])
                ])
                updated += 1
            except Exception as ex:
                logger.debug(f"Outcome compute error {row['symbol']} {row['signal_date']}: {ex}")

        conn.commit()
    logger.info(f"Updated {updated} alert outcomes (intraday OHLC method).")
    return updated


def get_most_recent_picks(max_days_back: int = 7, direction: str = "LONG") -> tuple[str, list[dict]]:
    """
    Return (signal_date_str, list_of_alert_dicts) for the most recent date
    that has alerts in AlertHistory.  Used as fallback for Today's Picks.
    Returns ("", []) if nothing found.
    """
    sql = """
        SELECT TOP 1 signal_date
        FROM AlertHistory
        WHERE signal_date <= CAST(GETDATE() AS DATE)
          AND ISNULL(direction,'LONG') = ?
        ORDER BY signal_date DESC
    """
    detail_sql = """
        SELECT signal_date, symbol, regime,
               ISNULL(direction,'LONG') AS direction,
               entry_price, stop_loss,
               target1, target2, target3, risk_reward,
               ml_win_prob, t2_prob, conviction, combined_score,
               entry_tier, thesis,
               rag_win_rate, rag_avg_return, rag_best, rag_worst, rag_matches,
               ISNULL(sector_name,'')   AS sector_name,
               ISNULL(sector_signal,'') AS sector_signal
        FROM AlertHistory
        WHERE signal_date = ?
          AND ISNULL(direction,'LONG') = ?
        ORDER BY combined_score DESC
    """
    try:
        with get_conn() as conn:
            row = conn.execute(sql, [direction]).fetchone()
            if not row:
                return ("", [])
            sig_date = str(row[0])
            cutoff = (date.today() - timedelta(days=max_days_back)).isoformat()
            if sig_date < cutoff:
                return ("", [])   # too old to be useful
            df = pd.read_sql(detail_sql, conn, params=[sig_date, direction])
        records = df.where(pd.notna(df), None).to_dict("records")
        # Normalise types for JSON
        import numpy as np
        clean = []
        for rec in records:
            row_clean = {}
            for k, v in rec.items():
                if isinstance(v, np.integer):
                    row_clean[k] = int(v)
                elif isinstance(v, np.floating):
                    row_clean[k] = None if np.isnan(v) else float(v)
                elif isinstance(v, np.bool_):
                    row_clean[k] = bool(v)
                elif hasattr(v, "isoformat"):
                    row_clean[k] = str(v)
                else:
                    row_clean[k] = v
            clean.append(row_clean)
        return (sig_date, clean)
    except Exception as ex:
        logger.debug(f"get_most_recent_picks error: {ex}")
        return ("", [])


def get_recently_alerted_symbols(as_of: date, lookback_days: int = 5) -> set:
    """
    Return set of symbols that had an open/unresolved alert in the last N trading days.
    Used to suppress repeat alerts (correlated losses prevention).
    """
    from datetime import timedelta
    cutoff = as_of - timedelta(days=lookback_days * 2)  # calendar days buffer for weekends
    sql = """
        SELECT DISTINCT symbol
        FROM AlertHistory
        WHERE signal_date >= ?
          AND signal_date < ?
          AND win_label IS NULL
    """
    try:
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[cutoff, as_of])
        return set(df["symbol"].str.upper().tolist())
    except Exception as ex:
        logger.debug(f"get_recently_alerted_symbols error: {ex}")
        return set()


def get_bear_historical_outcomes(lookback_days: int = 365) -> pd.DataFrame:
    """
    Same as get_historical_outcomes() but adds bear labels for short-model training.
    bear_label  = 1 if forward_return < -0.03 (stock dropped 3% in 10 days)
    bear_t2_label = 1 if forward_return < -0.06 (dropped 6%)
    """
    df = get_historical_outcomes(lookback_days)
    df["bear_label"]    = (df["forward_return"] < -0.03).astype(int)
    df["bear_t2_label"] = (df["forward_return"] < -0.06).astype(int)
    logger.info(
        f"Bear outcomes: {len(df)} rows | "
        f"bear win rate={df['bear_label'].mean():.1%} | "
        f"bear T2 rate={df['bear_t2_label'].mean():.1%}"
    )
    return df


def get_alert_frequency_features(symbols: list[str], as_of: date) -> pd.DataFrame:
    """
    For each symbol, compute two multi-day correlation features as of `as_of`:
      prior_alerts_30d      — how many times this symbol was alerted in the 30 days
                              BEFORE as_of (0 = first-time signal)
      days_since_last_alert — calendar days since most recent prior alert
                              (999 if no prior alert exists)

    These capture the research finding that 2 prior alerts → 87.8% win rate
    and consecutive-day signals → 88.4% win rate vs 72.4% for one-offs.

    Returns DataFrame indexed by Symbol with both columns filled (0 / 999 defaults).
    """
    if not symbols:
        return pd.DataFrame(columns=["prior_alerts_30d", "days_since_last_alert"])

    placeholders = ",".join(["?"] * len(symbols))
    sql = f"""
        SELECT
            symbol,
            COUNT(*)                                    AS prior_alerts_30d,
            DATEDIFF(day, MAX(signal_date), ?)          AS days_since_last_alert
        FROM AlertHistory
        WHERE symbol IN ({placeholders})
          AND signal_date < ?
          AND signal_date >= DATEADD(day, -30, ?)
        GROUP BY symbol
    """
    # params: as_of (for DATEDIFF), symbols..., as_of (upper bound), as_of (lower bound)
    params = [as_of] + symbols + [as_of, as_of]
    try:
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=params, index_col="symbol")
    except Exception as ex:
        logger.debug(f"get_alert_frequency_features error: {ex}")
        df = pd.DataFrame(columns=["prior_alerts_30d", "days_since_last_alert"])

    # Symbols with no prior alerts get defaults — deduplicate index to prevent join explosion
    unique_syms = list(dict.fromkeys(s.upper() for s in symbols))
    result = pd.DataFrame(index=unique_syms)
    result.index.name = "symbol"
    result["prior_alerts_30d"]      = df["prior_alerts_30d"].reindex(result.index).fillna(0).astype(int)
    result["days_since_last_alert"] = df["days_since_last_alert"].reindex(result.index).fillna(999).astype(int)
    return result


# Sector code ↔ ETF mapping (mirrors _SECTOR_CODES, used for rotation lookups)
SECTOR_CODE_TO_ETF = {
    1: "XLK", 2: "XLV", 3: "XLY", 4: "XLF",  5: "XLE",
    6: "XLI", 7: "XLC", 8: "XLB", 9: "XLP", 10: "XLRE", 11: "XLU",
}

# Sector → integer encoding (stable, known sectors)
_SECTOR_CODES = {
    "Information Technology": 1,
    "Health Care":             2,
    "Consumer Discretionary":  3,
    "Financials":              4,
    "Energy":                  5,
    "Industrials":             6,
    "Communication Services":  7,
    "Materials":               8,
    "Consumer Staples":        9,
    "Real Estate":            10,
    "Utilities":              11,
}

def get_sector_features(symbols: list[str]) -> pd.DataFrame:
    """
    Map each symbol to a numeric sector code from StockSectors table.
    Unknown sectors → 0.
    """
    if not symbols:
        return pd.DataFrame(columns=["sector_code"])
    placeholders = ",".join("?" * len(symbols))
    sql = f"SELECT Symbol, Sector FROM StockSectors WHERE Symbol IN ({placeholders})"
    try:
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[s.upper() for s in symbols])
        df["sector_code"] = df["Sector"].map(_SECTOR_CODES).fillna(0).astype(int)
        df = df.set_index("Symbol")[["sector_code"]]
    except Exception as ex:
        logger.debug(f"get_sector_features error: {ex}")
        df = pd.DataFrame(columns=["sector_code"])

    unique_syms = list(dict.fromkeys(s.upper() for s in symbols))
    result = pd.DataFrame(index=unique_syms)
    result.index.name = "Symbol"
    result["sector_code"] = df["sector_code"].reindex(result.index).fillna(0).astype(int)
    return result


# ── Shared market signal tables (written by C:\Claude\Projects\shared\market_data_engine.py) ──

def _vix_level_bucket(as_of: Optional[date] = None) -> int:
    """Return VIX level bucket: 0=calm(<15), 1=normal(15-20), 2=elevated(20-25), 3=fear(>25)."""
    as_of = as_of or date.today()
    try:
        sql = """
            SELECT TOP 1 ClosePrice FROM StockPriceHistory
            WHERE Symbol IN ('VIX','^VIX','$VIX') AND PriceDate <= ?
            ORDER BY PriceDate DESC
        """
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[as_of])
        if not df.empty:
            v = float(df["ClosePrice"].iloc[0])
            if v < 15: return 0
            if v < 20: return 1
            if v < 25: return 2
            return 3
    except Exception:
        pass
    return 1   # neutral default


def _default_regime_signals() -> dict:
    return {
        "brk_spy_slope_20d": 0.0, "iwd_iwf_slope_5d": 0.0,
        "iwd_iwf_slope_20d": 0.0, "qqq_ret_20d":       0.0,
        "sector_rs_value":   0.0, "sector_rs_growth":  0.0,
        "is_value_rotating": False, "is_transitioning": False,
        "dual_rotation":     False,
        "vix_level_bucket":  1,
    }


def get_market_regime_signals(as_of: Optional[date] = None) -> dict:
    """
    Read latest row from MarketRegimeSignal (written by shared market_data_engine).
    Returns most recent row on or before as_of. Falls back to zeros if table missing.
    """
    as_of = as_of or date.today()
    sql = """
        SELECT TOP 1
            BRK_SPY_Slope_20d, IWD_IWF_Slope_5d, IWD_IWF_Slope_20d,
            QQQ_Ret_20d, SectorRS_Value, SectorRS_Growth,
            IsValueRotating, IsTransitioning, DualRotationSignal
        FROM MarketRegimeSignal
        WHERE SignalDate <= ?
        ORDER BY SignalDate DESC
    """
    try:
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[as_of])
        if df.empty:
            return _default_regime_signals()
        r = df.iloc[0]
        return {
            "brk_spy_slope_20d": float(r["BRK_SPY_Slope_20d"] or 0),
            "iwd_iwf_slope_5d":  float(r["IWD_IWF_Slope_5d"]  or 0),
            "iwd_iwf_slope_20d": float(r["IWD_IWF_Slope_20d"] or 0),
            "qqq_ret_20d":       float(r["QQQ_Ret_20d"]        or 0),
            "sector_rs_value":   float(r["SectorRS_Value"]      or 0),
            "sector_rs_growth":  float(r["SectorRS_Growth"]     or 0),
            "is_value_rotating": bool(r["IsValueRotating"]),
            "is_transitioning":  bool(r["IsTransitioning"]),
            "dual_rotation":     bool(r["DualRotationSignal"]),
            "vix_level_bucket":  _vix_level_bucket(as_of),
        }
    except Exception as ex:
        logger.debug(f"get_market_regime_signals error: {ex}")
        return _default_regime_signals()


def get_sector_rotation_signals(as_of: Optional[date] = None) -> pd.DataFrame:
    """
    Read all 11 sector ETF rows from SectorRotationSignal for the most recent date
    on or before as_of. Returns DataFrame indexed by ETFSymbol.
    Columns: RSvsSPY_5d, RSvsSPY_20d, RSMomentum, PCR_NearTerm, SectorSignal, VolumeDryUp.
    Falls back to empty DataFrame if table missing or no data.
    """
    as_of = as_of or date.today()
    sql = """
        SELECT ETFSymbol, RSvsSPY_5d, RSvsSPY_20d, RSMomentum,
               PCR_NearTerm, SectorSignal, VolumeDryUp
        FROM SectorRotationSignal
        WHERE SignalDate = (
            SELECT MAX(SignalDate) FROM SectorRotationSignal WHERE SignalDate <= ?
        )
    """
    try:
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[as_of])
        if df.empty:
            return pd.DataFrame()
        return df.set_index("ETFSymbol")
    except Exception as ex:
        logger.debug(f"get_sector_rotation_signals error: {ex}")
        return pd.DataFrame()


def get_alert_history(days: int = 180, direction: str = "LONG") -> pd.DataFrame:
    """Return AlertHistory rows for the last N days, newest first."""
    cutoff = date.today() - timedelta(days=days)
    sql = """
        SELECT
            signal_date, symbol, regime, ISNULL(direction,'LONG') AS direction,
            entry_price,
            stop_loss, target1, target2, target3,
            risk_reward, ml_win_prob, t2_prob, conviction, combined_score,
            entry_tier, thesis,
            rag_win_rate, rag_avg_return, rag_best, rag_worst, rag_matches,
            exit_price, exit_date, forward_return_10d,
            win_label, stop_hit, target_hit, days_held
        FROM AlertHistory
        WHERE signal_date >= ?
          AND ISNULL(direction,'LONG') = ?
        ORDER BY signal_date DESC, combined_score DESC
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[cutoff, direction])
    return df


def get_winrate_stats() -> dict:
    """Aggregate win rate statistics from AlertHistory, split by direction."""
    sql = """
        SELECT
            ISNULL(direction,'LONG')                        AS direction,
            COUNT(*)                                        AS total_alerts,
            SUM(CASE WHEN win_label IS NOT NULL THEN 1 ELSE 0 END) AS with_outcomes,
            SUM(CAST(win_label AS INT))                     AS wins,
            AVG(forward_return_10d)                         AS avg_return,
            AVG(CAST(win_label AS FLOAT))                   AS win_rate,
            AVG(ml_win_prob)                                AS avg_ml_prob,
            AVG(risk_reward)                                AS avg_rr,
            SUM(CASE WHEN regime='BULL'     AND win_label=1 THEN 1 ELSE 0 END) AS bull_wins,
            SUM(CASE WHEN regime='BULL'     AND win_label IS NOT NULL THEN 1 ELSE 0 END) AS bull_total,
            SUM(CASE WHEN regime='SIDEWAYS' AND win_label=1 THEN 1 ELSE 0 END) AS sideways_wins,
            SUM(CASE WHEN regime='SIDEWAYS' AND win_label IS NOT NULL THEN 1 ELSE 0 END) AS sideways_total,
            SUM(CASE WHEN regime='RECOVERY' AND win_label=1 THEN 1 ELSE 0 END) AS recovery_wins,
            SUM(CASE WHEN regime='RECOVERY' AND win_label IS NOT NULL THEN 1 ELSE 0 END) AS recovery_total,
            SUM(CASE WHEN stop_hit=1 THEN 1 ELSE 0 END)    AS stop_hits,
            SUM(CASE WHEN target_hit>=1 THEN 1 ELSE 0 END) AS target_hits
        FROM AlertHistory
        WHERE win_label IS NOT NULL
        GROUP BY ISNULL(direction,'LONG')
    """
    with get_conn() as conn:
        rows = conn.execute(sql).fetchall()

    if not rows:
        return {"message": "No completed trades yet — run backfill first."}

    def _wr(w, t): return round(w / t, 3) if t else None

    def _parse(row):
        (_, total, with_outcomes, wins, avg_ret, win_rate, avg_ml,
         avg_rr, bull_w, bull_t, sw_w, sw_t, rec_w, rec_t,
         stop_hits, tgt_hits) = row
        return {
            "total_alerts":    int(total or 0),
            "with_outcomes":   int(with_outcomes or 0),
            "wins":            int(wins or 0),
            "win_rate":        round(float(win_rate or 0), 3),
            "avg_return_10d":  round(float(avg_ret or 0), 4),
            "avg_ml_prob":     round(float(avg_ml or 0), 3),
            "avg_risk_reward": round(float(avg_rr or 0), 2),
            "stop_hit_rate":   round((stop_hits or 0) / max(with_outcomes, 1), 3),
            "target_hit_rate": round((tgt_hits or 0) / max(with_outcomes, 1), 3),
            "by_regime": {
                "BULL":     {"win_rate": _wr(bull_w, bull_t),  "trades": int(bull_t or 0)},
                "SIDEWAYS": {"win_rate": _wr(sw_w,   sw_t),    "trades": int(sw_t or 0)},
                "RECOVERY": {"win_rate": _wr(rec_w,  rec_t),   "trades": int(rec_t or 0)},
            },
        }

    by_dir = {row[0]: _parse(row) for row in rows}
    long_s  = by_dir.get("LONG",  {})
    short_s = by_dir.get("SHORT", {})

    # Combined totals (sum counts, weighted average rates)
    def _combined():
        lt = long_s.get("with_outcomes", 0)
        st = short_s.get("with_outcomes", 0)
        tot = lt + st
        if not tot:
            return {}
        lw = long_s.get("wins", 0)
        sw_wins = short_s.get("wins", 0)
        return {
            "total_alerts":    long_s.get("total_alerts", 0) + short_s.get("total_alerts", 0),
            "with_outcomes":   tot,
            "wins":            lw + sw_wins,
            "win_rate":        round((lw + sw_wins) / tot, 3),
            "avg_return_10d":  round(
                (long_s.get("avg_return_10d", 0) * lt + short_s.get("avg_return_10d", 0) * st) / tot, 4
            ),
            "avg_ml_prob":     round(
                (long_s.get("avg_ml_prob", 0) * lt + short_s.get("avg_ml_prob", 0) * st) / tot, 3
            ),
            "avg_risk_reward": round(
                (long_s.get("avg_risk_reward", 0) * lt + short_s.get("avg_risk_reward", 0) * st) / tot, 2
            ),
            "stop_hit_rate":   round(
                ((long_s.get("stop_hit_rate", 0) * lt) + (short_s.get("stop_hit_rate", 0) * st)) / tot, 3
            ),
            "target_hit_rate": round(
                ((long_s.get("target_hit_rate", 0) * lt) + (short_s.get("target_hit_rate", 0) * st)) / tot, 3
            ),
            "by_regime": long_s.get("by_regime", {}),  # regime breakdown from LONG side
        }

    combined = _combined()
    return {
        **combined,   # top-level keys stay backward-compatible (combined totals)
        "long":  long_s,
        "short": short_s,
    }
