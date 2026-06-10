"""
SmartSwingAgent — Feature Fusion Engine
Merges price features + options features into one flat DataFrame
ready for LightGBM scoring and RAG embedding.
"""

import logging
import warnings
from datetime import date
from typing import Optional

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=FutureWarning, message="Downcasting object dtype")

from .config import TIER2_TOP_N
from .db import (get_universe, get_price_features, get_options_features,
                 get_alert_frequency_features, get_sector_features,
                 get_market_regime_signals, get_sector_rotation_signals,
                 SECTOR_CODE_TO_ETF)

logger = logging.getLogger(__name__)

# All 38 features used by LightGBM — must be in this exact order
# IMPORTANT: new features are APPENDED to end — never insert in the middle
FEATURE_COLS = [
    # Price features
    "obv_slope_5", "obv_slope_10", "vpt_slope",
    "rs_slope", "hv20", "hv20_contraction",
    "vol_expansion", "w52_position", "dist_52w_high",
    "price_vs_sma20", "price_vs_sma50", "price_vs_sma200",
    "ret_1m", "ret_5d",
    # Options features
    "iv_rank", "iv_today", "iv_52w_avg",
    "gex_billions",
    "pcr_5d", "pcr_10d", "pcr_falling",
    "oi_sweep_flag",
    "rel_volume", "days_to_earnings", "earnings_imminent",
    # Derived ratios
    "iv_hv_ratio",         # IV / HV20 — divergence signal
    "obv_vpt_agree",       # OBV and VPT both positive?
    "rs_positive",         # RS slope > 0?
    "gex_positive",        # GEX > 0 (dealers long gamma)?
    "pcr_low",             # PCR < 0.7 (call heavy = bullish)?
    "vol_above_avg",       # relative volume > 1.5?
    "iv_compressed",       # IV rank < 25 (compressed = breakout fuel)?
    "near_52w_high",       # within 10% of 52W high?
    "strong_obv",          # OBV slope > 0.5?
    "base_score",          # composite: hv_contraction + obv_strength
    # NEW — appended to preserve positional indexing of existing model
    "ret_3m",              # 63-day return: 3-month momentum (Jegadeesh & Titman)
    "bb_width",            # (upper - lower) / sma20: Bollinger squeeze indicator
    "iv_call_put_spread",  # avg call IV - avg put IV (Cremers & Weinbaum 2010)
    # Multi-day correlation features (research: prior alerts → higher win rate)
    "prior_alerts_30d",       # # times this symbol alerted in last 30d (0=first-time)
    "days_since_last_alert",  # calendar days since last alert (999=never seen before)
    # OHLC-based features (appended after OHLC added to StockPriceHistory)
    "range_pct",              # (High - Low) / Close — today's daily range as % of price
    "atr14_true",             # True ATR14: Wilder smoothed True Range (H-L-prevC)
    "atr14_ratio",            # today's range / ATR14 — expansion (>1) or contraction (<1)
    "upper_shadow",           # (High - max(O,C)) / Close — selling pressure candle wick
    "lower_shadow",           # (min(O,C) - Low) / Close — buying pressure candle wick
    "candle_body",            # |Close - Open| / Close — conviction of the day's move
    # Sector encoding
    "sector_code",            # 1=IT 2=HC 3=CD 4=Fin 5=Energy 6=Ind 7=Comm 8=Mat 9=Stap 10=RE 11=Util
    # NEW — market-level rotation + per-stock sector context (appended, positional order preserved)
    "bab_score",              # #48: 1.0=low beta(<0.8), 0.5=neutral, 0.0=high beta(>1.2) — Frazzini & Pedersen
    "brk_spy_slope_20d",      # #49: BRK-B/SPY ratio 20d slope — value rotation signal (market-level)
    "iwd_iwf_slope_5d",       # #50: IWD/IWF ratio 5d slope — ETF flow confirmation (market-level)
    "vix_slope_5d",           # #51: VIX 5d direction — fear accelerating(+) or unwinding(-) (market-level)
    "stock_sector_rs_20d",    # #52: this stock's sector ETF RS vs SPY 20d — Moskowitz & Grinblatt 1999
    "stock_sector_pcr",       # #53: this stock's sector ETF near-term put/call ratio
    # NEW — appended; requires model retrain to activate
    "ret_1d",                 # #54: 1-day return (today/yesterday close) — overnight momentum
    "vix_level_bucket",       # #55: VIX absolute level: 0=<15 (calm), 1=15-20, 2=20-25, 3=>25 (fear)
    "is_opex_day",            # #56: 1 if signal_date is monthly OpEx Friday ±1 day
    "regime_code",            # #57: 1=BULL 2=RECOVERY 3=SIDEWAYS 4=HIGH_VOL 5=BEAR — regime awareness
    # Chronos foundation model PCA embeddings (amazon/chronos-t5-tiny)
    # Captures complex temporal patterns from 60 days of price history
    # graceful: stays 0.0 if chronos-forecasting not installed
    "chronos_pc_0",           # #58: Chronos encoder PC-1 (highest variance direction)
    "chronos_pc_1",           # #59: Chronos encoder PC-2
    "chronos_pc_2",           # #60: Chronos encoder PC-3
    "chronos_pc_3",           # #61: Chronos encoder PC-4
    "chronos_pc_4",           # #62: Chronos encoder PC-5
    "chronos_pc_5",           # #63: Chronos encoder PC-6
    "chronos_pc_6",           # #64: Chronos encoder PC-7
    "chronos_pc_7",           # #65: Chronos encoder PC-8
]


def build_feature_matrix(as_of: Optional[date] = None,
                         symbols_filter: Optional[list] = None) -> pd.DataFrame:
    """
    Full pipeline: universe → price features → options features → merge → derived.
    Returns DataFrame indexed by Symbol with all FEATURE_COLS columns.

    symbols_filter: if provided, skip full universe load and only query these symbols.
                    Used during training to avoid loading 6000+ symbols per date.
    """
    as_of = as_of or date.today()

    # Step 1: Universe (skip if caller already knows which symbols they need)
    if symbols_filter:
        symbols  = symbols_filter
        universe = None
    else:
        logger.info(f"Building feature matrix for {as_of}")
        universe = get_universe(as_of)
        if universe.empty:
            logger.warning("Empty universe — no data for today?")
            return pd.DataFrame()
        symbols = universe["Symbol"].tolist()
        logger.info(f"  Universe: {len(symbols)} symbols")

    # Step 2: Price features (local computation, free)
    price_df = get_price_features(symbols, as_of, symbols_filter=symbols_filter)
    if not symbols_filter:
        logger.info(f"  Price features: {len(price_df)} symbols")

    # Step 3: Options features (from BestOptions SQL)
    opts_df = get_options_features(symbols, as_of, symbols_filter=symbols_filter)
    if not symbols_filter:
        logger.info(f"  Options features: {len(opts_df)} symbols")

    # Step 3b: Multi-day alert frequency features from AlertHistory
    freq_df = get_alert_frequency_features(symbols, as_of)

    # Step 3c: Sector encoding
    sector_df = get_sector_features(symbols)

    # Step 3d: Shared market signals (from market_data_engine → MarketRegimeSignal)
    mkt = get_market_regime_signals(as_of)

    # Step 3e: Sector rotation signals (from market_data_engine → SectorRotationSignal)
    sec_rot = get_sector_rotation_signals(as_of)

    # Step 4: Merge price + options + freq + sector
    df = price_df.join(opts_df, how="inner")
    df = df.join(freq_df, how="left")
    # Sector join: price_df uses upper-case Symbol index; sector uses upper-case too
    df = df.join(sector_df.rename_axis(None), how="left")

    # Step 4b: Inject market-level signals as constant columns (same value for all rows)
    df["brk_spy_slope_20d"] = mkt["brk_spy_slope_20d"]
    df["iwd_iwf_slope_5d"]  = mkt["iwd_iwf_slope_5d"]

    # Step 4c: Per-stock sector RS and PCR — map sector_code → ETF → rotation data
    if not sec_rot.empty and "sector_code" in df.columns:
        def _lookup_sector_rs(sc):
            etf = SECTOR_CODE_TO_ETF.get(int(sc) if sc == sc else 0)
            if etf and etf in sec_rot.index:
                return float(sec_rot.loc[etf, "RSvsSPY_20d"] or 0)
            return 0.0

        def _lookup_sector_pcr(sc):
            etf = SECTOR_CODE_TO_ETF.get(int(sc) if sc == sc else 0)
            if etf and etf in sec_rot.index:
                v = sec_rot.loc[etf, "PCR_NearTerm"]
                return float(v) if v is not None and v == v else 1.0
            return 1.0   # neutral fallback

        df["stock_sector_rs_20d"] = df["sector_code"].apply(_lookup_sector_rs)
        df["stock_sector_pcr"]    = df["sector_code"].apply(_lookup_sector_pcr)
    else:
        df["stock_sector_rs_20d"] = 0.0
        df["stock_sector_pcr"]    = 1.0

    # Add universe metadata (only in live mode — training filter mode skips full universe)
    if universe is not None:
        univ_idx = universe.set_index("Symbol")
        # Note: get_universe() returns price_raw (StockPriceHistory close) and
        # options_stock_price (BestOptions.StockPrice, may be stale).
        # price_raw is already the authoritative price column — no need to alias StockPrice.
        univ_cols = ["DaysToEarnings", "PutCallRatio", "StockChange", "RelativeVolume", "price_raw"]
        # Keep only columns that exist (options_stock_price dropped from join)
        univ_cols = [c for c in univ_cols if c in univ_idx.columns]
        df = df.join(univ_idx[univ_cols].rename(columns={
            "DaysToEarnings": "dte_raw",
            "PutCallRatio":   "pcr_raw",
            "StockChange":    "stock_change_pct",
            "RelativeVolume": "rel_vol_raw",
        }), how="left")

    # Step 5: Derived binary / ratio features
    df["iv_hv_ratio"]    = df["iv_today"] / (df["hv20"] + 1e-9)
    df["obv_vpt_agree"]  = ((df["obv_slope_5"] > 0) & (df["vpt_slope"] > 0)).astype(int)
    df["rs_positive"]    = (df["rs_slope"] > 0).astype(int)
    df["gex_positive"]   = (df["gex_billions"] > 0).astype(int)
    df["pcr_low"]        = (df["pcr_5d"] < 0.7).astype(int)
    df["vol_above_avg"]  = (df["vol_expansion"] > 1.5).astype(int)
    df["iv_compressed"]  = (df["iv_rank"] < 25).astype(int)
    df["near_52w_high"]  = (df["dist_52w_high"] < 0.10).astype(int)
    df["strong_obv"]     = (df["obv_slope_5"] > 0.5).astype(int)
    df["base_score"]     = (df["hv20_contraction"] + df["strong_obv"]).clip(0, 2) / 2.0

    # Step 5b: New candidate features (#54-56) — computed here, model uses after retrain
    # ret_1d: already in price_df as close.diff().iloc[-1] / close.shift(1).iloc[-1]
    # (price_df "ret_1d" column is added in db.get_price_features)
    # vix_level_bucket and is_opex_day are market/date-level, inject as constants
    _vix_level = mkt.get("vix_level_bucket", 1)
    df["vix_level_bucket"] = _vix_level

    # OpEx Friday = 3rd Friday of each month; flag ±1 trading day
    from datetime import timedelta
    def _opex_friday(y: int, m: int):
        import calendar
        d = 1
        while True:
            if calendar.weekday(y, m, d) == 4:  # first Friday
                break
            d += 1
        return date(y, m, d + 14)  # 3rd Friday = first + 2 weeks

    _opex = _opex_friday(as_of.year, as_of.month)
    df["is_opex_day"] = 1.0 if abs((as_of - _opex).days) <= 1 else 0.0

    # Step 5c: Chronos foundation model embeddings (#58-65)
    # Fetches 60-day price history, runs Chronos encoder, applies saved PCA
    # Graceful: if chronos not installed or PCA not fitted, columns stay 0.0 (filled in Step 6)
    try:
        from .chronos_features import get_chronos_embeddings
        chronos_df = get_chronos_embeddings(list(df.index), as_of)
        if not chronos_df.empty:
            df = df.join(chronos_df, how="left")
    except Exception as _ce:
        logger.debug("Chronos embedding step skipped: %s", _ce)

    # Feature #57: regime_code — numeric encoding so LightGBM learns per-regime thresholds
    try:
        from .regime import detect_regime, Regime
        _regime_obj = detect_regime(as_of)
        _regime_map = {
            Regime.BULL:     1.0,
            Regime.RECOVERY: 2.0,
            Regime.SIDEWAYS: 3.0,
            Regime.HIGH_VOL: 4.0,
            Regime.BEAR:     5.0,
        }
        df["regime_code"] = float(_regime_map.get(_regime_obj.regime, 3.0))
    except Exception:
        df["regime_code"] = 3.0  # default: SIDEWAYS (conservative)

    # Step 6: Fill NaN with median (never drop rows — LightGBM handles some NaN)
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median()).infer_objects(copy=False)
        else:
            df[col] = 0.0

    # Keep entry_price alongside features for stop/target calculation in alerts.
    # Priority: price_raw = actual close from StockPriceHistory (authoritative).
    # stock_price = BestOptions.StockPrice (may be stale if options data is old).
    price_col = None
    for candidate in ("price_raw", "close", "stock_price"):
        if candidate in df.columns:
            price_col = candidate
            break
    if price_col:
        df["entry_price"] = df[price_col]

    keep_cols = FEATURE_COLS + (["entry_price"] if price_col else [])
    df = df[[c for c in keep_cols if c in df.columns]]
    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0

    if not symbols_filter:
        logger.info(f"Feature matrix: {df.shape[0]} symbols × {len(FEATURE_COLS)} features")
    return df


def feature_to_text(symbol: str, features: pd.Series, outcome: Optional[dict] = None) -> str:
    """
    Convert a feature row to a natural language string for RAG embedding.
    This is what gets stored in ChromaDB as a searchable pattern document.
    """
    lines = [
        f"Symbol: {symbol}",
        f"IV Rank: {features.get('iv_rank', 0):.0f} ({'low/compressed' if features.get('iv_rank', 50) < 30 else 'elevated'})",
        f"GEX: {'positive' if features.get('gex_positive', 0) else 'negative'} "
        f"({features.get('gex_billions', 0):+.2f}B) — "
        f"dealers {'stabilizing' if features.get('gex_positive', 0) else 'amplifying'} moves",
        f"OBV slope (5d): {features.get('obv_slope_5', 0):+.2f} ({'rising' if features.get('obv_slope_5', 0) > 0 else 'falling'})",
        f"VPT slope: {features.get('vpt_slope', 0):+.2f}",
        f"OBV+VPT agreement: {'YES' if features.get('obv_vpt_agree', 0) else 'NO'}",
        f"RS vs SPY: {features.get('rs_slope', 0):+.3f} ({'outperforming' if features.get('rs_slope', 0) > 0 else 'lagging'})",
        f"HV20 contraction: {'YES' if features.get('hv20_contraction', 0) else 'NO'} (HV20={features.get('hv20', 0):.1f}%)",
        f"Volume expansion: {features.get('vol_expansion', 1):.1f}x average",
        f"52W position: {features.get('w52_position', 0):.0%} ({features.get('dist_52w_high', 0):.1%} from high)",
        f"Put/Call Ratio: {features.get('pcr_5d', 1):.2f} ({'falling/bullish' if features.get('pcr_falling', 0) else 'rising/bearish'})",
        f"OI sweep detected: {'YES' if features.get('oi_sweep_flag', 0) else 'NO'}",
        f"1M return: {features.get('ret_1m', 0):+.1%}",
        f"3M return: {features.get('ret_3m', 0):+.1%}",
        f"Bollinger Band width: {features.get('bb_width', 0):.3f} ({'compressed' if features.get('bb_width', 0.2) < 0.1 else 'normal'})",
        f"IV call-put spread: {features.get('iv_call_put_spread', 0):+.3f} ({'call IV elevated' if features.get('iv_call_put_spread', 0) > 0 else 'put IV elevated'})",
        f"Days to earnings: {features.get('days_to_earnings', 99):.0f}",
        f"Earnings imminent: {'YES' if features.get('earnings_imminent', 0) else 'NO'}",
        f"Prior alerts (30d): {int(features.get('prior_alerts_30d', 0))} "
        f"({'repeat signal' if features.get('prior_alerts_30d', 0) > 0 else 'first-time signal'})",
        f"Days since last alert: {int(features.get('days_since_last_alert', 999))} "
        f"({'consecutive' if features.get('days_since_last_alert', 999) <= 1 else 'gap signal'})",
        f"ATR14 (True Range): {features.get('atr14_true', 0):.4f} "
        f"({'high volatility' if features.get('atr14_true', 0) > 0.03 else 'low volatility' if features.get('atr14_true', 0) < 0.01 else 'moderate volatility'})",
        f"Daily range: {features.get('range_pct', 0):.2%} of price "
        f"({'expanding' if features.get('atr14_ratio', 1) > 1.2 else 'contracting' if features.get('atr14_ratio', 1) < 0.8 else 'normal'})",
        f"Upper wick: {features.get('upper_shadow', 0):.2%} | Lower wick: {features.get('lower_shadow', 0):.2%} | Body: {features.get('candle_body', 0):.2%}",
    ]
    if outcome:
        lines += [
            f"OUTCOME: {outcome.get('forward_return', 0):+.1%} in {outcome.get('days_held', 10)} days",
            f"RESULT: {'WIN' if outcome.get('win', False) else 'LOSS'}",
            f"Stop hit: {'YES' if outcome.get('stop_hit', False) else 'NO'}",
            f"Target hit: T{outcome.get('target_hit', 0)} of 3",
        ]
    return "\n".join(lines)
