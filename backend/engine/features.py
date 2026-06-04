"""
SmartSwingAgent — Feature Fusion Engine
Merges price features + options features into one flat DataFrame
ready for LightGBM scoring and RAG embedding.
"""

import logging
from datetime import date
from typing import Optional

import pandas as pd
import numpy as np

from .config import TIER2_TOP_N
from .db import get_universe, get_price_features, get_options_features

logger = logging.getLogger(__name__)

# All 35 features used by LightGBM — must be in this exact order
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
]


def build_feature_matrix(as_of: Optional[date] = None) -> pd.DataFrame:
    """
    Full pipeline: universe → price features → options features → merge → derived.
    Returns DataFrame indexed by Symbol with all FEATURE_COLS columns.
    """
    as_of = as_of or date.today()
    logger.info(f"Building feature matrix for {as_of}")

    # Step 1: Universe
    universe = get_universe(as_of)
    if universe.empty:
        logger.warning("Empty universe — no data for today?")
        return pd.DataFrame()

    symbols = universe["Symbol"].tolist()
    logger.info(f"  Universe: {len(symbols)} symbols")

    # Step 2: Price features (local computation, free)
    price_df = get_price_features(symbols, as_of)
    logger.info(f"  Price features: {len(price_df)} symbols")

    # Step 3: Options features (from BestOptions SQL)
    opts_df = get_options_features(symbols, as_of)
    logger.info(f"  Options features: {len(opts_df)} symbols")

    # Step 4: Merge
    df = price_df.join(opts_df, how="inner")

    # Add universe metadata
    univ_idx = universe.set_index("Symbol")
    df = df.join(univ_idx[["DaysToEarnings", "PutCallRatio", "StockChange",
                            "RelativeVolume", "StockPrice"]].rename(columns={
        "DaysToEarnings": "dte_raw",
        "PutCallRatio":   "pcr_raw",
        "StockChange":    "stock_change_pct",
        "RelativeVolume": "rel_vol_raw",
        "StockPrice":     "price_raw",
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

    # Step 6: Fill NaN with median (never drop rows — LightGBM handles some NaN)
    for col in FEATURE_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = 0.0

    df = df[FEATURE_COLS]
    logger.info(f"Feature matrix: {df.shape[0]} symbols × {df.shape[1]} features")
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
        f"Days to earnings: {features.get('days_to_earnings', 99):.0f}",
        f"Earnings imminent: {'YES' if features.get('earnings_imminent', 0) else 'NO'}",
    ]
    if outcome:
        lines += [
            f"OUTCOME: {outcome.get('forward_return', 0):+.1%} in {outcome.get('days_held', 10)} days",
            f"RESULT: {'WIN' if outcome.get('win', False) else 'LOSS'}",
            f"Stop hit: {'YES' if outcome.get('stop_hit', False) else 'NO'}",
            f"Target hit: T{outcome.get('target_hit', 0)} of 3",
        ]
    return "\n".join(lines)
