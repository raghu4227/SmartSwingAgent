"""
SmartSwingAgent — Market Regime Detection Engine
Classifies current market as: BULL, BEAR, HIGH_VOL, CHOPPY, or RECOVERY.
All inputs are daily data — no intraday required.
"""

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from enum import Enum
from typing import Optional

import pandas as pd
import requests

from .config import (
    FINNHUB_API_KEY,
    VIX_LOW, VIX_HIGH,
    ADX_TRENDING, ADX_CHOPPY,
)
from .db import get_conn

logger = logging.getLogger(__name__)


class Regime(str, Enum):
    BULL       = "BULL"        # SPY above both MAs, VIX < 20, ADX > 25 → full signals
    RECOVERY   = "RECOVERY"    # SPY below 200MA but above 50MA, VIX falling → max sensitivity
    SIDEWAYS   = "SIDEWAYS"    # ADX < 20 → reduce to RS rotation only
    HIGH_VOL   = "HIGH_VOL"    # VIX > 25 → halt new alerts, reduce size
    BEAR       = "BEAR"        # SPY below both MAs, VIX > 20 → ZERO long alerts


@dataclass
class RegimeState:
    regime:         Regime
    spy_close:      float
    spy_sma50:      float
    spy_sma200:     float
    vix:            float
    adx:            float
    vix_5d_change:  float
    as_of:          date
    description:    str

    # Per-regime trading rules
    @property
    def fire_long_alerts(self) -> bool:
        return self.regime not in (Regime.BEAR, Regime.HIGH_VOL)

    @property
    def position_size_pct(self) -> float:
        return {
            Regime.BULL:     1.00,
            Regime.RECOVERY: 0.75,
            Regime.SIDEWAYS: 0.50,
            Regime.HIGH_VOL: 0.25,
            Regime.BEAR:     0.00,
        }[self.regime]

    @property
    def score_threshold_boost(self) -> float:
        """Extra score % required in weak regimes."""
        return {
            Regime.BULL:     0.00,
            Regime.RECOVERY: 0.00,
            Regime.SIDEWAYS: 0.10,  # require 10% higher score
            Regime.HIGH_VOL: 0.15,
            Regime.BEAR:     0.99,  # effectively blocks all
        }[self.regime]

    @property
    def stop_atr_mult(self) -> float:
        """Tighter stops in volatile regimes."""
        return {
            Regime.BULL:     1.5,
            Regime.RECOVERY: 1.5,
            Regime.SIDEWAYS: 1.2,
            Regime.HIGH_VOL: 1.0,
            Regime.BEAR:     1.5,
        }[self.regime]

    @property
    def targets_active(self) -> list[int]:
        """Which targets to show (1=T1, 2=T2, 3=T3)."""
        return {
            Regime.BULL:     [1, 2, 3],
            Regime.RECOVERY: [1, 2, 3],
            Regime.SIDEWAYS: [1],       # T1 only in choppy
            Regime.HIGH_VOL: [1],
            Regime.BEAR:     [],
        }[self.regime]


def _get_spy_history(days: int = 220) -> pd.Series:
    """Pull SPY close prices from StockPriceHistory."""
    start = date.today() - timedelta(days=days)
    sql   = """
        SELECT PriceDate, ClosePrice
        FROM StockPriceHistory
        WHERE Symbol = 'SPY' AND PriceDate >= ?
        ORDER BY PriceDate
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[start], parse_dates=["PriceDate"])
    if df.empty:
        raise RuntimeError("SPY price history missing from StockPriceHistory table")
    return df.set_index("PriceDate")["ClosePrice"]


def _get_vix(as_of: Optional[date] = None) -> tuple[float, float]:
    """
    Fetch latest VIX close and 5-day change.
    Primary: StockPriceHistory (Symbol='VIX' if stored).
    Fallback: Finnhub quote for ^VIX.
    Returns (vix_today, vix_5d_change).
    """
    as_of  = as_of or date.today()
    start  = as_of - timedelta(days=15)

    # Try SQL first
    try:
        sql = """
            SELECT PriceDate, ClosePrice
            FROM StockPriceHistory
            WHERE Symbol IN ('VIX','^VIX','$VIX')
              AND PriceDate >= ?
            ORDER BY PriceDate DESC
        """
        with get_conn() as conn:
            df = pd.read_sql(sql, conn, params=[start], parse_dates=["PriceDate"])
        if not df.empty:
            vix_today  = df["ClosePrice"].iloc[0]
            vix_5d_ago = df["ClosePrice"].iloc[min(4, len(df)-1)]
            return float(vix_today), float(vix_today - vix_5d_ago)
    except Exception:
        pass

    # Fallback: Finnhub
    if FINNHUB_API_KEY:
        try:
            r = requests.get(
                "https://finnhub.io/api/v1/quote",
                params={"symbol": "VIX", "token": FINNHUB_API_KEY},
                timeout=10,
            )
            data = r.json()
            return float(data.get("c", 20)), float(data.get("c", 20) - data.get("pc", 20))
        except Exception:
            pass

    logger.warning("VIX not available — defaulting to 18 (calm)")
    return 18.0, 0.0


def _compute_adx(spy: pd.Series, period: int = 14) -> float:
    """Simple ADX approximation using price range changes."""
    diff = spy.diff().abs()
    adx  = diff.rolling(period).mean().iloc[-1]
    # Normalize to 0-100 scale relative to price
    adx_pct = (adx / spy.iloc[-1]) * 100 * 10   # rough scaling
    return min(float(adx_pct), 100.0)


def detect_regime(as_of: Optional[date] = None) -> RegimeState:
    """
    Main regime detection function.
    Called every 15 minutes during market hours (monitoring) and
    once at EOD (3:45pm) for signal generation decisions.
    """
    as_of = as_of or date.today()

    spy        = _get_spy_history()
    spy_close  = float(spy.iloc[-1])
    spy_sma50  = float(spy.tail(50).mean())
    spy_sma200 = float(spy.tail(200).mean()) if len(spy) >= 200 else spy_close
    vix, vix_5d_chg = _get_vix(as_of)
    adx        = _compute_adx(spy)

    # ── Classification logic (order matters — most restrictive first) ─────────

    if vix >= VIX_HIGH:
        regime = Regime.HIGH_VOL
        desc   = f"VIX={vix:.1f} ≥ {VIX_HIGH} — halting new long alerts, reduce size to 25%"

    elif spy_close < spy_sma200 and spy_close < spy_sma50:
        regime = Regime.BEAR
        desc   = (f"SPY({spy_close:.2f}) below 50MA({spy_sma50:.2f}) "
                  f"and 200MA({spy_sma200:.2f}) — ZERO long alerts")

    elif adx < ADX_CHOPPY:
        regime = Regime.SIDEWAYS
        desc   = (f"ADX={adx:.1f} < {ADX_CHOPPY} — choppy market, "
                  f"T1-only targets, top 100 RS rotation")

    elif spy_close < spy_sma200 and spy_close > spy_sma50 and vix_5d_chg < 0:
        regime = Regime.RECOVERY
        desc   = (f"SPY above 50MA but below 200MA, VIX falling ({vix_5d_chg:+.1f}) "
                  f"— early recovery, max alert sensitivity")

    else:
        regime = Regime.BULL
        desc   = (f"SPY({spy_close:.2f}) above 50MA({spy_sma50:.2f}) "
                  f"and 200MA({spy_sma200:.2f}), VIX={vix:.1f} — full signals")

    state = RegimeState(
        regime        = regime,
        spy_close     = spy_close,
        spy_sma50     = spy_sma50,
        spy_sma200    = spy_sma200,
        vix           = vix,
        adx           = adx,
        vix_5d_change = vix_5d_chg,
        as_of         = as_of,
        description   = desc,
    )
    logger.info(f"Regime: {regime.value} — {desc}")
    return state
