"""
SmartSwingAgent — Main Pipeline Orchestrator
Runs the full EOD pipeline: features → ML → RAG → alerts.
Called by scheduler at 3:45pm ET daily.
"""

import logging
from dataclasses import asdict
from datetime import date
from typing import Optional

from .config import TIER3_TOP_N
from .regime import detect_regime, RegimeState
from .features import build_feature_matrix
from .ml_model import get_top_candidates, load_model
from .rag import query_similar_patterns
from .alerts import build_alerts

logger = logging.getLogger(__name__)


def run_pipeline(as_of: Optional[date] = None,
                 model=None) -> dict:
    """
    Full EOD pipeline. Returns dict with alerts + regime + stats.
    """
    as_of = as_of or date.today()
    logger.info(f"=== SmartSwingAgent Pipeline — {as_of} ===")

    # Step 1: Regime
    regime = detect_regime(as_of)
    logger.info(f"Regime: {regime.regime.value} — {regime.description}")

    if not regime.fire_long_alerts:
        logger.warning(f"Regime {regime.regime.value} — pipeline halted, no alerts")
        return {
            "as_of":   str(as_of),
            "regime":  regime.regime.value,
            "regime_description": regime.description,
            "alerts":  [],
            "stats":   {"total_scored": 0, "alerts_generated": 0},
        }

    # Step 2: Features
    feat_matrix = build_feature_matrix(as_of)
    if feat_matrix.empty:
        logger.error("Empty feature matrix — check SQL Server connection")
        return {"as_of": str(as_of), "regime": regime.regime.value, "alerts": [], "stats": {}}

    # Step 3: ML scoring → top candidates
    if model is None:
        try:
            model = load_model()
        except FileNotFoundError:
            logger.warning("No trained model found — using raw feature score as proxy")
            model = None

    top_df = get_top_candidates(
        feat_matrix,
        regime_boost = regime.score_threshold_boost,
        top_n        = TIER3_TOP_N,
        model        = model,
    )
    logger.info(f"ML candidates: {len(top_df)}")

    if top_df.empty:
        return {
            "as_of":  str(as_of),
            "regime": regime.regime.value,
            "regime_description": regime.description,
            "alerts": [],
            "stats":  {"total_scored": len(feat_matrix), "alerts_generated": 0},
        }

    # Step 4: Build alerts (RAG + news + LLM + stop/target)
    alerts = build_alerts(
        scored_df   = top_df,
        regime      = regime,
        rag_query_fn= query_similar_patterns,
        as_of       = as_of,
    )

    # Serialize for API / storage
    alert_dicts = []
    for a in alerts:
        d = asdict(a)
        d["signal_date"] = str(d["signal_date"])
        d["as_of"]       = str(d["as_of"])
        # Add display fields
        d["stop_pct"]    = round(a.stop_pct * 100, 2)
        d["t1_pct"]      = round(a.t1_pct  * 100, 2)
        d["t2_pct"]      = round(a.t2_pct  * 100, 2)
        d["t3_pct"]      = round(a.t3_pct  * 100, 2)
        alert_dicts.append(d)

    result = {
        "as_of":   str(as_of),
        "regime":  regime.regime.value,
        "regime_description": regime.description,
        "regime_details": {
            "spy_close":     regime.spy_close,
            "spy_sma50":     regime.spy_sma50,
            "spy_sma200":    regime.spy_sma200,
            "vix":           regime.vix,
            "adx":           regime.adx,
            "position_size": regime.position_size_pct,
            "fire_alerts":   regime.fire_long_alerts,
        },
        "alerts": alert_dicts,
        "stats": {
            "total_in_universe": len(feat_matrix),
            "ml_candidates":     len(top_df),
            "alerts_generated":  len(alerts),
        },
    }
    logger.info(f"Pipeline complete: {len(alerts)} alerts generated")
    return result
