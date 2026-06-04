"""
SmartSwingAgent — FastAPI Backend
Serves alerts, regime state, win rate analytics, and position status.
"""

import json
import logging
import os
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..engine.pipeline import run_pipeline
from ..engine.regime import detect_regime
from ..engine.rag import get_rag_stats
from ..engine.ml_model import train as train_model

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s %(levelname)s %(name)s — %(message)s",
    handlers= [
        logging.StreamHandler(),
        logging.FileHandler("logs/api.log"),
    ],
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title       = "SmartSwingAgent API",
    description = "EOD daily swing trade alerts with ML + RAG + regime awareness",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["http://localhost:5173", "http://localhost:3000", "*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# In-memory cache of today's pipeline result
_pipeline_cache: dict = {}
_CACHE_FILE = Path("data/last_run.json")


def _load_cache() -> dict:
    if _CACHE_FILE.exists():
        try:
            return json.loads(_CACHE_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_cache(result: dict):
    _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CACHE_FILE.write_text(json.dumps(result, default=str, indent=2))


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


@app.get("/regime")
def regime():
    """Current market regime — called every 15 min by dashboard."""
    try:
        state = detect_regime()
        return {
            "regime":          state.regime.value,
            "description":     state.description,
            "spy_close":       state.spy_close,
            "spy_sma50":       state.spy_sma50,
            "spy_sma200":      state.spy_sma200,
            "vix":             state.vix,
            "vix_5d_change":   state.vix_5d_change,
            "adx":             state.adx,
            "fire_alerts":     state.fire_long_alerts,
            "position_size":   state.position_size_pct,
            "targets_active":  state.targets_active,
            "as_of":           str(state.as_of),
        }
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/alerts")
def get_alerts(as_of: Optional[str] = None):
    """
    Today's swing trade alerts. Triggers pipeline if not already run today.
    Returns cached result if called multiple times.
    """
    global _pipeline_cache

    target_date = date.fromisoformat(as_of) if as_of else date.today()

    # Return cache if same day
    if _pipeline_cache.get("as_of") == str(target_date):
        return _pipeline_cache

    # Try file cache
    file_cache = _load_cache()
    if file_cache.get("as_of") == str(target_date):
        _pipeline_cache = file_cache
        return _pipeline_cache

    # Run fresh pipeline
    logger.info(f"Running pipeline for {target_date}")
    try:
        result = run_pipeline(as_of=target_date)
        _pipeline_cache = result
        _save_cache(result)
        return result
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        raise HTTPException(500, f"Pipeline error: {str(e)}")


@app.post("/alerts/refresh")
def refresh_alerts(background_tasks: BackgroundTasks):
    """Force re-run of today's pipeline (e.g., called at 3:45pm by scheduler)."""
    global _pipeline_cache
    _pipeline_cache = {}

    def _run():
        global _pipeline_cache
        result = run_pipeline()
        _pipeline_cache = result
        _save_cache(result)
        logger.info(f"Pipeline refreshed: {len(result.get('alerts', []))} alerts")

    background_tasks.add_task(_run)
    return {"status": "pipeline started", "timestamp": datetime.utcnow().isoformat()}


@app.get("/alerts/{symbol}")
def get_alert_detail(symbol: str):
    """Detail for a specific alert from today's run."""
    cache = _pipeline_cache or _load_cache()
    alerts = cache.get("alerts", [])
    match  = [a for a in alerts if a["symbol"].upper() == symbol.upper()]
    if not match:
        raise HTTPException(404, f"{symbol} not in today's alerts")
    return match[0]


@app.get("/rag/stats")
def rag_stats():
    """ChromaDB knowledge base statistics."""
    return get_rag_stats()


@app.post("/model/train")
def trigger_training(background_tasks: BackgroundTasks):
    """Trigger ML model retraining (runs overnight via scheduler)."""
    def _train():
        try:
            metrics = train_model()
            logger.info(f"Training complete: {metrics}")
        except Exception as e:
            logger.error(f"Training error: {e}", exc_info=True)

    background_tasks.add_task(_train)
    return {"status": "training started"}


@app.get("/win-rate")
def win_rate_stats():
    """
    Historical win rate from cached pipeline runs.
    In production: query an AlertOutcomes SQL table populated nightly.
    """
    cache = _load_cache()
    alerts = cache.get("alerts", [])
    if not alerts:
        return {"message": "No data yet — run alerts first"}

    return {
        "total_alerts":    len(alerts),
        "avg_ml_win_prob": round(sum(a["ml_win_prob"] for a in alerts) / len(alerts), 3),
        "avg_conviction":  round(sum(a["conviction"] for a in alerts) / len(alerts), 1),
        "avg_rr":          round(sum(a["risk_reward"] for a in alerts) / len(alerts), 2),
        "regime":          cache.get("regime"),
        "as_of":           cache.get("as_of"),
    }
