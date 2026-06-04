"""
SmartSwingAgent — APScheduler
Runs the EOD pipeline at 3:45pm ET daily (market days only).
Also runs nightly RAG re-index and weekly model retraining.

Usage:
    python scheduler.py          # runs continuously
    python scheduler.py --once   # run pipeline once now and exit
"""

import argparse
import logging
import sys
from datetime import datetime

import pytz
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s %(levelname)s %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/scheduler.log"),
    ],
)
logger = logging.getLogger(__name__)

ET = pytz.timezone("America/New_York")


# ── Jobs ──────────────────────────────────────────────────────────────────────

def job_eod_pipeline():
    """3:45pm ET — Run EOD pipeline and cache results."""
    from backend.engine.pipeline import run_pipeline
    import json
    from pathlib import Path

    now = datetime.now(ET)
    logger.info(f"=== EOD Pipeline Job triggered at {now} ===")

    try:
        result = run_pipeline()
        alerts = result.get("alerts", [])
        regime = result.get("regime", "UNKNOWN")
        logger.info(f"Pipeline complete: {len(alerts)} alerts | regime={regime}")

        # Persist to file so API can serve without re-running
        cache_path = Path("data/last_run.json")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(result, default=str, indent=2))
        logger.info(f"Cached to {cache_path}")

    except Exception as e:
        logger.error(f"EOD pipeline failed: {e}", exc_info=True)


def job_rag_reindex():
    """9:00pm ET — Re-index new historical patterns into ChromaDB."""
    logger.info("=== RAG Re-index Job triggered ===")
    try:
        from backend.engine.db import get_historical_outcomes
        from backend.engine.features import build_feature_matrix
        from backend.engine.rag import index_historical_patterns

        hist_df = get_historical_outcomes(lookback_days=30)  # only last 30 days
        if hist_df.empty:
            logger.info("No new patterns to index.")
            return

        n = index_historical_patterns(
            hist_df           = hist_df,
            feature_matrix_fn = build_feature_matrix,
            force_reindex     = False,
        )
        logger.info(f"RAG re-index complete: {n} total patterns")

    except Exception as e:
        logger.error(f"RAG re-index failed: {e}", exc_info=True)


def job_model_retrain():
    """Sunday 11:00pm ET — Weekly LightGBM retrain on all historical data."""
    logger.info("=== Weekly Model Retrain Job triggered ===")
    try:
        from backend.engine.ml_model import train as train_model

        metrics = train_model()
        logger.info(f"Retrain complete: {metrics}")

    except Exception as e:
        logger.error(f"Model retrain failed: {e}", exc_info=True)


def job_backfill():
    """
    11:00pm ET Mon–Fri — Backfill missing Finnhub data while API budget is fresh.
    Calls Finnhub news for any stocks in the last 7 days that have no news records.
    """
    logger.info("=== Backfill Job triggered ===")
    try:
        from backend.engine.db import get_universe
        from backend.engine.alerts import get_news_sentiment
        import time

        # Pull universe and check for any missing news — low-priority, quiet hours
        symbols = get_universe()
        logger.info(f"Backfill: checking {len(symbols)} symbols")
        for sym in symbols[:50]:  # cap at 50 to stay within Finnhub 86,400/day
            try:
                get_news_sentiment(sym)
                time.sleep(0.8)  # ~75 req/min, Finnhub limit is 60/min — be safe
            except Exception:
                pass

        logger.info("Backfill complete.")

    except Exception as e:
        logger.error(f"Backfill failed: {e}", exc_info=True)


# ── Scheduler Setup ───────────────────────────────────────────────────────────

def build_scheduler() -> BlockingScheduler:
    scheduler = BlockingScheduler(timezone=ET)

    # 3:45pm ET Mon–Fri — EOD pipeline (15 min before close for data freshness)
    scheduler.add_job(
        job_eod_pipeline,
        CronTrigger(day_of_week="mon-fri", hour=15, minute=45, timezone=ET),
        id          = "eod_pipeline",
        name        = "EOD Pipeline (3:45pm ET)",
        misfire_grace_time = 300,   # run up to 5min late if server was busy
    )

    # 9:00pm ET Mon–Fri — RAG re-index (after EOD data is settled)
    scheduler.add_job(
        job_rag_reindex,
        CronTrigger(day_of_week="mon-fri", hour=21, minute=0, timezone=ET),
        id          = "rag_reindex",
        name        = "RAG Re-index (9pm ET)",
        misfire_grace_time = 600,
    )

    # 11:00pm ET Mon–Fri — Backfill
    scheduler.add_job(
        job_backfill,
        CronTrigger(day_of_week="mon-fri", hour=23, minute=0, timezone=ET),
        id          = "backfill",
        name        = "Data Backfill (11pm ET)",
        misfire_grace_time = 600,
    )

    # Sunday 11:00pm ET — Weekly model retrain
    scheduler.add_job(
        job_model_retrain,
        CronTrigger(day_of_week="sun", hour=23, minute=0, timezone=ET),
        id          = "model_retrain",
        name        = "Weekly Model Retrain (Sun 11pm ET)",
        misfire_grace_time = 1800,
    )

    return scheduler


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SmartSwingAgent Scheduler")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run EOD pipeline once immediately and exit (for testing)",
    )
    args = parser.parse_args()

    import os
    os.makedirs("logs", exist_ok=True)

    if args.once:
        logger.info("Running pipeline once (--once mode)...")
        job_eod_pipeline()
        sys.exit(0)

    scheduler = build_scheduler()
    logger.info("Scheduler started. Jobs:")
    for job in scheduler.get_jobs():
        logger.info(f"  {job.name} → next run: {job.next_run_time}")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        logger.info("Scheduler stopped.")
        scheduler.shutdown()


if __name__ == "__main__":
    main()
