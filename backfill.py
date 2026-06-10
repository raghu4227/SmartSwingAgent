"""
SmartSwingAgent — Alert History Backfill
Runs a fast pipeline (ML scoring only, no LLM) for every available trading
date in StockPriceHistory and saves results to AlertHistory SQL table.
Then computes forward-return outcomes for completed trades.

Usage:
    python backfill.py                  # backfill last 180 days
    python backfill.py --days 365       # backfill last 365 days
    python backfill.py --outcomes-only  # just compute outcomes, no pipeline
"""

import argparse
import logging
import os
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import pandas as pd

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")
warnings.filterwarnings("ignore", category=FutureWarning)

os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s %(levelname)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/backfill.log"),
    ],
)
logger = logging.getLogger(__name__)


def get_available_dates(days: int) -> list[date]:
    """All trading dates available in StockPriceHistory."""
    from backend.engine.db import get_conn
    cutoff = date.today() - timedelta(days=days)
    sql = """
        SELECT DISTINCT PriceDate
        FROM StockPriceHistory
        WHERE PriceDate >= ? AND PriceDate <= GETDATE()
        ORDER BY PriceDate
    """
    with get_conn() as conn:
        df = pd.read_sql(sql, conn, params=[cutoff])
    dates = pd.to_datetime(df["PriceDate"]).dt.date.tolist()
    logger.info(f"Found {len(dates)} trading dates to backfill.")
    return dates


def get_already_backfilled(direction: str = "LONG") -> set:
    """Dates already in AlertHistory for given direction — skip to allow resume."""
    from backend.engine.db import get_conn
    try:
        with get_conn() as conn:
            df = pd.read_sql(
                "SELECT DISTINCT signal_date FROM AlertHistory WHERE ISNULL(direction,'LONG') = ?",
                conn, params=[direction]
            )
        return set(str(d) for d in df["signal_date"].tolist())
    except Exception:
        return set()


def _backfill_date(dt: date, models: dict) -> tuple[list[dict], list[dict]]:
    """
    Process one date: build features ONCE, run both long + bear pipelines.
    Returns (long_alerts, bear_alerts).

    Models dict keys: 'model', 't2_model', 'bear_model'
    All model objects are thread-safe for read-only inference.
    """
    from backend.engine.regime import detect_regime
    from backend.engine.features import build_feature_matrix
    from backend.engine.ml_model import get_top_candidates, get_bear_candidates
    from backend.engine.alerts import (
        compute_stop_targets, compute_bear_stop_targets, fuse_scores,
    )
    from backend.engine.config import MIN_RISK_REWARD

    # ── Regime ────────────────────────────────────────────────────────────────
    try:
        regime = detect_regime(dt)
    except Exception as ex:
        logger.debug(f"{dt} regime error: {ex}")
        return [], []

    # ── Feature matrix — built ONCE, shared between long + bear ───────────────
    try:
        feat_matrix = build_feature_matrix(as_of=dt)
    except Exception as ex:
        logger.debug(f"{dt} feature matrix error: {ex}")
        return [], []

    if feat_matrix.empty:
        return [], []

    long_alerts = []
    bear_alerts = []

    # ── LONG pipeline ─────────────────────────────────────────────────────────
    if regime.fire_long_alerts and models.get("model") is not None:
        try:
            top_df = get_top_candidates(
                feat_matrix,
                regime_boost = 0.0,   # no ML pre-filter boost in backfill
                top_n        = 20,
                model        = models["model"],
            )
            for sym in top_df.index:
                try:
                    row = top_df.loc[sym]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]

                    entry = None
                    for col in ("price_raw", "entry_price", "stock_price", "close"):
                        if col in top_df.columns:
                            v = top_df.loc[sym, col]
                            entry = float(v.iloc[0] if isinstance(v, pd.Series) else v)
                            break
                    if not entry or entry <= 0:
                        continue

                    st = compute_stop_targets(sym, entry, regime, dt)
                    if st["rr"] < MIN_RISK_REWARD:
                        continue

                    ml_prob = float(row["win_prob"]) if "win_prob" in row.index else 0.0
                    t2_prob = float(row["t2_prob"])  if "t2_prob"  in row.index else 0.0

                    # Use fuse_scores() consistently with live pipeline.
                    # Backfill has no RAG/LLM — both redistributed to ML (85% ML + 15% news).
                    fused = fuse_scores(ml_prob, None, 0.0, None)

                    long_alerts.append({
                        "symbol":         sym,
                        "regime":         regime.regime.value,
                        "entry_price":    round(entry, 4),
                        "stop_loss":      st["stop"],
                        "target1":        st["t1"],
                        "target2":        st["t2"],
                        "target3":        st["t3"],
                        "atr14":          st["atr14"],
                        "risk_reward":    st["rr"],
                        "ml_win_prob":    round(ml_prob, 4),
                        "t2_prob":        round(t2_prob, 4),
                        "conviction":     0.0,       # no LLM in backfill
                        "combined_score": fused,
                        "entry_tier":     "BACKFILL",
                        "thesis":         "",
                    })
                except Exception as ex:
                    logger.debug(f"{dt} {sym} long alert error: {ex}")
        except Exception as ex:
            logger.debug(f"{dt} long ML error: {ex}")

    # ── BEAR pipeline ─────────────────────────────────────────────────────────
    if models.get("bear_model") is not None:
        try:
            top_df_bear = get_bear_candidates(
                feat_matrix,
                regime_boost = 0.0,   # no ML pre-filter boost in backfill
                top_n        = 15,
                model        = models["bear_model"],
            )
            for sym in top_df_bear.index:
                try:
                    row = top_df_bear.loc[sym]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]

                    entry = None
                    for col in ("price_raw", "entry_price", "stock_price", "close"):
                        if col in top_df_bear.columns:
                            v = top_df_bear.loc[sym, col]
                            entry = float(v.iloc[0] if isinstance(v, pd.Series) else v)
                            break
                    if not entry or entry <= 0:
                        continue

                    st = compute_bear_stop_targets(sym, entry, regime, dt)
                    if st["rr"] < MIN_RISK_REWARD:
                        continue

                    bear_prob = float(row["bear_prob"])    if "bear_prob"    in row.index else 0.0
                    bear_t2   = float(row["bear_t2_prob"]) if "bear_t2_prob" in row.index else 0.0

                    # Bear uses inverted sentiment (negative news = good for shorts).
                    # Backfill has no sentiment — use fuse_scores with neutral news=0.
                    fused_bear = fuse_scores(bear_prob, None, 0.0, None)

                    bear_alerts.append({
                        "symbol":         sym,
                        "direction":      "SHORT",
                        "regime":         regime.regime.value,
                        "entry_price":    round(entry, 4),
                        "stop_loss":      st["stop"],
                        "target1":        st["t1"],
                        "target2":        st["t2"],
                        "target3":        st["t3"],
                        "atr14":          st["atr14"],
                        "risk_reward":    st["rr"],
                        "ml_win_prob":    round(bear_prob, 4),
                        "t2_prob":        round(bear_t2, 4),
                        "conviction":     0.0,
                        "combined_score": fused_bear,
                        "entry_tier":     "BACKFILL",
                        "thesis":         "",
                    })
                except Exception as ex:
                    logger.debug(f"{dt} {sym} bear alert error: {ex}")
        except Exception as ex:
            logger.debug(f"{dt} bear ML error: {ex}")

    return long_alerts, bear_alerts


def backfill(days: int = 180, workers: int = 2, force: bool = False):
    """
    Backfill AlertHistory for all available trading dates.

    force=True  — reprocesses ALL dates, even those already in AlertHistory.
                  Use this after fixing entry price bugs or retraining models.
    force=False — resumes from where it left off (skips already-done dates).
    """
    from backend.engine.db import (
        create_alert_history_table, save_alerts, compute_and_update_outcomes,
    )
    from backend.engine.ml_model import load_model, load_t2_model, load_bear_model

    logger.info(f"=== SmartSwingAgent Backfill (force={force}) ===")
    create_alert_history_table()

    # ── Load models once — shared across all worker threads (read-only, thread-safe)
    logger.info("Loading models...")
    models: dict = {}
    try:
        models["model"]    = load_model()
        logger.info("  Bull model loaded")
    except FileNotFoundError:
        logger.warning("  No bull model found — long alerts skipped")

    try:
        models["t2_model"] = load_t2_model()
    except Exception:
        models["t2_model"] = None

    try:
        models["bear_model"] = load_bear_model()
        logger.info("  Bear model loaded")
    except FileNotFoundError:
        logger.info("  No bear model found — short alerts skipped")

    # ── Determine remaining dates ─────────────────────────────────────────────
    all_dates = get_available_dates(days)
    if force:
        remaining = all_dates
        logger.info(f"Force mode: reprocessing all {len(remaining)} dates")
    else:
        done_long  = get_already_backfilled("LONG")
        done_short = get_already_backfilled("SHORT")
        # Re-process a date only if BOTH directions are missing (full re-backfill)
        remaining  = [d for d in all_dates
                      if str(d) not in done_long or str(d) not in done_short]

    logger.info(
        f"Dates to process: {len(remaining)} "
        f"(skipping {len(all_dates) - len(remaining)} already done) "
        f"with {workers} parallel workers"
    )

    if not remaining:
        logger.info("Nothing to backfill.")
        _finish(compute_and_update_outcomes)
        return

    # ── Parallel date processing ───────────────────────────────────────────────
    total_long = total_bear = 0
    completed  = 0
    lock       = threading.Lock()

    def _save_and_log(dt: date, long_a: list, bear_a: list) -> None:
        nonlocal total_long, total_bear, completed
        if long_a:
            save_alerts(long_a, dt)
        if bear_a:
            save_alerts(bear_a, dt)
        with lock:
            total_long += len(long_a)
            total_bear += len(bear_a)
            completed  += 1
            if completed % 10 == 0 or completed == len(remaining):
                logger.info(
                    f"  {completed}/{len(remaining)} dates | "
                    f"last: {dt} | "
                    f"total: {total_long} long + {total_bear} short alerts"
                )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_backfill_date, dt, models): dt
            for dt in remaining
        }
        for future in as_completed(futures):
            dt = futures[future]
            try:
                long_a, bear_a = future.result()
            except Exception as ex:
                logger.warning(f"{dt} failed: {ex}")
                long_a, bear_a = [], []
            _save_and_log(dt, long_a, bear_a)

    logger.info(
        f"Backfill complete — {total_long} long + {total_bear} short alerts saved. "
        "Computing outcomes..."
    )
    updated = compute_and_update_outcomes()
    logger.info(f"Outcomes computed for {updated} trades.")


def _finish(compute_fn):
    updated = compute_fn()
    logger.info(f"Outcomes computed for {updated} trades.")


def outcomes_only():
    from backend.engine.db import create_alert_history_table, compute_and_update_outcomes
    create_alert_history_table()
    logger.info("Computing outcomes only...")
    updated = compute_and_update_outcomes()
    logger.info(f"Done — updated {updated} trades.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SmartSwingAgent Backfill")
    parser.add_argument("--days",          type=int, default=180,
                        help="How many days back to backfill (default 180)")
    parser.add_argument("--workers",       type=int, default=2,
                        help="Parallel worker threads (default 4)")
    parser.add_argument("--outcomes-only", action="store_true",
                        help="Only compute outcomes, skip pipeline backfill")
    parser.add_argument("--force", action="store_true",
                        help="Reprocess all dates even if already in AlertHistory (fixes bad prices)")
    args = parser.parse_args()

    if args.outcomes_only:
        outcomes_only()
    else:
        backfill(days=args.days, workers=args.workers, force=args.force)
