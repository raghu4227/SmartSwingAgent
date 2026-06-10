"""
SmartSwingAgent — Backtest + RAG Fill
======================================
1. Train the new model (walk-forward CV, T2, Optuna, CatBoost)
2. Run fast pipeline on all available historical dates
3. Compute forward-return outcomes for completed trades
4. Force-reindex RAG with all new features (38 total)
5. Print comprehensive performance report + all-trades table

Usage:
    python backtest_and_fill.py                  # full run
    python backtest_and_fill.py --skip-train     # skip training, use existing model
    python backtest_and_fill.py --skip-backfill  # skip pipeline backfill (reindex RAG only)
    python backtest_and_fill.py --days 180       # backfill last N days (default: all available)
    python backtest_and_fill.py --report-only    # just print results from existing AlertHistory
"""

import argparse
import logging
import os
import sys
import warnings
from datetime import date, timedelta

warnings.filterwarnings("ignore")
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s %(levelname)s — %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/backtest.log"),
    ],
)
logger = logging.getLogger(__name__)

os.makedirs("logs", exist_ok=True)


# ── Step 1: Train ─────────────────────────────────────────────────────────────

def step_train():
    print("\n" + "="*60)
    print("STEP 1: TRAINING NEW MODEL")
    print("="*60)
    print("  Using walk-forward TimeSeriesSplit CV (no lookahead bias)")
    print("  Training T1 model (3% target) + T2 model (6% target)")
    print("  Optional: Optuna tuning + CatBoost ensemble")
    print()

    from backend.engine.ml_model import train
    metrics = train(lookback_days=365, min_samples=50)

    print("\n  ✅ Training complete:")
    for k, v in metrics.items():
        print(f"     {k}: {v}")
    return metrics


# ── Step 2: Backfill ──────────────────────────────────────────────────────────

def step_backfill(days: int):
    print("\n" + "="*60)
    print(f"STEP 2: BACKFILLING {days or 'ALL'} DAYS OF HISTORICAL ALERTS")
    print("="*60)

    from backfill import get_available_dates, get_already_backfilled, run_fast_pipeline
    from backend.engine.db import (
        create_alert_history_table, save_alerts, compute_and_update_outcomes
    )

    create_alert_history_table()

    # Wipe existing backfill rows so we get fresh t2_prob with new model
    print("  Clearing existing backfill rows to re-score with new model…")
    try:
        from backend.engine.db import get_conn
        with get_conn() as conn:
            conn.execute("DELETE FROM AlertHistory WHERE entry_tier = 'BACKFILL'")
            conn.commit()
        print("  ✅ Old backfill rows cleared.")
    except Exception as e:
        print(f"  ⚠️  Could not clear rows: {e} — will skip already-done dates instead.")

    dates      = get_available_dates(days or 9999)
    done_dates = get_already_backfilled()
    remaining  = [d for d in dates if str(d) not in done_dates]

    print(f"  {len(remaining)} dates to process ({len(done_dates)} already done)")
    print()

    total_alerts = 0
    for i, dt in enumerate(remaining, 1):
        alerts = run_fast_pipeline(dt)
        if alerts:
            save_alerts(alerts, dt)
            total_alerts += len(alerts)
        if i % 5 == 0 or i == len(remaining):
            print(f"  [{i:3d}/{len(remaining)}] {dt} — {len(alerts)} alerts | total so far: {total_alerts}")

    print(f"\n  ✅ Backfill done: {total_alerts} alerts across {len(remaining)} dates")

    print("\n  Computing forward-return outcomes…")
    updated = compute_and_update_outcomes()
    print(f"  ✅ Outcomes computed for {updated} trades")


# ── Step 3: Reindex RAG ───────────────────────────────────────────────────────

def step_reindex_rag():
    print("\n" + "="*60)
    print("STEP 3: REINDEXING RAG KNOWLEDGE BASE")
    print("="*60)
    print("  Force-rebuilding ChromaDB with 38-feature embeddings")
    print("  (includes new: ret_3m, bb_width, iv_call_put_spread)")
    print()

    from backend.engine.db import get_historical_outcomes
    from backend.engine.features import build_feature_matrix
    from backend.engine.rag import index_historical_patterns

    print("  Loading historical outcomes…")
    hist_df = get_historical_outcomes(lookback_days=365)
    print(f"  {len(hist_df)} rows | T1 win rate: {hist_df['t1_label'].mean():.1%} | T2 win rate: {hist_df['t2_label'].mean():.1%}")

    if hist_df.empty:
        print("  ⚠️  No historical data — skipping RAG indexing.")
        return 0

    print("  Building RAG index (force_reindex=True)…")
    n = index_historical_patterns(
        hist_df          = hist_df,
        feature_matrix_fn= build_feature_matrix,
        force_reindex    = True,
    )
    print(f"  ✅ RAG indexed: {n} patterns in ChromaDB")
    return n


# ── Step 4: Performance Report ────────────────────────────────────────────────

def step_report():
    print("\n" + "="*60)
    print("STEP 4: PERFORMANCE REPORT")
    print("="*60)

    import pandas as pd
    import numpy as np
    from backend.engine.db import get_alert_history, get_winrate_stats

    stats = get_winrate_stats()
    df    = get_alert_history(days=400)

    if df.empty or stats.get("message"):
        print(f"  ⚠️  {stats.get('message', 'No data yet.')}")
        return df

    completed = df[df["win_label"].notna()].copy()

    print(f"\n  {'='*50}")
    print(f"  OVERALL RESULTS ({len(completed)} completed trades)")
    print(f"  {'='*50}")
    print(f"  Win Rate:          {stats['win_rate']:.1%}  ({stats['wins']} wins / {stats['with_outcomes']} trades)")
    print(f"  Avg 10d Return:    {stats['avg_return_10d']:+.2%}")
    print(f"  Avg ML Win Prob:   {stats['avg_ml_prob']:.1%}")
    print(f"  Avg Risk:Reward:   {stats['avg_risk_reward']:.2f}x")
    print(f"  Stop Hit Rate:     {stats['stop_hit_rate']:.1%}")
    print(f"  Target Hit Rate:   {stats['target_hit_rate']:.1%}")

    # T2 calibration (if t2_prob is populated)
    t2_rows = completed[completed["t2_prob"].notna() & (completed["t2_prob"] > 0)]
    if len(t2_rows) > 10:
        t2_actual = (completed["forward_return_10d"] > 0.06).mean()
        t2_pred   = t2_rows["t2_prob"].mean()
        print(f"\n  T2 Model (6% target):")
        print(f"  Avg T2 Prob:       {t2_pred:.1%}")
        print(f"  Actual T2 Rate:    {t2_actual:.1%}")

    # By regime
    print(f"\n  BY REGIME:")
    for regime, rdata in stats.get("by_regime", {}).items():
        if rdata["trades"]:
            wr = rdata["win_rate"]
            print(f"  {regime:10s}  {f'{wr:.1%}' if wr else 'N/A':>6}  ({rdata['trades']} trades)")

    # ML prob calibration
    if len(completed) > 10:
        print(f"\n  ML PROBABILITY CALIBRATION:")
        bins = [(0.55, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 1.0)]
        for lo, hi in bins:
            bucket = completed[(completed["ml_win_prob"] >= lo) & (completed["ml_win_prob"] < hi)]
            if len(bucket) >= 3:
                actual = bucket["win_label"].mean()
                print(f"  ML {lo:.0%}–{hi:.0%}:   actual {actual:.1%}  ({len(bucket)} trades)"
                      + ("  ✅" if abs(actual - (lo+hi)/2) < 0.10 else "  ⚠️ miscalibrated"))

    # Best / worst trades
    if len(completed) > 0:
        best  = completed.nlargest(3, "forward_return_10d")[["symbol","signal_date","forward_return_10d","regime"]]
        worst = completed.nsmallest(3, "forward_return_10d")[["symbol","signal_date","forward_return_10d","regime"]]
        print(f"\n  TOP 3 WINNERS:")
        for _, r in best.iterrows():
            print(f"  {r['symbol']:6s} {str(r['signal_date'])[:10]}  {r['forward_return_10d']:+.1%}  ({r['regime']})")
        print(f"\n  TOP 3 LOSERS:")
        for _, r in worst.iterrows():
            print(f"  {r['symbol']:6s} {str(r['signal_date'])[:10]}  {r['forward_return_10d']:+.1%}  ({r['regime']})")

    return df


def step_all_trades_table(df):
    """Print all trades in history as a formatted table."""
    print("\n" + "="*60)
    print("ALL TRADES IN HISTORY")
    print("="*60)

    if df.empty:
        print("  No trades found.")
        return

    import pandas as pd

    completed  = df[df["win_label"].notna()].sort_values("signal_date", ascending=False)
    pending    = df[df["win_label"].isna()].sort_values("signal_date", ascending=False)

    def _fmt_row(r):
        win   = r.get("win_label")
        ret   = r.get("forward_return_10d")
        t2p   = r.get("t2_prob")
        result= "WIN " if win == 1 else ("LOSS" if win == 0 else "PEND")
        ret_s = f"{ret:+.1%}" if ret is not None and ret == ret else "  —  "
        t2_s  = f"{t2p:.0%}" if t2p is not None and t2p == t2p and t2p > 0 else "  —  "
        return (f"  {str(r['signal_date'])[:10]}  {r['symbol']:6s}  {r.get('regime','?'):8s}"
                f"  ${r.get('entry_price',0):8.2f}  ML:{r.get('ml_win_prob',0):.0%}"
                f"  T2:{t2_s}  RR:{r.get('risk_reward',0):.1f}"
                f"  {result}  {ret_s}")

    print(f"\n  {'Date':10s}  {'Sym':6s}  {'Regime':8s}  {'Entry':>9s}  {'ML':>5s}  {'T2':>5s}  {'RR':>4s}  Result  Return")
    print("  " + "-"*80)

    for _, r in completed.iterrows():
        print(_fmt_row(r))

    if len(pending) > 0:
        print(f"\n  --- {len(pending)} trades pending outcome (< 10 days old) ---")
        for _, r in pending.iterrows():
            print(_fmt_row(r))

    total     = len(completed)
    wins      = int(completed["win_label"].sum()) if total else 0
    avg_ret   = float(completed["forward_return_10d"].mean()) if total else 0
    print(f"\n  TOTALS: {total} trades | {wins} wins | {total-wins} losses | win rate {wins/total:.1%} | avg return {avg_ret:+.2%}" if total else "  No completed trades.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train",    action="store_true", help="Skip model training")
    parser.add_argument("--skip-backfill", action="store_true", help="Skip historical pipeline backfill")
    parser.add_argument("--skip-rag",      action="store_true", help="Skip RAG reindexing")
    parser.add_argument("--report-only",   action="store_true", help="Only show report")
    parser.add_argument("--days",          type=int, default=None, help="Days back to backfill (default: all)")
    args = parser.parse_args()

    print("\n" + "🚀 "*20)
    print("SmartSwingAgent — Backtest + RAG Fill")
    print("🚀 "*20)

    train_metrics = None
    if not args.skip_train and not args.report_only:
        try:
            train_metrics = step_train()
        except Exception as e:
            print(f"\n  ⚠️  Training failed: {e}")
            print("     Continuing with existing model...")

    if not args.skip_backfill and not args.report_only:
        try:
            step_backfill(args.days)
        except Exception as e:
            print(f"\n  ❌ Backfill failed: {e}")
            import traceback; traceback.print_exc()

    if not args.skip_rag and not args.report_only:
        try:
            step_reindex_rag()
        except Exception as e:
            print(f"\n  ⚠️  RAG reindex failed: {e}")
            import traceback; traceback.print_exc()

    df = step_report()
    step_all_trades_table(df)

    print("\n" + "="*60)
    print("✅ BACKTEST + FILL COMPLETE")
    print("="*60)
    print("  Next steps:")
    print("  1. Open the dashboard: npm run dev (frontend) + uvicorn (backend)")
    print("  2. Go to 🏆 My History tab to see your report card")
    print("  3. Hit Refresh to run today's pipeline with the new model")
    print()


if __name__ == "__main__":
    main()
