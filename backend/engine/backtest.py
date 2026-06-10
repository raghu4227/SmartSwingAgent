"""
SmartSwingAgent — Backtest & Improvement Validator
Analyzes AlertHistory outcomes to find optimal thresholds and validate improvements.
Saves results to data/backtest_results/YYYY-MM-DD.json for dashboard display.
"""

import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import DATA_DIR
from .db import get_alert_history

logger = logging.getLogger(__name__)

BACKTEST_DIR = DATA_DIR / "backtest_results"
BACKTEST_DIR.mkdir(parents=True, exist_ok=True)

# ── Macro event calendar 2025-2026 ────────────────────────────────────────────
# Maps date string → human-readable event name.
# Sources: Fed calendar, BLS CPI schedule, BLS NFP schedule.
_MACRO_EVENTS: dict = {
    # ── FOMC meetings (2-day windows) ──
    "2025-01-29": "Fed Meeting", "2025-01-30": "Fed Meeting",
    "2025-03-18": "Fed Meeting", "2025-03-19": "Fed Meeting",
    "2025-05-06": "Fed Meeting", "2025-05-07": "Fed Meeting",
    "2025-06-17": "Fed Meeting", "2025-06-18": "Fed Meeting",
    "2025-07-29": "Fed Meeting", "2025-07-30": "Fed Meeting",
    "2025-09-16": "Fed Meeting", "2025-09-17": "Fed Meeting",
    "2025-10-28": "Fed Meeting", "2025-10-29": "Fed Meeting",
    "2025-12-09": "Fed Meeting", "2025-12-10": "Fed Meeting",
    "2026-01-27": "Fed Meeting", "2026-01-28": "Fed Meeting",
    "2026-03-17": "Fed Meeting", "2026-03-18": "Fed Meeting",
    "2026-04-28": "Fed Meeting", "2026-04-29": "Fed Meeting",
    "2026-06-16": "Fed Meeting", "2026-06-17": "Fed Meeting",
    "2026-07-28": "Fed Meeting", "2026-07-29": "Fed Meeting",
    # ── CPI reports (BLS, typically 2nd/3rd Wed of month) ──
    "2025-01-15": "CPI Report", "2025-02-12": "CPI Report",
    "2025-03-12": "CPI Report", "2025-04-10": "CPI Report",
    "2025-05-13": "CPI Report", "2025-06-11": "CPI Report",
    "2025-07-11": "CPI Report", "2025-08-12": "CPI Report",
    "2025-09-10": "CPI Report", "2025-10-15": "CPI Report",
    "2025-11-12": "CPI Report", "2025-12-10": "CPI Report",
    "2026-01-14": "CPI Report", "2026-02-11": "CPI Report",
    "2026-03-11": "CPI Report", "2026-04-08": "CPI Report",
    "2026-05-13": "CPI Report", "2026-06-10": "CPI Report",
    "2026-07-15": "CPI Report", "2026-08-12": "CPI Report",
    # ── NFP / Jobs reports (BLS, first Friday of month) ──
    "2025-01-10": "Jobs Report", "2025-02-07": "Jobs Report",
    "2025-03-07": "Jobs Report", "2025-04-04": "Jobs Report",
    "2025-05-02": "Jobs Report", "2025-06-06": "Jobs Report",
    "2025-07-03": "Jobs Report", "2025-08-01": "Jobs Report",
    "2025-09-05": "Jobs Report", "2025-10-03": "Jobs Report",
    "2025-11-07": "Jobs Report", "2025-12-05": "Jobs Report",
    "2026-01-09": "Jobs Report", "2026-02-06": "Jobs Report",
    "2026-03-06": "Jobs Report", "2026-04-03": "Jobs Report",
    "2026-05-01": "Jobs Report", "2026-06-05": "Jobs Report",
    "2026-07-02": "Jobs Report", "2026-08-07": "Jobs Report",
}

# Keep backward-compat set for existing callers
_FOMC_DATES = {d for d, e in _MACRO_EVENTS.items() if e == "Fed Meeting"}


def _opex_fridays(year: int) -> set:
    """Return all monthly OpEx Fridays (3rd Friday) for a given year."""
    fridays = set()
    for month in range(1, 13):
        d = date(year, month, 1)
        while d.weekday() != 4:
            d += timedelta(days=1)
        third_friday = d + timedelta(weeks=2)
        fridays.add(str(third_friday))
    return fridays


def get_calendar_event(signal_date: date) -> Optional[str]:
    """Return event name if today is a macro risk day, else None."""
    ds = str(signal_date)
    if ds in _MACRO_EVENTS:
        return _MACRO_EVENTS[ds]
    if ds in _opex_fridays(signal_date.year):
        return "Options Expiration (OpEx)"
    return None


def _is_calendar_risk(signal_date: date) -> bool:
    """Return True if signal_date is a known macro risk day."""
    return get_calendar_event(signal_date) is not None


def _threshold_sweep(df: pd.DataFrame, col: str,
                     thresholds: list, label: str) -> list:
    """Return win rate, count, avg return for each threshold value."""
    rows = []
    for t in thresholds:
        sub = df[df[col] >= t]
        if len(sub) < 5:
            continue
        wins = sub["win_label"].sum()
        total = len(sub)
        avg_ret = sub["forward_return_10d"].mean()
        rows.append({
            "threshold": round(t, 3),
            "label":     label,
            "count":     int(total),
            "wins":      int(wins),
            "win_rate":  round(wins / total, 4),
            "avg_return": round(float(avg_ret), 4),
            "expected_value": round(float(wins / total * avg_ret), 4),
        })
    return rows


def run_backtest(days: int = 365) -> dict:
    """
    Comprehensive backtest of AlertHistory data.
    Returns dict with all analysis sections.
    """
    logger.info(f"Running backtest over {days} days of AlertHistory...")

    # ── 1. Load completed trades ──────────────────────────────────────────────
    long_df  = get_alert_history(days=days, direction="LONG")
    short_df = get_alert_history(days=days, direction="SHORT")

    long_df  = long_df[long_df["win_label"].notna()].copy()
    short_df = short_df[short_df["win_label"].notna()].copy()

    all_df = pd.concat([long_df, short_df], ignore_index=True)
    logger.info(f"Loaded {len(long_df)} LONG + {len(short_df)} SHORT = {len(all_df)} completed trades")

    if len(all_df) < 10:
        return {"error": "Insufficient data — need at least 10 completed trades with outcomes."}

    # Convert types
    all_df["win_label"]         = all_df["win_label"].astype(int)
    all_df["forward_return_10d"] = all_df["forward_return_10d"].astype(float)
    all_df["combined_score"]    = all_df["combined_score"].astype(float)
    all_df["ml_win_prob"]       = all_df["ml_win_prob"].astype(float)
    all_df["risk_reward"]       = all_df["risk_reward"].astype(float)

    # ── 2. Baseline stats ─────────────────────────────────────────────────────
    baseline = _compute_stats(all_df, "ALL")
    baseline_long  = _compute_stats(long_df,  "LONG")
    baseline_short = _compute_stats(short_df, "SHORT") if len(short_df) >= 5 else {}

    # ── 3. Combined score threshold sweep ────────────────────────────────────
    score_thresholds = [0.45, 0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65, 0.68, 0.70]
    score_sweep = _threshold_sweep(
        all_df[all_df["combined_score"].notna()],
        "combined_score", score_thresholds, "combined_score"
    )
    # Find optimal: highest win_rate × count (information ratio proxy)
    if score_sweep:
        best_score = max(score_sweep, key=lambda x: x["win_rate"] * (x["count"] ** 0.5))
    else:
        best_score = None

    # ── 4. ML prob threshold sweep ────────────────────────────────────────────
    ml_thresholds = [0.55, 0.58, 0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75]
    ml_sweep = _threshold_sweep(all_df, "ml_win_prob", ml_thresholds, "ml_win_prob")

    # ── 5. Risk:Reward threshold sweep ───────────────────────────────────────
    rr_thresholds = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    rr_sweep = _threshold_sweep(all_df, "risk_reward", rr_thresholds, "risk_reward")

    # ── 6. Regime breakdown ───────────────────────────────────────────────────
    regime_stats = {}
    for regime in all_df["regime"].dropna().unique():
        sub = all_df[all_df["regime"] == regime]
        if len(sub) >= 5:
            regime_stats[regime] = _compute_stats(sub, regime)

    # ── 7. Calendar filter simulation ────────────────────────────────────────
    if "signal_date" in all_df.columns:
        all_df["signal_date_dt"] = pd.to_datetime(all_df["signal_date"]).dt.date
        all_df["is_calendar_risk"] = all_df["signal_date_dt"].apply(_is_calendar_risk)
        cal_risky   = all_df[all_df["is_calendar_risk"]]
        cal_safe    = all_df[~all_df["is_calendar_risk"]]
        calendar_analysis = {
            "risky_dates": {
                "count":     int(len(cal_risky)),
                "win_rate":  round(float(cal_risky["win_label"].mean()), 4) if len(cal_risky) > 0 else None,
                "avg_return": round(float(cal_risky["forward_return_10d"].mean()), 4) if len(cal_risky) > 0 else None,
            },
            "safe_dates": {
                "count":     int(len(cal_safe)),
                "win_rate":  round(float(cal_safe["win_label"].mean()), 4) if len(cal_safe) > 0 else None,
                "avg_return": round(float(cal_safe["forward_return_10d"].mean()), 4) if len(cal_safe) > 0 else None,
            },
        }
        # Simulated: apply calendar filter — remove risky dates
        if len(cal_risky) > 5 and len(cal_safe) > 5:
            delta_wr = calendar_analysis["safe_dates"]["win_rate"] - calendar_analysis["risky_dates"]["win_rate"]
            calendar_analysis["simulated_gain"] = round(delta_wr, 4)
            calendar_analysis["recommendation"] = (
                f"Filtering FOMC/OpEx days would remove {len(cal_risky)} trades "
                f"and raise win rate by ~{delta_wr:.1%}"
                if delta_wr > 0.02 else
                "Calendar filter shows minimal impact (<2% win rate difference)"
            )
    else:
        calendar_analysis = {}

    # ── 8. ML probability calibration check ──────────────────────────────────
    calibration = []
    bins = [(0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 0.75), (0.75, 1.0)]
    for lo, hi in bins:
        sub = all_df[(all_df["ml_win_prob"] >= lo) & (all_df["ml_win_prob"] < hi)]
        if len(sub) >= 5:
            calibration.append({
                "bin":         f"{lo:.0%}–{hi:.0%}",
                "predicted":   round((lo + hi) / 2, 3),
                "actual":      round(float(sub["win_label"].mean()), 4),
                "count":       int(len(sub)),
                "gap":         round(float(sub["win_label"].mean()) - (lo + hi) / 2, 4),
            })

    # ── 9. Top performers / worst performers ─────────────────────────────────
    if len(all_df) > 0:
        top5 = (all_df[all_df["win_label"] == 1]
                .nlargest(5, "forward_return_10d")[["symbol", "signal_date", "forward_return_10d", "ml_win_prob", "direction"]]
                .to_dict("records"))
        bot5 = (all_df[all_df["win_label"] == 0]
                .nsmallest(5, "forward_return_10d")[["symbol", "signal_date", "forward_return_10d", "ml_win_prob", "direction"]]
                .to_dict("records"))
        # Sanitize dates
        for r in top5 + bot5:
            r["signal_date"] = str(r["signal_date"])
            r["forward_return_10d"] = round(float(r["forward_return_10d"]), 4)
            r["ml_win_prob"] = round(float(r["ml_win_prob"]), 4)
    else:
        top5, bot5 = [], []

    # ── 10. Entry tier performance (if varied) ────────────────────────────────
    entry_tier_stats = {}
    if "entry_tier" in all_df.columns:
        for tier in all_df["entry_tier"].dropna().unique():
            sub = all_df[all_df["entry_tier"] == tier]
            if len(sub) >= 5:
                entry_tier_stats[tier] = _compute_stats(sub, tier)

    # ── 11. Recommendations ───────────────────────────────────────────────────
    recommendations = _generate_recommendations(
        baseline, score_sweep, best_score, ml_sweep, rr_sweep,
        regime_stats, calendar_analysis, calibration
    )

    result = {
        "run_date":         str(date.today()),
        "total_trades":     int(len(all_df)),
        "long_trades":      int(len(long_df)),
        "short_trades":     int(len(short_df)),
        "lookback_days":    days,
        "baseline":         baseline,
        "baseline_long":    baseline_long,
        "baseline_short":   baseline_short,
        "score_sweep":      score_sweep,
        "best_score_threshold": best_score,
        "ml_sweep":         ml_sweep,
        "rr_sweep":         rr_sweep,
        "regime_stats":     regime_stats,
        "calendar_analysis": calendar_analysis,
        "calibration":      calibration,
        "top_performers":   top5,
        "worst_performers": bot5,
        "entry_tier_stats": entry_tier_stats,
        "recommendations":  recommendations,
    }

    # Save to disk
    out_path = BACKTEST_DIR / f"{date.today()}.json"
    out_path.write_text(json.dumps(result, indent=2, default=str))
    logger.info(f"Backtest results saved: {out_path}")

    return result


def _compute_stats(df: pd.DataFrame, label: str) -> dict:
    """Compute standard performance stats for a subset of trades."""
    if len(df) == 0:
        return {"label": label, "count": 0}
    wins   = int(df["win_label"].sum())
    total  = len(df)
    wr     = wins / total
    avg_r  = float(df["forward_return_10d"].mean())
    std_r  = float(df["forward_return_10d"].std())
    # Sharpe-like: avg_return / std_return
    sharpe = avg_r / std_r if std_r > 1e-6 else 0.0
    # Profit factor: sum(winners) / abs(sum(losers))
    winner_sum = float(df[df["win_label"] == 1]["forward_return_10d"].sum())
    loser_sum  = abs(float(df[df["win_label"] == 0]["forward_return_10d"].sum()))
    pf = winner_sum / loser_sum if loser_sum > 1e-6 else 999.0
    return {
        "label":          label,
        "count":          total,
        "wins":           wins,
        "losses":         total - wins,
        "win_rate":       round(wr, 4),
        "avg_return":     round(avg_r, 4),
        "std_return":     round(std_r, 4),
        "best_return":    round(float(df["forward_return_10d"].max()), 4),
        "worst_return":   round(float(df["forward_return_10d"].min()), 4),
        "sharpe":         round(sharpe, 3),
        "profit_factor":  round(min(pf, 99.0), 3),
        "avg_ml_prob":    round(float(df["ml_win_prob"].mean()), 4),
        "avg_rr":         round(float(df["risk_reward"].mean()), 3),
    }


def _generate_recommendations(baseline, score_sweep, best_score,
                                ml_sweep, rr_sweep, regime_stats,
                                calendar_analysis, calibration) -> list:
    """Generate actionable recommendations from backtest results."""
    recs = []

    # 1. Optimal combined_score threshold
    if best_score and "threshold" in best_score:
        current = 0.50
        if best_score["threshold"] > current + 0.03:
            recs.append({
                "priority": "HIGH",
                "type":     "threshold",
                "title":    f"Raise MIN_COMBINED_SCORE from {current} → {best_score['threshold']}",
                "detail":   (f"At {best_score['threshold']} threshold: {best_score['count']} trades, "
                             f"{best_score['win_rate']:.1%} win rate "
                             f"(baseline: {baseline.get('win_rate', 0):.1%})"),
                "action":   f"Set MIN_COMBINED_SCORE = {best_score['threshold']} in config.py",
            })

    # 2. ML calibration gaps
    for c in calibration:
        if c["gap"] < -0.08:  # model is over-optimistic by >8pp
            recs.append({
                "priority": "MEDIUM",
                "type":     "calibration",
                "title":    f"ML model overestimates in {c['bin']} range",
                "detail":   (f"Model predicts {c['predicted']:.1%} but actual win rate is "
                             f"{c['actual']:.1%} ({c['count']} trades). "
                             "Consider raising threshold in this range."),
                "action":   "Retrain model with more recent data or adjust calibrator.",
            })

    # 3. Calendar filter
    ca = calendar_analysis
    if ca and ca.get("simulated_gain", 0) > 0.02:
        recs.append({
            "priority": "MEDIUM",
            "type":     "calendar_filter",
            "title":    "Skip FOMC/OpEx days (+{:.1%} win rate)".format(ca["simulated_gain"]),
            "detail":   ca.get("recommendation", ""),
            "action":   "Add calendar filter in pipeline.py before firing alerts.",
        })

    # 4. Regime-specific thresholds
    for regime, stats in regime_stats.items():
        if stats["count"] >= 10 and stats["win_rate"] < 0.50:
            recs.append({
                "priority": "MEDIUM",
                "type":     "regime_filter",
                "title":    f"Low win rate in {regime} regime ({stats['win_rate']:.1%})",
                "detail":   f"{stats['count']} trades in {regime} only won {stats['wins']} times.",
                "action":   f"Consider raising threshold or reducing size in {regime} regime.",
            })

    # 5. R:R analysis
    if rr_sweep:
        best_rr = max(rr_sweep, key=lambda x: x["win_rate"] * (x["count"] ** 0.5))
        if best_rr and best_rr["threshold"] > 2.5:
            recs.append({
                "priority": "LOW",
                "type":     "risk_reward",
                "title":    f"Higher R:R filter ({best_rr['threshold']}) improves quality",
                "detail":   (f"At R:R≥{best_rr['threshold']}: {best_rr['count']} trades, "
                             f"{best_rr['win_rate']:.1%} win rate"),
                "action":   f"Consider setting MIN_RISK_REWARD = {best_rr['threshold']}",
            })

    if not recs:
        recs.append({
            "priority": "INFO",
            "type":     "no_changes",
            "title":    "Current thresholds appear well-calibrated",
            "detail":   "No significant improvements found in threshold sweeps.",
            "action":   "Continue monitoring as more data accumulates.",
        })

    return recs


def get_latest_backtest() -> Optional[dict]:
    """Load the most recent backtest results from disk."""
    files = sorted(BACKTEST_DIR.glob("*.json"), reverse=True)
    if not files:
        return None
    try:
        return json.loads(files[0].read_text())
    except Exception:
        return None


def compare_before_after(before: dict, after: dict) -> dict:
    """
    Compare two backtest result dicts (run before/after a change).
    Returns a comparison summary with deltas.
    """
    def delta(a, b, key):
        v1 = a.get("baseline", {}).get(key, 0) or 0
        v2 = b.get("baseline", {}).get(key, 0) or 0
        return round(v2 - v1, 4)

    return {
        "win_rate_delta":    delta(before, after, "win_rate"),
        "avg_return_delta":  delta(before, after, "avg_return"),
        "sharpe_delta":      delta(before, after, "sharpe"),
        "pf_delta":          delta(before, after, "profit_factor"),
        "before_win_rate":   (before.get("baseline") or {}).get("win_rate"),
        "after_win_rate":    (after.get("baseline")  or {}).get("win_rate"),
        "before_count":      before.get("total_trades"),
        "after_count":       after.get("total_trades"),
        "improvement":       delta(before, after, "win_rate") > 0,
    }
