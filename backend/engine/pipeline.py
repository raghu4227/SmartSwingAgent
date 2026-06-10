"""
SmartSwingAgent — Main Pipeline Orchestrator
Runs the full EOD pipeline: features → ML → RAG → alerts.
Called by scheduler at 3:45pm ET daily.
"""

import logging
from dataclasses import asdict
from datetime import date
from typing import Optional

import pandas as pd

from .config import TIER3_TOP_N, MIN_COMBINED_SCORE, MIN_COMBINED_SCORE_NO_RAG, MIN_BEAR_COMBINED_SCORE
from .regime import detect_regime, RegimeState
from .features import build_feature_matrix
from .ml_model import get_top_candidates, load_model, get_bear_candidates, load_bear_model
from .rag import query_similar_patterns
from .alerts import build_alerts, build_bear_alerts, regime_to_plain_english
from .db import get_market_regime_signals, get_sector_rotation_signals, SECTOR_CODE_TO_ETF, get_recently_alerted_symbols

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

    # Step 2c: Market rotation signals (fetch before feature check so sector_weather is always present)
    mkt_signals = get_market_regime_signals(as_of)
    sec_rot     = get_sector_rotation_signals(as_of)

    # Step 2: Features (shared between bull and bear pipelines)
    feat_matrix = build_feature_matrix(as_of)
    if feat_matrix.empty:
        logger.warning(f"Empty feature matrix for {as_of} — no options data yet (normal before EOD)")
        # Still build sector_weather so UI shows sector context even with no picks
        _sw = []
        _emoji = {"XLK":"💻","XLV":"🏥","XLY":"🛍️","XLF":"🏦","XLE":"⛽","XLI":"🏭","XLC":"📡","XLB":"🧱","XLP":"🧴","XLRE":"🏠","XLU":"⚡"}
        _names = {"XLK":"Tech","XLV":"Health","XLY":"Shopping","XLF":"Finance","XLE":"Energy","XLI":"Industry","XLC":"Telecom","XLB":"Materials","XLP":"Staples","XLRE":"Real Estate","XLU":"Utilities"}
        _sc = {}
        if not sec_rot.empty:
            for etf, row in sec_rot.iterrows():
                _sc[etf] = {"signal": str(row.get("SectorSignal") or ""), "rs_20d": float(row.get("RSvsSPY_20d") or 0), "pcr": float(row.get("PCR_NearTerm") or 1), "dry_up": bool(row.get("VolumeDryUp") or False)}
        for etf in ["XLK","XLV","XLY","XLF","XLE","XLI","XLC","XLB","XLP","XLRE","XLU"]:
            ctx = _sc.get(etf, {})
            _sw.append({"etf": etf, "sector": _names.get(etf, etf), "emoji": _emoji.get(etf, "📊"), "signal": ctx.get("signal",""), "rs_20d": round(ctx.get("rs_20d",0.0),2), "pcr": round(ctx.get("pcr",1.0),3), "dry_up": ctx.get("dry_up",False)})
        regime_plain, regime_desc_plain = regime_to_plain_english(regime.regime.value)
        return {"as_of": str(as_of), "regime": regime.regime.value, "regime_plain": regime_plain, "regime_desc_plain": regime_desc_plain, "alerts": [], "bear_alerts": [], "stats": {}, "sector_weather": _sw, "is_transitioning": mkt_signals.get("is_transitioning", False), "is_value_rotating": mkt_signals.get("is_value_rotating", False), "stale": True}
    is_transitioning  = mkt_signals["is_transitioning"]
    is_value_rotating = mkt_signals["is_value_rotating"]

    # Build sector context lookup: etf → {signal, name}
    sec_context = {}
    if not sec_rot.empty:
        for etf, row in sec_rot.iterrows():
            sec_context[etf] = {
                "signal": str(row.get("SectorSignal") or ""),
                "rs_20d": float(row.get("RSvsSPY_20d") or 0),
                "pcr":    float(row.get("PCR_NearTerm") or 1),
                "dry_up": bool(row.get("VolumeDryUp") or False),
            }

    # ── Calendar risk filter (FOMC ±1 day / monthly OpEx Friday) ─────────────
    from .backtest import _is_calendar_risk, get_calendar_event
    _cal_risk      = _is_calendar_risk(as_of)
    _cal_event     = get_calendar_event(as_of)   # e.g. "Fed Meeting", "CPI Report", None
    _cal_risk_reason = _cal_event or ("Options Expiration" if _cal_risk else "")
    if _cal_risk:
        logger.info(f"Calendar risk day ({as_of}) — {_cal_risk_reason}. "
                    "Applying 5% combined_score boost (stricter filter).")

    # Sector cap: general max 3 picks per sector per day to avoid concentration
    # Also: limit growth sectors to 2 when value is rotating in
    GROWTH_SECTOR_CODES = {1, 7}   # IT, CommSvcs
    growth_sector_cap   = 2 if is_value_rotating else None
    MAX_PER_SECTOR      = 3       # absolute max any sector, any regime

    # 5-day repeat-alert deduplication: don't re-alert a symbol that's still open
    _repeat_blocked = get_recently_alerted_symbols(as_of, lookback_days=5)
    if _repeat_blocked:
        logger.info(f"Repeat-alert block ({len(_repeat_blocked)} symbols open in last 5d): {sorted(_repeat_blocked)}")

    def _enrich_alert_dict(d: dict, feat_matrix: pd.DataFrame) -> dict:
        """Attach sector rotation context to a serialised alert dict."""
        sym = d.get("symbol", "")
        sc  = int(feat_matrix.loc[sym, "sector_code"]) if sym in feat_matrix.index else 0
        etf = SECTOR_CODE_TO_ETF.get(sc, "")
        ctx = sec_context.get(etf, {})
        signal = ctx.get("signal", "")
        # Sector name from SectorRotationSignal (or fall back to code-based label)
        _SECTOR_NAMES = {
            1:"Information Technology", 2:"Health Care", 3:"Consumer Discretionary",
            4:"Financials", 5:"Energy", 6:"Industrials", 7:"Communication Services",
            8:"Materials", 9:"Consumer Staples", 10:"Real Estate", 11:"Utilities",
        }
        d["sector_signal"]      = signal
        d["sector_name"]        = _SECTOR_NAMES.get(sc, "")
        d["sector_is_hot"]      = signal == "ACCELERATING"
        d["sector_caution"]     = signal == "LAGGING" and ctx.get("rs_20d", 0) < -3
        d["is_transitioning"]   = is_transitioning
        return d

    # RAG query with regime filter — prefers patterns from same market regime
    _regime_str = regime.regime.value
    def _rag_query_with_regime(sym, feat):
        return query_similar_patterns(sym, feat, regime_filter=_regime_str)

    # Step 2b: Drift check (non-blocking)
    # Reference is saved from the full live universe so drift compares apples-to-apples.
    # On first run it creates the reference; on clean runs it updates it to track slow drift.
    try:
        from .drift_monitor import check_drift, save_reference_distribution, REFERENCE_PATH
        if not REFERENCE_PATH.exists():
            save_reference_distribution(feat_matrix)
        drift_report = check_drift(feat_matrix, as_of)
        if not drift_report.get("drift_detected"):
            save_reference_distribution(feat_matrix)
    except Exception as _e:
        drift_report = {}
        logger.debug(f"Drift check skipped: {_e}")

    # ── LONG pipeline ─────────────────────────────────────────────────────────
    alert_dicts = []
    long_top_df = pd.DataFrame()
    regime_plain, regime_desc_plain = regime_to_plain_english(regime.regime.value)

    if regime.fire_long_alerts:
        if model is None:
            try:
                model = load_model()
            except FileNotFoundError:
                logger.warning("No bull model — skipping long alerts")
                model = None

        if model is not None:
            long_top_df = get_top_candidates(
                feat_matrix,
                regime_boost = 0.0,   # regime filtering happens in fuse_scores threshold
                top_n        = TIER3_TOP_N,
                model        = model,
            )
            logger.info(f"Bull ML candidates: {len(long_top_df)}")

            # Hard-skip: earnings ≤1 day away — too risky to hold through report
            if "days_to_earnings" in long_top_df.columns:
                dte_skip = long_top_df["days_to_earnings"] <= 1
                if dte_skip.any():
                    skipped = long_top_df.index[dte_skip].tolist()
                    logger.info(f"Earnings skip (DTE≤1): {skipped}")
                    long_top_df = long_top_df[~dte_skip]

            if not long_top_df.empty:
                long_alerts = build_alerts(
                    scored_df   = long_top_df,
                    regime      = regime,
                    rag_query_fn= _rag_query_with_regime,
                    as_of       = as_of,
                    calendar_event = _cal_event or "",
                )
                _long_max = regime.max_alerts
                sector_counts: dict[int, int] = {}
                for a in long_alerts:
                    if len(alert_dicts) >= _long_max:
                        break

                    # 5-day repeat: skip if same symbol already has an open long trade
                    if a.symbol in _repeat_blocked:
                        logger.debug(f"Repeat-alert block (LONG): {a.symbol} still open from last 5d")
                        continue

                    # Calendar risk: skip alerts with marginal combined_score on FOMC/OpEx days
                    if _cal_risk and a.combined_score < (MIN_COMBINED_SCORE + 0.05):
                        logger.debug(f"Calendar risk filter: {a.symbol} score={a.combined_score:.3f} skipped")
                        continue

                    # NULL-RAG gate: when RAG is unavailable the score is inflated (0.85×ML).
                    # Data: score≥0.65+NULL-RAG → 63.2% WR vs score≥0.65+RAG≥0.60 → 84.2% WR.
                    # Require higher threshold to compensate for missing RAG evidence.
                    if a.rag_win_rate is None and a.combined_score < MIN_COMBINED_SCORE_NO_RAG:
                        logger.debug(f"NULL-RAG gate: {a.symbol} score={a.combined_score:.3f} < {MIN_COMBINED_SCORE_NO_RAG} (no RAG)")
                        continue

                    if a.symbol in feat_matrix.index:
                        sc = int(feat_matrix.loc[a.symbol, "sector_code"])
                        # Absolute sector concentration cap (max 3 per sector per day)
                        if sector_counts.get(sc, 0) >= MAX_PER_SECTOR:
                            logger.debug(f"Sector cap: {a.symbol} sc={sc} already has {MAX_PER_SECTOR} picks")
                            continue
                        # Growth sector cap when value rotating in
                        if growth_sector_cap is not None and sc in GROWTH_SECTOR_CODES:
                            if sector_counts.get(sc, 0) >= growth_sector_cap:
                                continue
                        sector_counts[sc] = sector_counts.get(sc, 0) + 1

                    d = asdict(a)
                    d["signal_date"] = str(d["signal_date"])
                    d["as_of"]       = str(d["as_of"])
                    d["stop_price"]  = d["stop_loss"]
                    d["t1_price"]    = d["target1"]
                    d["t2_price"]    = d["target2"]
                    d["t3_price"]    = d["target3"]
                    d["stop_pct"]    = round(a.stop_pct * 100, 2)
                    d["t1_pct"]      = round(a.t1_pct  * 100, 2)
                    d["t2_pct"]      = round(a.t2_pct  * 100, 2)
                    d["t3_pct"]      = round(a.t3_pct  * 100, 2)
                    d["llm_thesis"]  = d.get("thesis", "")
                    d["regime_plain"]            = regime_plain
                    d["regime_description_plain"]= regime_desc_plain
                    _enrich_alert_dict(d, feat_matrix)
                    alert_dicts.append(d)
    else:
        logger.info(f"Regime {regime.regime.value} — long alerts suppressed")

    # ── BEAR pipeline ─────────────────────────────────────────────────────────
    bear_dicts  = []
    bear_top_df = pd.DataFrame()

    try:
        bear_model = load_bear_model()
    except FileNotFoundError:
        logger.info("No bear model yet — run /model/bear/train to enable short alerts")
        bear_model = None

    if bear_model is not None:
        bear_top_df = get_bear_candidates(
            feat_matrix,
            regime_boost = 0.0,   # regime filtering happens in fuse_scores threshold
            top_n        = TIER3_TOP_N,
            model        = bear_model,
        )
        logger.info(f"Bear ML candidates: {len(bear_top_df)}")

        # Hard-skip earnings ≤1 day for bear picks too
        if "days_to_earnings" in bear_top_df.columns:
            dte_skip_b = bear_top_df["days_to_earnings"] <= 1
            if dte_skip_b.any():
                logger.info(f"Bear earnings skip (DTE≤1): {bear_top_df.index[dte_skip_b].tolist()}")
                bear_top_df = bear_top_df[~dte_skip_b]

        if not bear_top_df.empty:
            bear_alerts = build_bear_alerts(
                scored_df   = bear_top_df,
                regime      = regime,
                rag_query_fn= _rag_query_with_regime,
                as_of       = as_of,
                calendar_event = _cal_event or "",
            )
            _bear_max = regime.max_alerts
            bear_sector_counts: dict[int, int] = {}
            for a in bear_alerts:
                if len(bear_dicts) >= _bear_max:
                    break

                # 5-day repeat: skip if same symbol already has an open short trade
                if a.symbol in _repeat_blocked:
                    logger.debug(f"Repeat-alert block (SHORT): {a.symbol} still open from last 5d")
                    continue

                # NULL-RAG gate for shorts (same logic as longs)
                if a.rag_win_rate is None and a.combined_score < MIN_COMBINED_SCORE_NO_RAG:
                    logger.debug(f"Bear NULL-RAG gate: {a.symbol} score={a.combined_score:.3f} skipped")
                    continue
                # Calendar risk filter for bear alerts too
                if _cal_risk and a.combined_score < (MIN_BEAR_COMBINED_SCORE + 0.05):
                    logger.debug(f"Bear calendar risk filter: {a.symbol} score={a.combined_score:.3f} skipped")
                    continue

                # Bear sector concentration cap
                if a.symbol in feat_matrix.index:
                    _bsc = int(feat_matrix.loc[a.symbol, "sector_code"])
                    if bear_sector_counts.get(_bsc, 0) >= MAX_PER_SECTOR:
                        logger.debug(f"Bear sector cap: {a.symbol} sc={_bsc} already has {MAX_PER_SECTOR} picks")
                        continue
                    bear_sector_counts[_bsc] = bear_sector_counts.get(_bsc, 0) + 1

                d = asdict(a)
                d["signal_date"] = str(d["signal_date"])
                d["as_of"]       = str(d["as_of"])
                d["stop_price"]  = d["stop_loss"]
                d["t1_price"]    = d["target1"]
                d["t2_price"]    = d["target2"]
                d["t3_price"]    = d["target3"]
                d["stop_pct"]    = round(abs(a.stop_pct) * 100, 2)
                d["t1_pct"]      = round(abs(a.t1_pct)   * 100, 2)
                d["t2_pct"]      = round(abs(a.t2_pct)   * 100, 2)
                d["t3_pct"]      = round(abs(a.t3_pct)   * 100, 2)
                d["llm_thesis"]  = d.get("thesis", "")
                d["regime_plain"]             = regime_plain
                d["regime_description_plain"] = regime_desc_plain
                _enrich_alert_dict(d, feat_matrix)
                bear_dicts.append(d)

    # Build sector_weather array for UI SectorWeather strip
    _SECTOR_EMOJI = {
        "XLK":"💻","XLV":"🏥","XLY":"🛍️","XLF":"🏦","XLE":"⛽",
        "XLI":"🏭","XLC":"📡","XLB":"🧱","XLP":"🧴","XLRE":"🏠","XLU":"⚡",
    }
    _SECTOR_NAMES = {
        "XLK":"Tech","XLV":"Health","XLY":"Shopping","XLF":"Finance","XLE":"Energy",
        "XLI":"Industry","XLC":"Telecom","XLB":"Materials","XLP":"Staples",
        "XLRE":"Real Estate","XLU":"Utilities",
    }
    sector_weather = []
    for etf in ["XLK","XLV","XLY","XLF","XLE","XLI","XLC","XLB","XLP","XLRE","XLU"]:
        ctx = sec_context.get(etf, {})
        sig = ctx.get("signal", "")
        sector_weather.append({
            "etf":    etf,
            "sector": _SECTOR_NAMES.get(etf, etf),
            "emoji":  _SECTOR_EMOJI.get(etf, "📊"),
            "signal": sig,
            "rs_20d": round(ctx.get("rs_20d", 0.0), 2),
            "pcr":    round(ctx.get("pcr", 1.0), 3),
            "dry_up": ctx.get("dry_up", False),
        })

    result = {
        "as_of":   str(as_of),
        "regime":  regime.regime.value,
        "regime_description": regime.description,
        "regime_plain":       regime_plain,
        "regime_desc_plain":  regime_desc_plain,
        "is_transitioning":   is_transitioning,
        "is_value_rotating":  is_value_rotating,
        "calendar_risk_today":   _cal_risk,
        "calendar_risk_reason":  _cal_risk_reason,
        "sector_weather":     sector_weather,
        "drift":   drift_report,
        "regime_details": {
            "spy_close":         regime.spy_close,
            "spy_sma50":         regime.spy_sma50,
            "spy_sma200":        regime.spy_sma200,
            "vix":               regime.vix,
            "adx":               regime.adx,
            "position_size":     regime.position_size_pct,
            "fire_long_alerts":  regime.fire_long_alerts,
            "fire_short_alerts": regime.fire_short_alerts,
        },
        "alerts":      alert_dicts,
        "bear_alerts": bear_dicts,
        "stats": {
            "total_in_universe":    len(feat_matrix),
            "bull_ml_candidates":   len(long_top_df),
            "bear_ml_candidates":   len(bear_top_df),
            "long_alerts_generated": len(alert_dicts),
            "bear_alerts_generated": len(bear_dicts),
        },
    }
    logger.info(f"Pipeline complete: {len(alert_dicts)} long + {len(bear_dicts)} bear alerts")

    # Persist today's picks to AlertHistory so they appear in History tab
    try:
        from .db import save_alerts, create_alert_history_table
        create_alert_history_table()
        if alert_dicts:
            save_alerts(alert_dicts, as_of)
        if bear_dicts:
            save_alerts(bear_dicts, as_of)
        logger.info(f"Saved {len(alert_dicts)} long + {len(bear_dicts)} bear alerts to AlertHistory")
    except Exception as _e:
        logger.warning(f"Could not save live alerts to AlertHistory: {_e}")

    return result
