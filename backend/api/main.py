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

import pandas as pd

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from ..engine.pipeline import run_pipeline
from ..engine.regime import detect_regime
from ..engine.rag import get_rag_stats, query_similar_patterns
from ..engine.ml_model import train as train_model, train_bear as train_bear_model
from ..engine.alerts import regime_to_plain_english, update_entry_tiers_live
from ..engine.db import (
    get_alert_history, get_winrate_stats,
    compute_and_update_outcomes, create_alert_history_table,
    get_most_recent_picks,
)
from ..engine.config import DRIFT_REPORTS_DIR, MODELS_DIR
from ..engine.backtest import run_backtest, get_latest_backtest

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

# Disk-backed status files (survive uvicorn hot-reloads)
_TRAIN_STATUS_FILE    = Path("data/train_status.json")
_BACKTEST_STATUS_FILE = Path("data/backtest_status.json")
_RAG_BF_STATUS_FILE   = Path("data/rag_winrate_status.json")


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


def _persist_status(path: Path, d: dict):
    """Write status dict to disk so it survives hot-reloads."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, default=str))
    except Exception:
        pass


def _read_status(path: Path, default: dict) -> dict:
    """Read status from disk, falling back to default."""
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return default


def _clear_stale_status(path: Path, default: dict):
    """If status says 'running' on startup, the background task was killed — mark as failed."""
    s = _read_status(path, default)
    if s.get("running"):
        _persist_status(path, {**default, "running": False, "done": False,
                                "error": "Server restarted — training was interrupted. Please retrain.",
                                "phase": "error"})


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat(), "version": "v2-with-sector-weather"}


@app.delete("/alerts/date/{signal_date}")
def delete_alerts_for_date(signal_date: str):
    """
    Delete all AlertHistory rows for a specific date.
    Use when alerts were generated from stale/wrong data and need to be purged.
    Example: DELETE /alerts/date/2026-06-09
    """
    from ..engine.db import get_conn
    try:
        dt = date.fromisoformat(signal_date)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid date format: {signal_date}. Use YYYY-MM-DD.")
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM AlertHistory WHERE signal_date = ?", dt)
        count = cur.fetchone()[0]
        cur.execute("DELETE FROM AlertHistory WHERE signal_date = ?", dt)
        conn.commit()
    # Clear pipeline cache so next /alerts fetch re-runs without the deleted date
    global _pipeline_cache
    _pipeline_cache = {}
    try:
        if _CACHE_FILE.exists():
            _CACHE_FILE.unlink()
    except Exception:
        pass
    logger.info(f"Deleted {count} AlertHistory rows for {signal_date}")
    return {"deleted": count, "date": signal_date}


@app.get("/data/health")
def data_health():
    """
    Check freshness of all critical data tables + ML models.
    Returns per-table status and an overall is_healthy flag.
    Used by the UI to show a staleness warning banner.
    """
    from ..engine.db import get_conn
    from ..engine.ml_model import MODEL_PATH, BEAR_MODEL_PATH
    import time

    today = date.today()

    def last_business_day(d):
        """Most recent weekday on or before d."""
        from datetime import timedelta
        while d.weekday() >= 5:   # 5=Sat, 6=Sun
            d -= timedelta(days=1)
        return d

    expected_date = last_business_day(today)
    issues = []
    checks = {}

    # ── DB table freshness ────────────────────────────────────────
    table_checks = [
        ("StockPriceHistory", "PriceDate",   "Price History",  1),
        ("BestOptions",       "OptionDate",  "Options Data",   1),
    ]
    try:
        with get_conn() as conn:
            cur = conn.cursor()
            for tbl, col, label, max_stale_days in table_checks:
                cur.execute(f"SELECT MAX({col}), COUNT(*) FROM {tbl}")
                r = cur.fetchone()
                latest = r[0]
                rows   = int(r[1])
                if latest is None:
                    checks[tbl] = {"label": label, "status": "empty", "latest": None, "days_stale": None}
                    issues.append(f"{label} table is empty")
                    continue
                days_stale = (today - latest).days
                ok = days_stale <= max_stale_days or latest >= expected_date
                checks[tbl] = {
                    "label":      label,
                    "status":     "ok" if ok else "stale",
                    "latest":     str(latest),
                    "days_stale": days_stale,
                    "rows":       rows,
                }
                if not ok:
                    issues.append(f"{label} last updated {latest} ({days_stale}d ago) — run market data refresh")

            # SPY specifically (needed for regime)
            cur.execute("SELECT MAX(PriceDate) FROM StockPriceHistory WHERE Symbol='SPY'")
            spy_date = cur.fetchone()[0]
            spy_stale = (today - spy_date).days if spy_date else 999
            spy_ok = spy_stale <= 1 or (spy_date and spy_date >= expected_date)
            checks["SPY"] = {
                "label":      "Market Regime (SPY)",
                "status":     "ok" if spy_ok else "stale",
                "latest":     str(spy_date) if spy_date else None,
                "days_stale": spy_stale,
            }
            if not spy_ok:
                issues.append(f"SPY price missing for regime — last data {spy_date} ({spy_stale}d ago)")

            # AlertHistory coverage
            cur.execute("SELECT MAX(signal_date), COUNT(*) FROM AlertHistory")
            r = cur.fetchone()
            ah_latest = r[0]
            ah_rows   = int(r[1])
            checks["AlertHistory"] = {
                "label":  "Alert History",
                "status": "ok" if ah_rows > 0 else "empty",
                "latest": str(ah_latest) if ah_latest else None,
                "rows":   ah_rows,
            }
            if ah_rows == 0:
                issues.append("Alert History is empty — run Backfill & Reload")

    except Exception as e:
        checks["db"] = {"label": "Database", "status": "error", "error": str(e)}
        issues.append(f"Database connection error: {e}")

    # ── ML model freshness ────────────────────────────────────────
    import time as _time
    for path, label in [(MODEL_PATH, "Bull Model"), (BEAR_MODEL_PATH, "Bear Model")]:
        if not path.exists():
            checks[label] = {"label": label, "status": "missing"}
            issues.append(f"{label} not trained yet — run Train Bull/Bear Model")
        else:
            age_days = (_time.time() - path.stat().st_mtime) / 86400
            checks[label] = {
                "label":    label,
                "status":   "ok" if age_days < 30 else "stale",
                "age_days": round(age_days, 1),
            }
            if age_days > 30:
                issues.append(f"{label} is {int(age_days)}d old — consider retraining")

    return {
        "is_healthy":    len(issues) == 0,
        "issues":        issues,
        "checks":        checks,
        "expected_date": str(expected_date),
        "as_of":         str(today),
    }


@app.post("/restart")
def restart_backend(background_tasks: BackgroundTasks):
    """
    Hard restart: clears all in-memory caches then exits the worker process.
    Uvicorn's --reload watcher will respawn it immediately with fresh source code.
    """
    global _pipeline_cache, _backfill_status
    _pipeline_cache  = {}
    _backfill_status = {"running": False, "step": "", "done": False, "error": ""}
    try:
        if _CACHE_FILE.exists():
            _CACHE_FILE.unlink()
    except Exception:
        pass
    logger.info("Backend hard-restart: worker process will exit and reload now.")

    def _do_exit():
        import time
        time.sleep(0.6)   # allow response to be sent first
        os._exit(0)        # uvicorn watcher sees child exit and respawns with new code

    background_tasks.add_task(_do_exit)
    return {"status": "restarting", "message": "Server reloading — refresh in 5 seconds", "timestamp": datetime.utcnow().isoformat()}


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
    Falls back to the most recent cached result if today has no data yet.
    """
    global _pipeline_cache

    target_date = date.fromisoformat(as_of) if as_of else date.today()

    def _add_fallback(res: dict) -> dict:
        """Inject fallback_alerts and sector_weather into result."""
        if not res.get("alerts") and not res.get("fallback_alerts"):
            fb_date, fb_picks = get_most_recent_picks(max_days_back=7)
            if fb_picks:
                res["fallback_alerts"] = fb_picks
                res["fallback_date"]   = fb_date
        if not res.get("bear_alerts"):
            try:
                _, fb_bears = get_most_recent_picks(max_days_back=7, direction="SHORT")
                if fb_bears:
                    res["bear_alerts"] = fb_bears
            except Exception:
                pass
        # Always inject fresh sector_weather from DB (independent of pipeline cache age)
        if not res.get("sector_weather"):
            try:
                from ..engine.db import get_sector_rotation_signals
                sec_rot = get_sector_rotation_signals(target_date)
                _emoji = {"XLK":"💻","XLV":"🏥","XLY":"🛍️","XLF":"🏦","XLE":"⛽","XLI":"🏭","XLC":"📡","XLB":"🧱","XLP":"🧴","XLRE":"🏠","XLU":"⚡"}
                _names = {"XLK":"Tech","XLV":"Health","XLY":"Shopping","XLF":"Finance","XLE":"Energy","XLI":"Industry","XLC":"Telecom","XLB":"Materials","XLP":"Staples","XLRE":"Real Estate","XLU":"Utilities"}
                sc = {}
                if not sec_rot.empty:
                    for etf, row in sec_rot.iterrows():
                        sc[etf] = {"signal": str(row.get("SectorSignal") or ""), "rs_20d": float(row.get("RSvsSPY_20d") or 0), "pcr": float(row.get("PCR_NearTerm") or 1), "dry_up": bool(row.get("VolumeDryUp") or False)}
                sw = []
                for etf in ["XLK","XLV","XLY","XLF","XLE","XLI","XLC","XLB","XLP","XLRE","XLU"]:
                    ctx = sc.get(etf, {})
                    sw.append({"etf": etf, "sector": _names.get(etf, etf), "emoji": _emoji.get(etf, "📊"), "signal": ctx.get("signal", ""), "rs_20d": round(ctx.get("rs_20d", 0.0), 2), "pcr": round(ctx.get("pcr", 1.0), 3), "dry_up": ctx.get("dry_up", False)})
                if any(s["signal"] for s in sw):
                    res["sector_weather"] = sw
            except Exception as _e:
                logger.debug(f"sector_weather fallback failed: {_e}")
        # Enrich fallback/bear alerts that are missing sector info.
        # Build symbol→sector lookup from StockSectors, then join with sector_weather.
        _all_fallback_alerts = (
            (res.get("fallback_alerts") or []) +
            (res.get("bear_alerts") or []) +
            (res.get("alerts") or [])
        )
        _missing_sector = [a for a in _all_fallback_alerts if not a.get("sector_name") and not a.get("sector_signal")]
        if _missing_sector and res.get("sector_weather"):
            try:
                from ..engine.db import get_sector_features, SECTOR_CODE_TO_ETF
                _syms = list({a["symbol"] for a in _missing_sector})
                _sec_df = get_sector_features(_syms)
                # Build ETF→weather lookup
                _etf_weather = {s["etf"]: s for s in res["sector_weather"]}
                # Full sector name → short weather name lookup
                _FULL_TO_ETF = {
                    "Information Technology": "XLK", "Health Care": "XLV",
                    "Consumer Discretionary": "XLY", "Financials": "XLF",
                    "Energy": "XLE", "Industrials": "XLI",
                    "Communication Services": "XLC", "Materials": "XLB",
                    "Consumer Staples": "XLP", "Real Estate": "XLRE", "Utilities": "XLU",
                }
                _CODE_TO_NAME = {v: k for k, v in {
                    "Information Technology":1,"Health Care":2,"Consumer Discretionary":3,
                    "Financials":4,"Energy":5,"Industrials":6,"Communication Services":7,
                    "Materials":8,"Consumer Staples":9,"Real Estate":10,"Utilities":11,
                }.items()}
                _ETF_NAMES = {
                    "URA":"Uranium ETF","SMH":"Semiconductor ETF","SOXL":"Semiconductor ETF",
                    "SOXS":"Semiconductor ETF","GLD":"Gold ETF","SLV":"Silver ETF",
                    "TLT":"Bond ETF","IWM":"Small-Cap ETF","QQQ":"Nasdaq ETF",
                    "SPY":"S&P 500 ETF","ARKK":"Innovation ETF","XBI":"Biotech ETF",
                    "IBB":"Biotech ETF","KWEB":"China Tech ETF","FXI":"China ETF",
                    "EEM":"Emerging Markets ETF","GDX":"Gold Miners ETF","GDXJ":"Gold Miners ETF",
                    "REMX":"Rare Earth ETF","COPX":"Copper ETF","USO":"Oil ETF",
                    "BOIL":"Natural Gas ETF","KOLD":"Natural Gas ETF",
                }
                for _a in _missing_sector:
                    _sym = _a["symbol"]
                    if _sym in _sec_df.index:
                        _code = int(_sec_df.loc[_sym, "sector_code"])
                        _etf  = SECTOR_CODE_TO_ETF.get(_code, "")
                        _w    = _etf_weather.get(_etf, {})
                        _a["sector_name"]    = _CODE_TO_NAME.get(_code, "") or _ETF_NAMES.get(_sym, "")
                        _a["sector_signal"]  = _w.get("signal", "")
                        _a["sector_rs_20d"]  = _w.get("rs_20d", 0)
                        _a["sector_is_hot"]  = _w.get("signal") == "ACCELERATING"
                        _a["sector_caution"] = _w.get("signal") == "LAGGING"
            except Exception as _se:
                logger.debug(f"Sector enrichment for fallback alerts failed: {_se}")

        # Add regime plain-English if missing
        if not res.get("regime_plain") and res.get("regime"):
            try:
                from ..engine.alerts import regime_to_plain_english
                res["regime_plain"], res["regime_desc_plain"] = regime_to_plain_english(res["regime"])
            except Exception:
                pass
        return res

    # Return cache if same day
    if _pipeline_cache.get("as_of") == str(target_date):
        return _add_fallback(_pipeline_cache)

    # Try file cache for today
    file_cache = _load_cache()
    if file_cache.get("as_of") == str(target_date):
        _pipeline_cache = file_cache
        return _add_fallback(_pipeline_cache)

    # Run fresh pipeline
    logger.info(f"Running pipeline for {target_date}")
    try:
        result = run_pipeline(as_of=target_date)
        _pipeline_cache = result
        _save_cache(result)
    except Exception as e:
        logger.error(f"Pipeline error: {e}", exc_info=True)
        result = {"alerts": [], "as_of": str(target_date), "error": str(e)}

    return _add_fallback(result)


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


_rag_rebuild_status: dict = {"running": False, "indexed": 0, "done": False, "error": ""}

@app.get("/rag/rebuild/status")
def rag_rebuild_status():
    return _rag_rebuild_status


@app.post("/rag/rebuild")
def rag_rebuild(background_tasks: BackgroundTasks, force: bool = True):
    """Rebuild ChromaDB from AlertHistory — run after backfill or DB wipe."""
    global _rag_rebuild_status
    if _rag_rebuild_status["running"]:
        return {"status": "already running", **_rag_rebuild_status}
    _rag_rebuild_status = {"running": True, "indexed": 0, "done": False, "error": ""}

    def _run():
        global _rag_rebuild_status
        try:
            from ..engine.rag import index_historical_patterns
            from ..engine.db import get_historical_outcomes
            from ..engine.features import build_feature_matrix

            hist_df = get_historical_outcomes()
            if hist_df.empty:
                _rag_rebuild_status = {"running": False, "indexed": 0, "done": True,
                                       "error": "No historical outcomes in DB yet — run backfill first."}
                return

            def _progress(info):
                global _rag_rebuild_status
                phase = info.get("phase", "")
                if phase == "building":
                    _rag_rebuild_status["step"] = f"Building docs… {info.get('docs_built', 0)} built"
                elif phase == "embedding":
                    embedded = info.get("embedded", 0)
                    total = info.get("total", 0)
                    _rag_rebuild_status["step"] = f"Embedding… {embedded}/{total}"
                    _rag_rebuild_status["indexed"] = embedded

            n = index_historical_patterns(hist_df, build_feature_matrix,
                                          force_reindex=force, progress_callback=_progress)
            _rag_rebuild_status = {"running": False, "indexed": n, "done": True, "error": "", "step": ""}
            logger.info(f"RAG rebuild complete: {n} patterns indexed")
        except Exception as e:
            logger.error(f"RAG rebuild error: {e}", exc_info=True)
            _rag_rebuild_status = {"running": False, "indexed": 0, "done": False, "error": str(e)}

    background_tasks.add_task(_run)
    return {"status": "rag rebuild started"}


_RAG_BF_STATUS_DEFAULT = {"running": False, "done": False, "updated": 0, "total": 0,
                           "pct": 0, "step": "", "error": ""}
_rag_bf_status: dict = _read_status(_RAG_BF_STATUS_FILE, _RAG_BF_STATUS_DEFAULT)


def _set_rag_bf_status(d: dict):
    global _rag_bf_status
    _rag_bf_status = d
    _persist_status(_RAG_BF_STATUS_FILE, d)


@app.get("/rag/backfill-winrates/status")
def rag_backfill_winrates_status():
    """Current status of the RAG win-rate backfill job."""
    return _read_status(_RAG_BF_STATUS_FILE, _RAG_BF_STATUS_DEFAULT)


@app.post("/rag/backfill-winrates")
def rag_backfill_winrates(background_tasks: BackgroundTasks, days: int = 180):
    """
    Backfill rag_win_rate for AlertHistory rows that currently have NULL.
    Runs in background. Poll GET /rag/backfill-winrates/status for progress.
    """
    current = _read_status(_RAG_BF_STATUS_FILE, _RAG_BF_STATUS_DEFAULT)
    if current.get("running"):
        return {"status": "already running", **current}

    _set_rag_bf_status({"running": True, "done": False, "updated": 0, "total": 0,
                        "pct": 0, "step": "starting", "error": "",
                        "started": datetime.utcnow().isoformat()})

    def _run():
        from ..engine.rag import backfill_rag_winrates

        def _cb(pct: int, step: str, detail: str = ""):
            _set_rag_bf_status({**_read_status(_RAG_BF_STATUS_FILE, _RAG_BF_STATUS_DEFAULT),
                                "pct": pct, "step": step, "detail": detail})

        try:
            result = backfill_rag_winrates(days=days, progress_callback=_cb)
            _set_rag_bf_status({
                "running": False, "done": True, "error": "",
                "updated": result["updated"], "skipped": result["skipped"],
                "errors": result["errors"], "pct": 100,
                "step": f"Done — {result['updated']} rows updated",
            })
            logger.info(f"RAG win-rate backfill done: {result}")
        except Exception as e:
            logger.error(f"RAG win-rate backfill error: {e}", exc_info=True)
            _set_rag_bf_status({"running": False, "done": False, "error": str(e),
                                "pct": 0, "step": "error", "updated": 0, "total": 0})

    background_tasks.add_task(_run)
    return {"status": "rag win-rate backfill started",
            "message": "Poll GET /rag/backfill-winrates/status for progress."}


@app.get("/rag/similar")
def rag_similar(symbol: str, date: Optional[str] = None):
    """
    Return the top similar RAG patterns for a symbol+date from AlertHistory.
    Used by the History tab More Info / RAG button.
    """
    try:
        from ..engine.features import build_feature_matrix
        from datetime import date as date_cls

        as_of = date_cls.fromisoformat(date) if date else date_cls.today()
        feat_matrix = build_feature_matrix(as_of=as_of)

        if feat_matrix.empty or symbol.upper() not in feat_matrix.index:
            # Fall back: query by symbol name text only
            from ..engine.rag import _get_collection
            col = _get_collection()
            results = col.query(
                query_texts=[f"{symbol.upper()} swing trade setup"],
                n_results=10,
                include=["metadatas", "distances"],
            )
            metas  = results["metadatas"][0]
            dists  = results["distances"][0]
            matches = [
                {
                    "symbol":         m.get("symbol"),
                    "date":           m.get("signal_date"),
                    "win_label":      bool(m.get("win_label", 0)),
                    "forward_return": round(float(m.get("forward_return", 0)), 4),
                    "similarity":     round(1 - d, 3),
                }
                for m, d in zip(metas, dists)
            ]
            wins = [m["win_label"] for m in matches]
            rets = [m["forward_return"] for m in matches]
            return {
                "symbol": symbol.upper(),
                "date": str(as_of),
                "win_rate": round(sum(wins) / len(wins), 3) if wins else None,
                "avg_return": round(sum(rets) / len(rets), 4) if rets else None,
                "confidence": len(matches),
                "matches": matches,
                "summary": f"Found {len(matches)} patterns mentioning {symbol.upper()}.",
            }

        features = feat_matrix.loc[symbol.upper()]
        rag_result = query_similar_patterns(symbol.upper(), features, top_k=15)

        # Flatten matches for JSON serialisation
        raw = rag_result.get("matches", [])
        if raw and isinstance(raw[0], dict) and "symbol" not in raw[0]:
            # matches may be stored differently — rebuild from metadatas
            pass

        # matches is list of tuples: (symbol, date, win_label, forward_return, similarity)
        raw_matches = rag_result.get("matches", [])
        matches = [
            {
                "symbol":         m[0],
                "date":           m[1],
                "win_label":      bool(m[2]),
                "forward_return": round(float(m[3]), 4),
                "similarity":     round(float(m[4]), 3),
            }
            for m in raw_matches
        ]

        return {
            "symbol":     symbol.upper(),
            "date":       str(as_of),
            "win_rate":   rag_result.get("win_rate"),
            "avg_return": rag_result.get("avg_return"),
            "confidence": rag_result.get("confidence", 0),
            "summary":    rag_result.get("summary", ""),
            "matches":    matches,
        }
    except Exception as e:
        logger.error(f"/rag/similar error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


def _clear_stale_drift_report():
    """Delete today's drift report so next pipeline run regenerates it with new reference."""
    try:
        from datetime import date as _date
        today_report = DRIFT_REPORTS_DIR / f"{_date.today()}.json"
        if today_report.exists():
            today_report.unlink()
            logger.info("Cleared stale drift report — will regenerate on next pipeline run.")
    except Exception as e:
        logger.debug(f"Could not clear drift report: {e}")


@app.get("/model/drift")
def get_drift_report():
    """Latest feature drift report from drift_monitor."""
    try:
        from ..engine.ml_model import MODEL_PATH
        reports = sorted(DRIFT_REPORTS_DIR.glob("*.json"), reverse=True)
        if not reports:
            return {"drift_detected": False, "features_drifted": [], "max_psi": 0.0,
                    "note": "Not measured yet — click Reload Picks to run drift check."}
        report = json.loads(reports[0].read_text())
        # If model was retrained after the report was written, mark as stale
        ref_path = MODELS_DIR / "training_reference.parquet"
        if ref_path.exists() and reports[0].exists():
            ref_mtime    = ref_path.stat().st_mtime
            report_mtime = reports[0].stat().st_mtime
            if ref_mtime > report_mtime:
                report["drift_detected"]   = False
                report["features_drifted"] = []
                report["note"] = "Reference updated after last check — reload picks to re-check drift."
        return report
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/model/features")
def get_feature_importance():
    """Top 15 SHAP feature importances from last training run."""
    shap_path = MODELS_DIR / "shap_importance.csv"
    if not shap_path.exists():
        return {"features": [], "note": "No feature importance yet — train model first."}
    try:
        import pandas as pd
        df = pd.read_csv(shap_path).head(15)
        return {"features": df.to_dict("records")}
    except Exception as e:
        raise HTTPException(500, str(e))


_TRAIN_STATUS_DEFAULT = {"running": False, "done": False, "error": "", "metrics": {}, "phase": ""}
_train_status: dict = _read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT)


def _set_train_status(d: dict):
    global _train_status
    _train_status = d
    _persist_status(_TRAIN_STATUS_FILE, d)


@app.get("/model/train/status")
def get_train_status():
    # Always read from disk — survives hot-reloads
    s = _read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT)
    # Augment with model file info so UI can verify completion independently
    from ..engine.ml_model import MODEL_PATH, BEAR_MODEL_PATH
    import time
    s["bull_model_exists"] = MODEL_PATH.exists()
    s["bear_model_exists"] = BEAR_MODEL_PATH.exists()
    if MODEL_PATH.exists():
        mtime = MODEL_PATH.stat().st_mtime
        s["bull_model_age_hours"] = round((time.time() - mtime) / 3600, 1)
    if BEAR_MODEL_PATH.exists():
        mtime = BEAR_MODEL_PATH.stat().st_mtime
        s["bear_model_age_hours"] = round((time.time() - mtime) / 3600, 1)
    return s


@app.post("/model/train")
def trigger_training(background_tasks: BackgroundTasks):
    """Trigger ML model retraining in background. Poll /model/train/status for progress."""
    current = _read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT)
    if current.get("running"):
        return {"status": "already running", **current}

    status = {"running": True, "done": False, "error": "", "metrics": {},
              "phase": "starting", "started": datetime.utcnow().isoformat()}
    _set_train_status(status)

    def _train():
        def _cb(pct: int, phase: str, detail: str = ""):
            _set_train_status({**_read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT),
                               "pct": pct, "phase": phase, "detail": detail})
        try:
            metrics = train_model(progress_callback=_cb)
            _clear_stale_drift_report()
            _set_train_status({
                "running": False, "done": True, "error": "",
                "metrics": metrics, "phase": "complete", "pct": 100,
                "auc": metrics.get("auc"), "feature_count": metrics.get("feature_count"),
            })
            logger.info(f"Bull training complete: {metrics}")
        except Exception as e:
            logger.error(f"Training error: {e}", exc_info=True)
            _set_train_status({"running": False, "done": False, "error": str(e),
                               "phase": "error", "metrics": {}, "pct": 0})

    background_tasks.add_task(_train)
    return {"status": "training started", "message": "Poll GET /model/train/status for progress."}


@app.post("/model/bear/train")
def trigger_bear_training(background_tasks: BackgroundTasks):
    """Trigger bear/short ML model training in background."""
    current = _read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT)
    if current.get("running"):
        return {"status": "already running", **current}

    status = {"running": True, "done": False, "error": "", "metrics": {},
              "phase": "training bear model (this takes 15-30 min)…",
              "started": datetime.utcnow().isoformat()}
    _set_train_status(status)

    def _train():
        def _cb(pct: int, phase: str, detail: str = ""):
            _set_train_status({**_read_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT),
                               "pct": pct, "phase": phase, "detail": detail})
        try:
            metrics = train_bear_model(progress_callback=_cb)
            _clear_stale_drift_report()
            _set_train_status({
                "running": False, "done": True, "error": "",
                "metrics": metrics, "phase": "complete", "pct": 100,
                "bear_auc": metrics.get("bear_auc"), "feature_count": metrics.get("feature_count"),
            })
            logger.info(f"Bear training complete: {metrics}")
        except Exception as e:
            logger.error(f"Bear training error: {e}", exc_info=True)
            _set_train_status({"running": False, "done": False, "error": str(e),
                               "phase": "error", "metrics": {}, "pct": 0})

    background_tasks.add_task(_train)
    return {"status": "bear training started", "message": "Poll GET /model/train/status for progress."}


@app.get("/model/bear/status")
def bear_model_status():
    """Check whether the bear model files exist."""
    from ..engine.ml_model import BEAR_MODEL_PATH, BEAR_T2_MODEL_PATH
    return {
        "bear_model_exists":    BEAR_MODEL_PATH.exists(),
        "bear_t2_model_exists": BEAR_T2_MODEL_PATH.exists(),
        "bear_model_path":      str(BEAR_MODEL_PATH),
    }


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


# ── Alert History endpoints ────────────────────────────────────────────────────

@app.on_event("startup")
def startup_event():
    """Ensure AlertHistory table exists on startup. Clear stale training/backtest locks."""
    try:
        create_alert_history_table()
    except Exception as e:
        logger.warning(f"AlertHistory table init: {e}")

    # If status says "running" but we just started, the background task was killed.
    # Mark as failed so the UI doesn't poll forever.
    _clear_stale_status(_TRAIN_STATUS_FILE, _TRAIN_STATUS_DEFAULT)
    _clear_stale_status(_BACKTEST_STATUS_FILE, _BACKTEST_STATUS_DEFAULT)
    _clear_stale_status(_RAG_BF_STATUS_FILE, _RAG_BF_STATUS_DEFAULT)


@app.get("/history")
def alert_history(days: int = 180, direction: str = "LONG"):
    """Historical alerts with outcomes from AlertHistory table."""
    try:
        df = get_alert_history(days=days, direction=direction.upper())
        if df.empty:
            return {"alerts": [], "message": "No history yet — run backfill.py first"}
        import numpy as np
        # Replace NaN/NaT with None, convert numpy scalars, dates to strings
        df = df.where(pd.notna(df), None)
        records = []
        for row in df.to_dict("records"):
            clean = {}
            for k, v in row.items():
                if isinstance(v, float) and (v != v):  # nan check
                    clean[k] = None
                elif isinstance(v, np.integer):
                    clean[k] = int(v)
                elif isinstance(v, np.floating):
                    clean[k] = None if np.isnan(v) else float(v)
                elif isinstance(v, np.bool_):
                    clean[k] = bool(v)
                elif hasattr(v, "isoformat"):
                    clean[k] = str(v)
                else:
                    clean[k] = v
            records.append(clean)
        return {"alerts": records, "count": len(records), "days": days}
    except Exception as e:
        logger.error(f"/history error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


@app.get("/history/winrate")
def history_winrate():
    """Win rate statistics from AlertHistory."""
    try:
        return get_winrate_stats()
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/history/compute-outcomes")
def compute_outcomes_endpoint():
    """Compute forward-return outcomes for all AlertHistory rows with no win_label yet.
    Runs synchronously — returns count of rows updated. Takes ~5-30s for large histories."""
    try:
        n = compute_and_update_outcomes()
        logger.info(f"Outcomes computed: {n} updated")
        from ..engine.db import get_conn
        with get_conn() as conn:
            total_with = conn.execute(
                "SELECT COUNT(*) FROM AlertHistory WHERE win_label IS NOT NULL"
            ).fetchone()[0]
        return {"status": "done", "updated": n, "total_with_outcomes": int(total_with)}
    except Exception as e:
        logger.error(f"Outcome computation error: {e}", exc_info=True)
        raise HTTPException(500, str(e))


# ── Backfill endpoint ──────────────────────────────────────────────────────────

_backfill_status: dict = {"running": False, "step": "", "done": False, "error": ""}

@app.get("/backfill/status")
def backfill_status():
    return _backfill_status

@app.post("/backfill")
def run_backfill(background_tasks: BackgroundTasks, days: int = 400, force: bool = False):
    """
    Resumable backfill: skips dates already in AlertHistory, resumes from where it left off.
    force=true reprocesses ALL dates — use this after fixing entry price bugs or retraining.
    Called from UI Backfill & Reload button.
    """
    global _backfill_status
    if _backfill_status["running"]:
        return {"status": "already running", **_backfill_status}

    _backfill_status = {"running": True, "step": "starting", "done": False, "error": "",
                        "processed": 0, "total": 0, "force": force}

    def _run():
        global _backfill_status, _pipeline_cache
        try:
            import sys, os, subprocess, threading
            from concurrent.futures import ThreadPoolExecutor, as_completed
            sys.path.insert(0, os.getcwd())
            from backfill import (
                get_available_dates, get_already_backfilled, _backfill_date,
            )
            from backend.engine.db import save_alerts, compute_and_update_outcomes
            from backend.engine.ml_model import load_model, load_t2_model, load_bear_model

            # ── Step 0: Update StockPriceHistory + regime/sector signals first ──
            # This ensures entry prices in the feature matrix are current before
            # we build features for each historical date.
            engine_path = os.path.normpath(os.path.join(
                os.path.dirname(__file__), "..", "..", "..", "shared", "market_data_engine.py"
            ))
            if os.path.exists(engine_path):
                _backfill_status["step"] = "updating prices via market_data_engine…"
                logger.info(f"Backfill: running market_data_engine at {engine_path}")
                try:
                    result = subprocess.run(
                        [sys.executable, engine_path],
                        capture_output=True, text=True, timeout=300,
                    )
                    if result.returncode != 0:
                        logger.warning(f"market_data_engine non-zero exit: {result.stderr[-500:]}")
                    else:
                        logger.info("market_data_engine complete — prices/regime/sectors updated")
                except Exception as _me:
                    logger.warning(f"market_data_engine failed (continuing anyway): {_me}")
            else:
                logger.warning(f"market_data_engine not found at {engine_path} — skipping price update")

            all_dates = get_available_dates(days)
            if force:
                remaining = sorted(all_dates)
                logger.info(f"Force reprocess: {len(remaining)} dates")
            else:
                done_long  = get_already_backfilled("LONG")
                done_short = get_already_backfilled("SHORT")
                remaining  = sorted(
                    d for d in all_dates
                    if str(d) not in done_long or str(d) not in done_short
                )

            _backfill_status["total"] = len(remaining)
            _backfill_status["step"]  = f"0/{len(remaining)} dates — loading models"
            logger.info(f"Backfill: {len(remaining)} dates to process")

            # Load models once — shared across all worker threads (read-only, thread-safe)
            models: dict = {}
            try:
                models["model"] = load_model()
            except FileNotFoundError:
                pass
            try:
                models["t2_model"] = load_t2_model()
            except Exception:
                pass
            try:
                models["bear_model"] = load_bear_model()
            except FileNotFoundError:
                pass

            total_alerts = 0
            completed    = 0
            lock         = threading.Lock()

            def _save(dt, long_a, bear_a):
                nonlocal total_alerts, completed
                if long_a:
                    save_alerts(long_a, dt)
                if bear_a:
                    save_alerts(bear_a, dt)
                with lock:
                    total_alerts += len(long_a) + len(bear_a)
                    completed    += 1
                    _backfill_status["processed"] = completed
                    _backfill_status["step"] = (
                        f"{completed}/{len(remaining)} dates processed "
                        f"({total_alerts} alerts)"
                    )

            with ThreadPoolExecutor(max_workers=4) as pool:
                futures = {
                    pool.submit(_backfill_date, dt, models): dt
                    for dt in remaining
                }
                for future in as_completed(futures):
                    dt = futures[future]
                    try:
                        long_a, bear_a = future.result()
                    except Exception as ex:
                        logger.warning(f"{dt} backfill error: {ex}")
                        long_a, bear_a = [], []
                    _save(dt, long_a, bear_a)

            _backfill_status["step"] = "computing outcomes…"
            updated = compute_and_update_outcomes()

            _backfill_status["step"] = "refreshing today's alerts…"
            result = run_pipeline()
            _pipeline_cache = result
            _save_cache(result)

            _backfill_status = {
                "running":   False,
                "step":      "done",
                "done":      True,
                "error":     "",
                "processed": len(remaining),
                "total":     len(remaining),
                "alerts":    len(result.get("alerts", [])),
                "outcomes_updated": updated,
            }
            logger.info(f"Backfill complete — {total_alerts} alerts, {updated} outcomes updated")

        except Exception as e:
            logger.error(f"Backfill error: {e}", exc_info=True)
            _backfill_status = {"running": False, "step": "error", "done": False,
                                "error": str(e), "processed": _backfill_status.get("processed", 0),
                                "total": _backfill_status.get("total", 0)}

    background_tasks.add_task(_run)
    return {"status": "backfill started", "days": days}


# ── Market data refresh endpoint ───────────────────────────────────────────────

_market_refresh_status: dict = {"running": False, "step": "", "done": False, "error": ""}

@app.get("/market-data/status")
def market_data_status():
    return _market_refresh_status


@app.post("/market-data/refresh")
def refresh_market_data(background_tasks: BackgroundTasks):
    """
    Run the shared market_data_engine.py — updates MarketRegimeSignal +
    SectorRotationSignal tables so sector weather data stays fresh.
    Clears the pipeline cache afterwards so the next /alerts call
    picks up the new sector signals.
    """
    global _market_refresh_status
    if _market_refresh_status["running"]:
        return {"status": "already running", **_market_refresh_status}

    _market_refresh_status = {"running": True, "step": "starting", "done": False, "error": ""}

    def _run():
        global _market_refresh_status, _pipeline_cache
        import subprocess, sys, os
        engine_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "..", "shared", "market_data_engine.py"
        )
        engine_path = os.path.normpath(engine_path)
        try:
            if not os.path.exists(engine_path):
                raise FileNotFoundError(f"market_data_engine.py not found at {engine_path}")

            _market_refresh_status["step"] = "running market_data_engine…"
            logger.info(f"Running market_data_engine: {engine_path}")

            result = subprocess.run(
                [sys.executable, engine_path],
                capture_output=True, text=True, timeout=300,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr[-2000:] if result.stderr else "non-zero exit")

            # Clear pipeline cache so next /alerts re-runs with fresh sector signals
            _pipeline_cache = {}
            try:
                if _CACHE_FILE.exists():
                    _CACHE_FILE.unlink()
            except Exception:
                pass

            _market_refresh_status = {
                "running": False, "step": "done", "done": True, "error": "",
                "stdout_tail": result.stdout[-500:] if result.stdout else "",
            }
            logger.info("market_data_engine refresh complete")

        except Exception as e:
            logger.error(f"market-data refresh error: {e}", exc_info=True)
            _market_refresh_status = {
                "running": False, "step": "error", "done": False, "error": str(e),
            }

    background_tasks.add_task(_run)
    return {"status": "market data refresh started", "timestamp": datetime.utcnow().isoformat()}


# ── Entry tier check (call at market open for live gap classification) ────────

@app.post("/alerts/entry-check")
def entry_check(background_tasks: BackgroundTasks):
    """
    Re-classify entry tiers for today's alerts using live Finnhub quotes.
    Call this at market open (9:30am) to get accurate BUY/WAIT/SKIP instructions.
    Updates the pipeline cache so the /alerts endpoint shows fresh entry tiers.
    """
    global _pipeline_cache
    result = _pipeline_cache.copy()
    alerts_list = result.get("alerts", [])
    bear_alerts  = result.get("bear_alerts", [])

    if not alerts_list and not bear_alerts:
        return {"status": "no_alerts", "message": "No alerts in cache. Run refresh first."}

    # Update entry tiers with live prices
    today = date.today()
    updated_long  = update_entry_tiers_live(today, alerts_list)
    updated_short = update_entry_tiers_live(today, bear_alerts)

    result["alerts"]      = updated_long
    result["bear_alerts"] = updated_short
    _pipeline_cache = result

    # Count how many changed
    skips    = sum(1 for a in updated_long  if a.get("entry_tier") == "SKIP_GAP")
    confirms = sum(1 for a in updated_long  if a.get("entry_tier") == "TOMORROW_CONFIRM")
    flat     = sum(1 for a in updated_long  if a.get("entry_tier") == "TONIGHT_OR_FLAT_OPEN")

    return {
        "status":  "updated",
        "long_alerts": len(updated_long),
        "skip_gap":    skips,
        "wait_confirm": confirms,
        "enter_now":   flat,
        "timestamp": datetime.utcnow().isoformat(),
    }


# ── Backtest endpoints ────────────────────────────────────────────────────────

_BACKTEST_STATUS_DEFAULT = {"running": False, "done": False, "error": "", "started": ""}


def _set_backtest_status(d: dict):
    _persist_status(_BACKTEST_STATUS_FILE, d)


@app.get("/backtest/results")
def backtest_results():
    """Return most recent backtest results from disk."""
    data = get_latest_backtest()
    if data is None:
        return {"status": "no_results", "message": "No backtest run yet. POST /backtest/run first."}
    return data


@app.get("/backtest/status")
def backtest_status_endpoint():
    return _read_status(_BACKTEST_STATUS_FILE, _BACKTEST_STATUS_DEFAULT)


@app.post("/backtest/run")
def run_backtest_endpoint(background_tasks: BackgroundTasks, days: int = 365):
    """Run comprehensive backtest of AlertHistory. Takes ~5s. Results saved to disk."""
    current = _read_status(_BACKTEST_STATUS_FILE, _BACKTEST_STATUS_DEFAULT)
    if current.get("running"):
        return {"status": "already running", **current}

    _set_backtest_status({"running": True, "done": False, "error": "",
                          "started": datetime.utcnow().isoformat()})

    def _run():
        try:
            result = run_backtest(days=days)
            # run_backtest() may return {"error": "..."} for insufficient data (not a Python exception)
            if "error" in result and "total_trades" not in result:
                _set_backtest_status({
                    "running": False, "done": False,
                    "error": result["error"], "started": "",
                })
                return
            _set_backtest_status({
                "running":     False,
                "done":        True,
                "error":       "",
                "total_trades": result.get("total_trades", 0),
                "win_rate":    (result.get("baseline") or {}).get("win_rate"),
                "run_date":    result.get("run_date", ""),
            })
            logger.info(f"Backtest complete: {result.get('total_trades')} trades analyzed")
        except Exception as e:
            logger.error(f"Backtest error: {e}", exc_info=True)
            _set_backtest_status({
                "running": False, "done": False,
                "error": str(e), "started": "",
            })

    background_tasks.add_task(_run)
    return {"status": "backtest started", "days": days,
            "timestamp": datetime.utcnow().isoformat()}
