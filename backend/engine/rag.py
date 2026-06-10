"""
SmartSwingAgent — RAG Knowledge Base
Stores historical trade patterns as vectors in ChromaDB.
At alert time, retrieves the 10 most similar historical setups
and their outcomes — giving the LLM grounded evidence, not guesses.
"""

import logging
from datetime import date
from typing import Optional

import pandas as pd

from .config import (
    CHROMA_DIR, EMBED_MODEL,
    CHROMA_COLLECTION, RAG_TOP_K, RAG_MIN_MATCHES,
)
from .features import feature_to_text, FEATURE_COLS

logger = logging.getLogger(__name__)


_chroma_client     = None
_chroma_collection = None


def _get_chroma():
    """Lazy-load ChromaDB client (persists to disk like SQLite)."""
    global _chroma_client
    if _chroma_client is not None:
        return _chroma_client
    try:
        import chromadb
    except ImportError:
        raise RuntimeError("Install ChromaDB: pip install chromadb")
    try:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _chroma_client
    except Exception as e:
        # Corrupted DB — wipe and recreate so it doesn't crash the whole process
        import shutil
        logger.warning(f"ChromaDB corrupted ({e}) — wiping {CHROMA_DIR} and recreating")
        try:
            shutil.rmtree(CHROMA_DIR, ignore_errors=True)
            CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return _chroma_client


def _get_collection():
    global _chroma_collection
    if _chroma_collection is not None:
        return _chroma_collection
    client = _get_chroma()
    try:
        # Use local sentence-transformer embeddings — zero API cost, runs on CPU
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    except ImportError:
        raise RuntimeError("Install: pip install sentence-transformers")

    _chroma_collection = client.get_or_create_collection(
        name               = CHROMA_COLLECTION,
        embedding_function = embed_fn,
        metadata           = {"hnsw:space": "cosine"},
    )
    return _chroma_collection


def _reset_collection_cache():
    """Force _get_collection() to re-open the collection (call after a rebuild)."""
    global _chroma_client, _chroma_collection
    _chroma_client     = None
    _chroma_collection = None


# ── Indexing (one-time + nightly refresh) ────────────────────────────────────

def index_historical_patterns(hist_df: pd.DataFrame,
                               feature_matrix_fn,
                               force_reindex: bool = False,
                               progress_callback=None) -> int:
    """
    Embed all historical alert patterns into ChromaDB.
    hist_df: from db.get_historical_outcomes()
    feature_matrix_fn: callable(as_of_date) → feature DataFrame
    Returns number of patterns indexed.
    """
    if force_reindex:
        _reset_collection_cache()

    collection = _get_collection()
    existing   = collection.count()

    if existing > 0 and not force_reindex:
        logger.info(f"RAG: {existing} patterns already indexed. "
                    "Pass force_reindex=True to rebuild.")
        return existing

    # Deduplicate on (Symbol, signal_date) — keep highest win_label or first occurrence
    hist_df = hist_df.drop_duplicates(subset=["Symbol", "signal_date"], keep="first")

    logger.info(f"RAG: Indexing {len(hist_df)} historical patterns "
                f"across {hist_df['signal_date'].nunique()} dates...")

    documents, metadatas, ids = [], [], []
    seen_ids: set = set()

    # Group by date — one feature matrix build per date (not per row)
    for dt, group in hist_df.groupby("signal_date"):
        try:
            feat_matrix = feature_matrix_fn(as_of=dt)
            if feat_matrix.empty:
                continue
        except Exception as ex:
            logger.debug(f"Feature matrix failed for {dt}: {ex}")
            continue

        for _, row in group.iterrows():
            sym = row["Symbol"]
            if sym not in feat_matrix.index:
                continue
            try:
                feat = feat_matrix.loc[sym]
                if isinstance(feat, pd.DataFrame):
                    feat = feat.iloc[0]

                fwd = float(row.get("forward_return", 0) or 0)
                outcome = {
                    "forward_return": fwd,
                    "win":            bool(row.get("win_label", 0)),
                    "days_held":      10,
                    "stop_hit":       bool(fwd < -0.03),
                    "target_hit":     3 if fwd > 0.10
                                      else 2 if fwd > 0.06
                                      else 1 if fwd > 0.03
                                      else 0,
                }

                doc_id = f"{sym}_{dt}"
                if doc_id in seen_ids:
                    continue
                seen_ids.add(doc_id)

                doc = feature_to_text(sym, feat, outcome)

                documents.append(doc)
                metadatas.append({
                    "symbol":         sym,
                    "signal_date":    str(dt),
                    "win_label":      int(row.get("win_label", 0)),
                    "forward_return": fwd,
                    "iv_rank":        float(feat.get("iv_rank", 50)),
                    "gex_positive":   int(feat.get("gex_positive", 0)),
                    "regime":         str(row.get("regime", "UNKNOWN")),
                })
                ids.append(doc_id)

            except Exception as ex:
                logger.debug(f"Skip {sym} {dt}: {ex}")

        logger.info(f"  {dt}: {len(group)} symbols | total indexed: {len(documents)}")
        if progress_callback:
            progress_callback({"phase": "building", "docs_built": len(documents)})

    if not documents:
        logger.warning("No documents to index.")
        return 0

    if progress_callback:
        progress_callback({"phase": "embedding", "docs_built": len(documents), "total": len(documents)})

    # Upsert in batches of 100 (ChromaDB recommendation)
    batch_size = 100
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        collection.upsert(
            documents = documents[start:end],
            metadatas = metadatas[start:end],
            ids       = ids[start:end],
        )
        if progress_callback:
            progress_callback({"phase": "embedding", "embedded": min(end, len(documents)), "total": len(documents)})

    total = collection.count()
    logger.info(f"RAG: Indexed {total} patterns total in ChromaDB")
    return total


# ── Querying (at alert time) ──────────────────────────────────────────────────

def query_similar_patterns(symbol: str,
                            features: pd.Series,
                            top_k: int = RAG_TOP_K,
                            regime_filter: Optional[str] = None) -> dict:
    """
    Find the top_k most similar historical patterns to the current setup.
    Returns a dict with:
      - matches: list of similar patterns with outcomes
      - win_rate: % of matches that were winners
      - avg_return: average forward return of matches
      - avg_days: average days to peak
      - confidence: how many matches found (vs top_k requested)
      - summary: natural language summary for LLM prompt
    """
    try:
        collection = _get_collection()
    except Exception as e:
        logger.warning(f"RAG unavailable for {symbol}: {e}")
        return {"win_rate": None, "avg_return": None, "matches": [],
                "confidence": 0, "summary": "Past trade patterns not available."}

    if collection.count() < RAG_MIN_MATCHES:
        return {
            "win_rate":   None,
            "avg_return": None,
            "matches":    [],
            "confidence": 0,
            "summary":    "Insufficient historical patterns — RAG not available yet.",
        }

    if isinstance(features, pd.DataFrame):
        features = features.iloc[0]
    query_text = feature_to_text(symbol, features)

    # Regime-filtered query: prefer similar historical setups from same market regime
    # Fetch 2× results then filter, so we get at least top_k after filtering
    query_kwargs: dict = {
        "query_texts": [query_text],
        "n_results":   top_k,
        "include":     ["metadatas", "distances", "documents"],
    }
    if regime_filter:
        try:
            # ChromaDB where filter — only patterns from matching regime
            query_kwargs["where"]     = {"regime": {"$eq": regime_filter}}
            query_kwargs["n_results"] = top_k * 2   # cast wide, trim after
        except Exception:
            pass  # graceful — if filter syntax fails, fall through

    try:
        results = collection.query(**query_kwargs)
    except Exception as e:
        # Regime filter may fail if metadata field not present — fall back to unfiltered
        logger.debug(f"RAG regime filter failed ({e}) — falling back to unfiltered query")
        query_kwargs.pop("where", None)
        query_kwargs["n_results"] = top_k
        results = collection.query(**query_kwargs)

    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]
    documents  = results["documents"][0]

    # If regime filter returned too few matches, fall back to unfiltered
    if len(metadatas) < RAG_MIN_MATCHES and regime_filter:
        query_kwargs.pop("where", None)
        query_kwargs["n_results"] = top_k
        results = collection.query(**query_kwargs)
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]
        documents = results["documents"][0]

    # Trim to top_k after over-fetching for regime filter
    if len(metadatas) > top_k:
        metadatas = metadatas[:top_k]
        distances = distances[:top_k]
        documents = documents[:top_k]

    if not metadatas:
        return {
            "win_rate":   None,
            "avg_return": None,
            "matches":    [],
            "confidence": 0,
            "summary":    "No similar patterns found.",
        }

    # Parse results
    wins    = [m["win_label"]      for m in metadatas]
    returns = [m["forward_return"] for m in metadatas]
    symbols = [m["symbol"]         for m in metadatas]
    dates   = [m["signal_date"]    for m in metadatas]
    sims    = [round(1 - d, 3)     for d in distances]  # cosine similarity

    win_rate   = sum(wins) / len(wins)
    avg_return = sum(returns) / len(returns)
    best_case  = max(returns)
    worst_case = min(returns)

    # Build readable summary for LLM
    match_lines = []
    for i, (sym, dt, win, ret, sim) in enumerate(
            zip(symbols, dates, wins, returns, sims), 1):
        match_lines.append(
            f"  {i}. {sym} ({dt}): {'WIN' if win else 'LOSS'} "
            f"{ret:+.1%} — similarity {sim:.2f}"
        )

    summary = (
        f"Found {len(wins)} similar historical setups:\n"
        + "\n".join(match_lines)
        + f"\n\nAggregate: {win_rate:.0%} win rate | "
        f"avg return {avg_return:+.1%} | "
        f"best {best_case:+.1%} | worst {worst_case:+.1%}"
    )

    return {
        "win_rate":   round(win_rate, 4),
        "avg_return": round(avg_return, 4),
        "best_case":  round(best_case, 4),
        "worst_case": round(worst_case, 4),
        "matches":    list(zip(symbols, dates, wins, returns, sims)),
        "confidence": len(wins),
        "summary":    summary,
    }


def backfill_rag_winrates(days: int = 180, progress_callback=None) -> dict:
    """
    Backfill rag_win_rate for AlertHistory rows that have NULL values.
    Queries ChromaDB for each historical row and batch-updates the DB.

    Returns: {"updated": int, "skipped": int, "errors": int}
    """
    from datetime import date, timedelta
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .db import get_conn
    from .features import build_feature_matrix

    cutoff = date.today() - timedelta(days=days)

    # 1. Fetch rows with NULL rag_win_rate
    with get_conn() as conn:
        rows = conn.cursor().execute(
            """
            SELECT signal_date, symbol, direction, regime
            FROM AlertHistory
            WHERE rag_win_rate IS NULL
              AND signal_date >= ?
            ORDER BY signal_date
            """,
            (str(cutoff),),
        ).fetchall()

    if not rows:
        logger.info("backfill_rag_winrates: nothing to do — all rows already have rag_win_rate")
        return {"updated": 0, "skipped": 0, "errors": 0}

    logger.info(f"backfill_rag_winrates: {len(rows)} rows need RAG win-rate")

    # 2. Group by signal_date
    from collections import defaultdict
    by_date: dict = defaultdict(list)
    for r in rows:
        by_date[r[0]].append({"symbol": r[1], "direction": r[2], "regime": r[3]})

    dates = sorted(by_date.keys())
    total_dates = len(dates)
    updates: list = []  # list of (rag_win_rate, rag_avg_return, rag_confidence, signal_date, symbol, direction)
    errors = 0
    processed = 0

    # 3. Process each date (keep workers=2 — ChromaDB is not heavy but feature matrix is)
    def _process_date(dt):
        nonlocal errors
        local_updates = []
        local_errors = 0
        try:
            feat_matrix = build_feature_matrix(as_of=dt)
            if feat_matrix is None or feat_matrix.empty:
                return local_updates, local_errors
        except Exception as ex:
            logger.debug(f"backfill_rag_winrates: feature matrix failed for {dt}: {ex}")
            return local_updates, 1

        for item in by_date[dt]:
            sym = item["symbol"]
            regime = item.get("regime") or None
            direction = item.get("direction", "LONG")
            if sym not in feat_matrix.index:
                continue
            try:
                feat_row = feat_matrix.loc[sym]
                if isinstance(feat_row, pd.DataFrame):
                    feat_row = feat_row.iloc[0]
                result = query_similar_patterns(sym, feat_row, regime_filter=regime)
                local_updates.append((
                    result.get("win_rate"),
                    result.get("avg_return"),
                    result.get("best_case"),
                    result.get("worst_case"),
                    result.get("confidence", 0),
                    dt,
                    sym,
                    direction,
                ))
            except Exception as ex:
                logger.debug(f"backfill_rag_winrates: RAG query failed {sym} {dt}: {ex}")
                local_errors += 1

        return local_updates, local_errors

    # Sequential is fine here — ChromaDB queries are fast and we don't want OOM
    for i, dt in enumerate(dates):
        dt_updates, dt_errors = _process_date(dt)
        updates.extend(dt_updates)
        errors += dt_errors
        processed += 1

        if progress_callback and (processed % 10 == 0 or processed == total_dates):
            pct = round(processed / total_dates * 100)
            progress_callback(pct, f"{processed}/{total_dates} dates", f"{len(updates)} updates queued")

    # 4. Batch-update the DB
    if updates:
        with get_conn() as conn:
            cursor = conn.cursor()
            cursor.executemany(
                """
                UPDATE AlertHistory
                SET rag_win_rate   = ?,
                    rag_avg_return = ?,
                    rag_best       = ?,
                    rag_worst      = ?,
                    rag_matches    = ?
                WHERE signal_date = ? AND symbol = ? AND direction = ?
                """,
                updates,
            )
            conn.commit()
        logger.info(f"backfill_rag_winrates: updated {len(updates)} rows, {errors} errors")
    else:
        logger.info(f"backfill_rag_winrates: no RAG results to write ({errors} errors)")

    return {"updated": len(updates), "skipped": len(rows) - len(updates) - errors, "errors": errors}


def get_rag_stats() -> dict:
    """Return knowledge base statistics for the dashboard."""
    try:
        collection = _get_collection()
        count      = collection.count()
        return {"total_patterns": count, "status": "ok"}
    except Exception as e:
        return {"total_patterns": 0, "status": str(e)}
