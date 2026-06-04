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


def _get_chroma():
    """Lazy-load ChromaDB client (persists to disk like SQLite)."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        return client
    except ImportError:
        raise RuntimeError("Install ChromaDB: pip install chromadb")


def _get_collection():
    client = _get_chroma()
    try:
        import chromadb
        # Use local sentence-transformer embeddings — zero API cost, runs on CPU
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
        embed_fn = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    except ImportError:
        raise RuntimeError("Install: pip install sentence-transformers")

    return client.get_or_create_collection(
        name             = CHROMA_COLLECTION,
        embedding_function = embed_fn,
        metadata         = {"hnsw:space": "cosine"},
    )


# ── Indexing (one-time + nightly refresh) ────────────────────────────────────

def index_historical_patterns(hist_df: pd.DataFrame,
                               feature_matrix_fn,
                               force_reindex: bool = False) -> int:
    """
    Embed all historical alert patterns into ChromaDB.
    hist_df: from db.get_historical_outcomes()
    feature_matrix_fn: callable(as_of_date) → feature DataFrame
    Returns number of patterns indexed.
    """
    collection = _get_collection()
    existing   = collection.count()

    if existing > 0 and not force_reindex:
        logger.info(f"RAG: {existing} patterns already indexed. "
                    "Pass force_reindex=True to rebuild.")
        return existing

    logger.info(f"RAG: Indexing {len(hist_df)} historical patterns...")

    documents, metadatas, ids = [], [], []

    for i, (_, row) in enumerate(hist_df.iterrows()):
        try:
            feat_matrix = feature_matrix_fn(as_of=row["signal_date"])
            if row["Symbol"] not in feat_matrix.index:
                continue

            feat = feat_matrix.loc[row["Symbol"]]
            outcome = {
                "forward_return": float(row.get("forward_return", 0)),
                "win":            bool(row.get("win_label", 0)),
                "days_held":      10,
                "stop_hit":       bool(row.get("forward_return", 0) < -0.03),
                "target_hit":     3 if row.get("forward_return", 0) > 0.10
                                  else 2 if row.get("forward_return", 0) > 0.06
                                  else 1 if row.get("forward_return", 0) > 0.03
                                  else 0,
            }

            doc = feature_to_text(row["Symbol"], feat, outcome)
            doc_id = f"{row['Symbol']}_{row['signal_date']}"

            documents.append(doc)
            metadatas.append({
                "symbol":         row["Symbol"],
                "signal_date":    str(row["signal_date"]),
                "win_label":      int(row.get("win_label", 0)),
                "forward_return": float(row.get("forward_return", 0)),
                "iv_rank":        float(feat.get("iv_rank", 50)),
                "gex_positive":   int(feat.get("gex_positive", 0)),
                "regime":         str(row.get("regime", "UNKNOWN")),
            })
            ids.append(doc_id)

            if len(documents) % 100 == 0:
                logger.info(f"  Indexed {len(documents)}/{len(hist_df)}...")

        except Exception as ex:
            logger.debug(f"Skip {row.get('Symbol')} {row.get('signal_date')}: {ex}")

    if not documents:
        logger.warning("No documents to index.")
        return 0

    # Upsert in batches of 100 (ChromaDB recommendation)
    batch_size = 100
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        collection.upsert(
            documents = documents[start:end],
            metadatas = metadatas[start:end],
            ids       = ids[start:end],
        )

    total = collection.count()
    logger.info(f"RAG: Indexed {total} patterns total in ChromaDB")
    return total


# ── Querying (at alert time) ──────────────────────────────────────────────────

def query_similar_patterns(symbol: str,
                            features: pd.Series,
                            top_k: int = RAG_TOP_K) -> dict:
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
    collection = _get_collection()

    if collection.count() < RAG_MIN_MATCHES:
        return {
            "win_rate":   None,
            "avg_return": None,
            "matches":    [],
            "confidence": 0,
            "summary":    "Insufficient historical patterns — RAG not available yet.",
        }

    query_text = feature_to_text(symbol, features)

    results = collection.query(
        query_texts = [query_text],
        n_results   = top_k,
        include     = ["metadatas", "distances", "documents"],
    )

    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]
    documents  = results["documents"][0]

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


def get_rag_stats() -> dict:
    """Return knowledge base statistics for the dashboard."""
    try:
        collection = _get_collection()
        count      = collection.count()
        return {"total_patterns": count, "status": "ok"}
    except Exception as e:
        return {"total_patterns": 0, "status": str(e)}
