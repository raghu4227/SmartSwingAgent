"""
Chronos Foundation Model Embeddings
------------------------------------
Uses amazon/chronos-t5-tiny to generate time-series embeddings from 60 days
of close prices, then compresses via PCA to N_COMPONENTS features per stock.

These features capture complex temporal patterns (momentum regimes, volatility
structures, mean-reversion signals) that hand-crafted features miss.

Graceful: returns empty DataFrame if chronos / torch not installed.
Cached: each (date) is stored in data/chronos_cache/ to avoid recomputation.
"""

import logging
import pickle
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

N_COMPONENTS = 8        # PCA components kept as features
SEQ_LEN      = 60       # trading days of history fed to Chronos (~3 months)
MODEL_NAME   = "amazon/chronos-t5-tiny"   # 8M params, hidden_dim=256, CPU-fast

# Paths
_BASE        = Path(__file__).resolve().parents[2]
_MODELS_DIR  = _BASE / "data" / "ml_models"
_CACHE_DIR   = _BASE / "data" / "chronos_cache"
_PCA_PATH    = _MODELS_DIR / "chronos_pca.pkl"

# Lazy singleton — model loaded once, stays in RAM
_pipeline = None


def _load_pipeline():
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    try:
        import torch
        from chronos import ChronosPipeline
        logger.info("Loading Chronos (amazon/chronos-t5-tiny) — first call only…")
        _pipeline = ChronosPipeline.from_pretrained(
            MODEL_NAME,
            device_map="cpu",
            dtype=torch.float32,
        )
        logger.info("Chronos loaded. hidden_dim=256, seq_len=%d", SEQ_LEN)
        return _pipeline
    except ImportError:
        logger.debug("chronos-forecasting not installed — Chronos features disabled")
        return None
    except Exception as e:
        logger.warning("Chronos load failed: %s", e)
        return None


def _fetch_price_series(symbols: list, as_of: date) -> dict:
    """Return {symbol: np.array(float32)} of close prices, length <= SEQ_LEN."""
    from .db import get_conn
    start = as_of - timedelta(days=SEQ_LEN * 2 + 30)  # buffer for weekends/holidays
    placeholders = ",".join("?" * len(symbols))
    with get_conn() as conn:
        rows = conn.execute(
            f"""
            SELECT Symbol, ClosePrice
            FROM   StockPriceHistory
            WHERE  Symbol IN ({placeholders})
              AND  PriceDate BETWEEN ? AND ?
            ORDER  BY Symbol, PriceDate
            """,
            symbols + [start.isoformat(), as_of.isoformat()],
        ).fetchall()

    price_map: dict = {}
    for sym, price in rows:
        price_map.setdefault(sym, []).append(float(price))

    result = {}
    for sym, prices in price_map.items():
        if len(prices) >= 20:  # skip symbols with very short history
            arr = np.array(prices[-SEQ_LEN:], dtype=np.float32)
            result[sym] = arr
    return result


def _embed(pipeline, price_series: dict):
    """
    Run Chronos encoder on a batch of price series.
    Returns (symbols_list, raw_embeddings) where embeddings shape = (n, hidden_dim).
    """
    import torch
    symbols = list(price_series.keys())

    # Build list of 1-D tensors (variable length OK — Chronos handles padding internally)
    contexts = [torch.from_numpy(price_series[s]) for s in symbols]

    with torch.no_grad():
        # embed() returns (batch, seq_len+1, hidden_dim), scale (batch,)
        embedding, _ = pipeline.embed(contexts)
        # Mean-pool over the time dimension → (batch, hidden_dim)
        pooled = embedding.mean(dim=1).numpy()   # (n_symbols, 256)

    return symbols, pooled


def _load_pca():
    if _PCA_PATH.exists():
        try:
            with open(_PCA_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return None


def fit_chronos_pca(all_embeddings: np.ndarray) -> object:
    """
    Fit PCA on a collected set of raw Chronos embeddings (called once during training).
    Saves to disk and returns fitted PCA.
    """
    from sklearn.decomposition import PCA
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    pca.fit(all_embeddings)
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(_PCA_PATH, "wb") as f:
        pickle.dump(pca, f)
    explained = pca.explained_variance_ratio_.sum()
    logger.info(
        "Chronos PCA fitted: %d components, %.1f%% variance explained",
        N_COMPONENTS, explained * 100,
    )
    return pca


def get_chronos_embeddings(symbols: list, as_of: date) -> pd.DataFrame:
    """
    Returns DataFrame indexed by symbol with columns chronos_pc_0 … chronos_pc_{N-1}.
    Returns empty DataFrame if:
      - chronos-forecasting not installed
      - fewer than 5 symbols have enough price history
      - any unexpected error
    Uses per-date disk cache to avoid recomputing on repeated calls.
    """
    if len(symbols) < 5:
        return pd.DataFrame()

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _CACHE_DIR / f"{as_of.isoformat()}.parquet"

    # --- Cache hit ---
    if cache_path.exists():
        try:
            cached = pd.read_parquet(cache_path)
            wanted = [s for s in symbols if s in cached.index]
            if len(wanted) >= 5:
                return cached.loc[wanted]
        except Exception:
            pass  # corrupt cache → regenerate

    # --- Generate ---
    pipeline = _load_pipeline()
    if pipeline is None:
        return pd.DataFrame()

    try:
        price_series = _fetch_price_series(symbols, as_of)
        if len(price_series) < 5:
            logger.debug("Chronos: not enough price history for %s", as_of)
            return pd.DataFrame()

        valid_syms, raw_emb = _embed(pipeline, price_series)  # (n, 256)

        # PCA: load saved model or fit lazily on first call
        pca = _load_pca()
        if pca is None:
            logger.info("Chronos PCA not found — fitting on current batch of %d stocks…", len(valid_syms))
            pca = fit_chronos_pca(raw_emb)

        compressed = pca.transform(raw_emb)  # (n, N_COMPONENTS)

        col_names = [f"chronos_pc_{i}" for i in range(N_COMPONENTS)]
        result = pd.DataFrame(compressed, index=valid_syms, columns=col_names)

        # Save cache (all symbols computed for this date)
        try:
            result.to_parquet(cache_path)
        except Exception:
            pass

        logger.info("Chronos embeddings: %d symbols × %d PCs for %s", len(valid_syms), N_COMPONENTS, as_of)
        return result

    except Exception as e:
        logger.warning("Chronos embedding failed for %s: %s", as_of, e)
        return pd.DataFrame()


def precompute_training_cache(dates_symbols: dict, pca_sample_dates: int = 20) -> bool:
    """
    Pre-compute and cache Chronos embeddings for all training dates SEQUENTIALLY.
    Call this before the parallel feature-building loop to avoid:
      1. Race conditions on PCA fitting
      2. Multiple threads hitting the Chronos model simultaneously

    Steps:
      a) Sample up to pca_sample_dates dates → collect raw embeddings → fit global PCA
      b) Process ALL dates → apply PCA → write per-date cache parquet
      c) Return True if Chronos is available, False if not installed

    Subsequent calls to get_chronos_embeddings() will just read from cache (fast).
    """
    pipeline = _load_pipeline()
    if pipeline is None:
        return False

    dates = sorted(dates_symbols.keys())
    logger.info("Chronos pre-compute: %d training dates → fitting PCA then caching…", len(dates))

    # Step a: Fit PCA on a representative sample
    if not _PCA_PATH.exists():
        step = max(1, len(dates) // pca_sample_dates)
        sample_dates = dates[::step][:pca_sample_dates]
        sample_emb = []
        for d in sample_dates:
            syms = dates_symbols[d]
            try:
                ps = _fetch_price_series(syms, d)
                if len(ps) >= 5:
                    _, raw = _embed(pipeline, ps)
                    sample_emb.append(raw)
            except Exception:
                pass
        if sample_emb:
            fit_chronos_pca(np.vstack(sample_emb))
        else:
            logger.warning("Chronos: no embeddings collected for PCA — skipping.")
            return False

    pca = _load_pca()
    if pca is None:
        return False

    # Step b: Process all dates and write cache
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for i, d in enumerate(dates):
        cache_path = _CACHE_DIR / f"{d.isoformat()}.parquet"
        if cache_path.exists():
            continue  # already cached
        syms = dates_symbols[d]
        try:
            ps = _fetch_price_series(syms, d)
            if len(ps) < 5:
                continue
            valid_syms, raw = _embed(pipeline, ps)
            compressed = pca.transform(raw)
            col_names = [f"chronos_pc_{i}" for i in range(N_COMPONENTS)]
            df = pd.DataFrame(compressed, index=valid_syms, columns=col_names)
            df.to_parquet(cache_path)
        except Exception as e:
            logger.debug("Chronos cache skip %s: %s", d, e)

        if (i + 1) % 10 == 0:
            logger.info("  Chronos cache: %d/%d dates done", i + 1, len(dates))

    logger.info("Chronos pre-compute complete: %d dates cached", len(dates))
    return True


def collect_training_embeddings(dates_symbols: dict) -> Optional[np.ndarray]:
    """
    Collect raw Chronos embeddings across many historical dates (for PCA fitting).
    Called once at the start of training to build a proper global PCA.

    dates_symbols: {date_obj: [sym1, sym2, ...]}
    Returns: stacked raw embeddings array (total_symbols, hidden_dim) or None if Chronos unavailable.
    """
    pipeline = _load_pipeline()
    if pipeline is None:
        return None

    all_emb = []
    dates = sorted(dates_symbols.keys())
    logger.info("Collecting Chronos embeddings from %d dates for PCA fitting…", len(dates))

    for i, d in enumerate(dates):
        syms = dates_symbols[d]
        try:
            price_series = _fetch_price_series(syms, d)
            if len(price_series) < 5:
                continue
            _, raw_emb = _embed(pipeline, price_series)
            all_emb.append(raw_emb)
        except Exception as e:
            logger.debug("Chronos embedding skipped for %s: %s", d, e)
        if (i + 1) % 10 == 0:
            logger.info("  %d/%d dates processed for PCA", i + 1, len(dates))

    if not all_emb:
        return None

    stacked = np.vstack(all_emb)   # (total_stock_days, 256)
    logger.info("Collected %d embeddings for PCA fitting", len(stacked))
    return stacked
