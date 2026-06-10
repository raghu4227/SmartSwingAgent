"""
SmartSwingAgent — LightGBM Win Probability Model
Trains on historical alert outcomes, calibrates probabilities,
and scores live candidates. Saves/loads model from disk.
"""

import logging
import pickle
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable")

from .config import MODELS_DIR, MIN_ML_WIN_PROB, OPTUNA_TRIALS
from .db import get_historical_outcomes, get_bear_historical_outcomes
from .features import build_feature_matrix, FEATURE_COLS, feature_to_text

logger = logging.getLogger(__name__)

MODEL_PATH       = MODELS_DIR / "lgbm_model.pkl"
T2_MODEL_PATH    = MODELS_DIR / "lgbm_t2_model.pkl"
CATBOOST_PATH    = MODELS_DIR / "catboost_model.pkl"
XGB_PATH         = MODELS_DIR / "xgb_model.pkl"
CALIBRATOR_PATH  = MODELS_DIR / "calibrator.pkl"
SHAP_PATH        = MODELS_DIR / "shap_importance.csv"
BEST_PARAMS_PATH = MODELS_DIR / "best_params.json"
# Bear / short models
BEAR_MODEL_PATH    = MODELS_DIR / "lgbm_bear_model.pkl"
BEAR_T2_MODEL_PATH = MODELS_DIR / "lgbm_bear_t2_model.pkl"

# Ensemble weights: LGBM 40% + CatBoost 35% + XGBoost 25% = 100%
XGB_ENSEMBLE_WEIGHT = 0.25

DEFAULT_LGBM_PARAMS = {
    "n_estimators":      500,
    "learning_rate":     0.05,
    "num_leaves":        31,
    "min_child_samples": 20,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
}


# ── Training ──────────────────────────────────────────────────────────────────

def _get_lgbm_params(X_train, y_train) -> dict:
    """Optuna hyperparameter search (optional, falls back to defaults)."""
    try:
        import optuna
        import lightgbm as lgb
        from sklearn.model_selection import cross_val_score
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {
                "n_estimators":      trial.suggest_int("n_estimators", 200, 800),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                "num_leaves":        trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 50),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_alpha":         trial.suggest_float("reg_alpha", 1e-3, 1.0, log=True),
                "reg_lambda":        trial.suggest_float("reg_lambda", 1e-3, 1.0, log=True),
                "verbose": -1, "n_jobs": -1, "random_state": 42,
            }
            clf = lgb.LGBMClassifier(**params)
            # TimeSeriesSplit avoids lookahead bias in hyperparameter tuning
            from sklearn.model_selection import TimeSeriesSplit as _TSS
            scores = cross_val_score(clf, X_train, y_train, cv=_TSS(n_splits=3), scoring="roc_auc")
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
        best = study.best_params
        import json
        BEST_PARAMS_PATH.write_text(json.dumps(best, indent=2))
        logger.info(f"Optuna best AUC: {study.best_value:.4f} | params: {best}")
        return best
    except ImportError:
        logger.info("Optuna not installed — using default LightGBM params")
        return DEFAULT_LGBM_PARAMS


def _train_catboost(X_train, y_train):
    """Optional CatBoost model (graceful fallback to None if not installed)."""
    try:
        from catboost import CatBoostClassifier
        cb = CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6,
            verbose=0, random_seed=42,
            eval_metric="AUC",
        )
        cb.fit(X_train, y_train)
        return cb
    except ImportError:
        logger.info("CatBoost not installed — CatBoost ensemble disabled")
        return None


def _train_xgboost(X_train, y_train):
    """Optional XGBoost model (graceful fallback to None if not installed)."""
    try:
        import xgboost as xgb
        scale = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        xgb_clf = xgb.XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale,
            eval_metric="auc",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        xgb_clf.fit(X_train, y_train)
        return xgb_clf
    except ImportError:
        logger.info("XGBoost not installed — XGBoost ensemble disabled")
        return None


def train(lookback_days: int = 365, min_samples: int = 200,
          progress_callback=None) -> dict:
    """
    Train LightGBM on historical BestOptions data with forward returns.
    Uses walk-forward CV, optional Optuna tuning, optional CatBoost ensemble, T2 model.
    Saves model + calibrator to disk. Returns training metrics.

    progress_callback(pct, phase, detail) — called at each stage if provided.
    """
    def _progress(pct: int, phase: str, detail: str = ""):
        if progress_callback:
            try:
                progress_callback(pct, phase, detail)
            except Exception:
                pass
    try:
        import lightgbm as lgb
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import roc_auc_score, brier_score_loss
    except ImportError as e:
        raise RuntimeError(f"Install dependencies: pip install lightgbm scikit-learn\n{e}")

    _progress(2, "Loading training data", "Reading AlertHistory outcomes…")
    logger.info("Loading historical outcomes for training...")
    hist = get_historical_outcomes(lookback_days)
    if len(hist) < min_samples:
        raise RuntimeError(
            f"Only {len(hist)} training samples. Need {min_samples}+. "
            "Run more history or lower min_samples."
        )

    # ── Feature building: parallel + symbol-filtered + checkpointed ──────────────
    CHECKPOINT_PATH = MODELS_DIR / "train_checkpoint.parquet"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    unique_dates = sorted(hist["signal_date"].unique())

    # Resume from checkpoint if present
    if CHECKPOINT_PATH.exists():
        ckpt_df      = pd.read_parquet(CHECKPOINT_PATH)
        done_dates   = set(ckpt_df["signal_date"].astype(str))
        feature_rows = ckpt_df.to_dict("records")
        logger.info(f"Resuming checkpoint: {len(done_dates)}/{len(unique_dates)} dates done, "
                    f"{len(feature_rows)} rows loaded.")
    else:
        done_dates   = set()
        feature_rows = []

    remaining = [d for d in unique_dates if str(d) not in done_dates]
    logger.info(f"Building features: {len(remaining)} dates remaining "
                f"| {len(unique_dates)} total | {len(hist)} hist rows")
    _progress(5, "Building features",
              f"{len(unique_dates) - len(remaining)}/{len(unique_dates)} dates cached")

    # Pre-compute Chronos embeddings sequentially BEFORE parallel workers start.
    # This avoids: (1) PCA race conditions, (2) multiple threads hitting the GPU/CPU model.
    # Workers will just read from CACHE_DIR/*.parquet (fast, thread-safe).
    try:
        from .chronos_features import precompute_training_cache
        _progress(5, "Chronos pre-compute", "Fitting PCA + caching embeddings for all dates…")
        dates_symbols_map = {
            dt: hist[hist["signal_date"] == dt]["Symbol"].unique().tolist()
            for dt in unique_dates
        }
        precompute_training_cache(dates_symbols_map)
    except Exception as _ce:
        logger.warning(f"Chronos pre-compute skipped: {_ce}")

    def _process_date(dt):
        """Query features for only the symbols needed on this date."""
        date_rows   = hist[hist["signal_date"] == dt]
        needed_syms = date_rows["Symbol"].unique().tolist()
        if not needed_syms:
            return []
        try:
            feat_matrix = build_feature_matrix(as_of=dt, symbols_filter=needed_syms)
            rows = []
            for _, row in date_rows.iterrows():
                if row["Symbol"] in feat_matrix.index:
                    feat_row = feat_matrix.loc[row["Symbol"]].copy()
                    feat_row["win_label"]      = row["win_label"]
                    feat_row["t2_label"]       = row.get("t2_label", int(row.get("forward_return", 0) > 0.06))
                    feat_row["forward_return"] = row["forward_return"]
                    feat_row["signal_date"]    = row["signal_date"]
                    rows.append(feat_row.to_dict())
            return rows
        except Exception as ex:
            logger.debug(f"Skip {dt}: {ex}")
            return []

    # Process dates in parallel (4 workers — each opens its own DB connection)
    WORKERS = 4
    completed = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(_process_date, dt): dt for dt in remaining}
        for future in as_completed(futures):
            rows = future.result()
            feature_rows.extend(rows)
            completed += 1
            # Checkpoint after every date so restarts pick up exactly here
            pd.DataFrame(feature_rows).to_parquet(CHECKPOINT_PATH, index=False)
            if completed % 5 == 0 or completed == len(remaining):
                logger.info(f"  {completed}/{len(remaining)} dates done "
                            f"| {len(feature_rows)} training rows")
                # Feature building is 5–72% of total progress
                feat_pct = 5 + int((completed / max(len(remaining), 1)) * 67)
                _progress(feat_pct, "Building features",
                          f"{completed}/{len(remaining)} dates · {len(feature_rows)} rows")

    if not feature_rows:
        raise RuntimeError("No feature rows built. Check DB connectivity.")

    df = pd.DataFrame(feature_rows).dropna(subset=["win_label"])
    # Sort chronologically — required for walk-forward CV (no lookahead)
    df = df.sort_values("signal_date").reset_index(drop=True)
    logger.info(f"Training on {len(df)} samples | T1 win rate={df['win_label'].mean():.1%}")

    X  = df[FEATURE_COLS].values
    y  = df["win_label"].values.astype(int)
    y2 = df["t2_label"].values.astype(int) if "t2_label" in df.columns else None

    _progress(73, "Splitting data", f"{len(df)} samples · walk-forward CV")
    # ── Walk-forward CV (no lookahead bias) ──────────────────────────────────
    tscv = TimeSeriesSplit(n_splits=5)
    splits = list(tscv.split(X))
    # Use last fold as test set (most recent data = true holdout)
    train_idx, test_idx = splits[-1]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    logger.info(f"Walk-forward CV: train={len(X_train)}, test={len(X_test)}")

    _progress(76, "Tuning hyperparameters", "Optuna search (skipped if not installed)")
    # ── Optuna hyperparameter search (optional) ───────────────────────────────
    lgb_params = _get_lgbm_params(X_train, y_train)

    pos_neg_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    # ── Primary LightGBM T1 model ─────────────────────────────────────────────
    lgb_clf = lgb.LGBMClassifier(
        **lgb_params,
        scale_pos_weight = pos_neg_ratio,
        random_state     = 42,
        n_jobs           = -1,
        verbose          = -1,
    )

    _progress(82, "Training LightGBM", f"train={len(X_train)} · test={len(X_test)}")
    # Train on walk-forward train fold for evaluation
    lgb_clf.fit(X_train, y_train)

    # Evaluate T1 on holdout (most recent data)
    y_prob = lgb_clf.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    brier  = brier_score_loss(y_test, y_prob)
    win_at_threshold = (y_test[y_prob >= MIN_ML_WIN_PROB] == 1).mean() if (y_prob >= MIN_ML_WIN_PROB).any() else 0.0
    n_above = (y_prob >= MIN_ML_WIN_PROB).sum()

    # Re-fit on ALL data for production use (no holdout waste)
    lgb_clf_final = lgb.LGBMClassifier(
        **lgb_params,
        scale_pos_weight = pos_neg_ratio,
        random_state     = 42,
        n_jobs           = -1,
        verbose          = -1,
    )
    lgb_clf_final.fit(X, y)

    _progress(90, "Training T2 model", f"AUC: {auc:.3f}")
    # ── T2 secondary model (6% threshold) ────────────────────────────────────
    if y2 is not None:
        y2_train = y2[train_idx]
        y2_test  = y2[test_idx]
        lgb_t2 = lgb.LGBMClassifier(
            **lgb_params,
            scale_pos_weight = (y2_train == 0).sum() / max((y2_train == 1).sum(), 1),
            random_state     = 42,
            n_jobs           = -1,
            verbose          = -1,
        )
        lgb_t2.fit(X_train, y2_train)
        t2_prob_test = lgb_t2.predict_proba(X_test)[:, 1]
        t2_auc = roc_auc_score(y2_test, t2_prob_test)
        logger.info(f"T2 model AUC: {t2_auc:.4f}")
        # Re-fit T2 on all data for production
        lgb_t2_final = lgb.LGBMClassifier(
            **lgb_params,
            scale_pos_weight = (y2 == 0).sum() / max((y2 == 1).sum(), 1),
            random_state     = 42,
            n_jobs           = -1,
            verbose          = -1,
        )
        lgb_t2_final.fit(X, y2)
        with open(T2_MODEL_PATH, "wb") as f:
            pickle.dump(lgb_t2_final, f)
        logger.info(f"T2 model saved: {T2_MODEL_PATH}")

    # ── Optional CatBoost ensemble ────────────────────────────────────────────
    cb_model = _train_catboost(X_train, y_train)
    if cb_model is not None:
        with open(CATBOOST_PATH, "wb") as f:
            pickle.dump(cb_model, f)
        logger.info(f"CatBoost ensemble saved: {CATBOOST_PATH}")

    # ── Optional XGBoost ensemble ─────────────────────────────────────────────
    xgb_model = _train_xgboost(X_train, y_train)
    if xgb_model is not None:
        with open(XGB_PATH, "wb") as f:
            pickle.dump(xgb_model, f)
        logger.info(f"XGBoost ensemble saved: {XGB_PATH}")

    metrics = {
        "auc":              round(auc, 4),
        "brier_score":      round(brier, 4),
        "win_rate_at_threshold": round(win_at_threshold, 4),
        "samples_above_threshold": int(n_above),
        "total_test_samples": len(y_test),
        "training_samples": len(X_train),
        "class_win_rate":   round(float(y.mean()), 4),
        "t2_model_saved":   T2_MODEL_PATH.exists(),
        "catboost_saved":   CATBOOST_PATH.exists(),
        "xgboost_saved":    XGB_PATH.exists(),
        "feature_count":    len(FEATURE_COLS),
    }
    logger.info(f"Model metrics: {metrics}")

    # SHAP feature importance
    try:
        import shap
        explainer  = shap.TreeExplainer(lgb_clf_final)
        shap_vals  = explainer.shap_values(X_train)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        importance = pd.DataFrame({
            "feature":    FEATURE_COLS,
            "importance": np.abs(shap_vals).mean(axis=0),
        }).sort_values("importance", ascending=False)
        importance.to_csv(SHAP_PATH, index=False)
        logger.info(f"SHAP importance saved: {SHAP_PATH}")
    except Exception as e:
        logger.info(f"SHAP skipped: {e}")

    _progress(97, "Saving model", "Writing model files to disk…")
    # Save primary model (trained on full dataset)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(lgb_clf_final, f)
    with open(CALIBRATOR_PATH, "wb") as f:
        pickle.dump({"feature_cols": FEATURE_COLS, "metrics": metrics}, f)

    logger.info(f"Model saved: {MODEL_PATH}")

    # Clear checkpoint — training succeeded, no need to resume next time
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
        logger.info("Checkpoint cleared.")

    return metrics


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model():
    """Load primary T1 model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {MODEL_PATH}. Run train() first or call: "
            "python -m backend.engine.ml_model train"
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_t2_model():
    """Load T2 model if available, else None."""
    if not T2_MODEL_PATH.exists():
        return None
    with open(T2_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_catboost_model():
    """Load CatBoost ensemble model if available, else None."""
    if not CATBOOST_PATH.exists():
        return None
    try:
        with open(CATBOOST_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def load_xgb_model():
    """Load XGBoost ensemble model if available, else None."""
    if not XGB_PATH.exists():
        return None
    try:
        with open(XGB_PATH, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def score(feature_matrix: pd.DataFrame, model=None,
          t2_model=None, catboost_model=None, xgb_model=None) -> pd.DataFrame:
    """
    Score all symbols in the feature matrix.
    Returns DataFrame with win_prob (T1) and t2_prob (T2) columns.
    3-model ensemble: 40% LGBM + 35% CatBoost + 25% XGBoost (when all available).
    """
    from .config import CATBOOST_ENSEMBLE_WEIGHT
    if model is None:
        model = load_model()
    if t2_model is None:
        t2_model = load_t2_model()
    if catboost_model is None:
        catboost_model = load_catboost_model()
    if xgb_model is None:
        xgb_model = load_xgb_model()

    X = feature_matrix[FEATURE_COLS].values

    def _safe_predict(mdl, X_input):
        """Predict with graceful fallback when feature count changed after retrain."""
        try:
            return mdl.predict_proba(X_input)[:, 1]
        except Exception as e:
            if "features" in str(e).lower() or "feature" in str(e).lower():
                # Feature count mismatch — model trained on fewer features
                try:
                    n_old = mdl.n_features_in_
                except AttributeError:
                    raise e
                if n_old < X_input.shape[1]:
                    logger.warning(
                        "Feature count mismatch: model=%d, input=%d. "
                        "Using first %d features. Retrain model to use all features.",
                        n_old, X_input.shape[1], n_old
                    )
                    return mdl.predict_proba(X_input[:, :n_old])[:, 1]
            raise

    lgbm_probs = _safe_predict(model, X)

    # 3-model ensemble: LGBM 40% + CatBoost 35% + XGBoost 25%
    cb_probs  = None
    xgb_probs = None
    if catboost_model is not None:
        try:
            cb_probs = catboost_model.predict_proba(X)[:, 1]
        except Exception:
            pass
    if xgb_model is not None:
        try:
            xgb_probs = xgb_model.predict_proba(X)[:, 1]
        except Exception:
            pass

    # Proportional weight redistribution: missing models' weight distributed
    # to remaining models in proportion to their original shares.
    # Full: LGBM=0.40, CB=0.35, XGB=0.25
    _lgbm_w = 1.0 - CATBOOST_ENSEMBLE_WEIGHT - XGB_ENSEMBLE_WEIGHT  # 0.40
    if cb_probs is not None and xgb_probs is not None:
        win_probs = _lgbm_w * lgbm_probs + CATBOOST_ENSEMBLE_WEIGHT * cb_probs + XGB_ENSEMBLE_WEIGHT * xgb_probs
    elif cb_probs is not None:
        # XGB missing: redistribute XGB weight proportionally to LGBM and CB
        total = _lgbm_w + CATBOOST_ENSEMBLE_WEIGHT
        win_probs = (_lgbm_w / total) * lgbm_probs + (CATBOOST_ENSEMBLE_WEIGHT / total) * cb_probs
    elif xgb_probs is not None:
        # CB missing: redistribute CB weight proportionally to LGBM and XGB
        total = _lgbm_w + XGB_ENSEMBLE_WEIGHT
        win_probs = (_lgbm_w / total) * lgbm_probs + (XGB_ENSEMBLE_WEIGHT / total) * xgb_probs
    else:
        win_probs = lgbm_probs

    # T2 probabilities
    if t2_model is not None:
        try:
            t2_probs = _safe_predict(t2_model, X)
        except Exception:
            t2_probs = np.zeros(len(X))
    else:
        t2_probs = np.zeros(len(X))

    return pd.DataFrame({
        "win_prob": win_probs,
        "t2_prob":  t2_probs,
    }, index=feature_matrix.index)


def get_top_candidates(feature_matrix: pd.DataFrame,
                       regime_boost: float = 0.0,
                       top_n: int = 100,
                       model=None) -> pd.DataFrame:
    """
    Score + filter + rank.
    Returns top_n symbols with win_prob above threshold, sorted descending.
    Includes t2_prob column for T2 target probability.
    """
    threshold = MIN_ML_WIN_PROB + regime_boost
    scores_df = score(feature_matrix, model)

    result = feature_matrix.copy()
    result["win_prob"] = scores_df["win_prob"]
    result["t2_prob"]  = scores_df["t2_prob"]
    result = result[~result.index.duplicated(keep="first")]
    result = result[result["win_prob"] >= threshold]
    result = result.sort_values("win_prob", ascending=False).head(top_n)

    logger.info(
        f"ML scoring: {len(scores_df)} scored, "
        f"{len(result)} above {threshold:.0%} threshold"
    )
    return result


# ── Bear / Short model ────────────────────────────────────────────────────────

def train_bear(lookback_days: int = 365, min_samples: int = 200,
               progress_callback=None) -> dict:
    """
    Train LightGBM bear models on historical data.
    bear_label   = forward_return < -0.03  (stock dropped 3%)
    bear_t2_label = forward_return < -0.06 (stock dropped 6%)
    Uses same FEATURE_COLS and walk-forward CV as the bull model.
    Saves: lgbm_bear_model.pkl + lgbm_bear_t2_model.pkl

    progress_callback(pct, phase, detail) — called at each stage if provided.
    """
    def _progress(pct: int, phase: str, detail: str = ""):
        if progress_callback:
            try:
                progress_callback(pct, phase, detail)
            except Exception:
                pass
    try:
        import lightgbm as lgb
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.metrics import roc_auc_score
    except ImportError as e:
        raise RuntimeError(f"Install dependencies: pip install lightgbm scikit-learn\n{e}")

    _progress(2, "Loading training data", "Reading bear AlertHistory outcomes…")
    logger.info("Bear model: loading historical outcomes...")
    hist = get_bear_historical_outcomes(lookback_days)
    if len(hist) < min_samples:
        raise RuntimeError(f"Only {len(hist)} samples. Need {min_samples}+.")

    BEAR_CHECKPOINT = MODELS_DIR / "bear_train_checkpoint.parquet"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    unique_dates = sorted(hist["signal_date"].unique())

    if BEAR_CHECKPOINT.exists():
        ckpt_df      = pd.read_parquet(BEAR_CHECKPOINT)
        done_dates   = set(ckpt_df["signal_date"].astype(str))
        feature_rows = ckpt_df.to_dict("records")
        logger.info(f"Resuming bear checkpoint: {len(done_dates)}/{len(unique_dates)} dates")
    else:
        done_dates, feature_rows = set(), []

    remaining = [d for d in unique_dates if str(d) not in done_dates]
    _progress(5, "Building features",
              f"{len(unique_dates) - len(remaining)}/{len(unique_dates)} dates cached")

    # Pre-compute Chronos embeddings sequentially before parallel workers start
    try:
        from .chronos_features import precompute_training_cache
        dates_symbols_map = {
            dt: hist[hist["signal_date"] == dt]["Symbol"].unique().tolist()
            for dt in unique_dates
        }
        precompute_training_cache(dates_symbols_map)
    except Exception as _ce:
        logger.warning(f"Chronos bear pre-compute skipped: {_ce}")

    def _process_date(dt):
        date_rows   = hist[hist["signal_date"] == dt]
        needed_syms = date_rows["Symbol"].unique().tolist()
        if not needed_syms:
            return []
        try:
            feat_matrix = build_feature_matrix(as_of=dt, symbols_filter=needed_syms)
            rows = []
            for _, row in date_rows.iterrows():
                if row["Symbol"] in feat_matrix.index:
                    feat_row = feat_matrix.loc[row["Symbol"]].copy()
                    feat_row["bear_label"]    = int(row["bear_label"])
                    feat_row["bear_t2_label"] = int(row.get("bear_t2_label", row.get("forward_return", 0) < -0.06))
                    feat_row["forward_return"]= row["forward_return"]
                    feat_row["signal_date"]   = row["signal_date"]
                    rows.append(feat_row.to_dict())
            return rows
        except Exception as ex:
            logger.debug(f"Bear skip {dt}: {ex}")
            return []

    completed = 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(_process_date, dt): dt for dt in remaining}
        for future in as_completed(futures):
            feature_rows.extend(future.result())
            completed += 1
            pd.DataFrame(feature_rows).to_parquet(BEAR_CHECKPOINT, index=False)
            if completed % 5 == 0 or completed == len(remaining):
                feat_pct = 5 + int((completed / max(len(remaining), 1)) * 67)
                _progress(feat_pct, "Building features",
                          f"{completed}/{len(remaining)} dates · {len(feature_rows)} rows")
                logger.info(f"  Bear features: {completed}/{len(remaining)} dates")

    if not feature_rows:
        raise RuntimeError("No bear feature rows built.")

    df = pd.DataFrame(feature_rows).dropna(subset=["bear_label"])
    df = df.sort_values("signal_date").reset_index(drop=True)
    logger.info(f"Bear training: {len(df)} samples | bear win rate={df['bear_label'].mean():.1%}")

    X  = df[FEATURE_COLS].values
    y  = df["bear_label"].values.astype(int)
    y2 = df["bear_t2_label"].values.astype(int) if "bear_t2_label" in df.columns else None

    _progress(73, "Splitting data", f"{len(df)} samples · walk-forward CV")
    tscv = TimeSeriesSplit(n_splits=5)
    train_idx, test_idx = list(tscv.split(X))[-1]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    logger.info(f"Bear walk-forward CV: train={len(X_train)}, test={len(X_test)}")

    _progress(76, "Tuning hyperparameters", "Optuna search (skipped if not installed)")
    lgb_params = _get_lgbm_params(X_train, y_train)
    pos_neg_ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    _progress(82, "Training LightGBM", f"train={len(X_train)} · test={len(X_test)}")
    lgb_clf = lgb.LGBMClassifier(
        **lgb_params,
        scale_pos_weight = pos_neg_ratio,
        random_state     = 42,
        n_jobs           = -1,
        verbose          = -1,
    )
    lgb_clf.fit(X_train, y_train)

    y_prob = lgb_clf.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    win_at_threshold = (y_test[y_prob >= MIN_ML_WIN_PROB] == 1).mean() if (y_prob >= MIN_ML_WIN_PROB).any() else 0.0
    logger.info(f"Bear T1 AUC: {auc:.4f} | win@threshold={win_at_threshold:.1%}")

    # Re-fit on all data for production
    lgb_clf_final = lgb.LGBMClassifier(
        **lgb_params,
        scale_pos_weight = pos_neg_ratio,
        random_state     = 42,
        n_jobs           = -1,
        verbose          = -1,
    )
    lgb_clf_final.fit(X, y)

    _progress(90, "Training T2 model", f"Bear AUC: {auc:.3f}")
    # Bear T2 model
    if y2 is not None:
        y2_train = y2[train_idx]
        y2_test  = y2[test_idx]
        lgb_t2 = lgb.LGBMClassifier(
            **lgb_params,
            scale_pos_weight = (y2_train == 0).sum() / max((y2_train == 1).sum(), 1),
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb_t2.fit(X_train, y2_train)
        t2_auc = roc_auc_score(y2_test, lgb_t2.predict_proba(X_test)[:, 1])
        logger.info(f"Bear T2 AUC: {t2_auc:.4f}")
        lgb_t2_final = lgb.LGBMClassifier(
            **lgb_params,
            scale_pos_weight = (y2 == 0).sum() / max((y2 == 1).sum(), 1),
            random_state=42, n_jobs=-1, verbose=-1,
        )
        lgb_t2_final.fit(X, y2)
        with open(BEAR_T2_MODEL_PATH, "wb") as f:
            pickle.dump(lgb_t2_final, f)
        logger.info(f"Bear T2 model saved: {BEAR_T2_MODEL_PATH}")

    _progress(97, "Saving model", "Writing bear model files to disk…")
    with open(BEAR_MODEL_PATH, "wb") as f:
        pickle.dump(lgb_clf_final, f)
    logger.info(f"Bear model saved: {BEAR_MODEL_PATH}")

    if BEAR_CHECKPOINT.exists():
        BEAR_CHECKPOINT.unlink()

    metrics = {
        "bear_auc":              round(auc, 4),
        "bear_win_rate_at_threshold": round(float(win_at_threshold), 4),
        "bear_training_samples": len(X_train),
        "bear_class_win_rate":   round(float(y.mean()), 4),
        "bear_t2_model_saved":   BEAR_T2_MODEL_PATH.exists(),
        "feature_count":         len(FEATURE_COLS),
    }
    logger.info(f"Bear model metrics: {metrics}")
    return metrics


def load_bear_model():
    """Load the bear/short T1 model from disk."""
    if not BEAR_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No bear model at {BEAR_MODEL_PATH}. Run: "
            "python -m backend.engine.ml_model train_bear"
        )
    with open(BEAR_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def load_bear_t2_model():
    """Load the bear T2 model if available, else None."""
    if not BEAR_T2_MODEL_PATH.exists():
        return None
    with open(BEAR_T2_MODEL_PATH, "rb") as f:
        return pickle.load(f)


def score_bear(feature_matrix: pd.DataFrame, model=None, t2_model=None) -> pd.DataFrame:
    """
    Score all symbols for SHORT/bear probability.
    Returns DataFrame with bear_prob (T1) and bear_t2_prob columns.
    """
    if model is None:
        model = load_bear_model()
    if t2_model is None:
        t2_model = load_bear_t2_model()

    X = feature_matrix[FEATURE_COLS].values

    def _safe_predict_bear(mdl, X_input):
        try:
            return mdl.predict_proba(X_input)[:, 1]
        except Exception as e:
            if "features" in str(e).lower() or "feature" in str(e).lower():
                try:
                    n_old = mdl.n_features_in_
                except AttributeError:
                    raise e
                if n_old < X_input.shape[1]:
                    logger.warning(
                        f"Bear model feature mismatch: model={n_old}, input={X_input.shape[1]}. "
                        "Using first %d features. Retrain to use all.", n_old
                    )
                    return mdl.predict_proba(X_input[:, :n_old])[:, 1]
            raise

    bear_probs = _safe_predict_bear(model, X)

    if t2_model is not None:
        try:
            t2_probs = _safe_predict_bear(t2_model, X)
        except Exception:
            t2_probs = np.zeros(len(X))
    else:
        t2_probs = np.zeros(len(X))

    return pd.DataFrame({
        "bear_prob":    bear_probs,
        "bear_t2_prob": t2_probs,
    }, index=feature_matrix.index)


def get_bear_candidates(feature_matrix: pd.DataFrame,
                        regime_boost: float = 0.0,
                        top_n: int = 50,
                        model=None) -> pd.DataFrame:
    """
    Score + filter + rank for short candidates.
    Returns top_n symbols with bear_prob above threshold, sorted descending.
    """
    from .config import MIN_BEAR_ML_WIN_PROB
    threshold = MIN_BEAR_ML_WIN_PROB + regime_boost
    scores_df = score_bear(feature_matrix, model)

    result = feature_matrix.copy()
    result["bear_prob"]    = scores_df["bear_prob"]
    result["bear_t2_prob"] = scores_df["bear_t2_prob"]
    result = result[~result.index.duplicated(keep="first")]
    result = result[result["bear_prob"] >= threshold]
    result = result.sort_values("bear_prob", ascending=False).head(top_n)

    logger.info(
        f"Bear ML scoring: {len(scores_df)} scored, "
        f"{len(result)} above {threshold:.0%} threshold"
    )
    return result


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        metrics = train()
        print("\n=== Bull Training Complete ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    elif cmd == "train_bear":
        metrics = train_bear()
        print("\n=== Bear Training Complete ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    else:
        print("Usage: python -m backend.engine.ml_model train | train_bear")
