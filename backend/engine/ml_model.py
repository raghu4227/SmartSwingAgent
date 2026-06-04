"""
SmartSwingAgent — LightGBM Win Probability Model
Trains on historical alert outcomes, calibrates probabilities,
and scores live candidates. Saves/loads model from disk.
"""

import logging
import pickle
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import MODELS_DIR, MIN_ML_WIN_PROB
from .db import get_historical_outcomes
from .features import build_feature_matrix, FEATURE_COLS, feature_to_text

logger = logging.getLogger(__name__)

MODEL_PATH     = MODELS_DIR / "lgbm_model.pkl"
CALIBRATOR_PATH= MODELS_DIR / "calibrator.pkl"
SHAP_PATH      = MODELS_DIR / "shap_importance.csv"


# ── Training ──────────────────────────────────────────────────────────────────

def train(lookback_days: int = 365, min_samples: int = 200) -> dict:
    """
    Train LightGBM on historical BestOptions data with forward returns.
    Saves model + calibrator to disk.
    Returns training metrics.
    """
    try:
        import lightgbm as lgb
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import roc_auc_score, brier_score_loss
    except ImportError as e:
        raise RuntimeError(f"Install dependencies: pip install lightgbm scikit-learn\n{e}")

    logger.info("Loading historical outcomes for training...")
    hist = get_historical_outcomes(lookback_days)
    if len(hist) < min_samples:
        raise RuntimeError(
            f"Only {len(hist)} training samples. Need {min_samples}+. "
            "Run more history or lower min_samples."
        )

    # Build features for historical signal dates
    feature_rows = []
    for _, row in hist.iterrows():
        try:
            feat_matrix = build_feature_matrix(as_of=row["signal_date"])
            if row["Symbol"] in feat_matrix.index:
                feat_row = feat_matrix.loc[row["Symbol"]].copy()
                feat_row["win_label"]       = row["win_label"]
                feat_row["forward_return"]  = row["forward_return"]
                feat_row["signal_date"]     = row["signal_date"]
                feature_rows.append(feat_row)
        except Exception as ex:
            logger.debug(f"Skip {row['Symbol']} {row['signal_date']}: {ex}")

    if not feature_rows:
        raise RuntimeError("No feature rows built. Check DB connectivity.")

    df = pd.DataFrame(feature_rows).dropna(subset=["win_label"])
    logger.info(f"Training on {len(df)} samples | win rate={df['win_label'].mean():.1%}")

    X = df[FEATURE_COLS].values
    y = df["win_label"].values.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # LightGBM — tuned for financial tabular data
    lgb_clf = lgb.LGBMClassifier(
        n_estimators      = 500,
        learning_rate     = 0.05,
        num_leaves        = 31,
        min_child_samples = 20,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        reg_alpha         = 0.1,
        reg_lambda        = 0.1,
        scale_pos_weight  = (y == 0).sum() / (y == 1).sum(),  # class balance
        random_state      = 42,
        n_jobs            = -1,
        verbose           = -1,
    )

    # Calibration — ensures 0.70 really means 70% win probability
    calibrated = CalibratedClassifierCV(lgb_clf, method="isotonic", cv=5)
    calibrated.fit(X_train, y_train)

    # Evaluate
    y_prob = calibrated.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    brier  = brier_score_loss(y_test, y_prob)
    win_at_threshold = (y_test[y_prob >= MIN_ML_WIN_PROB] == 1).mean()
    n_above = (y_prob >= MIN_ML_WIN_PROB).sum()

    metrics = {
        "auc":              round(auc, 4),
        "brier_score":      round(brier, 4),
        "win_rate_at_threshold": round(win_at_threshold, 4),
        "samples_above_threshold": int(n_above),
        "total_test_samples": len(y_test),
        "training_samples": len(X_train),
        "class_win_rate":   round(float(y.mean()), 4),
    }
    logger.info(f"Model metrics: {metrics}")

    # SHAP feature importance
    try:
        import shap
        explainer  = shap.TreeExplainer(lgb_clf)
        shap_vals  = explainer.shap_values(X_train)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        importance = pd.DataFrame({
            "feature":    FEATURE_COLS,
            "importance": np.abs(shap_vals).mean(axis=0),
        }).sort_values("importance", ascending=False)
        importance.to_csv(SHAP_PATH, index=False)
        logger.info(f"SHAP importance saved: {SHAP_PATH}")
    except ImportError:
        logger.info("SHAP not installed — skipping feature importance")

    # Save model
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(calibrated, f)
    with open(CALIBRATOR_PATH, "wb") as f:
        pickle.dump({"feature_cols": FEATURE_COLS, "metrics": metrics}, f)

    logger.info(f"Model saved: {MODEL_PATH}")
    return metrics


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model():
    """Load trained model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model at {MODEL_PATH}. Run train() first or call: "
            "python -m backend.engine.ml_model train"
        )
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def score(feature_matrix: pd.DataFrame, model=None) -> pd.Series:
    """
    Score all symbols in the feature matrix.
    Returns a Series: Symbol → win_probability (0.0–1.0), calibrated.
    """
    if model is None:
        model = load_model()

    X = feature_matrix[FEATURE_COLS].values
    probs = model.predict_proba(X)[:, 1]
    return pd.Series(probs, index=feature_matrix.index, name="win_prob")


def get_top_candidates(feature_matrix: pd.DataFrame,
                       regime_boost: float = 0.0,
                       top_n: int = 100,
                       model=None) -> pd.DataFrame:
    """
    Score + filter + rank.
    Returns top_n symbols with win_prob above threshold, sorted descending.
    """
    threshold = MIN_ML_WIN_PROB + regime_boost
    probs     = score(feature_matrix, model)

    result = feature_matrix.copy()
    result["win_prob"] = probs
    result = result[result["win_prob"] >= threshold]
    result = result.sort_values("win_prob", ascending=False).head(top_n)

    logger.info(
        f"ML scoring: {len(probs)} scored, "
        f"{len(result)} above {threshold:.0%} threshold"
    )
    return result


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        metrics = train()
        print("\n=== Training Complete ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    else:
        print("Usage: python -m backend.engine.ml_model train")
