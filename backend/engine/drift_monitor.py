"""
SmartSwingAgent — PSI-Based Feature Drift Monitor
Detects when today's feature distributions diverge from training.
PSI > 0.2 on any key feature triggers a drift alert.
"""

import json
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import MODELS_DIR, DRIFT_REPORTS_DIR, PSI_DRIFT_ALERT
from .features import FEATURE_COLS

logger = logging.getLogger(__name__)

REFERENCE_PATH = MODELS_DIR / "training_reference.parquet"

# Key features most predictive of distribution shift
KEY_FEATURES = ["iv_rank", "gex_billions", "pcr_5d", "ret_1m", "hv20",
                "bb_width", "ret_3m", "iv_call_put_spread"]


def compute_psi(reference: np.ndarray, current: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index (PSI).
    PSI < 0.1  → stable
    PSI 0.1-0.2 → slight shift
    PSI > 0.2  → significant shift (alert)
    """
    # Clip to avoid edge issues
    reference = np.nan_to_num(reference, nan=0.0)
    current   = np.nan_to_num(current, nan=0.0)

    # Build bins from reference distribution
    min_val = min(reference.min(), current.min())
    max_val = max(reference.max(), current.max())
    if max_val == min_val:
        return 0.0

    bins = np.linspace(min_val, max_val, n_bins + 1)
    ref_counts, _ = np.histogram(reference, bins=bins)
    cur_counts, _ = np.histogram(current,   bins=bins)

    # Add small epsilon to avoid log(0)
    eps = 1e-6
    ref_pct = (ref_counts + eps) / (len(reference) + eps * n_bins)
    cur_pct = (cur_counts + eps) / (len(current)   + eps * n_bins)

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))
    return float(psi)


def save_reference_distribution(feature_matrix: pd.DataFrame):
    """
    Save feature statistics from training data as reference.
    Called once during model training.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    cols = [c for c in KEY_FEATURES if c in feature_matrix.columns]
    if not cols:
        logger.warning("No key features found in training matrix — drift reference not saved.")
        return
    ref_df = feature_matrix[cols].fillna(0)
    ref_df.to_parquet(REFERENCE_PATH, index=False)
    logger.info(f"Drift reference saved: {len(ref_df)} rows, {len(cols)} features -> {REFERENCE_PATH}")


def check_drift(feature_matrix: pd.DataFrame, as_of: date = None) -> dict:
    """
    Compare today's feature distributions to training reference.
    Returns {"drift_detected": bool, "features_drifted": list, "max_psi": float}
    Saves report to data/drift_reports/YYYY-MM-DD.json
    """
    as_of = as_of or date.today()

    if not REFERENCE_PATH.exists():
        logger.info("No drift reference found — skipping drift check (run training first).")
        result = {"date": str(as_of), "drift_detected": False, "features_drifted": [],
                  "max_psi": 0.0, "note": "Not measured yet — click Refresh to run drift check."}
        DRIFT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        (DRIFT_REPORTS_DIR / f"{as_of}.json").write_text(json.dumps(result, indent=2))
        return result

    ref_df = pd.read_parquet(REFERENCE_PATH)
    available_cols = [c for c in KEY_FEATURES if c in feature_matrix.columns and c in ref_df.columns]

    if not available_cols:
        return {"drift_detected": False, "features_drifted": [], "max_psi": 0.0}

    psi_results = {}
    for col in available_cols:
        ref_vals = ref_df[col].dropna().values
        cur_vals = feature_matrix[col].dropna().values
        if len(ref_vals) < 10 or len(cur_vals) < 5:
            continue
        psi_results[col] = round(compute_psi(ref_vals, cur_vals), 4)

    if not psi_results:
        return {"drift_detected": False, "features_drifted": [], "max_psi": 0.0}

    drifted = [f for f, psi in psi_results.items() if psi > PSI_DRIFT_ALERT]
    max_psi = max(psi_results.values())

    report = {
        "date":              str(as_of),
        "drift_detected":    len(drifted) > 0,
        "features_drifted":  drifted,
        "max_psi":           round(max_psi, 4),
        "psi_by_feature":    psi_results,
    }

    # Save to drift reports dir
    DRIFT_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = DRIFT_REPORTS_DIR / f"{as_of}.json"
    report_path.write_text(json.dumps(report, indent=2))

    if report["drift_detected"]:
        logger.warning(f"DRIFT DETECTED: {drifted} | max PSI={max_psi:.3f}")
    else:
        logger.info(f"Drift check OK: max PSI={max_psi:.3f}")

    return report
