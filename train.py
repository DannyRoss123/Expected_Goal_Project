"""
Train the xG (Expected Goals) model and save it to disk.
Run this once before launching the app: python train.py

Model: XGBoost binary classifier saved via XGBoost's native JSON format.
Calibration is handled at inference via a small isotonic regression saved
as a separate lightweight pickle — avoids the 5x model duplication of
CalibratedClassifierCV(cv=5) which created files too large to save.

Data: StatsBomb open data, La Liga 2004–2021 (~16k shots).
"""

import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss, roc_curve

import requests_cache
from src.data_loader import load_all_shots, extract_shot_features

# Disable statsbombpy's HTTP cache — writes to SQLite on disk which fails
# when disk space is low. Data is re-fetched each run (fast with parallelism).
requests_cache.uninstall_cache()

FEATURE_COLS = [
    "x", "y", "distance", "angle",
    "is_header", "is_penalty", "is_free_kick",
    "under_pressure", "is_first_time", "one_on_one"
]


def train():
    # ── 1. Load & engineer features ──────────────────────────────────────────
    print("Loading StatsBomb data...")
    raw = load_all_shots()
    df  = extract_shot_features(raw)

    X = df[FEATURE_COLS]
    y = df["goal"]

    # Three-way split: train / calibrate / test
    # Keeping calibration separate from training prevents data leakage
    # into the isotonic regression calibrator.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # ── 2. XGBoost model ──────────────────────────────────────────────────────
    # Design decision: XGBoost over logistic regression because shot quality
    # has nonlinear interactions — angle matters more at close range,
    # and headers have a different distance/angle profile than foot shots.
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
        eval_metric="logloss",
        random_state=42,
        verbosity=0,
    )
    xgb.fit(X_train, y_train)

    # ── 3. Isotonic calibration on held-out calibration set ───────────────────
    # Raw XGBoost scores can be over-confident. Isotonic regression is a
    # non-parametric monotone function fit to map raw scores → true probabilities.
    # Using a separate calibration set (not training data) prevents overfitting.
    raw_cal_probs = xgb.predict_proba(X_cal)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_cal_probs, y_cal)

    # ── 4. Evaluate on test set ───────────────────────────────────────────────
    raw_test_probs = xgb.predict_proba(X_test)[:, 1]
    probs = calibrator.predict(raw_test_probs)

    auc     = roc_auc_score(y_test, probs)
    brier   = brier_score_loss(y_test, probs)
    logloss = log_loss(y_test, probs)

    print(f"\nTest Set Metrics")
    print(f"  ROC-AUC    : {auc:.4f}")
    print(f"  Brier Score: {brier:.4f}  (lower = better, 0 = perfect)")
    print(f"  Log Loss   : {logloss:.4f}")

    # ── 5. Save ───────────────────────────────────────────────────────────────
    # XGBoost native JSON: compact, no temp files, ~5-15 MB.
    # Calibrator is a tiny sklearn IsotonicRegression (~KB).
    os.makedirs("models", exist_ok=True)

    xgb.save_model("models/xg_model.json")

    with open("models/calibrator.pkl", "wb") as f:
        pickle.dump(calibrator, f)

    meta = {
        "feature_cols": FEATURE_COLS,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "goal_rate": float(y.mean()),
        "auc": round(auc, 4),
        "brier": round(brier, 4),
        "logloss": round(logloss, 4),
    }
    with open("models/meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("Model saved to models/")

    # ── 6. Evaluation plots ───────────────────────────────────────────────────
    _save_calibration_plot(y_test, probs)
    _save_roc_plot(y_test, probs, auc)
    _save_feature_importance(xgb, FEATURE_COLS)
    print("Plots saved to models/")


def _save_calibration_plot(y_true, probs):
    fig, ax = plt.subplots(figsize=(6, 5))
    frac_pos, mean_pred = calibration_curve(y_true, probs, n_bins=15, strategy="quantile")
    ax.plot(mean_pred, frac_pos, "o-", label="XGB + Isotonic", color="#e84855")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted xG")
    ax.set_ylabel("Fraction of Goals")
    ax.set_title("Calibration Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig("models/calibration.png", dpi=150)
    plt.close(fig)


def _save_roc_plot(y_true, probs, auc):
    fpr, tpr, _ = roc_curve(y_true, probs)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#e84855", label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — xG Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig("models/roc.png", dpi=150)
    plt.close(fig)


def _save_feature_importance(model, feature_cols):
    fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    fi.plot.barh(ax=ax, color="#e84855")
    ax.set_title("Feature Importance (XGBoost gain)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig("models/feature_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    train()
