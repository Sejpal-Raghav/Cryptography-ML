"""
Step 3: Model Training — XGBoost + Random Forest
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
import os

FEATURES_DIR = "features"
MODELS_DIR   = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

SEQ_LENGTHS  = [256, 1024, 4096, 16384]

FEATURE_COLS = [
    "bit_freq", "num_runs", "longest_run_0", "longest_run_1",
    "autocorr_lag1", "autocorr_lag2", "autocorr_lag3", "autocorr_lag4", "autocorr_lag5",
    "approx_entropy", "byte_entropy",
    "spectral_mean", "spectral_std", "spectral_max",
    "compression_ratio", "ngram2_chi2", "ngram3_chi2", "linear_complexity"
]

for seq_len in SEQ_LENGTHS:
    print(f"\n{'='*50}")
    print(f"Training models for seq_len = {seq_len}")
    print(f"{'='*50}")

    df = pd.read_parquet(f"{FEATURES_DIR}/features_len{seq_len}.parquet")
    df = df.dropna()

    X = df[FEATURE_COLS].values
    y = df["label"].values        # 1 = weak, 0 = secure

    # ── XGBoost ─────────────────────────────
    xgb = XGBClassifier(
        n_estimators    = 300,
        max_depth       = 6,
        learning_rate   = 0.05,
        subsample       = 0.8,
        colsample_bytree= 0.8,
        use_label_encoder=False,
        eval_metric     = "logloss",
        random_state    = 42,
        n_jobs          = -1,
    )

    # ── Random Forest ────────────────────────
    rf = RandomForestClassifier(
        n_estimators    = 300,
        max_depth       = 15,        # was None — unlimited caused overfit
        min_samples_leaf= 5,         # prevents memorizing individual samples
        random_state    = 42,
        n_jobs          = -1,
    )

    # ── 5-fold cross validation ──────────────
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # for name, model in [("XGBoost", xgb), ("RandomForest", rf)]:
    for name, model in [("RandomForest", rf)]:   # XGBoost skipped
        print(f"\n  [{name}] cross-validating...")
        scores = cross_validate(
            model, X, y, cv=cv,
            scoring=["roc_auc", "f1"],
            return_train_score=False,
            n_jobs=-1
        )
        print(f"    ROC-AUC : {scores['test_roc_auc'].mean():.4f} ± {scores['test_roc_auc'].std():.4f}")
        print(f"    F1      : {scores['test_f1'].mean():.4f}     ± {scores['test_f1'].std():.4f}")

        # Final fit on full data + save
        model.fit(X, y)
        path = f"{MODELS_DIR}/{name}_len{seq_len}.pkl"
        joblib.dump(model, path)
        print(f"    Saved: {path}")

    # ── Feature importance (RF) ──────────────
    rf_final = joblib.load(f"{MODELS_DIR}/RandomForest_len{seq_len}.pkl")
    importances = pd.Series(rf_final.feature_importances_, index=FEATURE_COLS)
    importances = importances.sort_values(ascending=False)
    print(f"\n  Top 5 features (seq_len={seq_len}):")
    print(importances.head(5).to_string())

print("\nTraining complete.")