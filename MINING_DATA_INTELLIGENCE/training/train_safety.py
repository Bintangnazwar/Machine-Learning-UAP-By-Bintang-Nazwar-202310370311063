"""Skrip pelatihan dan evaluasi model klasifikasi tingkat keparahan insiden K3."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.save_best_model import (
    ensure_model_directories,
    save_best_model_artifact,
    update_feature_columns,
)
from utils.data_loader import EVALUATION_DIR, MODELS_DIR, load_sheet_raw
from utils.preprocessing import prepare_safety_features


def train_safety_models() -> pd.DataFrame:
    """Melatih 5 algoritma klasifikasi untuk memprediksi keparahan insiden K3 tanpa leakage."""
    ensure_model_directories()
    df = load_sheet_raw("safety_k3", clean=True)
    df = df.dropna(subset=["severity"]).reset_index(drop=True)

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["severity"].astype(str)
    )

    encoder = LabelEncoder()
    encoder.fit(train_df["severity"].astype(str))

    X_train, y_train, encoder, feature_cols = prepare_safety_features(
        train_df, is_training=True, encoder=encoder, feature_columns=None
    )
    X_test, _, _, _ = prepare_safety_features(
        test_df, is_training=False, encoder=encoder, feature_columns=feature_cols
    )
    y_test = encoder.transform(test_df["severity"].astype(str))

    joblib.dump(encoder, MODELS_DIR / "preprocessing" / "safety_encoder.pkl")
    update_feature_columns("safety", feature_cols)

    candidates = [
        (
            "Logistic Regression",
            "logistic_regression.pkl",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        (
            "Decision Tree Classifier",
            "decision_tree_classifier.pkl",
            DecisionTreeClassifier(max_depth=8, min_samples_leaf=10, class_weight="balanced", random_state=42),
        ),
        (
            "Random Forest Classifier",
            "random_forest_classifier.pkl",
            RandomForestClassifier(
                n_estimators=150, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
            ),
        ),
        (
            "Gradient Boosting Classifier",
            "gradient_boosting_classifier.pkl",
            GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42),
        ),
        (
            "XGBoost Classifier",
            "xgboost_classifier.pkl",
            XGBClassifier(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=4,
                random_state=42,
                eval_metric="mlogloss",
                n_jobs=-1,
            ),
        ),
    ]

    class_labels = [str(c) for c in encoder.classes_]
    records: list[dict[str, object]] = []

    for model_name, filename, estimator in candidates:
        t0 = time.perf_counter()
        estimator.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = estimator.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        roc_auc = np.nan
        if hasattr(estimator, "predict_proba"):
            y_prob = estimator.predict_proba(X_test)
            try:
                roc_auc = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"))
            except ValueError:
                roc_auc = np.nan

        cm = confusion_matrix(y_test, y_pred).tolist()
        joblib.dump(estimator, MODELS_DIR / "safety" / filename)

        records.append(
            {
                "model_name": model_name,
                "model_file": filename,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
                "class_labels_json": json.dumps(class_labels),
                "confusion_matrix_json": json.dumps(cm),
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "training_time_sec": round(elapsed, 3),
            }
        )

    metrics_df = pd.DataFrame(records).sort_values(by="f1_score", ascending=False).reset_index(drop=True)
    metrics_df["is_best"] = False
    metrics_df.loc[0, "is_best"] = True

    best_file = str(metrics_df.loc[0, "model_file"])
    save_best_model_artifact("safety", best_file, "best_safety_model.pkl")

    metrics_df.to_csv(EVALUATION_DIR / "safety_metrics.csv", index=False)
    return metrics_df


if __name__ == "__main__":
    result = train_safety_models()
    print("=== Hasil Evaluasi Model Klasifikasi Keselamatan K3 ===")
    print(result[["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "is_best"]].to_string(index=False))
