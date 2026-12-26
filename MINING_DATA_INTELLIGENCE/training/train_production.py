"""Skrip pelatihan dan evaluasi model regresi prediksi produksi (tonnage)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.save_best_model import (
    ensure_model_directories,
    save_best_model_artifact,
    update_feature_columns,
)
from utils.data_loader import EVALUATION_DIR, MODELS_DIR, load_sheet_raw
from utils.preprocessing import prepare_production_features


def train_production_models() -> pd.DataFrame:
    """Melatih 5 algoritma regresi untuk prediksi tonase produksi tanpa kebocoran data."""
    ensure_model_directories()
    df = load_sheet_raw("production", clean=True)
    df = df.dropna(subset=["tonnage"]).reset_index(drop=True)

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    X_train, y_train, scaler, feature_cols = prepare_production_features(
        train_df, is_training=True, scaler=None, feature_columns=None
    )
    X_test, _, _, _ = prepare_production_features(
        test_df, is_training=False, scaler=scaler, feature_columns=feature_cols
    )
    y_test = test_df["tonnage"].astype(float).reset_index(drop=True)

    joblib.dump(scaler, MODELS_DIR / "preprocessing" / "production_scaler.pkl")
    update_feature_columns("production", feature_cols)

    candidates = [
        ("Linear Regression", "linear_regression.pkl", LinearRegression()),
        (
            "Decision Tree Regressor",
            "decision_tree_regressor.pkl",
            DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=42),
        ),
        (
            "Random Forest Regressor",
            "random_forest_regressor.pkl",
            RandomForestRegressor(
                n_estimators=150, max_depth=8, min_samples_leaf=10, random_state=42, n_jobs=-1
            ),
        ),
        (
            "Gradient Boosting Regressor",
            "gradient_boosting_regressor.pkl",
            GradientBoostingRegressor(
                n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42
            ),
        ),
        (
            "XGBoost Regressor",
            "xgboost_regressor.pkl",
            XGBRegressor(
                n_estimators=120,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    records: list[dict[str, object]] = []

    for model_name, filename, estimator in candidates:
        t0 = time.perf_counter()
        cv_scores = cross_val_score(estimator, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        estimator.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0

        y_pred = estimator.predict(X_test)
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2 = float(r2_score(y_test, y_pred))
        mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100.0)
        cv_rmse = float(-cv_scores.mean())

        joblib.dump(estimator, MODELS_DIR / "production" / filename)

        records.append(
            {
                "model_name": model_name,
                "model_file": filename,
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "r2_score": round(r2, 4),
                "mape_pct": round(mape, 4),
                "cv_rmse": round(cv_rmse, 4),
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "training_time_sec": round(elapsed, 3),
            }
        )

    metrics_df = pd.DataFrame(records).sort_values(by="rmse", ascending=True).reset_index(drop=True)
    metrics_df["is_best"] = False
    metrics_df.loc[0, "is_best"] = True

    best_file = str(metrics_df.loc[0, "model_file"])
    save_best_model_artifact("production", best_file, "best_production_model.pkl")

    metrics_df.to_csv(EVALUATION_DIR / "production_metrics.csv", index=False)
    return metrics_df


if __name__ == "__main__":
    result = train_production_models()
    print("=== Hasil Evaluasi Model Regresi Produksi ===")
    print(result[["model_name", "mae", "rmse", "r2_score", "mape_pct", "is_best"]].to_string(index=False))
