from __future__ import annotations

import sys
from pathlib import Path

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = ROOT / "data" / "processed_races.csv"
MODEL_DIR = ROOT / "models"

FEATURE_COLS = [
    "grid_position",
    "avg_pit_stop_duration",
    "pit_stop_count",
    "constructor_points_ytd",
    "driver_points_ytd",
    "circuit_encoded",
    "driver_avg_finish_this_circuit",
    "constructor_avg_finish_this_circuit",
    "is_wet_race",
]


def load_training_frame() -> pd.DataFrame:
    df = pd.read_csv(DATA_CSV, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    le = LabelEncoder()
    df["circuit_encoded"] = le.fit_transform(df["circuit_id"].astype(str))
    return df, le


def build_estimator() -> VotingRegressor:
    rf = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
    )
    return VotingRegressor([("rf", rf), ("xgb", xgb)])


def main() -> None:
    df, circuit_le = load_training_frame()
    X = df[FEATURE_COLS].astype(float)
    y = df["finishing_position"].astype(float)

    tss = TimeSeriesSplit(n_splits=5)
    maes: list[float] = []
    r2s: list[float] = []
    for train_idx, test_idx in tss.split(X):
        est = build_estimator()
        est.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred = est.predict(X.iloc[test_idx])
        maes.append(mean_absolute_error(y.iloc[test_idx], pred))
        r2s.append(r2_score(y.iloc[test_idx], pred))

    print(f"TimeSeriesSplit CV — MAE: {np.mean(maes):.4f} (+/- {np.std(maes):.4f})")
    print(f"TimeSeriesSplit CV — R²:  {np.mean(r2s):.4f} (+/- {np.std(r2s):.4f})")

    final = build_estimator()
    final.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL_DIR / "apexpredict_model.pkl")
    joblib.dump({"circuit_id": circuit_le}, MODEL_DIR / "encoders.pkl")
    joblib.dump(FEATURE_COLS, MODEL_DIR / "feature_cols.pkl")

    rf_est = final.named_estimators_["rf"]
    imp = dict(zip(FEATURE_COLS, rf_est.feature_importances_.tolist()))
    print("RF global feature importances (top 5):")
    for k, v in sorted(imp.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  {k}: {v:.4f}")

    metrics = {
        "cv_mae_mean": float(np.mean(maes)),
        "cv_mae_std": float(np.std(maes)),
        "cv_r2_mean": float(np.mean(r2s)),
        "cv_r2_std": float(np.std(r2s)),
        "n_rows": int(len(df)),
    }
    (MODEL_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved model, encoders, feature_cols, training_metrics.json to", MODEL_DIR)


if __name__ == "__main__":
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    main()
