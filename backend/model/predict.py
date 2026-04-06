from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def load_artifacts() -> tuple[Any, dict[str, LabelEncoder], list[str]]:
    model = joblib.load(MODEL_DIR / "apexpredict_model.pkl")
    encoders: dict = joblib.load(MODEL_DIR / "encoders.pkl")
    feature_cols: list[str] = joblib.load(MODEL_DIR / "feature_cols.pkl")
    return model, encoders, feature_cols


def encode_circuit(circuit_id: str, le: LabelEncoder) -> int:
    cid = str(circuit_id).lower().strip()
    if cid in le.classes_:
        return int(le.transform([cid])[0])
    return 0


def podium_probability(predicted_position: float) -> float:
    return max(0.0, min(1.0, 1.0 - (predicted_position - 1.0) / 10.0))


def top_features(
    model: Any,
    X: pd.DataFrame,
    raw_values: dict[str, float],
    circuit_id_label: str,
) -> list[dict[str, Any]]:
    rf = model.named_estimators_["rf"]
    imps = rf.feature_importances_
    order = np.argsort(-imps)[:3]
    out: list[dict[str, Any]] = []
    fc = list(X.columns)
    for i in order:
        fname = fc[i]
        disp = "circuit_id" if fname == "circuit_encoded" else fname
        if fname == "circuit_encoded":
            val: Any = circuit_id_label
        else:
            val = raw_values.get(fname)
        out.append(
            {
                "feature": disp,
                "importance": round(float(imps[i]), 4),
                "your_value": val,
            }
        )
    return out


def predict_from_body(body: dict[str, Any]) -> dict[str, Any]:
    model, encoders, feature_cols = load_artifacts()
    le = encoders["circuit_id"]
    enc = encode_circuit(str(body["circuit_id"]), le)
    raw_values = {
        "grid_position": float(body["grid_position"]),
        "avg_pit_stop_duration": float(body["avg_pit_stop_duration"]),
        "pit_stop_count": float(body["pit_stop_count"]),
        "constructor_points_ytd": float(body["constructor_points_ytd"]),
        "driver_points_ytd": float(body["driver_points_ytd"]),
        "circuit_encoded": float(enc),
        "driver_avg_finish_this_circuit": float(body["driver_avg_finish_this_circuit"]),
        "constructor_avg_finish_this_circuit": float(body["constructor_avg_finish_this_circuit"]),
        "is_wet_race": float(1 if body.get("is_wet_race") else 0),
    }
    X = pd.DataFrame([raw_values])[feature_cols]
    pred = float(model.predict(X)[0])
    pred = max(1.0, min(20.0, pred))

    top = top_features(model, X, raw_values, str(body["circuit_id"]))

    return {
        "predicted_position": round(pred, 2),
        "podium_probability": round(podium_probability(pred), 4),
        "top_features": top,
    }


def train_circuit_importance(circuit_id: str, top_k: int = 5) -> list[dict[str, Any]]:
    csv_path = ROOT / "data" / "processed_races.csv"
    df = pd.read_csv(csv_path)
    sub = df[df["circuit_id"].astype(str).str.lower() == str(circuit_id).lower()]
    if len(sub) < 30:
        sub = df
    le = LabelEncoder()
    sub = sub.copy()
    sub["circuit_encoded"] = le.fit_transform(sub["circuit_id"].astype(str))

    cols = [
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
    X = sub[cols].astype(float)
    y = sub["finishing_position"].astype(float)
    rf = RandomForestRegressor(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1)
    rf.fit(X, y)
    names = [c if c != "circuit_encoded" else "circuit_id" for c in cols]
    pairs = sorted(zip(names, rf.feature_importances_.tolist()), key=lambda x: -x[1])[:top_k]
    return [{"feature": n, "importance": round(float(v), 4)} for n, v in pairs]
