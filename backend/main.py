from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.model.predict import predict_from_body, train_circuit_importance

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "processed_races.csv"
METRICS_JSON = ROOT / "models" / "training_metrics.json"

_df_cache: pd.DataFrame | None = None


def _get_df() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        if not DATA_CSV.is_file():
            raise HTTPException(status_code=503, detail="processed_races.csv missing; run data pipeline")
        _df_cache = pd.read_csv(DATA_CSV, parse_dates=["date"])
    return _df_cache


def enrich_prediction_inputs(body: dict[str, Any]) -> dict[str, Any]:
    df = _get_df()
    d_id = str(body["driver_id"]).lower().strip()
    c_id = str(body["circuit_id"]).lower().strip()

    sub = df[(df["driver_id"].astype(str).str.lower() == d_id) & (df["circuit_id"].astype(str).str.lower() == c_id)]
    sub = sub.sort_values("date")

    if "driver_avg_finish_this_circuit" not in body or body.get("driver_avg_finish_this_circuit") is None:
        if len(sub) > 0:
            body["driver_avg_finish_this_circuit"] = float(sub.iloc[-1]["driver_avg_finish_this_circuit"])
        else:
            d_all = df[df["driver_id"].astype(str).str.lower() == d_id]
            body["driver_avg_finish_this_circuit"] = (
                float(d_all["finishing_position"].mean()) if len(d_all) > 0 else 10.0
            )

    if "constructor_avg_finish_this_circuit" not in body or body.get("constructor_avg_finish_this_circuit") is None:
        drows = df[df["driver_id"].astype(str).str.lower() == d_id].sort_values("date")
        if len(drows) == 0:
            body["constructor_avg_finish_this_circuit"] = float(body["driver_avg_finish_this_circuit"])
        else:
            cons = str(drows.iloc[-1]["constructor_id"])
            csub = df[
                (df["constructor_id"].astype(str).str.lower() == cons.lower())
                & (df["circuit_id"].astype(str).str.lower() == c_id)
            ].sort_values("date")
            if len(csub) > 0:
                body["constructor_avg_finish_this_circuit"] = float(csub.iloc[-1]["constructor_avg_finish_this_circuit"])
            else:
                c_all = df[df["constructor_id"].astype(str).str.lower() == cons.lower()]
                body["constructor_avg_finish_this_circuit"] = (
                    float(c_all["finishing_position"].mean()) if len(c_all) > 0 else 10.0
                )

    return body


class PredictRequest(BaseModel):
    driver_id: str = Field(..., description="Ergast driverId e.g. hamilton")
    circuit_id: str = Field(..., description="Ergast circuitId e.g. monaco")
    grid_position: int = Field(..., ge=1, le=24)
    pit_stop_count: int = Field(..., ge=0, le=10)
    avg_pit_stop_duration: float = Field(..., ge=0)
    constructor_points_ytd: float = Field(..., ge=0)
    driver_points_ytd: float = Field(..., ge=0)
    is_wet_race: bool = False
    driver_avg_finish_this_circuit: float | None = None
    constructor_avg_finish_this_circuit: float | None = None


app = FastAPI(title="ApexPredict API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_loaded = False


@app.on_event("startup")
def startup() -> None:
    global _model_loaded
    try:
        from backend.model.predict import load_artifacts

        load_artifacts()
        _model_loaded = True
    except Exception:
        _model_loaded = False


@app.get("/health")
def health() -> dict[str, Any]:
    out: dict[str, Any] = {"status": "ok", "model_loaded": _model_loaded}
    if METRICS_JSON.is_file():
        out["metrics"] = json.loads(METRICS_JSON.read_text())
    return out


@app.post("/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    body = req.model_dump()
    body = enrich_prediction_inputs(body)
    return predict_from_body(body)


@app.get("/feature-importance/{circuit_id}")
def feature_importance_circuit(circuit_id: str) -> dict[str, Any]:
    if not DATA_CSV.is_file():
        raise HTTPException(status_code=503, detail="No training data")
    items = train_circuit_importance(circuit_id, top_k=5)
    return {"circuit_id": circuit_id, "top_features": items}


def main() -> None:
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=False)


if __name__ == "__main__":
    main()
