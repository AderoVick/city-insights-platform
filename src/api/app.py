"""Serve a locally trained forest. Never load model files supplied by clients."""
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.features.build_features import FEATURES
from src.models.train_model import MODEL_PATH

app = FastAPI(
    title="City Insights API",
    version="1.0.0",
    description="Next-hour PM2.5 estimates from simulated hourly observations.",
)
logger = logging.getLogger(__name__)
# Trees convert inputs to float32 internally.
Reading = Annotated[float, Field(ge=0, le=3.4e38)]


class Row(BaseModel):
    """The current hour and its two immediately preceding hours in one city."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    traffic_flow: Reading
    avg_speed_kmh: Reading
    temp_c: float = Field(ge=-100, le=100)
    humidity: float = Field(ge=0, le=100)
    rain_mm: Reading
    pm25: Reading
    pm25_lag1: Reading
    pm25_lag2: Reading
    flow_lag1: Reading
    speed_lag1: Reading
    is_rush: int = Field(ge=0, le=1, description="1 for local hours 07–09 or 16–19 inclusive.")


@lru_cache(maxsize=1)
def _load(path: Path, modified_ns: int):
    # File modification time is part of the cache key so retraining refreshes the model.
    model = joblib.load(path)
    if list(model.feature_names_in_) != FEATURES:
        raise ValueError("Model input schema does not match the service.")
    return model


def get_model():
    try:
        return _load(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
    except FileNotFoundError:
        return None
    except Exception:
        logger.exception("Could not load the trained forest.")
        return None


@app.get("/health")
def health():
    loaded = get_model() is not None
    return {"status": "ok" if loaded else "untrained", "model_loaded": loaded}


@app.post("/predict")
def predict(row: Row):
    model = get_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable. Run python -m src.models.train_model on the server.",
        )
    inputs = pd.DataFrame([row.model_dump()], columns=FEATURES)
    return {
        "pm25_next": float(model.predict(inputs)[0]),
        "persistence": row.pm25,
        "unit": "µg/m³",
        "horizon_hours": 1,
        "model": "random_forest",
        "synthetic": True,
    }
