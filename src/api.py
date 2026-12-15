import os
from datetime import date
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from src.inference_store import (
    log_inference,
    get_unprocessed_count,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(ROOT_DIR / "models" / "deployment" / "champion_model.joblib"),
    )
)

MINIMUM_CURRENT_ROWS = 100

STATIONS = {
    "Stasiun Klimatologi Banten": {
        "station_id": 96733,
        "region_name": "Jakarta Selatan",
    },
    "Stasiun Meteorologi Maritim Tanjung Priok": {
        "station_id": 96741,
        "region_name": "Jakarta Utara",
    },
    "Stasiun Meteorologi Kemayoran": {
        "station_id": 96745,
        "region_name": "Jakarta Pusat",
    },
    "Halim Perdana Kusuma Jakarta": {
        "station_id": 96747,
        "region_name": "Jakarta Timur",
    },
}

NUMERIC_MEDIANS = {
    "Tn": 25.0,
    "Tx": 32.6,
    "Tavg": 28.4,
    "RH_avg": 77.0,
    "RR": 1.4,
    "ss": 5.4,
    "ff_x": 4.0,
    "ddd_x": 230.0,
    "ff_avg": 2.0,
}

WIND_DIRECTIONS = {
    "C", "E", "N", "NE", "NW",
    "S", "SE", "SW", "W", "UNKNOWN",
}


class WeatherInput(BaseModel):
    date: date
    station_name: str

    Tn: Optional[float] = None
    Tx: Optional[float] = None
    Tavg: Optional[float] = None
    RH_avg: Optional[float] = None
    RR: Optional[float] = None
    ss: Optional[float] = None
    ff_x: Optional[float] = None
    ddd_x: Optional[float] = None
    ff_avg: Optional[float] = None

    ddd_car: Optional[str] = None


app = FastAPI(
    title="Jakarta Flood Prediction API",
    description="Machine Learning API for Jakarta flood prediction",
    version="1.0.0",
)


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model not found: {MODEL_PATH}. "
            "Run src/export_champion.py first."
        )

    loaded_model = joblib.load(MODEL_PATH)

    feature_columns = list(
        loaded_model.feature_names_in_
    )

    return loaded_model, feature_columns


model, FEATURE_COLUMNS = load_model()


def reload_model():
    global model, FEATURE_COLUMNS

    new_model, new_features = load_model()

    model = new_model
    FEATURE_COLUMNS = new_features

    print(
        "[API] Champion model reloaded. Features:",
        len(FEATURE_COLUMNS),
    )


def preprocess_input(data: WeatherInput) -> pd.DataFrame:
    if data.station_name not in STATIONS:
        raise ValueError(
            f"Unknown station_name: {data.station_name}. "
            f"Available stations: {list(STATIONS.keys())}"
        )

    station = STATIONS[data.station_name]

    wind_direction = (
        data.ddd_car.strip().upper()
        if data.ddd_car
        else "UNKNOWN"
    )

    if wind_direction not in WIND_DIRECTIONS:
        raise ValueError(
            f"Invalid wind direction: {wind_direction}"
        )

    row = {
        "year": data.date.year,
        "month": data.date.month,
        "day": data.date.day,
        "dayofweek": data.date.weekday(),
    }

    numeric_columns = [
        "Tn",
        "Tx",
        "Tavg",
        "RH_avg",
        "RR",
        "ss",
        "ff_x",
        "ddd_x",
        "ff_avg",
    ]

    for column in numeric_columns:
        value = getattr(data, column)

        if value is None or value in (8888, 9999):
            value = NUMERIC_MEDIANS[column]

        if not np.isfinite(value):
            raise ValueError(
                f"{column} must be a finite number"
            )

        row[column] = value

    row["station_id"] = station["station_id"]
    row["ddd_car"] = wind_direction
    row["station_name"] = data.station_name
    row["region_name"] = station["region_name"]

    input_df = pd.DataFrame([row])

    encoded = pd.get_dummies(
        input_df,
        columns=[
            "ddd_car",
            "station_name",
            "region_name",
        ],
        drop_first=False,
        dtype=int,
    )

    encoded = encoded.reindex(
        columns=FEATURE_COLUMNS,
        fill_value=0,
    )

    return encoded


@app.get("/")
def root():
    return {
        "message": "Jakarta Flood Prediction API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    try:
        pending_count = get_unprocessed_count()
    except Exception:
        pending_count = None

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_name": "JakartaFloodModel",
        "model_alias": "champion",
        "feature_count": len(FEATURE_COLUMNS),
        "pending_monitoring_inputs": pending_count,
        "monitoring_trigger_threshold": MINIMUM_CURRENT_ROWS,
    }


@app.post("/predict")
def predict(
    data: WeatherInput,
    background_tasks: BackgroundTasks,
):
    try:
        input_df = preprocess_input(data)

        prediction = int(
            model.predict(input_df)[0]
        )

        probability = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                input_df
            )[0]

            positive_class_index = list(
                model.classes_
            ).index(1)

            probability = float(
                probabilities[positive_class_index]
            )

        # Save the input for monitoring.
        # Prediction is never treated as a verified flood label.
        log_inference(
            request_date=data.date.isoformat(),
            station_name=data.station_name,
            prediction=prediction,
            probability=probability,
            features=input_df.iloc[0].to_dict(),
        )

        pending_count = get_unprocessed_count()

        # Start background monitoring only after 100 inputs.
        if pending_count >= MINIMUM_CURRENT_ROWS:
            from src.auto_monitor import (
                run_monitoring_pipeline,
            )

            background_tasks.add_task(
                run_monitoring_pipeline
            )

        return {
            "prediction": prediction,
            "risk": (
                "Potential Flood"
                if prediction == 1
                else "No Flood Detected"
            ),
            "probability": probability,
            "station": data.station_name,
            "model": "JakartaFloodModel",
            "model_alias": "champion",
        }

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    except Exception as error:
        print("[API] Prediction error:", str(error))

        raise HTTPException(
            status_code=500,
            detail="Prediction or inference logging failed.",
        )
