"""API tests.

src.api loads the model at import time, so these tests train a tiny
throwaway model with the same feature-naming scheme as production and
point MODEL_PATH at it. No dependency on MLflow or the real champion.
"""
import importlib
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

STATION = "Stasiun Meteorologi Kemayoran"

NUMERIC = ["Tn", "Tx", "Tavg", "RH_avg", "RR", "ss", "ff_x", "ddd_x", "ff_avg"]
FEATURES = (
    ["year", "month", "day", "dayofweek"]
    + NUMERIC
    + ["station_id", "ddd_car_N", "ddd_car_UNKNOWN", f"station_name_{STATION}"]
)

VALID_PAYLOAD = {
    "date": "2024-01-15",
    "station_name": STATION,
    "Tn": 24.0,
    "Tx": 31.0,
    "Tavg": 27.0,
    "RH_avg": 85.0,
    "RR": 40.0,
    "ss": 2.0,
    "ff_x": 5.0,
    "ddd_x": 200.0,
    "ff_avg": 3.0,
    "ddd_car": "N",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.random((60, len(FEATURES))), columns=FEATURES)
    y = np.array([0, 1] * 30)
    model = LogisticRegression(max_iter=200).fit(X, y)

    model_path = tmp_path_factory.mktemp("model") / "champion_model.joblib"
    joblib.dump(model, model_path)

    mp = pytest.MonkeyPatch()
    mp.setenv("MODEL_PATH", str(model_path))
    sys.modules.pop("src.api", None)

    from fastapi.testclient import TestClient

    api = importlib.import_module("src.api")
    yield TestClient(api.app)

    mp.undo()
    sys.modules.pop("src.api", None)


def test_root(client):
    assert client.get("/").status_code == 200


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["feature_count"] == len(FEATURES)


def test_predict_valid(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["station"] == STATION


def test_predict_missing_numeric_uses_defaults(client):
    payload = {"date": "2024-01-15", "station_name": STATION}
    assert client.post("/predict", json=payload).status_code == 200


def test_predict_unknown_station_rejected(client):
    payload = {**VALID_PAYLOAD, "station_name": "Stasiun Antah Berantah"}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_invalid_wind_direction_rejected(client):
    payload = {**VALID_PAYLOAD, "ddd_car": "XYZ"}
    assert client.post("/predict", json=payload).status_code == 422


def test_predict_bad_date_rejected(client):
    payload = {**VALID_PAYLOAD, "date": "bukan-tanggal"}
    assert client.post("/predict", json=payload).status_code == 422
