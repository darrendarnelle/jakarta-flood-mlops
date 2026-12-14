import os
from pathlib import Path
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

os.environ["MLFLOW_TRACKING_URI"] = os.getenv("MLFLOW_TRACKING_URI", "databricks")
os.environ["MLFLOW_REGISTRY_URI"] = os.getenv("MLFLOW_REGISTRY_URI", "databricks-uc")

MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "workspace.default.JakartaFloodModel")
MODEL_URI = f"models:/{MODEL_NAME}@champion"

BASE_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="Jakarta Flood Prediction Web App", version="1.0.0")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
model = None


def load_champion_model():
    global model
    model = mlflow.pyfunc.load_model(MODEL_URI)


@app.on_event("startup")
def startup_event():
    try:
        load_champion_model()
    except Exception as exc:
        print(f"[WARN] Gagal memuat model saat startup: {exc}")


class FloodInput(BaseModel):
    rainfall: float
    water_level: float
    humidity: float
    temperature: float


def run_prediction(payload: FloodInput) -> int:
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum dimuat.")
    df = pd.DataFrame([payload.model_dump()])
    pred = model.predict(df)
    return int(pred[0])


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": None,
            "model_uri": MODEL_URI,
            "form_data": {
                "rainfall": 45.2,
                "water_level": 180.0,
                "humidity": 85.0,
                "temperature": 27.5,
            },
        },
    )


@app.post("/", response_class=HTMLResponse)
def predict_from_web(
    request: Request,
    rainfall: float = Form(...),
    water_level: float = Form(...),
    humidity: float = Form(...),
    temperature: float = Form(...),
):
    payload = FloodInput(
        rainfall=rainfall,
        water_level=water_level,
        humidity=humidity,
        temperature=temperature,
    )
    pred = run_prediction(payload)
    label = "Potensi Banjir" if pred == 1 else "Aman / Tidak Banjir"
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "prediction": f"{label} (kelas: {pred})",
            "model_uri": MODEL_URI,
            "form_data": payload.model_dump(),
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_uri": MODEL_URI}


@app.post("/predict")
def api_predict(payload: FloodInput):
    pred = run_prediction(payload)
    return {"prediction": pred}


@app.post("/reload-model")
def reload_model():
    load_champion_model()
    return {"status": "reloaded", "model_uri": MODEL_URI}