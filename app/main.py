"""Inference API for the hate speech classifier."""
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "modelos_exportados" / "pipeline_lightgbm_produccion.joblib"
MODEL_VERSION = "lightgbm-optuna-v1"
THRESHOLD = 0.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model into memory
    app.state.model = joblib.load(MODEL_PATH)
    yield
    # Runs once at shutdown
    app.state.model = None


app = FastAPI(title="Hate Speech Classifier API", version="1.0.0", lifespan=lifespan)


class Features(BaseModel):
    A: float = Field(..., ge=0, description="Count of positive words")
    C: float = Field(..., ge=0, description="Count of most common bigrams")
    E: int = Field(..., ge=0, le=6, description="Emotion category (pysentimiento)")
    Valor_3: float
    Valor_4: float
    Valor_8: float
    Valor_9: float
    Valor_10: float


class Prediction(BaseModel):
    probability_hate: float
    is_hate: bool
    model_version: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(features: Features, request: Request):
    model = request.app.state.model
    X = pd.DataFrame([features.model_dump()])
    probability = float(model.predict_proba(X)[0, 1])
    return Prediction(
        probability_hate=round(probability, 4),
        is_hate=probability >= THRESHOLD,
        model_version=MODEL_VERSION,
    )
