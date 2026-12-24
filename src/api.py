"""FastAPI service that scores one customer at a time."""
import logging
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, resolve, risk_segment  # noqa: E402

logger = logging.getLogger("churn_api")
app = FastAPI(title="Bank Churn Prediction API")


class CustomerData(BaseModel):
    CreditScore: int = Field(ge=300, le=850)
    Geography: Literal["France", "Spain", "Germany"]
    Gender: Literal["Male", "Female"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0)
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=4)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)


def load_model():
    path = resolve(load_config()["model"]["save_path"])
    try:
        return joblib.load(path)
    except Exception:
        logger.exception("Could not load the model from %s", path)
        return None


model_pipeline = load_model()


@app.get("/")
def health_check():
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(customer: CustomerData):
    if model_pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    frame = pd.DataFrame([customer.model_dump()])
    probability = float(model_pipeline.predict_proba(frame)[0, 1])
    return {
        "churn_probability": round(probability, 4),
        "risk_segment": risk_segment(probability),
    }
