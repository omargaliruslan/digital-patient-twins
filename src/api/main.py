"""Heart-disease risk-scoring API (research prototype - NOT a medical device).

Endpoints
  GET  /health      liveness + whether the model is loaded
  GET  /model-info  version, metrics, intended use, limitations
  POST /predict     risk score for one patient record
Run:  uvicorn src.api.main:app --port 8000
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.environ.get("DPT_MODEL_PATH", ROOT / "models" / "risk_model.joblib"))
PRED_LOG = os.environ.get("DPT_PREDICTION_LOG")  # optional JSONL log for drift monitoring

DISCLAIMER = (
    "RESEARCH PROTOTYPE - NOT FOR CLINICAL USE. This score comes from a statistical model trained on "
    "1980s data from two hospitals (Cleveland, Budapest; 70% male). It has not been clinically validated, "
    "is not a diagnosis and must not be used to make or change any medical decision. Anyone with chest pain "
    "or other symptoms should contact a doctor or emergency services."
)

CP = {"typical_angina": 1, "atypical_angina": 2, "non_anginal_pain": 3, "asymptomatic": 4}
ECG = {"normal": 0, "st_t_abnormality": 1, "lv_hypertrophy": 2}
SLOPE = {"unknown": 0, "upsloping": 1, "flat": 2, "downsloping": 3}


class PatientInput(BaseModel):
    """One patient. Ranges are physiological plausibility limits, not normal ranges."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "age": 61, "sex": "male", "chest_pain_type": "asymptomatic", "resting_bp": 140,
        "cholesterol": 260, "fasting_blood_sugar_gt_120": False, "resting_ecg": "lv_hypertrophy",
        "max_heart_rate": 125, "exercise_angina": True, "st_depression": 2.2, "st_slope": "flat"}})

    age: int = Field(..., ge=18, le=100, description="years")
    sex: Literal["female", "male"]
    chest_pain_type: Literal["typical_angina", "atypical_angina", "non_anginal_pain", "asymptomatic"]
    resting_bp: float = Field(..., ge=70, le=250, description="resting systolic blood pressure, mm Hg")
    cholesterol: Optional[float] = Field(None, ge=80, le=650,
                                         description="serum cholesterol, mg/dl (NOT mmol/L); null if unknown")
    fasting_blood_sugar_gt_120: bool
    resting_ecg: Literal["normal", "st_t_abnormality", "lv_hypertrophy"]
    max_heart_rate: float = Field(..., ge=50, le=230, description="maximum heart rate on exercise test, bpm")
    exercise_angina: bool
    st_depression: float = Field(..., ge=-3, le=7, description="ST depression on exercise vs rest, mm")
    st_slope: Literal["unknown", "upsloping", "flat", "downsloping"] = "unknown"

    def to_record(self) -> dict:
        return {"age": self.age, "sex": int(self.sex == "male"), "cp": CP[self.chest_pain_type],
                "trestbps": self.resting_bp, "chol": self.cholesterol,
                "fbs": int(self.fasting_blood_sugar_gt_120), "restecg": ECG[self.resting_ecg],
                "thalach": self.max_heart_rate, "exang": int(self.exercise_angina),
                "oldpeak": self.st_depression, "slope": SLOPE[self.st_slope]}


class PredictionOutput(BaseModel):
    risk_probability: float
    risk_band: Literal["low", "moderate", "high"]
    warnings: list[str]
    model_version: str
    disclaimer: str
    timestamp: str


_state: dict = {}


def load_model(path: Path = MODEL_PATH) -> None:
    bundle = joblib.load(path)
    _state.clear()
    _state.update(bundle)


@asynccontextmanager
async def lifespan(_app):
    try:
        load_model()
    except Exception as e:  # keep the service up; /health reports the problem
        _state.clear()
        _state["error"] = str(e)
    yield


app = FastAPI(title="Digital Patient Twins - risk-scoring research API", version="1.0.0",
              description=DISCLAIMER, lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "message": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid patient record", "errors": errors,
                                                  "disclaimer": DISCLAIMER})


@app.get("/health")
def health():
    ok = "model" in _state
    return {"status": "ok" if ok else "degraded", "model_loaded": ok,
            "model_version": _state.get("meta", {}).get("model_version"),
            **({"error": _state["error"]} if "error" in _state else {})}


@app.get("/model-info")
def model_info():
    if "meta" not in _state:
        raise HTTPException(503, "model not loaded")
    m = _state["meta"]
    return {"model_version": m["model_version"], "algorithm": m["algorithm"], "training_data": m["training_data"],
            "internal_cv_auc": m["internal_cv_auc"], "external_validation_auc": m["external_validation"]["auc"],
            "intended_use": "teaching and research on synthetic-data methods only",
            "not_intended_for": "diagnosis, triage, treatment decisions, insurance or employment decisions",
            "disclaimer": DISCLAIMER}


def _warnings(rec: dict, meta: dict) -> list[str]:
    w = []
    for c, (lo, hi) in meta["training_ranges"].items():
        v = rec[c]
        if v is not None and not (lo <= v <= hi):
            w.append(f"{c}={v} is outside the training range [{lo:g}, {hi:g}]; the score is an extrapolation")
    if rec["chol"] is None:
        w.append("cholesterol missing: imputed with the training median")
    if rec["slope"] == 0:
        w.append("ST slope unknown: model uses the 'unknown' category learned mostly from one hospital")
    if rec["sex"] == 0:
        w.append(f"women were only {100 * meta['training_female_share']:.0f}% of training patients; "
                 "subgroup estimates are less certain (see Model Card)")
    return w


@app.post("/predict", response_model=PredictionOutput)
def predict(patient: PatientInput):
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="model not loaded")
    rec = patient.to_record()
    X = _state["encoder"].transform(pd.DataFrame([rec]))
    p = float(_state["model"].predict_proba(X)[0, 1])
    bands = _state["meta"]["risk_bands"]
    band = "low" if p < bands["moderate"][0] else "moderate" if p < bands["high"][0] else "high"
    out = PredictionOutput(risk_probability=round(p, 4), risk_band=band, warnings=_warnings(rec, _state["meta"]),
                           model_version=_state["meta"]["model_version"], disclaimer=DISCLAIMER,
                           timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if PRED_LOG:
        with open(PRED_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "risk": p, "ts": out.timestamp}) + "\n")
    return out
