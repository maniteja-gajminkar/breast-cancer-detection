# src/serve_api.py
from __future__ import annotations

import joblib
import pandas as pd
from typing import List, Dict, Any, Union
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import MODEL_PATH, PROCESSED_CSV, THRESHOLD

TARGET_COL = "diagnosis"  # change if you used a different target

app = FastAPI(title="Breast Cancer Model API")

# ---------- load model ----------
def unwrap_model(artifact):
    if hasattr(artifact, "predict"):
        return artifact
    if isinstance(artifact, dict):
        for k in ("model", "pipeline", "clf", "estimator"):
            if k in artifact:
                return artifact[k]
    raise TypeError("Saved file is not a model/pipeline (or dict missing 'model'/'pipeline').")

artifact = joblib.load(MODEL_PATH)
model = unwrap_model(artifact)

# figure out feature names
feature_names = list(getattr(model, "feature_names_in_", []))
if not feature_names:
    # fallback: read from processed CSV (all columns minus target)
    df_cols = pd.read_csv(PROCESSED_CSV, nrows=1).columns.tolist()
    feature_names = [c for c in df_cols if c != TARGET_COL]

def positive_index(m) -> int:
    # prefer class '1' if present; else last column
    try:
        classes = list(m.classes_)  # estimator with classes_
    except Exception:
        try:
            last_step = list(m.named_steps.keys())[-1]
            classes = list(m.named_steps[last_step].classes_)
        except Exception:
            classes = []
    if classes:
        return classes.index(1) if 1 in classes else len(classes) - 1
    return -1

POS_IDX = positive_index(model)

# ---------- request/response models ----------
class PredictRequest(BaseModel):
    inputs: Union[Dict[str, Any], List[Dict[str, Any]]]

class PredictResponseItem(BaseModel):
    proba: float
    pred: int

# ---------- routes ----------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "n_features": len(feature_names)}

@app.get("/schema")
def schema():
    return {"feature_names": feature_names, "threshold": THRESHOLD}

@app.post("/predict", response_model=List[PredictResponseItem])
def predict(req: PredictRequest):
    # normalize to list
    rows = req.inputs if isinstance(req.inputs, list) else [req.inputs]
    # validate keys
    for i, row in enumerate(rows):
        missing = [c for c in feature_names if c not in row]
        extra = [k for k in row.keys() if k not in feature_names]
        if missing:
            raise HTTPException(status_code=400, detail=f"row {i}: missing keys {missing}")
        if extra:
            raise HTTPException(status_code=400, detail=f"row {i}: unexpected keys {extra}")
    X = pd.DataFrame(rows)[feature_names]
    if not hasattr(model, "predict_proba"):
        raise HTTPException(status_code=400, detail="model has no predict_proba; retrain with a probabilistic classifier")
    proba = model.predict_proba(X)[:, POS_IDX]
    preds = (proba >= THRESHOLD).astype(int)
    return [{"proba": float(p), "pred": int(y)} for p, y in zip(proba, preds)]

if __name__ == "__main__":
    import uvicorn
    # run: python -m src.serve_api
    uvicorn.run("src.serve_api:app", host="0.0.0.0", port=8000, reload=False)