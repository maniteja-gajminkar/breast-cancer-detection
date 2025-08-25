# src/evaluate.py
"""
Beginner-friendly evaluation script for breast cancer model.
- Loads processed CSV
- Loads saved model (or unwraps it if saved inside a dict)
- Uses predict_proba with a configurable threshold
- Saves metrics and predictions to reports/
"""

import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

from src.config import (
    PROCESSED_CSV, MODEL_PATH, REPORTS_DIR,
    TEST_SIZE, RANDOM_STATE, THRESHOLD,
)

TARGET_COL = "diagnosis"  # change if your target is named differently


def unwrap_model(artifact):
    """Return an estimator/pipeline from an artifact that could be a dict or already a model."""
    if hasattr(artifact, "predict"):
        return artifact
    if isinstance(artifact, dict):
        for key in ("model", "pipeline", "clf", "estimator"):
            if key in artifact:
                return artifact[key]
    raise TypeError(
        "Loaded artifact is not a model/pipeline. "
        "Either save just the pipeline (joblib.dump(pipeline, MODEL_PATH)) "
        "or ensure the dict has a key like 'model' or 'pipeline'."
    )


def positive_index(model):
    """Return index of the positive class in predict_proba (prefer class '1', else last column)."""
    # Try direct .classes_
    try:
        classes = list(model.classes_)
        if classes:
            return classes.index(1) if 1 in classes else len(classes) - 1
    except Exception:
        pass

    # If it's a Pipeline, look at the final estimator's classes_
    try:
        final_step_name = list(model.named_steps.keys())[-1]
        final_estimator = model.named_steps[final_step_name]
        classes = list(final_estimator.classes_)
        if classes:
            return classes.index(1) if 1 in classes else len(classes) - 1
    except Exception:
        pass

    # Fallback: use last column
    return -1


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load data
    df = pd.read_csv(PROCESSED_CSV)
    if TARGET_COL not in df.columns:
        raise KeyError(f"'{TARGET_COL}' not in columns: {list(df.columns)}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    # Map common string labels to 0/1 if needed
    if y.dtype == object:
        mapping = {"malignant": 0, "benign": 1, "M": 0, "B": 1}
        if set(y.unique()) <= set(mapping.keys()):
            y = y.map(mapping)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 2) Load & unwrap model
    artifact = joblib.load(MODEL_PATH)
    model = unwrap_model(artifact)

    # 3) Predict probabilities
    if not hasattr(model, "predict_proba"):
        raise AttributeError(
            "This model does not support predict_proba(). "
            "Train a classifier with probabilities (e.g., LogisticRegression, RandomForest) "
            "or enable them (SVC(probability=True)), then re-train and save."
        )

    pos_idx = positive_index(model)
    proba = model.predict_proba(X_test)[:, pos_idx]
    preds = (proba >= THRESHOLD).astype(int)

    # 4) Metrics
    metrics = {
        "threshold": THRESHOLD,
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba),
        "n_test": int(len(y_test)),
    }

    # 5) Save
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"y_true": y_test, "proba": proba, "pred": preds})\
        .to_csv(REPORTS_DIR / "predictions.csv", index=False)

    print("Evaluation complete! See reports/metrics.json and reports/predictions.csv")


if __name__ == "__main__":
    main()
