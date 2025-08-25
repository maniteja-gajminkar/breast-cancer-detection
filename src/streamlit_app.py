import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
import streamlit as st
from src.config import MODEL_PATH, PROCESSED_CSV, THRESHOLD

TARGET_COL = "diagnosis"

def unwrap_model(artifact):
    if hasattr(artifact, "predict"):
        return artifact
    if isinstance(artifact, dict):
            for k in ("model", "pipeline", "clf", "estimator"):
                if k in artifact:
                    return artifact[k]
    raise TypeError("Saved file is not a model/pipeline (or dict missing key).")

def get_final_estimator(m):
    # if Pipeline, return last step; else return m
    try:
        last_name = list(m.named_steps.keys())[-1]
        return m.named_steps[last_name]
    except Exception:
        return m

def get_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    cols = pd.read_csv(PROCESSED_CSV, nrows=1).columns.tolist()
    return [c for c in cols if c != TARGET_COL]

def detect_classes(model):
    est = get_final_estimator(model)
    try:
        classes = list(est.classes_)
    except Exception:
        classes = []
    return classes

def pick_positive_index(classes, prefer="benign"):
    """
    Decide which column in predict_proba is 'positive'.
    prefer='benign' tries to map to 'benign'/'B'/1;
    prefer='malignant' maps to 'malignant'/'M'/1 accordingly.
    """
    if not classes:
        return -1  # fallback to last column
    norm = [str(c).lower() for c in classes]
    if prefer == "benign":
        for key in ("benign", "b"):
            if key in norm:
                return norm.index(key)
        if 1 in classes:
            return classes.index(1)
        return len(classes) - 1  # fallback
    else:
        for key in ("malignant", "m"):
            if key in norm:
                return norm.index(key)
        if 1 in classes:
            return classes.index(1)
        return len(classes) - 1

# --------- Load model & schema ----------
artifact = joblib.load(MODEL_PATH)
model = unwrap_model(artifact)
feature_names = get_feature_names(model)
classes = detect_classes(model)

st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🩺", layout="wide")
st.title("🩺 Breast Cancer Predictor")

with st.sidebar:
    st.subheader("Settings")
    threshold = st.slider("Decision threshold", 0.0, 1.0, float(THRESHOLD), 0.01)
    # Let you choose which label is treated as "positive" (probability column)
    pos_label_choice = st.selectbox(
        "Treat which label as 'positive'?",
        options=("benign", "malignant"),
        index=0
    )
    st.caption(f"Model classes_: {classes if classes else '(unknown)'}")

# inputs
st.write("Enter values for each feature (or paste from presets you tried earlier):")
inputs = {}
for name in feature_names:
    inputs[name] = st.number_input(name, value=float(inputs.get(name, 0.0)) if 'inputs' in st.session_state else 0.0)

if st.button("Predict"):
    X = pd.DataFrame([inputs])[feature_names]

    if not hasattr(model, "predict_proba"):
        st.error("❌ Model has no predict_proba. Retrain with a probabilistic classifier.")
    else:
        pos_idx = pick_positive_index(classes, prefer=pos_label_choice)
        proba_all = model.predict_proba(X)
        proba_pos = proba_all[:, pos_idx][0]
        pred = int(proba_pos >= threshold)

        st.write(f"Model classes_ order: {classes if classes else '(unknown → using last column)'}")
        st.success(f"Probability (positive='{pos_label_choice}') = **{proba_pos:.4f}**  →  Prediction: **{pred}**")

        # Also show both class probs for clarity
        if classes:
            probs_dict = {str(lbl): float(p) for lbl, p in zip(classes, proba_all[0])}
            st.json({"class_probs": probs_dict})
        else:
            st.json({"class_probs": list(map(float, proba_all[0]))})
