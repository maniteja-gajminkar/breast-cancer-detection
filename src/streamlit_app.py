import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))  # ensure 'src' import works

import joblib
import pandas as pd
import streamlit as st
from src.config import MODEL_PATH, THRESHOLD

TARGET_COL = "diagnosis"

# --- Hardcoded 30 feature names (Breast Cancer Wisconsin) as fallback ---
DEFAULT_FEATURES = [
    "radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean",
    "compactness_mean","concavity_mean","concave points_mean","symmetry_mean","fractal_dimension_mean",
    "radius_se","texture_se","perimeter_se","area_se","smoothness_se","compactness_se","concavity_se",
    "concave points_se","symmetry_se","fractal_dimension_se",
    "radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst",
    "compactness_worst","concavity_worst","concave points_worst","symmetry_worst","fractal_dimension_worst"
]

# -------------- helpers --------------
def unwrap_model(artifact):
    if hasattr(artifact, "predict"):
        return artifact
    if isinstance(artifact, dict):
        for k in ("model", "pipeline", "clf", "estimator"):
            if k in artifact:
                return artifact[k]
    raise TypeError("Saved file is not a model/pipeline (or dict missing model/pipeline key).")

def get_feature_names(model):
    # Prefer names stored by sklearn (when fit on a DataFrame)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    # Fallback to well-known 30 features
    return DEFAULT_FEATURES

def get_final_estimator(m):
    try:
        last_name = list(m.named_steps.keys())[-1]
        return m.named_steps[last_name]
    except Exception:
        return m

def detect_classes(model):
    est = get_final_estimator(model)
    try:
        return list(est.classes_)
    except Exception:
        return []

def pick_positive_index(classes, prefer="benign"):
    """Return index in predict_proba corresponding to the 'positive' label."""
    if not classes:
        return -1  # fallback: last column
    norm = [str(c).lower() for c in classes]
    if prefer == "benign":
        for key in ("benign", "b"):
            if key in norm:
                return norm.index(key)
        if 1 in classes:
            return classes.index(1)
        return len(classes) - 1
    else:  # malignant
        for key in ("malignant", "m"):
            if key in norm:
                return norm.index(key)
        if 1 in classes:
            return classes.index(1)
        return len(classes) - 1

# --- Preset rows (start from typical values) ---
def benign_preset():
    # A benign-like row (values are plausible)
    return {
        "radius_mean": 12.45, "texture_mean": 15.70, "perimeter_mean": 82.57, "area_mean": 477.1,
        "smoothness_mean": 0.1278, "compactness_mean": 0.1700, "concavity_mean": 0.1578,
        "concave points_mean": 0.0809, "symmetry_mean": 0.2087, "fractal_dimension_mean": 0.07613,
        "radius_se": 0.3345, "texture_se": 1.890, "perimeter_se": 2.217, "area_se": 27.19,
        "smoothness_se": 0.0075, "compactness_se": 0.0334, "concavity_se": 0.0364,
        "concave points_se": 0.0110, "symmetry_se": 0.0216, "fractal_dimension_se": 0.0027,
        "radius_worst": 13.87, "texture_worst": 20.70, "perimeter_worst": 92.04, "area_worst": 595.7,
        "smoothness_worst": 0.1525, "compactness_worst": 0.2706, "concavity_worst": 0.3097,
        "concave points_worst": 0.0926, "symmetry_worst": 0.3171, "fractal_dimension_worst": 0.09267
    }

def malignant_preset():
    # A malignant-like row
    return {
        "radius_mean": 17.99, "texture_mean": 10.38, "perimeter_mean": 122.80, "area_mean": 1001.0,
        "smoothness_mean": 0.1184, "compactness_mean": 0.2776, "concavity_mean": 0.3001,
        "concave points_mean": 0.1471, "symmetry_mean": 0.2419, "fractal_dimension_mean": 0.07871,
        "radius_se": 1.095, "texture_se": 0.905, "perimeter_se": 8.589, "area_se": 153.40,
        "smoothness_se": 0.0064, "compactness_se": 0.0490, "concavity_se": 0.0537,
        "concave points_se": 0.0159, "symmetry_se": 0.0300, "fractal_dimension_se": 0.0062,
        "radius_worst": 25.38, "texture_worst": 17.33, "perimeter_worst": 184.60, "area_worst": 2019.0,
        "smoothness_worst": 0.1622, "compactness_worst": 0.6656, "concavity_worst": 0.7119,
        "concave points_worst": 0.2654, "symmetry_worst": 0.4601, "fractal_dimension_worst": 0.1189
    }

# -------------- load model & schema --------------
artifact = joblib.load(MODEL_PATH)
model = unwrap_model(artifact)
feature_names = get_feature_names(model)
classes = detect_classes(model)

# -------------- UI --------------
st.set_page_config(page_title="Breast Cancer Predictor", page_icon="🩺", layout="wide")
st.title("🩺 Breast Cancer Predictor")

with st.sidebar:
    st.subheader("Settings")
    threshold = st.slider("Decision threshold", 0.0, 1.0, float(THRESHOLD), 0.01)
    pos_label_choice = st.selectbox("Treat which label as 'positive'?", ("benign", "malignant"), index=0)
    st.caption(f"Model classes_: {classes if classes else '(unknown)'}")

# Preset buttons
c1, c2, c3 = st.columns(3)
if "inputs" not in st.session_state:
    st.session_state.inputs = {name: 0.0 for name in feature_names}

with c1:
    if st.button("Fill Benign example"):
        st.session_state.inputs = {**{n: 0.0 for n in feature_names}, **benign_preset()}
with c2:
    if st.button("Fill Malignant example"):
        st.session_state.inputs = {**{n: 0.0 for n in feature_names}, **malignant_preset()}
with c3:
    if st.button("Clear all"):
        st.session_state.inputs = {name: 0.0 for name in feature_names}

# Inputs
st.write("Enter values for each feature (or use a preset):")
for name in feature_names:
    st.session_state.inputs[name] = st.number_input(name, value=float(st.session_state.inputs.get(name, 0.0)))

# Predict
if st.button("Predict"):
    X = pd.DataFrame([st.session_state.inputs])[feature_names]
    if not hasattr(model, "predict_proba"):
        st.error("This model has no predict_proba(). Retrain with a probabilistic classifier.")
    else:
        pos_idx = pick_positive_index(classes, prefer=pos_label_choice)
        proba_all = model.predict_proba(X)
        proba_pos = proba_all[:, pos_idx][0]
        pred = int(proba_pos >= threshold)

        st.success(f"Probability (positive = '{pos_label_choice}'): **{proba_pos:.4f}**  →  Prediction: **{pred}**")
        if classes:
            st.caption("Class probabilities from the model:")
            st.json({str(lbl): float(p) for lbl, p in zip(classes, proba_all[0])})
