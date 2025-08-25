# src/train_manual.py
# Goal: Load processed CSV -> scale features -> train Logistic Regression -> save scaler + model.

import joblib
import numpy as np
import pandas as pd

from .config import PROCESSED_CSV, MODEL_PATH, RANDOM_STATE, TEST_SIZE, THRESHOLD

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

def main():
    # 0) make sure processed data exists
    if not PROCESSED_CSV.exists():
        raise FileNotFoundError(f"Missing {PROCESSED_CSV}. Run: python -m src.preprocess")

    # 1) load processed data
    df = pd.read_csv(PROCESSED_CSV)
    y = df["diagnosis"].astype(int)          # target: 0=malignant, 1=benign
    X = df.drop(columns=["diagnosis"])       # features: 30 numeric cols

    # 2) split into train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    # 3) scale features manually (fit on train, transform on both)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit scaler on train data
    X_test_scaled  = scaler.transform(X_test)        # use same scaler for test

    # 4) train logistic regression on the SCALED data
    clf = LogisticRegression(max_iter=500, n_jobs=None)
    clf.fit(X_train_scaled, y_train)

    # 5) evaluate
    proba = clf.predict_proba(X_test_scaled)[:, 1]   # prob of class=1 (benign)
    preds = (proba >= THRESHOLD).astype(int)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    # 6) save BOTH scaler and model (+ metadata)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"scaler": scaler, "model": clf, "feature_names": list(X.columns),
         "target_names": ["malignant", "benign"]},
        MODEL_PATH
    )

    # 7) summary
    print("✅ Training complete (manual, no Pipeline)")
    print(f"Model+scaler saved to: {MODEL_PATH}")
    print(f"Accuracy: {acc:.4f} | AUC: {auc:.4f}")
    print(f"Decision rule: prob_benign >= {THRESHOLD} → 'benign'(1), else 'malignant'(0)")

if __name__ == "__main__":
    main()
