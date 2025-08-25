# src/preprocess.py
# Beginner-friendly preprocessing for Breast Cancer dataset

import pandas as pd
from pathlib import Path

# --- Where to read from / write to ---
RAW_DIR = Path("data/raw")                                   # folder with your raw CSV
PROCESSED_FILE = Path("data/processed/breast-cancer.clean.csv")  # output cleaned CSV

def main():
    # 1) Pick the first CSV in data/raw/
    csv_list = sorted(RAW_DIR.glob("*.csv"))
    if not csv_list:
        raise FileNotFoundError(f"No CSV found in {RAW_DIR}. Put your Kaggle file there.")
    raw_file = csv_list[0]
    print(f"Reading raw file: {raw_file}")

    # 2) Read CSV
    df = pd.read_csv(raw_file)

    # 3) Drop 'id' column (not useful for ML)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # 4) Map diagnosis to numbers: M -> 0 (malignant), B -> 1 (benign)
    if "diagnosis" not in df.columns:
        raise ValueError("Expected a 'diagnosis' column in the dataset.")
    df["diagnosis"] = df["diagnosis"].map({"M": 0, "B": 1})

    # 5) Save cleaned CSV
    PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_FILE, index=False)

    # 6) Print summary
    print("✅ Preprocessing complete!")
    print(f"Saved cleaned dataset to: {PROCESSED_FILE}")
    print("Shape (rows, cols):", df.shape)
    print("Class counts (0=malignant, 1=benign):")
    print(df["diagnosis"].value_counts())

    # 7) Show samples of the processed data
    print("\nFirst 5 rows (processed):")
    print(df.head())

    print("\nLast 5 rows (processed):")
    print(df.tail())

if __name__ == "__main__":
    main()
