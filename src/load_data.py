# src/load_data.py
# Goal: Load the raw CSV and print a simple summary so we know what's inside.

from pathlib import Path  # comments: for file paths
import pandas as pd       # comments: to read and inspect CSVs
from .config import RAW_DIR  # comments: where raw files live (from config.py)

def main():  # comments: entry function
    csvs = sorted(RAW_DIR.glob("*.csv"))  # comments: find all CSVs in data/raw
    if not csvs:  # comments: if no CSVs found, stop with a helpful message
        raise FileNotFoundError(f"No CSV found in {RAW_DIR}. Put your Kaggle file there.")
    src = csvs[0]  # comments: pick the first CSV (you can change logic if needed)

    df = pd.read_csv(src)  # comments: read the CSV into a DataFrame
    print(f"✅ Loaded: {src}")  # comments: confirm which file we loaded
    print("Shape:", df.shape)  # comments: rows, columns
    print("Columns:", list(df.columns))  # comments: column names
    if "diagnosis" in df.columns:  # comments: if label present, show distribution
        print("\nDiagnosis counts (raw):")
        print(df["diagnosis"].value_counts())
    print("\nSample rows:")
    print(df.head())  # comments: show first 5 rows

if __name__ == "__main__":  # comments: allow `python -m src.load_data`
    main()
