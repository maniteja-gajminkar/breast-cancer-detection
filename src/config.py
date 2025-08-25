# src/config.py

# import Path for filesystem work
from pathlib import Path  # comments: Path gives OS-agnostic paths

# define the canonical project folders
DATA_DIR = Path("data")                 # comments: root data directory
RAW_DIR = DATA_DIR / "raw"              # comments: original, read-only downloads
PROCESSED_DIR = DATA_DIR / "processed"  # comments: cleaned data for training
MODELS_DIR = Path("models")             # comments: where trained models are saved
REPORTS_DIR = Path("reports")           # comments: where metrics/plots go

# ensure output dirs exist (safe if already present)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # comments: create processed/
MODELS_DIR.mkdir(parents=True, exist_ok=True)     # comments: create models/
REPORTS_DIR.mkdir(parents=True, exist_ok=True)    # comments: create reports/

# default filenames for convenience (you can rename)
PROCESSED_CSV = PROCESSED_DIR / "breast-cancer.clean.csv"  # comments: training-ready CSV
MODEL_PATH = MODELS_DIR / "model.joblib"                   # comments: persisted model path

# experiment knobs (single source of truth)
RANDOM_STATE = 42     # comments: reproducibility seed
TEST_SIZE = 0.2       # comments: 20% test split
THRESHOLD = 0.5       # comments: probability cutoff for class 1 (benign)
