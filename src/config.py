from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

# Model directory
MODEL_DIR = BASE_DIR / "models"

# Reports directories
FIGURES_DIR = BASE_DIR / "reports" / "figures"
METRICS_DIR = BASE_DIR / "reports" / "metrics"

# Dataset
RAW_DATA_PATH = RAW_DATA_DIR / "insurance.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_insurance.csv"

# Saved model
MODEL_PATH = MODEL_DIR / "healthcare_cost_model.joblib"

# Create directories if they do not exist
for folder in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    FIGURES_DIR,
    METRICS_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)