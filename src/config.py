"""Central configuration for the credit-card fraud project."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUT_FIG = ROOT / "outputs" / "figures"
OUT_TAB = ROOT / "outputs" / "tables"
OUT_MODEL = ROOT / "outputs" / "models"
OUT_PRED = ROOT / "outputs" / "predictions"
OUT_LOG = ROOT / "outputs" / "logs"

for _p in (DATA_PROCESSED, OUT_FIG, OUT_TAB, OUT_MODEL, OUT_PRED, OUT_LOG):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "Class"
V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time"] + V_COLS + ["Amount"]

# 60 / 20 / 20 stratified split
TEST_FRAC = 0.20
VALID_FRAC = 0.25  # of the remaining 80 % -> 20 % of the full dataset

# Strategies compared in the imbalance experiment
STRATEGIES = ["none", "class_weight", "undersample", "oversample", "smote"]
STRATEGY_LABELS = {
    "none": "No resampling",
    "class_weight": "Class weighting",
    "undersample": "Random undersampling",
    "oversample": "Random oversampling",
    "smote": "SMOTE",
}

MODELS = ["logistic", "random_forest", "xgboost", "lightgbm"]
MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
}

# Resampling intensities (documented in the report).
UNDERSAMPLE_RATIO = 1.0     # majority:minority = 1:1
OVERSAMPLE_RATIO = 0.10     # minority becomes 10 % of majority
SMOTE_RATIO = 0.10
SMOTE_K = 5

# Cost scenarios: C_FP in USD per false alert, loss_factor scales Amount
BASE_CFP = 25.0
BASE_LOSS_FACTOR = 1.0
CFP_GRID = [5.0, 15.0, 25.0, 50.0, 100.0]
LOSS_FACTORS = [0.5, 1.0]
COST_SCENARIOS = [
    {"name": f"cfp{int(cfp)}_loss{str(lf).replace('.', 'p')}",
     "cfp": float(cfp), "loss_factor": float(lf)}
    for cfp in CFP_GRID for lf in LOSS_FACTORS
]
BASE_SCENARIO = "cfp25_loss1p0"

TOP_K = [10, 50, 100]
TOP_K_FRACS = [0.001, 0.01]

# Threshold grid for the cost curve
THRESHOLD_GRID = np.unique(np.concatenate([
    np.linspace(0.001, 0.05, 50),
    np.linspace(0.05, 0.95, 181),
    np.linspace(0.95, 0.999, 50),
])).round(4).tolist()
