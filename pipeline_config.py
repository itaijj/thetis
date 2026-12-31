"""Shared task schema, default paths, and reproducible training settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REGRESSION_ARTIFACT_DIR = ARTIFACT_DIR / "regression"
INACCURACY_ARTIFACT_DIR = ARTIFACT_DIR / "inaccuracy"
DETECTOR_PATH = INACCURACY_ARTIFACT_DIR / "detector.joblib"

TARGET_COLUMN = "y"
ID_COLUMN = "id"
TRAIN_FILENAME = "train.csv"
VAL_FILENAME = "val.csv"
TEST_FILENAME = "test_inputs.csv"
PREDICTIONS_FILENAME = "predictions.csv"
# Public output schema; keep independent literal expectations in contract tests.
PREDICTION_COLUMNS = [ID_COLUMN, "y_pred", "inaccuracy_score", "is_unreliable"]

DEFAULT_SEED = 42
# Separate controls: hyperparameter selection versus residual-model training.
DEFAULT_TUNING_CV_FOLDS = 5
DEFAULT_OOF_CV_FOLDS = 5

# Task-defined outcome label: errors strictly above this FULL-validation quantile
# count as inaccurate. This does not set coverage or the detector review budget.
request_p_model_abs_errors = 0.9

# Independent modeling choice: nominal marginal prediction-interval coverage,
# subject to conformal assumptions; not the probability a row is inaccurate.
MAPIE_CONFIDENCE_LEVEL = 0.9

# Independent operational choice: target fraction flagged on calibration inputs.
# Flag threshold = score quantile (1 - rate); ties/shift can change the actual rate.
FLAG_REJECTION_RATE = 1 - MAPIE_CONFIDENCE_LEVEL

# Changes require retraining and regenerating predictions/reports. Inference
# retains the settings/thresholds stored in the bundle, not current config values.
