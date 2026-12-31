"""Predict y and reliability using trusted, locally saved model artifacts."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inaccuracy import predict_frame

from pipeline_config import DATA_DIR, DETECTOR_PATH, PREDICTION_COLUMNS


def predict_file(input_path, output_path, model_path=DETECTOR_PATH):
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.exists() and not input_path.is_absolute():
        input_path = DATA_DIR / input_path
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Output must not overwrite input")
    if not Path(model_path).exists():
        raise FileNotFoundError("Train first: python train_inaccuracy.py")
    bundle = joblib.load(model_path)  # Never load untrusted joblib files.
    frame = pd.read_csv(input_path)
    if frame.empty:
        raise ValueError("Input must contain at least one row")
    with threadpool_limits(limits=2):
        result = predict_frame(bundle, frame)
    assert list(result.columns) == PREDICTION_COLUMNS
    assert len(result) == len(frame)
    assert np.isfinite(result[["y_pred", "inaccuracy_score"]]).all().all()
    assert result.inaccuracy_score.between(0, 1).all()
    assert result.is_unreliable.isin([0, 1]).all()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DETECTOR_PATH)
    args = parser.parse_args()
    predictions = predict_file(args.input, args.output, args.model)
    print(f"Saved {len(predictions)} rows to {args.output}; flagged {predictions.is_unreliable.mean():.1%}")
