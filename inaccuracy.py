"""Shared label-free inference; all score references are fixed at training time."""
import numpy as np
import pandas as pd
from pipeline_config import ID_COLUMN, PREDICTION_COLUMNS


def percentile_score(reference, values):
    return np.searchsorted(reference, values, side="right") / len(reference)


def diagnostics(bundle, frame):
    missing = set(bundle["features"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    X = frame[bundle["features"]]
    encoded = bundle["regressor"].named_steps["preprocess"].transform(X)
    prediction, intervals = bundle["mapie"].predict_interval(encoded)
    width = intervals[:, 1, 0] - intervals[:, 0, 0]
    transformed = bundle["novelty_preprocessor"].transform(X)
    novelty = -bundle["novelty_model"].score_samples(transformed)
    uncertainty_rank = percentile_score(bundle["width_reference"], width)
    novelty_rank = percentile_score(bundle["novelty_reference"], novelty)
    score = 0.5 * uncertainty_rank + 0.5 * novelty_rank
    distance = np.sqrt(np.mean((transformed - bundle["training_center"]) ** 2, axis=1))
    return pd.DataFrame({"y_pred": prediction, "inaccuracy_score": score,
                         "interval_lower": intervals[:, 0, 0], "interval_upper": intervals[:, 1, 0],
                         "interval_width": width, "uncertainty_percentile": uncertainty_rank,
                         "novelty_percentile": novelty_rank, "naive_score": distance})


def score_samples(bundle, frame):
    d = diagnostics(bundle, frame)
    return d.y_pred.to_numpy(), d.inaccuracy_score.to_numpy(), d.naive_score.to_numpy()


def predict_frame(bundle, frame):
    if bundle["id_column"] not in frame:
        raise ValueError(f"Input must contain {bundle['id_column']!r}")
    prediction, score, _ = score_samples(bundle, frame)
    return pd.DataFrame({ID_COLUMN: frame[bundle["id_column"]].to_numpy(), "y_pred": prediction,
                         "inaccuracy_score": score,
                         "is_unreliable": (score >= bundle["flag_threshold"]).astype(int)},
                        columns=PREDICTION_COLUMNS)
