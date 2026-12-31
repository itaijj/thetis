"""Persist regressors, fit a two-signal reliability detector, and evaluate it.

Only train.csv and val.csv are read. test_inputs.csv is deliberately not accessed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from mapie.regression import SplitConformalRegressor
from mapie.conformity_scores import ResidualNormalisedScore
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from inaccuracy import predict_frame, score_samples, diagnostics
from pipeline_config import (
    request_p_model_abs_errors, MAPIE_CONFIDENCE_LEVEL, FLAG_REJECTION_RATE,
    DATA_DIR, REGRESSION_ARTIFACT_DIR,
    INACCURACY_ARTIFACT_DIR, ID_COLUMN, TRAIN_FILENAME,
    DEFAULT_SEED, DEFAULT_OOF_CV_FOLDS,
)
from scripts.compare_regressors import load_data, make_preprocessor, model_specs


def preserve_models(model_dir, metadata, X, y, X_val):
    """Recover unsaved models deterministically, verifying previous predictions."""
    saved_predictions = pd.read_csv(model_dir / "validation_predictions.csv")
    winner = joblib.load(model_dir / "best_model.joblib")
    for name, (estimator, _) in model_specs(metadata["seed"]).items():
        path = model_dir / f"{name}.joblib"
        if path.exists():
            model = joblib.load(path)
        elif name == metadata["best_model"]:
            model = winner
        else:
            print(f"Restoring {name} using recorded parameters", flush=True)
            model = Pipeline([
                ("preprocess", make_preprocessor(X, scale=name == "elastic_net")),
                ("model", estimator),
            ]).set_params(**metadata["best_parameters"][name]).fit(X, y)
        np.testing.assert_allclose(model.predict(X_val), saved_predictions[name], rtol=1e-9, atol=1e-9)
        if not path.exists():
            joblib.dump(model, path)
    return joblib.load(model_dir / "gradient_boosted_trees.joblib")


def risk_curve(errors, scores, name):
    # Discard highest scores first. Coverage is the exact retained fraction.
    order = np.argsort(scores, kind="stable")
    rows = []
    for discard in range(0, 100, 5):
        keep = max(1, int(len(errors) * (1 - discard / 100)))
        retained = errors[order[:keep]]
        rows.append({"detector": name, "discard_percent": discard,
                     "coverage": keep / len(errors), "mae": retained.mean(),
                     "rmse": np.sqrt(np.mean(retained ** 2)),
                     "inaccurate_rate": None})
    return rows


def calibrate_thresholds(errors, scores, baseline_scores, *, error_quantile, rejection_rate):
    """Separate the outcome cutoff from the operational score thresholds.

    Errors are full-validation errors; score arrays must contain calibration rows
    only. Interval confidence is deliberately not an input to this function.
    """
    for name, value in (("error_quantile", error_quantile), ("rejection_rate", rejection_rate)):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be strictly between 0 and 1")
    return (
        float(np.quantile(errors, error_quantile)),
        float(np.quantile(scores, 1 - rejection_rate)),
        float(np.quantile(baseline_scores, 1 - rejection_rate)),
    )


def train(args):
    for name, value in (("request_p_model_abs_errors", request_p_model_abs_errors),
                        ("MAPIE_CONFIDENCE_LEVEL", MAPIE_CONFIDENCE_LEVEL),
                        ("FLAG_REJECTION_RATE", FLAG_REJECTION_RATE)):
        if not 0 < value < 1:
            raise ValueError(f"{name} must be strictly between 0 and 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((args.model_dir / "summary.json").read_text())
    X, y, X_val, y_val, val = load_data(args.data_dir, metadata["target"], ID_COLUMN)
    if X.columns.tolist() != metadata["features"]:
        raise ValueError("Training features differ from the previous run")
    regressor = preserve_models(args.model_dir, metadata, X, y, X_val)

    # Each residual comes from a model/preprocessor that did not see that row.
    oof = np.empty(len(X))
    for fold, (fit_idx, held_idx) in enumerate(KFold(args.folds, shuffle=True, random_state=args.seed).split(X)):
        print(f"OOF residual fold {fold + 1}/{args.folds}", flush=True)
        estimator = clone(regressor).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        oof[held_idx] = estimator.predict(X.iloc[held_idx])
    residual = np.abs(y.to_numpy() - oof)
    encoded = regressor.named_steps["preprocess"].transform(X)
    error_model = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=10, random_state=args.seed, early_stopping=False),
        func=np.log, inverse_func=np.exp,
    ).fit(encoded, np.maximum(residual, 1e-6))
    calibration, evaluation = train_test_split(np.arange(len(val)), test_size=0.5, random_state=args.seed)
    mapie = SplitConformalRegressor(
        estimator=regressor.named_steps["model"], confidence_level=MAPIE_CONFIDENCE_LEVEL, prefit=True,
        conformity_score=ResidualNormalisedScore(residual_estimator=error_model, prefit=True),
    )
    mapie.conformalize(regressor.named_steps["preprocess"].transform(X_val.iloc[calibration]),
                      y_val.iloc[calibration])
    _, train_intervals = mapie.predict_interval(encoded)
    novelty_preprocessor = make_preprocessor(X, scale=True)
    transformed = novelty_preprocessor.fit_transform(X)
    novelty_model = IsolationForest(n_estimators=200, random_state=args.seed, n_jobs=2).fit(transformed)
    bundle = {
        "regressor": regressor, "error_model": error_model, "mapie": mapie,
        "novelty_preprocessor": novelty_preprocessor, "novelty_model": novelty_model,
        "width_reference": np.sort(train_intervals[:, 1, 0] - train_intervals[:, 0, 0]),
        "novelty_reference": np.sort(-novelty_model.score_samples(transformed)),
        "training_center": transformed.mean(axis=0),
        "features": X.columns.tolist(), "id_column": ID_COLUMN, "target": metadata["target"],
        "request_p_model_abs_errors": request_p_model_abs_errors,
        "mapie_confidence_level": MAPIE_CONFIDENCE_LEVEL,
        "flag_rejection_rate": FLAG_REJECTION_RATE,
    }
    prediction, scores, baseline = score_samples(bundle, X_val)
    errors = np.abs(y_val.to_numpy() - prediction)
    # Full-validation errors define labels; only calibration scores set flags.
    error_threshold, flag_threshold, baseline_threshold = calibrate_thresholds(
        errors, scores[calibration], baseline[calibration],
        error_quantile=request_p_model_abs_errors, rejection_rate=FLAG_REJECTION_RATE,
    )
    inaccurate = errors > error_threshold
    bundle["flag_threshold"] = flag_threshold
    bundle["inaccurate_error_threshold"] = error_threshold
    eval_labels = inaccurate[evaluation]
    metrics, curves = [], []
    for name, signal, threshold in [
        ("combined", scores, bundle["flag_threshold"]),
        ("naive_distance_from_training_center", baseline, baseline_threshold),
    ]:
        ev_scores = signal[evaluation]
        flagged = ev_scores >= threshold
        metrics.append({
            "detector": name,
            "auroc": float(roc_auc_score(eval_labels, ev_scores)) if len(np.unique(eval_labels)) == 2 else None,
            "auprc": float(average_precision_score(eval_labels, ev_scores)) if eval_labels.any() else None,
            "flag_rate": float(flagged.mean()),
            "flag_precision": float(eval_labels[flagged].mean()) if flagged.any() else None,
            "flag_recall": float((flagged & eval_labels).sum() / eval_labels.sum()) if eval_labels.any() else None,
        })
        these_curves = risk_curve(errors[evaluation], ev_scores, name)
        order = np.argsort(ev_scores, kind="stable")
        for row in these_curves:
            keep = round(row["coverage"] * len(evaluation))
            row["inaccurate_rate"] = float(eval_labels[order[:keep]].mean())
        curves.extend(these_curves)
    joblib.dump(bundle, args.output_dir / "detector.joblib")
    pd.DataFrame({ID_COLUMN: pd.read_csv(args.data_dir / TRAIN_FILENAME)[ID_COLUMN],
                  "oof_prediction": oof, "absolute_error": residual}).to_csv(
                      args.output_dir / "training_oof_residuals.csv", index=False)
    output = predict_frame(bundle, val)
    output["y_actual"] = y_val.to_numpy()
    output["absolute_error"] = errors
    output["is_inaccurate"] = inaccurate.astype(int)
    output["split"] = "calibration"
    output.loc[evaluation, "split"] = "evaluation"
    details = diagnostics(bundle, val)
    for column in ["naive_score", "interval_lower", "interval_upper", "interval_width",
                   "uncertainty_percentile", "novelty_percentile"]:
        output[column] = details[column].to_numpy()
    output.to_csv(args.output_dir / "validation_detection.csv", index=False)
    pd.DataFrame(metrics).to_csv(args.output_dir / "evaluation_metrics.csv", index=False)
    curve_frame = pd.DataFrame(curves)
    curve_frame.to_csv(args.output_dir / "risk_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, group in curve_frame.groupby("detector", sort=False):
        ax.plot(group.coverage, group.mae, marker=".", label=name)
    ax.set(xlabel="Coverage (fraction retained)", ylabel="MAE on retained evaluation rows",
           title="Risk–coverage: discard highest inaccuracy scores first")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "risk_coverage.png", dpi=160)
    plt.close(fig)
    report = {
        "request_p_model_abs_errors": request_p_model_abs_errors,
        "mapie_confidence_level": MAPIE_CONFIDENCE_LEVEL,
        "flag_rejection_rate": FLAG_REJECTION_RATE,
        "signals": [f"MAPIE locally adaptive {MAPIE_CONFIDENCE_LEVEL:.0%} prediction interval width, using OOF residual model", "Isolation Forest novelty"],
        "combination": "Equal-weight mean of fixed training-reference percentiles; not a calibrated probability",
        "inaccurate_definition": f"absolute_error > full-validation quantile {request_p_model_abs_errors:g}",
        "absolute_error_threshold": error_threshold,
        "flag_threshold": bundle["flag_threshold"],
        "flag_threshold_choice": f"Flag scores at or above quantile {1 - FLAG_REJECTION_RATE:g} on the calibration half of validation, targeting a {FLAG_REJECTION_RATE:.0%} review rate (ties may differ).",
        "detector_fit_rows": len(X), "calibration_rows": len(calibration),
        "evaluation_rows": len(evaluation), "evaluation_inaccurate_rate": float(eval_labels.mean()),
        "seed": args.seed, "oof_folds": args.folds,
        "regressor_sha256": hashlib.sha256((args.model_dir / "gradient_boosted_trees.joblib").read_bytes()).hexdigest(),
        "evaluation_caveat": "Evaluation rows were not used to fit/calibrate the detector or set its flag threshold. "
            "However, validation previously selected the regressor and its full errors define the required "
            f"quantile-{request_p_model_abs_errors:g} outcome cutoff; this is not a fully independent final test.",
        "test_inputs_used": False, "metrics": metrics,
    }
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--model-dir", type=Path, default=REGRESSION_ARTIFACT_DIR)
    parser.add_argument("--output-dir", type=Path, default=INACCURACY_ARTIFACT_DIR)
    parser.add_argument("--folds", type=int, default=DEFAULT_OOF_CV_FOLDS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    arguments = parser.parse_args()
    with threadpool_limits(limits=2):
        train(arguments)
