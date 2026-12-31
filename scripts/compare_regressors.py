"""Tune on train folds, select a regressor on validation, never load test inputs."""

import argparse
import json
from pathlib import Path
import sys

# Support direct execution from scripts/ as well as importing from the project.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline_config import (
    PROJECT_ROOT as ROOT, DATA_DIR, REGRESSION_ARTIFACT_DIR,
    TARGET_COLUMN, ID_COLUMN, TRAIN_FILENAME, VAL_FILENAME,
    DEFAULT_SEED, DEFAULT_TUNING_CV_FOLDS,
)

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_data(data_dir, target, id_column):
    # Deliberately read only the two labeled splits, never test_inputs.csv.
    train = pd.read_csv(data_dir / TRAIN_FILENAME)
    val = pd.read_csv(data_dir / VAL_FILENAME)
    for name, frame in (("train", train), ("val", val)):
        if target not in frame:
            raise ValueError(f"{name}.csv has no target column {target!r}")
        if frame.empty or not pd.api.types.is_numeric_dtype(frame[target]):
            raise ValueError(f"{name}.csv must have rows and a numeric target")
        if not np.isfinite(frame[target].to_numpy()).all():
            raise ValueError(f"{name}.csv target contains missing or infinite values")
    features = [c for c in train if c not in {target, id_column}]
    val_features = [c for c in val if c not in {target, id_column}]
    if not features or set(features) != set(val_features):
        raise ValueError("Train and validation must have the same nonempty feature set")
    if id_column in train and id_column in val:
        if train[id_column].isna().any() or val[id_column].isna().any():
            raise ValueError("IDs must not be missing")
        if not train[id_column].is_unique or not val[id_column].is_unique:
            raise ValueError("IDs must be unique within each split")
        if set(train[id_column]) & set(val[id_column]):
            raise ValueError("Train and validation IDs overlap")
    return train[features], train[target], val[features], val[target], val


def make_preprocessor(X, scale):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X if c not in numeric]
    numeric_steps = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("numeric", Pipeline(numeric_steps), numeric),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ],
        sparse_threshold=0,
    )


def model_specs(seed):
    return {
        "gradient_boosted_trees": (
            HistGradientBoostingRegressor(random_state=seed, early_stopping=False),
            {
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_iter": [150, 300],
                "model__max_leaf_nodes": [15, 31],
                "model__min_samples_leaf": [10, 30],
                "model__l2_regularization": [0.0, 1.0, 10.0],
            },
        ),
        "elastic_net": (
            ElasticNet(max_iter=20000, tol=1e-4, random_state=seed),
            {
                "model__alpha": np.logspace(-4, 1, 30).tolist(),
                "model__l1_ratio": [0.05, 0.2, 0.5, 0.8, 0.95, 1.0],
            },
        ),
        "random_forest": (
            RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=1),
            {
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": [0.6, 1.0],
            },
        ),
    }


def compare(args):
    X_train, y_train, X_val, y_val, val = load_data(
        args.data_dir, args.target, args.id_column
    )
    if not 2 <= args.folds <= len(X_train):
        raise ValueError("--folds must be between 2 and the number of training rows")
    if args.n_iter < 1:
        raise ValueError("--n-iter must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows, models, predictions, parameters = [], {}, {}, {}
    for name, (model, space) in model_specs(args.seed).items():
        print(f"Tuning {name}: {args.n_iter} candidates x {args.folds} folds", flush=True)
        pipeline = Pipeline([
            ("preprocess", make_preprocessor(X_train, scale=name == "elastic_net")),
            ("model", model),
        ])
        # The entire pipeline is cloned/fitted within each train-only fold.
        # refit=True then fits the winning configuration on ALL training rows.
        search = RandomizedSearchCV(
            pipeline, space, n_iter=args.n_iter, scoring="neg_root_mean_squared_error",
            cv=cv, refit=True, n_jobs=args.jobs, random_state=args.seed,
            error_score="raise", return_train_score=False,
        )
        search.fit(X_train, y_train)
        prediction = search.predict(X_val)
        best_index = search.best_index_
        rows.append({
            "model": name,
            "cv_rmse_mean": -search.best_score_,
            "cv_rmse_std": search.cv_results_["std_test_score"][best_index],
            "val_rmse": root_mean_squared_error(y_val, prediction),
            "val_mae": mean_absolute_error(y_val, prediction),
            "val_r2": r2_score(y_val, prediction),
        })
        models[name] = search.best_estimator_
        joblib.dump(search.best_estimator_, args.output_dir / f"{name}.joblib")
        predictions[name] = prediction
        parameters[name] = search.best_params_
        cv_results = pd.DataFrame(search.cv_results_)
        cv_results["params"] = cv_results["params"].map(json.dumps)
        cv_results.to_csv(args.output_dir / f"{name}_cv_results.csv", index=False)

    results = pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)
    winner = results.loc[0, "model"]
    results.to_csv(args.output_dir / "comparison.csv", index=False)
    joblib.dump(models[winner], args.output_dir / "best_model.joblib")
    output = pd.DataFrame({"actual": y_val.to_numpy(), **predictions})
    if args.id_column in val:
        output.insert(0, args.id_column, val[args.id_column].to_numpy())
    output.to_csv(args.output_dir / "validation_predictions.csv", index=False)
    metadata = {
        "best_model": winner,
        "selection_metric": "val_rmse (lower is better)",
        "tuning_metric": "mean train-only cross-validation RMSE",
        "best_parameters": parameters,
        "target": args.target,
        "features": X_train.columns.tolist(),
        "train_rows": len(X_train), "validation_rows": len(X_val),
        "folds": args.folds, "candidates_per_model": args.n_iter, "seed": args.seed,
        "saved_model_fit": "all train.csv rows only; validation excluded",
        "test_inputs_used": False,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(results))
    axes[0].bar(x - 0.2, results.cv_rmse_mean, 0.4,
                yerr=results.cv_rmse_std, capsize=3, label="Train CV (fold SD)")
    axes[0].bar(x + 0.2, results.val_rmse, 0.4, label="Validation")
    axes[0].set_xticks(x, results.model, rotation=15)
    axes[0].set_ylabel("RMSE (lower is better)")
    axes[0].legend()
    axes[1].scatter(y_val, predictions[winner], s=10, alpha=0.4)
    limits = [min(y_val.min(), predictions[winner].min()),
              max(y_val.max(), predictions[winner].max())]
    axes[1].plot(limits, limits, "k--", linewidth=1)
    axes[1].set(xlabel="Actual y", ylabel="Predicted y", title=f"Validation: {winner}")
    fig.tight_layout()
    fig.savefig(args.output_dir / "comparison.png", dpi=160)
    plt.close(fig)
    print(results.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\nSelected: {winner}\nArtifacts: {args.output_dir.resolve()}")
    print("Validation was used for selection, not an unbiased final evaluation. Test was not read.")
    return results


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=REGRESSION_ARTIFACT_DIR)
    parser.add_argument("--target", default=TARGET_COLUMN)
    parser.add_argument("--id-column", default=ID_COLUMN)
    parser.add_argument("--folds", type=int, default=DEFAULT_TUNING_CV_FOLDS)
    parser.add_argument("--n-iter", type=int, default=12, help="Candidates per model")
    parser.add_argument("--jobs", type=int, default=2, help="Parallel CV workers; -1 uses all CPUs")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


if __name__ == "__main__":
    compare(parse_args())
