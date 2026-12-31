"""Reusable report analysis; the notebook imports these helpers and inference code."""
import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from inaccuracy import diagnostics

from pipeline_config import (
    DATA_DIR, REGRESSION_ARTIFACT_DIR, INACCURACY_ARTIFACT_DIR, DETECTOR_PATH,
    TARGET_COLUMN, ID_COLUMN, TRAIN_FILENAME, VAL_FILENAME, TEST_FILENAME,
)


def load_report():
    train = pd.read_csv(DATA_DIR / TRAIN_FILENAME)
    val = pd.read_csv(DATA_DIR / VAL_FILENAME)
    test = pd.read_csv(DATA_DIR / TEST_FILENAME)
    bundle = joblib.load(DETECTOR_PATH)
    report = json.loads((INACCURACY_ARTIFACT_DIR / 'report.json').read_text())
    detection = pd.read_csv(INACCURACY_ARTIFACT_DIR / 'validation_detection.csv')
    return train, val, test, bundle, report, detection


def data_summary(train, val, test):
    return pd.DataFrame([{'split': name, 'rows': len(df), 'columns': len(df.columns),
                          'missing_cells': int(df.isna().sum().sum()),
                          'duplicate_ids': int(df[ID_COLUMN].duplicated().sum()),
                          'target_mean': df[TARGET_COLUMN].mean() if TARGET_COLUMN in df else np.nan,
                          'target_std': df[TARGET_COLUMN].std() if TARGET_COLUMN in df else np.nan}
                         for name, df in [('train', train), ('validation', val), ('test', test)]])


def shift_tables(train, test, features):
    numeric = train[features].select_dtypes(include='number').columns
    rows = []
    for col in numeric:
        a, b = train[col].dropna(), test[col].dropna()
        rows.append({'feature': col, 'train_mean': a.mean(), 'test_mean': b.mean(),
                     'standardized_mean_shift': (b.mean()-a.mean()) / max(a.std(), 1e-12),
                     'test_train_std_ratio': b.std()/max(a.std(), 1e-12),
                     'KS_statistic': ks_2samp(a, b).statistic,
                     'test_missing_rate': test[col].isna().mean()})
    categories = []
    for col in [c for c in features if c not in numeric]:
        a = train[col].fillna('<missing>').value_counts(normalize=True)
        b = test[col].fillna('<missing>').value_counts(normalize=True)
        keys = a.index.union(b.index)
        categories.append({'feature': col,
                           'total_variation_distance': 0.5 * abs(a.reindex(keys, fill_value=0)-b.reindex(keys, fill_value=0)).sum(),
                           'unseen_test_category_rate': (~test[col].isin(train[col].dropna())).mean(),
                           'train_proportions': a.round(3).to_dict(), 'test_proportions': b.round(3).to_dict()})
    return pd.DataFrame(rows).sort_values('KS_statistic', ascending=False), pd.DataFrame(categories)


def shift_plot(shifts):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].bar(shifts.feature, shifts.standardized_mean_shift)
    axes[0].set(ylabel='(test mean − train mean) / train SD', title='Numeric location shift')
    axes[1].bar(shifts.feature, shifts.KS_statistic)
    axes[1].set(ylabel='Two-sample KS statistic', title='Full-distribution differences')
    axes[2].bar(shifts.feature, shifts.test_train_std_ratio)
    axes[2].axhline(1, color='k', linestyle='--')
    axes[2].set(ylabel='Test SD / train SD (log scale)', yscale='log', title='Tail / scale differences')
    fig.tight_layout()
    return fig


def performance(train, val, bundle):
    results = pd.read_csv(REGRESSION_ARTIFACT_DIR / 'comparison.csv')
    dummy = DummyRegressor(strategy='mean').fit(train[bundle['features']], train[bundle.get('target', TARGET_COLUMN)])
    p = dummy.predict(val[bundle['features']])
    target = val[bundle.get('target', TARGET_COLUMN)]
    row = {'model': 'mean_prediction_baseline', 'val_rmse': root_mean_squared_error(target, p),
           'val_mae': mean_absolute_error(target, p), 'val_r2': r2_score(target, p)}
    return pd.concat([results[['model','val_rmse','val_mae','val_r2']], pd.DataFrame([row])], ignore_index=True)


def performance_plot(table):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.barh(table.model, table.val_rmse)
    ax.set(xlabel='Validation RMSE (lower is better)', title='Regression comparison')
    fig.tight_layout()
    return fig


def risk_plot():
    curves = pd.read_csv(INACCURACY_ARTIFACT_DIR / 'risk_coverage.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, group in curves.groupby('detector', sort=False):
        axes[0].plot(group.coverage, group.mae, marker='.', label=name)
        axes[1].plot(group.coverage, group.inaccurate_rate, marker='.', label=name)
    axes[0].set(xlabel='Coverage', ylabel='Retained MAE', title='Risk–coverage')
    axes[1].set(xlabel='Coverage', ylabel='Retained inaccurate fraction', title='Large-error risk')
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig, curves


def novelty_plot(train, test, bundle):
    a, b = diagnostics(bundle, train), diagnostics(bundle, test)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(a.inaccuracy_score, bins=25, density=True, alpha=.5, label='Train (in-sample reference)')
    ax.hist(b.inaccuracy_score, bins=25, density=True, alpha=.5, label='Unlabeled test')
    ax.axvline(bundle['flag_threshold'], color='k', linestyle='--', label='Flag threshold')
    ax.set(xlabel='Inaccuracy score (not an error probability)', ylabel='Density', title='Deployment score distribution')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig, b


def flag_examples(detection):
    examples = detection.query("split == 'evaluation' and is_unreliable == 1").nlargest(6, 'inaccuracy_score').copy()
    examples['reason'] = [
        f"Interval width {r.interval_width:.2f} (train percentile {r.uncertainty_percentile:.0%}); "
        f"input novelty percentile {r.novelty_percentile:.0%}"
        for r in examples.itertuples()]
    return examples[[ID_COLUMN,'y_pred','y_actual','absolute_error','is_inaccurate','inaccuracy_score','reason']]
