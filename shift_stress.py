"""Deterministic, label-free shift probes; never fit or recalibrate the bundle.

Run: python shift_stress.py
Synthetic rows have no known outcomes: these summaries do not estimate coverage.
"""
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from inaccuracy import diagnostics
from pipeline_config import DATA_DIR, DETECTOR_PATH


def stress_frames(train, validation):
    """Paired x4 probes plus an exact-rate, combined 1,000-row shift fixture."""
    base = validation.drop(columns='y', errors='ignore').iloc[:256].copy()
    center, scale = train.x4.mean(), train.x4.std()
    frames = {}
    for z in (0, -20.2, 20.2, -40.4, 40.4, -100, 100):
        frame = base.copy()
        frame['x4'] = center + z * scale
        frames[f'x4_z={z}'] = frame

    combined = validation.drop(columns='y', errors='ignore').iloc[:1000].copy()
    if len(combined) != 1000:
        raise ValueError('Combined stress fixture requires 1,000 validation rows')
    for column, ratio in (('x4', 20.2), ('x1', 1.39)):
        values = combined[column]
        combined[column] = (train[column].mean() +
                            (values - values.mean()) / values.std() *
                            train[column].std() * ratio)
    # Exact missing/novel rates, rather than adding them to existing missingness.
    combined['x3'] = combined.x3.fillna(train.x3.median())
    rng = np.random.default_rng(42)
    combined.loc[combined.index[rng.choice(1000, 50, replace=False)], 'x3'] = np.nan
    known = set(train.cat_a.dropna())
    combined['cat_a'] = combined.cat_a.where(combined.cat_a.isin(known),
                                            train.cat_a.mode().iloc[0])
    combined.loc[combined.index[rng.choice(1000, 40, replace=False)],
                 'cat_a'] = '__stress_unseen__'
    frames['combined_shift'] = combined
    return frames


def summarize(bundle, frame):
    d = diagnostics(bundle, frame)
    encoded = bundle['novelty_preprocessor'].transform(frame[bundle['features']])
    raw_novelty = -bundle['novelty_model'].score_samples(encoded)
    return {
        'rows': len(frame),
        'mean_interval_width': float(d.interval_width.mean()),
        'mean_uncertainty_percentile': float(d.uncertainty_percentile.mean()),
        'mean_raw_novelty': float(raw_novelty.mean()),
        'mean_novelty_percentile': float(d.novelty_percentile.mean()),
        'mean_score': float(d.inaccuracy_score.mean()),
        'flag_rate': float((d.inaccuracy_score >= bundle['flag_threshold']).mean()),
    }


def collect_stress_results(train, validation, test, bundle):
    """Shared analysis for the CLI and executed report; does not mutate artifacts."""
    with threadpool_limits(limits=2):
        frames = stress_frames(train, validation)
        results = {name: summarize(bundle, frame) for name, frame in frames.items()}
        # Characterize saturation without making it a required model property.
        saturation = {}
        columns = ['y_pred', 'interval_width', 'uncertainty_percentile',
                   'novelty_percentile', 'inaccuracy_score']
        for sign in (-1, 1):
            near = diagnostics(bundle, frames[f'x4_z={sign * 20.2}'])
            far = diagnostics(bundle, frames[f'x4_z={sign * 100}'])
            saturation[str(sign)] = (far[columns] - near[columns]).abs().max().to_dict()
        # Unlabeled real-test strata are descriptive, never used to set thresholds.
        z = ((test.x4 - train.x4.mean()) / train.x4.std()).abs()
        strata = {}
        for name, mask in {'abs_z<=3': z <= 3, '3<abs_z<=10': (z > 3) & (z <= 10),
                           '10<abs_z<=20': (z > 10) & (z <= 20),
                           'abs_z>20': z > 20}.items():
            if mask.any():
                strata[name] = summarize(bundle, test.loc[mask])
    return {'synthetic_scenarios': results,
            'max_abs_change_20_2_to_100_sd': saturation,
            'unlabeled_test_x4_strata': strata}


def main():
    bundle = joblib.load(DETECTOR_PATH)  # Trusted local artifacts only.
    train = pd.read_csv(DATA_DIR / 'train.csv')
    validation = pd.read_csv(DATA_DIR / 'val.csv')
    test = pd.read_csv(DATA_DIR / 'test_inputs.csv')
    print(json.dumps(collect_stress_results(train, validation, test, bundle), indent=2))


if __name__ == '__main__':
    main()
