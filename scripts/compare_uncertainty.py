"""Exploratory uncertainty benchmark; never changes the deployed detector.

Reads train/validation only. Uses saved evaluation split and outcome labels.
All uncertainty estimators use the same encoded training features; bootstraps
resample rows, not preprocessing. No hyperparameter search is performed.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from mapie.regression import ConformalizedQuantileRegressor
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from inaccuracy import diagnostics, percentile_score
from pipeline_config import DATA_DIR, DETECTOR_PATH, INACCURACY_ARTIFACT_DIR, PROJECT_ROOT
from shift_stress import stress_frames

BASELINE = 'oof_error_conformal_width+isolation_forest'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def combine(ranks, names, novelty=None):
    parts = [ranks[name] for name in names]
    if novelty is not None:
        parts.append(novelty)
    return np.mean(parts, axis=0)


def evaluate(errors, labels, scores, threshold):
    order = np.argsort(scores, kind='stable')
    keep = int(len(errors) * .9)
    flagged = scores >= threshold
    return {'auprc': average_precision_score(labels, scores),
            'auroc': roc_auc_score(labels, scores),
            'mae_at_90pct_coverage': errors[order[:keep]].mean(),
            'flag_rate': flagged.mean(),
            'flag_precision': labels[flagged].mean() if flagged.any() else np.nan,
            'flag_recall': (labels & flagged).sum() / labels.sum(),
            'flag_threshold': threshold}


def run(args):
    if args.members < 2:
        raise ValueError('At least two bootstrap members are required')
    if args.output_dir.resolve() == INACCURACY_ARTIFACT_DIR.resolve():
        raise ValueError('Use a separate comparison output directory')
    protected = [DETECTOR_PATH, PROJECT_ROOT / 'predictions.csv']
    before = {str(p): digest(p) for p in protected}
    bundle = joblib.load(DETECTOR_PATH)
    settings = json.loads((INACCURACY_ARTIFACT_DIR / 'report.json').read_text())
    train = pd.read_csv(DATA_DIR / 'train.csv')
    val = pd.read_csv(DATA_DIR / 'val.csv')
    saved = pd.read_csv(INACCURACY_ARTIFACT_DIR / 'validation_detection.csv')
    np.testing.assert_array_equal(val.id, saved.id)
    calibration = saved.split.eq('calibration').to_numpy()
    evaluation = saved.split.eq('evaluation').to_numpy()
    preprocess = bundle['regressor'].named_steps['preprocess']
    template = bundle['regressor'].named_steps['model']
    X = preprocess.transform(train[bundle['features']])
    V = preprocess.transform(val[bundle['features']])
    y = train[bundle.get('target', 'y')].to_numpy()
    errors = np.abs(val.y.to_numpy() - bundle['regressor'].predict(val[bundle['features']]))
    np.testing.assert_allclose(errors, saved.absolute_error, atol=1e-10)
    labels = errors > bundle['inaccurate_error_threshold']
    np.testing.assert_array_equal(labels, saved.is_inaccurate.astype(bool))
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    ensemble = []
    for member in range(args.members):
        print(f'Bootstrap model {member + 1}/{args.members}', flush=True)
        indices = rng.integers(0, len(X), len(X))
        model = clone(template).set_params(random_state=args.seed + member)
        ensemble.append(model.fit(X[indices], y[indices]))
    ensemble_seconds = time.perf_counter() - start
    start = time.perf_counter()
    confidence = bundle['mapie_confidence_level']
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2, .5]
    quantile_models = []
    for q in quantiles:
        print(f'Quantile model {q:.3f}', flush=True)
        model = clone(template).set_params(loss='quantile', quantile=q, random_state=args.seed)
        quantile_models.append(model.fit(X, y))
    cqr = ConformalizedQuantileRegressor(quantile_models, confidence_level=confidence, prefit=True)
    cqr.conformalize(V[calibration], val.y.to_numpy()[calibration])
    quantile_seconds = time.perf_counter() - start

    def signals(frame):
        encoded = preprocess.transform(frame[bundle['features']])
        d = diagnostics(bundle, frame)
        lower, upper = [m.predict(encoded) for m in quantile_models[:2]]
        _, intervals = cqr.predict_interval(encoded)
        return {
            'oof_error_conformal_width': d.interval_width.to_numpy(),
            'bootstrap_ensemble_std': np.std([m.predict(encoded) for m in ensemble], axis=0, ddof=1),
            # Crossing is recorded separately; clamp only the raw width signal.
            'quantile_width': np.maximum(upper - lower, 0),
            'conformal_quantile_width': np.maximum(intervals[:, 1, 0] - intervals[:, 0, 0], 0),
            'oof_error_scale': bundle['error_model'].predict(encoded),
        }, d.novelty_percentile.to_numpy()

    reference_raw, _ = signals(train)
    references = {name: np.sort(values) for name, values in reference_raw.items()}
    raw, novelty = signals(val)
    ranks = {name: percentile_score(references[name], values) for name, values in raw.items()}
    # These three uncertainty families are distinct; conformalized OOF width and
    # raw OOF scale are not counted as separate independent components.
    families = ['oof_error_conformal_width', 'bootstrap_ensemble_std', 'quantile_width']
    specs = []
    for size in range(1, 4):
        for names in combinations(families, size):
            for with_novelty in (True, False):
                specs.append((names, with_novelty))
    for name in ('oof_error_scale', 'conformal_quantile_width'):
        specs.extend([((name,), True), ((name,), False)])
    scores, thresholds, rows = {}, {}, []
    for names, with_novelty in specs:
        name = '+'.join(names) + ('+isolation_forest' if with_novelty else '')
        score = combine(ranks, names, novelty if with_novelty else None)
        threshold = float(np.quantile(score[calibration], 1 - bundle['flag_rejection_rate']))
        if name == BASELINE:
            np.testing.assert_allclose(score, saved.inaccuracy_score, atol=1e-12)
            np.testing.assert_allclose(threshold, bundle['flag_threshold'], atol=1e-12)
        scores[name], thresholds[name] = score, threshold
        rows.append({'detector': name, 'uses_novelty': with_novelty,
                     'signal_count': len(names) + int(with_novelty),
                     **evaluate(errors[evaluation], labels[evaluation], score[evaluation], threshold)})
    table = pd.DataFrame(rows).sort_values(['auprc', 'mae_at_90pct_coverage'], ascending=[False, True])
    best = table.iloc[0].detector
    best_two = table.query('signal_count >= 2').iloc[0].detector
    best_novelty = table.query('uses_novelty').iloc[0].detector
    # Paired bootstrap on evaluation rows. Exploratory interval ignores selection
    # across candidates and dependence from the task's full-validation cutoff.
    boot = np.random.default_rng(args.seed + 1000)
    comparison_names = list(dict.fromkeys([best, best_two, best_novelty]))
    delta = {name: {'auprc': [], 'auroc': [], 'mae_at_90pct_coverage': []}
             for name in comparison_names}
    e, lab = errors[evaluation], labels[evaluation]
    for _ in range(args.bootstrap):
        idx = boot.integers(0, len(e), len(e))
        if len(np.unique(lab[idx])) < 2:
            continue
        b = evaluate(e[idx], lab[idx], scores[BASELINE][evaluation][idx], thresholds[BASELINE])
        for name in comparison_names:
            a = evaluate(e[idx], lab[idx], scores[name][evaluation][idx], thresholds[name])
            for metric in delta[name]:
                delta[name][metric].append(a[metric] - b[metric])
    intervals = {name: {m: np.quantile(values, [.025, .975]).tolist()
                        for m, values in metrics.items()} for name, metrics in delta.items()}
    # Unlabeled feature probes characterize sensitivity only; never reuse y after mutation.
    stress_rows = []
    for scenario, frame in stress_frames(train, val).items():
        tail_raw, tail_novelty = signals(frame)
        tail_ranks = {name: percentile_score(references[name], values)
                      for name, values in tail_raw.items()}
        for names, with_novelty in specs:
            name = '+'.join(names) + ('+isolation_forest' if with_novelty else '')
            s = combine(tail_ranks, names, tail_novelty if with_novelty else None)
            stress_rows.append({'scenario': scenario, 'detector': name,
                                'mean_score': s.mean(), 'flag_rate': (s >= thresholds[name]).mean(),
                                **{f'mean_raw_{k}': v.mean() for k, v in tail_raw.items()}})
    lo, hi = [m.predict(V) for m in quantile_models[:2]]
    _, ci = cqr.predict_interval(V[evaluation])
    metadata = {
        'baseline_name': BASELINE, 'primary_metric': 'evaluation AUPRC (higher is better)',
        'best_exploratory_detector': best,
        'best_two_signal_detector': best_two,
        'best_with_novelty_detector': best_novelty,
        'seed': args.seed, 'ensemble_members': args.members,
        'fit_seconds': {'ensemble': ensemble_seconds, 'quantiles_and_conformalization': quantile_seconds},
        'error_cutoff': bundle['inaccurate_error_threshold'],
        'calibration_rows': int(calibration.sum()), 'evaluation_rows': int(evaluation.sum()),
        'evaluation_inaccurate_rows': int(labels[evaluation].sum()),
        'paired_bootstrap_repetitions': args.bootstrap,
        'candidate_minus_current_95pct_bootstrap_intervals': intervals,
        'validation_quantile_crossing_rate': float((lo > hi).mean()),
        'cqr_evaluation_coverage': float(((val.y.to_numpy()[evaluation] >= ci[:, 0, 0]) &
                                        (val.y.to_numpy()[evaluation] <= ci[:, 1, 0])).mean()),
        'caveats': ['Exploratory comparison on previously inspected validation; not a fresh final test.',
                    'Full-validation errors define the task outcome cutoff; regressor selection also reused validation.',
                    'Bootstrap intervals do not account for candidate selection, model fitting, or cutoff uncertainty.',
                    'Fixed configurations, one seed, no tuning; no test inputs read.',
                    'Tail probes have no known targets: no shifted error/coverage claims.',
                    'CQR intervals describe its own quantile predictor, not coverage for the frozen point regressor.',
                    'Raw OOF error scale and normalized conformal width may have identical rankings.',
                    'Equal weight per component; adding components changes novelty weight.'],
        'protected_file_sha256': before,
    }
    assert before == {str(p): digest(p) for p in protected}, 'Protected files changed'
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / 'metrics.csv', index=False)
    curves = []
    for name, score in scores.items():
        order = np.argsort(score[evaluation], kind='stable')
        for discard in range(0, 100, 5):
            keep = max(1, int(len(e) * (1 - discard / 100)))
            retained = order[:keep]
            curves.append({'detector': name, 'coverage': keep / len(e),
                           'discard_percent': discard, 'mae': e[retained].mean(),
                           'inaccurate_rate': lab[retained].mean()})
    pd.DataFrame(curves).to_csv(args.output_dir / 'risk_coverage.csv', index=False)
    pd.DataFrame(stress_rows).to_csv(args.output_dir / 'tail_stress.csv', index=False)
    pd.DataFrame({'id': val.id, 'split': saved.split, 'absolute_error': errors,
                  'is_inaccurate': labels.astype(int), **scores}).to_csv(args.output_dir / 'validation_scores.csv', index=False)
    joblib.dump({'ensemble': ensemble, 'quantile_models': quantile_models, 'cqr': cqr,
                 'references': references, 'thresholds': thresholds,
                 'specs': specs, 'metadata': metadata}, args.output_dir / 'comparison_models.joblib')
    (args.output_dir / 'summary.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(table.to_string(index=False))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PROJECT_ROOT / 'artifacts/uncertainty_comparison')
    parser.add_argument('--members', type=int, default=8)
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeat-seeds', nargs='+', type=int,
                        help='Repeat comparison-model fits; production model and evaluation split stay fixed')
    arguments = parser.parse_args()
    with threadpool_limits(limits=2):
        if arguments.repeat_seeds:
            tables = []
            for index, seed in enumerate(arguments.repeat_seeds):
                directory = arguments.output_dir if index == 0 else arguments.output_dir / f'seed{seed}'
                repeated = argparse.Namespace(**vars(arguments))
                repeated.seed, repeated.output_dir = seed, directory
                run(repeated)
                table = pd.read_csv(directory / 'metrics.csv')
                table['seed'] = seed
                tables.append(table)
            pd.concat(tables, ignore_index=True).to_csv(
                arguments.output_dir / 'seed_sensitivity.csv', index=False)
        else:
            run(arguments)
