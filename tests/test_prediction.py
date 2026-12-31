"""Contract, shift-response and resource checks for a trusted local bundle."""
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from inaccuracy import diagnostics, predict_frame
from shift_stress import stress_frames
from predict import predict_file
from train_inaccuracy import calibrate_thresholds
from pipeline_config import DATA_DIR, VAL_FILENAME, TARGET_COLUMN, DETECTOR_PATH


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(DETECTOR_PATH)
        cls.frame = pd.read_csv(DATA_DIR / VAL_FILENAME).iloc[:8].drop(columns=TARGET_COLUMN)
        cls.limiter = threadpool_limits(limits=2)

    def assert_contract(self, result, source):
        # Literal schema intentionally independent of pipeline_config.
        self.assertEqual(list(result.columns),
                         ['id', 'y_pred', 'inaccuracy_score', 'is_unreliable'])
        self.assertEqual(len(result), len(source))
        np.testing.assert_array_equal(result.id.to_numpy(), source.id.to_numpy())
        self.assertTrue(np.isfinite(result[['y_pred', 'inaccuracy_score']]).all().all())
        self.assertTrue(result.inaccuracy_score.between(0, 1).all())
        self.assertTrue(pd.api.types.is_integer_dtype(result.is_unreliable.dtype))
        self.assertTrue(result.is_unreliable.isin([0, 1]).all())

    @classmethod
    def tearDownClass(cls):
        cls.limiter.restore_original_limits()

    def test_format_roundtrip_and_saved_predictions(self):
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            self.frame.to_csv(source, index=False)
            result = predict_file(source, output)
            restored = pd.read_csv(output)
            self.assert_contract(result, self.frame)
            self.assert_contract(restored, self.frame)
            np.testing.assert_allclose(result.y_pred, self.bundle['regressor'].predict(
                self.frame[self.bundle['features']]))

    def test_error_definition_and_rejection_budget_are_independent(self):
        errors = np.arange(101, dtype=float)
        scores = np.linspace(0, 1, 101)
        baseline_scores = 2 * scores
        original = calibrate_thresholds(
            errors, scores, baseline_scores, error_quantile=0.8, rejection_rate=0.2)
        changed_labels = calibrate_thresholds(
            errors, scores, baseline_scores, error_quantile=0.6, rejection_rate=0.2)
        self.assertNotEqual(original[0], changed_labels[0])
        self.assertEqual(original[1:], changed_labels[1:])
        changed_budget = calibrate_thresholds(
            errors, scores, baseline_scores, error_quantile=0.8, rejection_rate=0.4)
        self.assertEqual(original[0], changed_budget[0])
        self.assertLess(changed_budget[1], original[1])
        self.assertLess(changed_budget[2], original[2])
        for bad_rate in (0, 1, -0.1):
            with self.assertRaises(ValueError):
                calibrate_thresholds(errors, scores, baseline_scores,
                                     error_quantile=0.8, rejection_rate=bad_rate)

    def test_batch_independence_and_missing_feature(self):
        batch = predict_frame(self.bundle, self.frame)
        single = predict_frame(self.bundle, self.frame.iloc[[0]])
        np.testing.assert_allclose(batch.iloc[0, 1:].to_numpy(), single.iloc[0, 1:].to_numpy())
        with self.assertRaisesRegex(ValueError, 'Missing feature'):
            predict_frame(self.bundle, self.frame.drop(columns='x0'))

    def test_row_permutation_preserves_predictions_and_input_id_order(self):
        # Retain a non-default index to catch accidental pandas index alignment.
        source = self.frame.copy()
        source.index = np.arange(len(source)) * 3 + 100
        original = predict_frame(self.bundle, source)
        shuffled = source.sample(frac=1, random_state=42)
        permuted = predict_frame(self.bundle, shuffled)
        self.assert_contract(permuted, shuffled)
        pd.testing.assert_frame_equal(
            original.set_index('id').sort_index(),
            permuted.set_index('id').sort_index(), check_exact=True)

    def test_missing_x3_and_unseen_categories(self):
        # Missing values are supported; a missing feature column is not.
        for missing_x3, unseen in ((True, False), (False, True), (True, True)):
            with self.subTest(missing_x3=missing_x3, unseen=unseen):
                shifted = self.frame.copy()
                if missing_x3:
                    shifted['x3'] = np.nan
                if unseen:
                    for column in ('cat_a', 'cat_b'):
                        shifted[column] = '__never_seen_in_training__'
                result = predict_frame(self.bundle, shifted)
                self.assert_contract(result, shifted)
                pd.testing.assert_frame_equal(result, predict_frame(self.bundle, shifted))
                single = predict_frame(self.bundle, shifted.iloc[[0]])
                pd.testing.assert_frame_equal(result.iloc[[0]], single)
        with self.assertRaisesRegex(ValueError, 'Missing feature.*x3'):
            predict_frame(self.bundle, self.frame.drop(columns='x3'))

    def test_x4_tail_signals_and_combined_shift(self):
        train = pd.read_csv(DATA_DIR / 'train.csv')
        validation = pd.read_csv(DATA_DIR / VAL_FILENAME)
        frames = stress_frames(train, validation)
        center = diagnostics(self.bundle, frames['x4_z=0'])
        for name, frame in frames.items():
            with self.subTest(scenario=name):
                before = frame.copy(deep=True)
                d = diagnostics(self.bundle, frame)
                result = predict_frame(self.bundle, frame)
                self.assert_contract(result, frame)
                self.assertTrue(np.isfinite(d.to_numpy()).all())
                self.assertTrue((d.interval_width > 0).all())
                self.assertTrue((d.interval_lower <= d.y_pred).all())
                self.assertTrue((d.y_pred <= d.interval_upper).all())
                for column in ('uncertainty_percentile', 'novelty_percentile'):
                    self.assertTrue(d[column].between(0, 1).all())
                np.testing.assert_allclose(
                    d.inaccuracy_score,
                    (d.uncertainty_percentile + d.novelty_percentile) / 2)
                np.testing.assert_array_equal(
                    result.is_unreliable,
                    (d.inaccuracy_score >= self.bundle['flag_threshold']).astype(int))
                # Repeatability, permutation/batch independence under extreme shift.
                reversed_result = predict_frame(self.bundle, frame.iloc[::-1])
                pd.testing.assert_frame_equal(
                    result, reversed_result.iloc[::-1].reset_index(drop=True))
                pd.testing.assert_frame_equal(
                    result.iloc[[0]], predict_frame(self.bundle, frame.iloc[[0]]))
                pd.testing.assert_frame_equal(frame, before)
                if name not in ('x4_z=0', 'combined_shift'):
                    # Aggregate responsiveness, NOT per-row monotonicity or coverage.
                    self.assertGreater(d.interval_width.mean(), center.interval_width.mean())
                    self.assertGreater(d.novelty_percentile.mean(),
                                       center.novelty_percentile.mean())
                    self.assertGreater(d.inaccuracy_score.mean(), center.inaccuracy_score.mean())
        combined = frames['combined_shift']
        for column, ratio in (('x4', 20.2), ('x1', 1.39)):
            self.assertAlmostEqual(combined[column].std() / train[column].std(), ratio)
        self.assertEqual(int(combined.x3.isna().sum()), 50)
        self.assertEqual(int((~combined.cat_a.isin(train.cat_a.dropna())).sum()), 40)

    @unittest.skipUnless(sys.platform.startswith('linux') or sys.platform == 'darwin',
                         'Peak RSS measurement requires Linux/macOS resource support')
    def test_3000_row_prediction_latency_and_memory_budget(self):
        # Fresh process: peak RSS includes imports, bundle, native arrays and output.
        # Timed region includes bundle loading, CSV I/O and inference, not imports.
        script = '''
import json
import resource
import sys
import time
from predict import predict_file
start = time.perf_counter()
result = predict_file(sys.argv[1], sys.argv[2])
elapsed = time.perf_counter() - start
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({'seconds': elapsed,
                  'peak_mib': rss / (1024 ** 2 if sys.platform == 'darwin' else 1024)}))
'''
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            source = pd.read_csv(DATA_DIR / 'test_inputs.csv')
            self.assertEqual(len(source), 3000)
            input_path = Path(directory) / 'input.csv'
            output_path = Path(directory) / 'output.csv'
            source.to_csv(input_path, index=False)
            completed = subprocess.run(
                [sys.executable, '-c', script, str(input_path), str(output_path)],
                cwd=root, capture_output=True, text=True, timeout=60, check=True)
            metrics = json.loads(completed.stdout.strip().splitlines()[-1])
            self.assert_contract(pd.read_csv(output_path), source)
        self.assertLess(metrics['seconds'], 30, metrics)
        self.assertLess(metrics['peak_mib'], 512, metrics)


if __name__ == '__main__':
    unittest.main()
