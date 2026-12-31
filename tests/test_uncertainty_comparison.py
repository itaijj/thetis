"""Small checks for the isolated uncertainty-comparison helpers."""
import unittest

import numpy as np

from scripts.compare_uncertainty import combine, evaluate


class UncertaintyComparisonTests(unittest.TestCase):
    def test_equal_component_weights(self):
        ranks = {'a': np.array([0., 1.]), 'b': np.array([1., .5])}
        np.testing.assert_allclose(combine(ranks, ['a', 'b']), [.5, .75])
        np.testing.assert_allclose(combine(ranks, ['a', 'b'], np.array([.5, 0.])),
                                   [.5, .5])

    def test_flag_threshold_inclusive_and_metrics(self):
        errors = np.arange(10, dtype=float)
        labels = errors >= 8
        scores = errors / 10
        result = evaluate(errors, labels, scores, .8)
        self.assertEqual(result['auprc'], 1)
        self.assertEqual(result['auroc'], 1)
        self.assertEqual(result['flag_precision'], 1)
        self.assertEqual(result['flag_recall'], 1)
        self.assertAlmostEqual(result['flag_rate'], .2)
        self.assertEqual(result['mae_at_90pct_coverage'], 4)


if __name__ == '__main__':
    unittest.main()
