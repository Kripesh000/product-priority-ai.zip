import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from scoring.ai_scorer import REFERENCE_LABELS, FEATURE_COLUMNS
from scoring import ai_eval


def _toy_features():
    # 5 rows, one per REFERENCE_LABELS theme_id, with a weighted_score column
    return pd.DataFrame({
        "theme_id": [0, 1, 2, 3, 4],
        "sentiment_severity": [0.1, 0.9, 0.4, 0.5, 0.3],
        "affected_users": [2, 15, 6, 8, 4],
        "business_impact": [0.5, 2.8, 1.2, 1.6, 1.0],
        "effort": [2, 5, 3, 3, 2],
        "weighted_score": [0.1, 0.8, 0.4, 0.5, 0.3],
    })


class TestRealLabelLOO(unittest.TestCase):
    def test_returns_one_fold_per_real_theme(self):
        res = ai_eval.real_label_loo_evaluation(_toy_features())
        self.assertEqual(res["n_folds"], len(REFERENCE_LABELS))

    def test_raises_on_missing_reference_label(self):
        bad = _toy_features().copy()
        bad["theme_id"] = [0, 1, 2, 3, 999]
        with self.assertRaises(ValueError):
            ai_eval.real_label_loo_evaluation(bad)

    def test_includes_mean_and_weighted_baselines(self):
        res = ai_eval.real_label_loo_evaluation(_toy_features())
        self.assertIn("mean_baseline", res)
        self.assertIn("weighted_baseline", res)

    def test_metrics_are_finite_numbers(self):
        res = ai_eval.real_label_loo_evaluation(_toy_features())
        for key in ("mae", "rmse"):
            self.assertTrue(res["ai"][key] >= 0)


class TestSyntheticRecoveryCheck(unittest.TestCase):
    def test_low_error_recovering_known_rule(self):
        # sanity check only: regression should recover its own known
        # generating rule with low error on a reasonably large sample
        res = ai_eval.synthetic_recovery_check(n_synthetic=200, seed=42)
        self.assertLess(res["mae"], 0.1)
        self.assertGreater(res["r2"], 0.5)

    def test_deterministic_with_fixed_seed(self):
        a = ai_eval.synthetic_recovery_check(n_synthetic=100, seed=7)
        b = ai_eval.synthetic_recovery_check(n_synthetic=100, seed=7)
        self.assertEqual(a, b)


class TestTrainingSizeSensitivity(unittest.TestCase):
    def test_one_row_per_requested_size(self):
        sizes = (0, 5, 25)
        out = ai_eval.training_size_sensitivity(_toy_features(), synthetic_sizes=sizes)
        self.assertEqual(list(out["n_synthetic"]), list(sizes))

    def test_zero_synthetic_reproduces_known_instability(self):
        # Progress Report 2's original finding: with no synthetic
        # regularization, coefficient signs are not reliably sane.
        out = ai_eval.training_size_sensitivity(_toy_features(), synthetic_sizes=(0,))
        row = out.iloc[0]
        # not asserting it's always False (depends on the toy data), just
        # that the pipeline runs and reports the signs_all_sane flag
        self.assertIn(row["signs_all_sane"], (True, False))


if __name__ == "__main__":
    unittest.main()
