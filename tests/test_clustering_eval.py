import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing.clean import load_feedback, clean_feedback
from nlp import clustering_eval

_CLEANED = clean_feedback(load_feedback(
    os.path.join(os.path.dirname(__file__), "..", "data", "sample", "sample_feedback.csv")
))


class TestClusteringReproducibility(unittest.TestCase):
    def test_same_order_same_seed_is_perfectly_stable(self):
        res = clustering_eval.repeated_same_order_runs(_CLEANED, n_runs=3)
        self.assertTrue(res["all_identical"])
        self.assertEqual(res["min_ari"], 1.0)

    def test_row_order_sensitivity_runs_and_bounds_ari(self):
        res = clustering_eval.row_order_sensitivity(_CLEANED, n_shuffles=3)
        self.assertEqual(res["n_shuffles"], 3)
        for v in res["pairwise_ari"]:
            self.assertGreaterEqual(v, -1.0)
            self.assertLessEqual(v, 1.0)

    def test_random_state_sensitivity_runs_and_bounds_ari(self):
        res = clustering_eval.random_state_sensitivity(_CLEANED, seeds=(0, 1, 2))
        self.assertEqual(len(res["pairwise_ari"]), 3)  # 3 seeds -> 3 pairs
        for v in res["pairwise_ari"]:
            self.assertGreaterEqual(v, -1.0)
            self.assertLessEqual(v, 1.0)


if __name__ == "__main__":
    unittest.main()
