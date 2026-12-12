import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from scoring import ranking_eval


class TestRankingEval(unittest.TestCase):
    def test_ndcg_perfect_match_is_one(self):
        ref = {0: 1, 1: 2, 2: 3}
        self.assertAlmostEqual(ranking_eval.ndcg_at_k(ref, ref, k=3), 1.0)

    def test_ndcg_reversed_is_less_than_one(self):
        ref = {0: 1, 1: 2, 2: 3}
        reversed_pred = {0: 3, 1: 2, 2: 1}
        self.assertLess(ranking_eval.ndcg_at_k(reversed_pred, ref, k=3), 1.0)

    def test_precision_recall_perfect_match(self):
        ref = {0: 1, 1: 2, 2: 3, 3: 4}
        out = ranking_eval.precision_recall_at_k(ref, ref, k=2)
        self.assertEqual(out["precision_at_k"], 1.0)
        self.assertEqual(out["recall_at_k"], 1.0)

    def test_kendalls_tau_perfect_agreement(self):
        ref = {0: 1, 1: 2, 2: 3}
        out = ranking_eval.kendalls_tau(ref, ref)
        self.assertAlmostEqual(out["tau"], 1.0)

    def test_evaluate_all_methods_runs_on_rank_table(self):
        table = pd.DataFrame({
            "theme_id": [0, 1, 2, 3, 4],
            "rice_rank": [5, 3, 1, 2, 4],
            "weighted_rank": [5, 1, 2, 3, 4],
            "ai_rank": [5, 1, 4, 2, 3],
            "hybrid_rank": [5, 1, 3, 2, 4],
        })
        out = ranking_eval.evaluate_all_methods(table, k=2)
        self.assertEqual(len(out), 4)
        self.assertIn("ndcg_at_2", out.columns)

    def test_rank_stability_detects_identical_orderings(self):
        features = pd.DataFrame({"theme_id": [0, 1, 2], "score": [0.1, 0.9, 0.5]})

        def deterministic_score(df):
            return df  # already sorted-able by 'score', deterministic

        out = ranking_eval.rank_stability(deterministic_score, features, "score", n_runs=3)
        self.assertTrue(out["all_identical_order"])


if __name__ == "__main__":
    unittest.main()
