import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scoring.correlation import rank_table, pairwise_spearman, top_k_disagreement


def _sample_scores():
    return pd.DataFrame({
        "theme_id": [0, 1, 2, 3],
        "rice_score": [10, 40, 30, 20],
        "weighted_score": [0.1, 0.9, 0.5, 0.3],
        "ai_score": [0.1, 0.9, 0.5, 0.3],       # identical to weighted -> r=1.0
        "hybrid_score": [0.2, 0.8, 0.6, 0.1],    # different order
    })


class TestCorrelation(unittest.TestCase):
    def test_rank_table_has_one_row_per_theme(self):
        ranks = rank_table(_sample_scores())
        self.assertEqual(len(ranks), 4)
        self.assertEqual(set(ranks["theme_id"]), {0, 1, 2, 3})

    def test_identical_methods_correlate_perfectly(self):
        ranks = rank_table(_sample_scores())
        corr = pairwise_spearman(ranks)
        row = corr[(corr.method_a == "weighted") & (corr.method_b == "ai")]
        self.assertAlmostEqual(row.iloc[0]["spearman_r"], 1.0)

    def test_disagreement_sets_partition_correctly(self):
        ranks = rank_table(_sample_scores())
        diag = top_k_disagreement(ranks, k=2)
        pair = diag["weighted_vs_ai"]
        # identical methods -> no disagreement, everything agreed
        self.assertEqual(pair["only_in_weighted"], [])
        self.assertEqual(pair["only_in_ai"], [])


if __name__ == "__main__":
    unittest.main()
