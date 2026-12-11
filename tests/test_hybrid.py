import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scoring.hybrid import score_features


def _sample():
    return pd.DataFrame({
        "theme_id": [0, 1, 2],
        "weighted_score": [0.1, 0.9, 0.5],
        "ai_score": [0.2, 0.8, 0.5],
    })


class TestHybrid(unittest.TestCase):
    def test_alpha_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            score_features(_sample(), alpha=1.5)

    def test_alpha_1_matches_weighted_only(self):
        result = score_features(_sample(), alpha=1.0).sort_values("theme_id")
        # normalized weighted_score should equal hybrid_score when alpha=1
        self.assertAlmostEqual(result.iloc[0]["hybrid_score"], 0.0, places=5)
        self.assertAlmostEqual(result.iloc[1]["hybrid_score"], 1.0, places=5)

    def test_alpha_0_matches_ai_only(self):
        result = score_features(_sample(), alpha=0.0).sort_values("theme_id")
        self.assertAlmostEqual(result.iloc[0]["hybrid_score"], 0.2, places=5)
        self.assertAlmostEqual(result.iloc[1]["hybrid_score"], 0.8, places=5)

    def test_sorted_descending(self):
        result = score_features(_sample(), alpha=0.5)
        self.assertTrue((result["hybrid_score"].diff().dropna() <= 0).all())


if __name__ == "__main__":
    unittest.main()
