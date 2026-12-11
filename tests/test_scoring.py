import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
<<<<<<< HEAD
=======

>>>>>>> origin/main
from scoring.rice import rice_score, score_features as rice_score_features
from scoring.weighted import score_features as weighted_score_features


class TestRiceScoring(unittest.TestCase):
    def test_basic_formula(self):
        self.assertEqual(rice_score(reach=100, impact=2, confidence=0.8, effort=4), 40.0)

    def test_zero_effort_raises(self):
        with self.assertRaises(ValueError):
            rice_score(reach=100, impact=2, confidence=0.8, effort=0)

    def test_score_features_sorts_descending(self):
        df = pd.DataFrame({
            "reach": [100, 500],
            "impact": [1, 1],
            "confidence": [1, 1],
            "effort": [10, 1],
        })
        ranked = rice_score_features(df)
        self.assertGreaterEqual(ranked.iloc[0]["rice_score"], ranked.iloc[1]["rice_score"])


class TestWeightedScoring(unittest.TestCase):
    def test_higher_effort_lowers_rank(self):
        df = pd.DataFrame({
            "affected_users": [50, 50],
            "business_impact": [1, 1],
            "sentiment_severity": [0.5, 0.5],
            "effort": [1, 10],
        })
        ranked = weighted_score_features(df)
        low_effort_row = ranked[ranked["effort"] == 1].iloc[0]
        high_effort_row = ranked[ranked["effort"] == 10].iloc[0]
        self.assertGreater(low_effort_row["weighted_score"], high_effort_row["weighted_score"])

    def test_constant_column_does_not_crash(self):
        df = pd.DataFrame({
            "affected_users": [10, 10],
            "business_impact": [1, 1],
            "sentiment_severity": [0.5, 0.5],
            "effort": [3, 3],
        })
        ranked = weighted_score_features(df)
        self.assertEqual(len(ranked), 2)


if __name__ == "__main__":
    unittest.main()
