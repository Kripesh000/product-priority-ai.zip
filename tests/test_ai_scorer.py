import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scoring.ai_scorer import score_features, train_ai_scorer, REFERENCE_LABELS


def _sample_features():
    return pd.DataFrame({
        "theme_id": list(REFERENCE_LABELS.keys()),
        "sentiment_severity": [0.0, 0.67, 0.2, 0.5, 0.33],
        "affected_users": [4, 6, 5, 2, 3],
        "business_impact": [1.0, 2.33, 1.4, 2.0, 1.67],
        "effort": [1, 8, 2, 5, 3],
    })


class TestAiScorer(unittest.TestCase):
    def test_scores_are_normalized_0_to_1(self):
        result = score_features(_sample_features())
        self.assertAlmostEqual(result["ai_score"].max(), 1.0)
        self.assertAlmostEqual(result["ai_score"].min(), 0.0)

    def test_raises_on_missing_reference_label(self):
        df = _sample_features()
        df.loc[0, "theme_id"] = 999  # not in REFERENCE_LABELS
        with self.assertRaises(ValueError):
            train_ai_scorer(df)

    def test_model_coefficients_recorded(self):
        result = score_features(_sample_features())
        self.assertIn("ai_model_coef", result.attrs)
        self.assertEqual(len(result.attrs["ai_model_coef"]), 4)


if __name__ == "__main__":
    unittest.main()
