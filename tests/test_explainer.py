import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scoring.ai_scorer import train_ai_scorer, REFERENCE_LABELS, FEATURE_COLUMNS
from explain import explainer


def _sample_features():
    return pd.DataFrame({
        "theme_id": list(REFERENCE_LABELS.keys()),
        "sentiment_severity": [0.0, 0.67, 0.2, 0.5, 0.33],
        "affected_users": [4, 6, 5, 2, 3],
        "business_impact": [1.0, 2.33, 1.4, 2.0, 1.67],
        "effort": [1, 8, 2, 5, 3],
    })


class TestExplainer(unittest.TestCase):
    def test_perturbation_returns_all_features(self):
        df = _sample_features()
        model = train_ai_scorer(df)
        contributions = explainer.explain_ai_perturbation(df, model, row_idx=1)
        self.assertEqual(len(contributions), len(FEATURE_COLUMNS))

    def test_representative_quote_found(self):
        themed = pd.DataFrame({
            "theme_id": [0, 0, 1],
            "clean_text": ["export csv please", "need csv export", "app crashes"],
        })
        quote = explainer.representative_quote(themed, theme_id=1)
        self.assertEqual(quote, "app crashes")

    def test_representative_quote_missing_theme_returns_empty(self):
        themed = pd.DataFrame({"theme_id": [0], "clean_text": ["hello"]})
        self.assertEqual(explainer.representative_quote(themed, theme_id=99), "")


if __name__ == "__main__":
    unittest.main()
