import sys
import os
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from nlp.sentiment import score_sentiment, sentiment_label, TransformerSentimentScorer


class TestLexiconSentiment(unittest.TestCase):
    def test_positive_text(self):
        self.assertGreater(score_sentiment("great app love it"), 0)

    def test_negative_text(self):
        self.assertLess(score_sentiment("app crashes constantly, frustrating"), 0)

    def test_neutral_empty(self):
        self.assertEqual(score_sentiment(""), 0.0)


class TestTransformerSentimentScorer(unittest.TestCase):
    """
    This sandbox has no network access, so `transformers`/`torch` cannot be
    installed here. These tests verify the FALLBACK path only -- they are
    not evidence that the real transformer path works, only that the
    scorer degrades safely and correctly when it's unavailable.
    """

    def setUp(self):
        self.scorer = TransformerSentimentScorer()

    def test_falls_back_when_transformers_unavailable(self):
        # In this environment transformers/torch are not installed, so we
        # expect (and require) the fallback to have engaged.
        self.assertTrue(self.scorer.using_fallback)

    def test_fallback_output_matches_lexicon_scorer(self):
        text = "the app crashes every time i upload a photo"
        self.assertEqual(self.scorer.score(text), score_sentiment(text))

    def test_fallback_output_in_valid_range(self):
        for text in ["great great great", "bad bad bad", "", "neutral words here"]:
            s = self.scorer.score(text)
            self.assertGreaterEqual(s, -1.0)
            self.assertLessEqual(s, 1.0)

    def test_score_batch_matches_single_score(self):
        texts = ["great app", "terrible bug", ""]
        batch_scores = self.scorer.score_batch(texts)
        single_scores = [self.scorer.score(t) for t in texts]
        self.assertEqual(batch_scores, single_scores)

    def test_empty_batch_returns_empty_list(self):
        self.assertEqual(self.scorer.score_batch([]), [])


if __name__ == "__main__":
    unittest.main()
