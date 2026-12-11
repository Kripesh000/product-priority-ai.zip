import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
<<<<<<< HEAD
=======

>>>>>>> origin/main
from preprocessing.clean import clean_text, clean_feedback


class TestCleanText(unittest.TestCase):
    def test_lowercases_and_strips_punctuation(self):
        self.assertEqual(clean_text("Great App!!"), "great app")

    def test_strips_html(self):
        self.assertEqual(clean_text("<b>Broken</b> link"), "broken link")

    def test_handles_non_string(self):
        self.assertEqual(clean_text(None), "")


class TestCleanFeedback(unittest.TestCase):
    def test_drops_duplicates_and_empties(self):
        df = pd.DataFrame({
            "review_id": [1, 2, 3],
            "review_text": ["Great app", "Great app!", ""],
        })
        cleaned = clean_feedback(df)
<<<<<<< HEAD
=======
        # "Great app" and "Great app!" normalize to the same clean_text
>>>>>>> origin/main
        self.assertEqual(len(cleaned), 1)


if __name__ == "__main__":
    unittest.main()
