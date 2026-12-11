import sys
import os
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from persistence.db import init_db, upsert_raw_feedback, connect


class TestPersistence(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmpdir, "test.db")
        init_db(self.db_path)

    def test_schema_creates_all_tables(self):
        with connect(self.db_path) as conn:
            tables = {row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )}
        expected = {"raw_feedback", "scoring_runs", "clusters", "feature_candidates", "scores", "explanations"}
        self.assertTrue(expected.issubset(tables))

    def test_upsert_inserts_new_rows(self):
        df = pd.DataFrame({
            "review_id": [1, 2],
            "product_category": ["app", "app"],
            "review_text": ["Great", "Bad"],
            "clean_text": ["great", "bad"],
        })
        inserted = upsert_raw_feedback(self.db_path, df)
        self.assertEqual(inserted, 2)

    def test_upsert_is_idempotent(self):
        df = pd.DataFrame({
            "review_id": [1, 2],
            "product_category": ["app", "app"],
            "review_text": ["Great", "Bad"],
            "clean_text": ["great", "bad"],
        })
        upsert_raw_feedback(self.db_path, df)
        second_pass = upsert_raw_feedback(self.db_path, df)
        self.assertEqual(second_pass, 0)


if __name__ == "__main__":
    unittest.main()
