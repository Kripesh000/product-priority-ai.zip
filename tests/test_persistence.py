import sys
import os
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from persistence.db import init_db, upsert_raw_feedback, connect, start_run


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

    def test_run_ids_are_unique_and_increasing(self):
        run_a = start_run(self.db_path, notes="first run")
        run_b = start_run(self.db_path, notes="second run")
        self.assertNotEqual(run_a, run_b)
        self.assertGreater(run_b, run_a)

    def test_scoring_runs_table_isolates_notes_per_run(self):
        run_a = start_run(self.db_path, notes="config A: alpha=0.5")
        run_b = start_run(self.db_path, notes="config B: alpha=0.8")
        with connect(self.db_path) as conn:
            rows = dict(conn.execute("SELECT run_id, notes FROM scoring_runs").fetchall())
        self.assertEqual(rows[run_a], "config A: alpha=0.5")
        self.assertEqual(rows[run_b], "config B: alpha=0.8")


if __name__ == "__main__":
    unittest.main()
