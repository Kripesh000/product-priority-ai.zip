import sys
import os
import unittest
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing.kaggle_adapter import (
    map_dataframe, detect_schema, SchemaValidationError, NORMALIZED_COLUMNS,
)


def _datafiniti_sample():
    return pd.DataFrame({
        "id": ["A1", "A2", "A3"],
        "name": ["Kindle", "Kindle", "Echo Dot"],
        "reviews.text": ["Battery lasts forever", "", "Great sound for the price"],
        "reviews.rating": [5, 3, 4],
    })


def _fine_food_sample():
    return pd.DataFrame({
        "Id": [1, 2, 3],
        "ProductId": ["B001", "B001", "B002"],
        "Text": ["Too sweet for me", "Loved it, reordering", None],
        "Score": [2, 5, 4],
    })


def _sealuzh_sample():
    return pd.DataFrame({
        "id": ["r1", "r2", "r3"],
        "package_name": ["org.telegram.messenger", "org.telegram.messenger", "org.wikipedia"],
        "review": ["Crashes on startup now", "", "Dark mode is great, thanks"],
        "date": ["January 01 2020", "January 02 2020", "January 03 2020"],
        "star": [1, 4, 5],
        "version_id": [10, 10, 7],
    })


class TestKaggleAdapter(unittest.TestCase):
    def test_detect_schema_datafiniti(self):
        self.assertEqual(detect_schema(_datafiniti_sample()), "datafiniti_amazon")

    def test_detect_schema_fine_food(self):
        self.assertEqual(detect_schema(_fine_food_sample()), "kaggle_amazon_fine_food")

    def test_detect_schema_unknown_raises(self):
        with self.assertRaises(SchemaValidationError):
            detect_schema(pd.DataFrame({"foo": [1], "bar": [2]}))

    def test_map_datafiniti_normalizes_columns(self):
        mapped = map_dataframe(_datafiniti_sample())
        self.assertEqual(list(mapped.columns), NORMALIZED_COLUMNS)

    def test_map_datafiniti_drops_empty_text_rows(self):
        mapped = map_dataframe(_datafiniti_sample())
        # the row with "" review text should be dropped
        self.assertEqual(len(mapped), 2)

    def test_map_fine_food_normalizes_columns(self):
        mapped = map_dataframe(_fine_food_sample(), source="kaggle_amazon_fine_food")
        self.assertEqual(list(mapped.columns), NORMALIZED_COLUMNS)

    def test_map_fine_food_drops_null_text_rows(self):
        mapped = map_dataframe(_fine_food_sample(), source="kaggle_amazon_fine_food")
        self.assertEqual(len(mapped), 2)  # the None Text row should be dropped

    def test_missing_required_column_raises(self):
        broken = _fine_food_sample().drop(columns=["Score"])
        with self.assertRaises(SchemaValidationError):
            map_dataframe(broken, source="kaggle_amazon_fine_food")

    def test_unknown_explicit_source_raises(self):
        with self.assertRaises(SchemaValidationError):
            map_dataframe(_fine_food_sample(), source="not_a_real_schema")

    def test_detect_schema_sealuzh(self):
        self.assertEqual(detect_schema(_sealuzh_sample()), "sealuzh_app_reviews")

    def test_map_sealuzh_normalizes_columns(self):
        mapped = map_dataframe(_sealuzh_sample())
        self.assertEqual(list(mapped.columns), NORMALIZED_COLUMNS)

    def test_map_sealuzh_drops_empty_text_rows(self):
        mapped = map_dataframe(_sealuzh_sample())
        self.assertEqual(len(mapped), 2)  # the "" review row should be dropped

    def test_map_sealuzh_preserves_package_as_category(self):
        mapped = map_dataframe(_sealuzh_sample())
        self.assertIn("org.telegram.messenger", mapped["product_category"].values)


if __name__ == "__main__":
    unittest.main()
