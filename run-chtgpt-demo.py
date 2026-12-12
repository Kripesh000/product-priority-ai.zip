"""End-to-end pipeline run against Kaggle's saloni1712/app-app-reviews dataset."""

import sys
import pandas as pd

sys.path.insert(0, "src")
from preprocessing.kaggle_adapter import map_dataframe
import run_demo

RAW_CSV = "data/kaggle/chatgpt_reviews.csv"
NORMALIZED_CSV = "data/kaggle/app_normalized.csv"
DB_PATH = "data/app_run.db"


def main():
    raw = pd.read_csv(RAW_CSV)
    mapped = map_dataframe(raw, source="chatgpt_app_reviews")
    mapped.to_csv(NORMALIZED_CSV, index=False)
    print(f"[kaggle_adapter] normalized {len(mapped)} rows -> {NORMALIZED_CSV}\n")

    run_demo.main(
        csv_path=NORMALIZED_CSV,
        db_path=DB_PATH,
        n_clusters=5,
        run_notes="run_app_demo.py: 2,292 real app mobile app reviews (Kaggle)",
    )


if __name__ == "__main__":
    main()
