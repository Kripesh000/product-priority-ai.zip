"""
Idempotent ETL entry point: raw feedback CSV -> cleaned -> SQLite.

STATUS (Progress Report 2): schema validation, deduplication, and the
SQLite tables are real and tested. The CSV input itself is still the
20-row placeholder sample from Report 1 -- swapping in a real Kaggle
dataset (Milestone 1's other half) is blocked on network access in this
dev sandbox and remains a Next Step.
"""

import sys
sys.path.insert(0, "src")

from preprocessing.clean import load_feedback, clean_feedback
from persistence.db import init_db, upsert_raw_feedback

DB_PATH = "data/product_priority.db"


def run_ingest(csv_path: str, db_path: str = DB_PATH) -> dict:
    raw = load_feedback(csv_path)
    cleaned = clean_feedback(raw)
    init_db(db_path)
    inserted = upsert_raw_feedback(db_path, cleaned)
    return {
        "raw_rows": len(raw),
        "cleaned_rows": len(cleaned),
        "newly_inserted": inserted,
    }


if __name__ == "__main__":
    stats = run_ingest("data/sample/sample_feedback.csv")
    print(f"[ingest] raw={stats['raw_rows']} cleaned={stats['cleaned_rows']} "
          f"newly_inserted={stats['newly_inserted']}")
