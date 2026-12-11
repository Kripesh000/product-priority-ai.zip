"""
SQLite persistence layer.

Schema (5 tables, normalized):
  raw_feedback(review_id PK, product_category, review_text, clean_text, ingested_at)
  clusters(theme_id PK, run_id, size, top_keywords, avg_sentiment)
  feature_candidates(feature_id PK, theme_id FK, run_id, reach, impact,
                      confidence, effort, affected_users, business_impact,
                      sentiment_severity)
  scoring_runs(run_id PK, created_at, method, notes)
  scores(id PK, run_id, feature_id, method, score, rank)
  explanations(id PK, run_id, feature_id, method, explanation_text)

Design notes:
- run_id ties every row in clusters/feature_candidates/scores/explanations
  back to one pipeline execution, so results from different runs (e.g.
  different scoring-weight configs) never get mixed together.
- ingest is idempotent: re-running it on the same CSV does not create
  duplicate raw_feedback rows (INSERT OR IGNORE on review_id as primary key).
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_feedback (
    review_id INTEGER PRIMARY KEY,
    product_category TEXT,
    review_text TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    ingested_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scoring_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS clusters (
    theme_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL REFERENCES scoring_runs(run_id),
    size INTEGER NOT NULL,
    top_keywords TEXT,
    avg_sentiment REAL,
    PRIMARY KEY (theme_id, run_id)
);

CREATE TABLE IF NOT EXISTS feature_candidates (
    feature_id INTEGER PRIMARY KEY AUTOINCREMENT,
    theme_id INTEGER NOT NULL,
    run_id INTEGER NOT NULL REFERENCES scoring_runs(run_id),
    reach REAL, impact REAL, confidence REAL, effort REAL,
    affected_users REAL, business_impact REAL, sentiment_severity REAL,
    UNIQUE(theme_id, run_id)
);

CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES scoring_runs(run_id),
    feature_id INTEGER NOT NULL REFERENCES feature_candidates(feature_id),
    method TEXT NOT NULL CHECK (method IN ('rice', 'weighted', 'ai', 'hybrid')),
    score REAL NOT NULL,
    rank INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS explanations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES scoring_runs(run_id),
    feature_id INTEGER NOT NULL REFERENCES feature_candidates(feature_id),
    method TEXT NOT NULL,
    explanation_text TEXT NOT NULL
);
"""


@contextmanager
def connect(db_path: str):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: str) -> None:
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)


def start_run(db_path: str, notes: str = "") -> int:
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO scoring_runs (created_at, notes) VALUES (?, ?)",
            (datetime.now(timezone.utc).isoformat(), notes),
        )
        return cur.lastrowid


def upsert_raw_feedback(db_path: str, df) -> int:
    """Idempotent insert: re-running on the same CSV will not duplicate rows."""
    inserted = 0
    with connect(db_path) as conn:
        for _, row in df.iterrows():
            cur = conn.execute(
                "INSERT OR IGNORE INTO raw_feedback "
                "(review_id, product_category, review_text, clean_text, ingested_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    int(row["review_id"]),
                    row.get("product_category", ""),
                    row["review_text"],
                    row["clean_text"],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            inserted += cur.rowcount
    return inserted
