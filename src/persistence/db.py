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
    review_id TEXT PRIMARY KEY,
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


def persist_clusters(db_path: str, run_id: int, themes_df) -> None:
    """Write one row per theme (clusters table) for this run."""
    with connect(db_path) as conn:
        for _, row in themes_df.iterrows():
            conn.execute(
                "INSERT OR REPLACE INTO clusters (theme_id, run_id, size, top_keywords, avg_sentiment) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(row["theme_id"]), run_id, int(row["size"]), row.get("top_keywords", ""),
                 float(row.get("avg_sentiment", 0.0))),
            )


def persist_feature_candidates(db_path: str, run_id: int, features_df) -> dict:
    """
    Write one row per candidate feature (feature_candidates table) for this
    run. Returns a {theme_id: feature_id} map so callers can then write
    scores/explanations rows against the right feature_id.
    """
    theme_to_feature_id = {}
    cols = ["reach", "impact", "confidence", "effort", "affected_users", "business_impact", "sentiment_severity"]
    with connect(db_path) as conn:
        for _, row in features_df.iterrows():
            values = [float(row[c]) if c in row and pd_notna(row[c]) else None for c in cols]
            cur = conn.execute(
                "INSERT OR REPLACE INTO feature_candidates "
                "(theme_id, run_id, reach, impact, confidence, effort, affected_users, business_impact, sentiment_severity) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (int(row["theme_id"]), run_id, *values),
            )
            theme_to_feature_id[int(row["theme_id"])] = cur.lastrowid
    return theme_to_feature_id


def pd_notna(value) -> bool:
    # Local helper so this module doesn't need a hard pandas import just
    # for one null check; works for plain floats/ints too.
    try:
        return value == value  # NaN != NaN
    except Exception:
        return value is not None


def persist_scores(db_path: str, run_id: int, theme_to_feature_id: dict, method: str, scored_df, score_col: str, rank_col: str) -> None:
    """Write one row per theme/method into the scores table."""
    with connect(db_path) as conn:
        for _, row in scored_df.iterrows():
            feature_id = theme_to_feature_id.get(int(row["theme_id"]))
            if feature_id is None:
                continue
            conn.execute(
                "INSERT INTO scores (run_id, feature_id, method, score, rank) VALUES (?, ?, ?, ?, ?)",
                (run_id, feature_id, method, float(row[score_col]), int(row[rank_col])),
            )


def upsert_raw_feedback(db_path: str, df) -> int:
    """
    Idempotent insert: re-running on the same CSV will not duplicate rows.

    review_id is stored as TEXT (not INTEGER): the placeholder sample uses
    small integer IDs, but real datasets commonly use string/UUID IDs (e.g.
    the sealuzh_app_reviews adapter's real Telegram sample). This was a real
    bug found only once a real external dataset was run through the
    pipeline for the first time (Weeks 8-9) -- str(...) now accepts both.
    """
    inserted = 0
    with connect(db_path) as conn:
        for _, row in df.iterrows():
            cur = conn.execute(
                "INSERT OR IGNORE INTO raw_feedback "
                "(review_id, product_category, review_text, clean_text, ingested_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(row["review_id"]),
                    row.get("product_category", ""),
                    row["review_text"],
                    row["clean_text"],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            inserted += cur.rowcount
    return inserted
