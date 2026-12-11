"""
Column-mapping adapters for real Kaggle product-review datasets, so they can
be normalized into the same shape ingest.py already expects
(review_id, review_text, product_category, rating, source) before going
into raw_feedback.

STATUS (Week 7): this module is implemented and unit-tested against small,
representative synthetic rows shaped like each real schema below. It has
NOT been run against an actual downloaded Kaggle file yet -- this dev
sandbox has no network access to fetch one. That remains the one real
verification still needed before Milestone 1 can be marked complete:
downloading a real file and running `map_dataframe` on it end-to-end.

Supported source schemas:
  - "datafiniti_amazon": Datafiniti's "Consumer Reviews of Amazon Products"
    (columns include `reviews.text`, `reviews.rating`, `name`/`id`)
  - "kaggle_amazon_fine_food": the classic Amazon review CSV
    (columns: `Id`, `Text`, `Score`, optionally `ProductId`)

Adding a new source means adding one entry to SCHEMA_MAP and one adapter
function -- the rest of the pipeline (cleaning, clustering, scoring) does
not need to change, since it only ever sees the normalized output columns.
"""

from typing import Callable, Dict
import pandas as pd

NORMALIZED_COLUMNS = ["review_id", "review_text", "product_category", "rating", "source"]


class SchemaValidationError(ValueError):
    """Raised when a source dataframe is missing columns an adapter requires."""


def _require_columns(df: pd.DataFrame, required: list, source_name: str) -> None:
    missing = set(required) - set(df.columns)
    if missing:
        raise SchemaValidationError(
            f"'{source_name}' adapter requires columns {sorted(missing)}, "
            f"which are missing from the input dataframe."
        )


def from_datafiniti_amazon(df: pd.DataFrame) -> pd.DataFrame:
    """Datafiniti 'Consumer Reviews of Amazon Products' -> normalized schema."""
    _require_columns(df, ["reviews.text", "reviews.rating"], "datafiniti_amazon")
    out = pd.DataFrame()
    out["review_id"] = df.index if "id" not in df.columns else df["id"].astype(str)
    out["review_text"] = df["reviews.text"]
    out["rating"] = pd.to_numeric(df["reviews.rating"], errors="coerce")
    out["product_category"] = df["name"] if "name" in df.columns else "unknown"
    out["source"] = "datafiniti_amazon"
    return out[NORMALIZED_COLUMNS]


def from_kaggle_amazon_fine_food(df: pd.DataFrame) -> pd.DataFrame:
    """Kaggle 'Amazon Fine Food Reviews' (Id/Text/Score) -> normalized schema."""
    _require_columns(df, ["Id", "Text", "Score"], "kaggle_amazon_fine_food")
    out = pd.DataFrame()
    out["review_id"] = df["Id"].astype(str)
    out["review_text"] = df["Text"]
    out["rating"] = pd.to_numeric(df["Score"], errors="coerce")
    out["product_category"] = df["ProductId"] if "ProductId" in df.columns else "unknown"
    out["source"] = "kaggle_amazon_fine_food"
    return out[NORMALIZED_COLUMNS]


SCHEMA_MAP: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "datafiniti_amazon": from_datafiniti_amazon,
    "kaggle_amazon_fine_food": from_kaggle_amazon_fine_food,
}


def detect_schema(df: pd.DataFrame) -> str:
    """Best-effort detection of which known schema a raw dataframe matches."""
    cols = set(df.columns)
    if {"reviews.text", "reviews.rating"}.issubset(cols):
        return "datafiniti_amazon"
    if {"Id", "Text", "Score"}.issubset(cols):
        return "kaggle_amazon_fine_food"
    raise SchemaValidationError(
        "Could not detect a known schema. Known schemas require either "
        "{'reviews.text', 'reviews.rating'} or {'Id', 'Text', 'Score'}."
    )


def map_dataframe(df: pd.DataFrame, source: str = None) -> pd.DataFrame:
    """
    Map a raw Kaggle-style dataframe into the normalized schema ingest.py
    expects. If `source` is not given, attempt to auto-detect it.
    """
    source = source or detect_schema(df)
    if source not in SCHEMA_MAP:
        raise SchemaValidationError(f"Unknown source schema: '{source}'")
    mapped = SCHEMA_MAP[source](df)
    mapped = mapped.dropna(subset=["review_text"])
    mapped = mapped[mapped["review_text"].str.strip().str.len() > 0]
    return mapped.reset_index(drop=True)
