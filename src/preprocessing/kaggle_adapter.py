"""
Column-mapping adapters for real Kaggle product-review datasets, so they can
be normalized into the same shape ingest.py already expects
(review_id, review_text, product_category, rating, source) before going
into raw_feedback.

STATUS (Weeks 8-9 update): `datafiniti_amazon` and `kaggle_amazon_fine_food`
are still unit-tested against synthetic rows only -- this dev sandbox still
has no network access to Kaggle or Hugging Face directly (both confirmed
connection-rejected again this round). However, `sealuzh_app_reviews` BELOW
has now actually been run end-to-end against a real, publicly downloaded
dataset: 150 real Google Play reviews of Telegram, sampled from the
sealuzh/user_quality GitHub repository (Grano et al., "Software Applications
User Reviews", WAMA 2017 -- the same corpus Hugging Face's `app_reviews`
dataset is built from), cloned directly via `git clone` from github.com,
which this sandbox CAN reach even though pypi.org/kaggle.com/
huggingface.co cannot be reached directly. See `data/real/README.md` for
exactly how that sample was pulled and `WEEKS_8_9_NOTES.md` for the run
that proves it. This is the first time in the project a *real* external
dataset -- not the 20-row placeholder -- has gone through the full
clean -> cluster -> score -> persist pipeline.

Supported source schemas:
  - "datafiniti_amazon": Datafiniti's "Consumer Reviews of Amazon Products"
    (columns include `reviews.text`, `reviews.rating`, `name`/`id`) --
    implemented, synthetic-tested only.
  - "kaggle_amazon_fine_food": the classic Amazon review CSV
    (columns: `Id`, `Text`, `Score`, optionally `ProductId`) --
    implemented, synthetic-tested only.
  - "sealuzh_app_reviews": real Google Play app reviews, the schema used by
    the sealuzh/user_quality dataset (columns: `id`, `package_name`,
    `review`, `star`) -- implemented AND run against 150 real rows.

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


def from_sealuzh_app_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """
    Real Google Play app-review schema (sealuzh/user_quality, Grano et al.
    2017 -- the same corpus behind Hugging Face's `app_reviews` dataset) ->
    normalized schema. Columns: id, package_name, review, star.
    """
    _require_columns(df, ["id", "package_name", "review", "star"], "sealuzh_app_reviews")
    out = pd.DataFrame()
    out["review_id"] = df["id"].astype(str)
    out["review_text"] = df["review"]
    out["rating"] = pd.to_numeric(df["star"], errors="coerce")
    out["product_category"] = df["package_name"]
    out["source"] = "sealuzh_app_reviews"
    return out[NORMALIZED_COLUMNS]


def from_chatgpt_app_reviews(df: pd.DataFrame) -> pd.DataFrame:
    """Kaggle 'ChatGPT App Reviews' (date/title/review/rating) -> normalized schema."""
    _require_columns(df, ["review", "rating"], "chatgpt_app_reviews")
    titles = (
        df["title"].fillna("").astype(str).str.strip()
        if "title" in df.columns
        else pd.Series("", index=df.index)
    )
    reviews = df["review"].fillna("").astype(str).str.strip()
    combined_text = [
        f"{t}: {r}" if t and r and t.lower() not in r.lower() else (r or t)
        for t, r in zip(titles, reviews)
    ]

    out = pd.DataFrame()
    out["review_id"] = df.index.astype(str)
    out["review_text"] = combined_text
    out["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    out["product_category"] = "chatgpt_app_reviews"
    out["source"] = "chatgpt_app_reviews"
    return out[NORMALIZED_COLUMNS]


SCHEMA_MAP: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "datafiniti_amazon": from_datafiniti_amazon,
    "kaggle_amazon_fine_food": from_kaggle_amazon_fine_food,
    "sealuzh_app_reviews": from_sealuzh_app_reviews,
    "chatgpt_app_reviews": from_chatgpt_app_reviews,
}


def detect_schema(df: pd.DataFrame) -> str:
    """Best-effort detection of which known schema a raw dataframe matches."""
    cols = set(df.columns)
    if {"reviews.text", "reviews.rating"}.issubset(cols):
        return "datafiniti_amazon"
    if {"Id", "Text", "Score"}.issubset(cols):
        return "kaggle_amazon_fine_food"
    if {"id", "package_name", "review", "star"}.issubset(cols):
        return "sealuzh_app_reviews"
    if {"review", "rating"}.issubset(cols):
        return "chatgpt_app_reviews"
    raise SchemaValidationError(
        "Could not detect a known schema. Known schemas require "
        "{'reviews.text', 'reviews.rating'}, {'Id', 'Text', 'Score'}, or "
        "{'id', 'package_name', 'review', 'star'}."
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
