"""
Data cleaning and preprocessing for customer feedback text.
"""

import re
import pandas as pd


def load_feedback(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required_cols = {"review_id", "review_text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    return df


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_feedback(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["clean_text"] = df["review_text"].apply(clean_text)
    df = df[df["clean_text"].str.len() > 0]
    df = df.drop_duplicates(subset="clean_text")
    df = df.reset_index(drop=True)
    return df


if __name__ == "__main__":
    raw = load_feedback("data/sample/sample_feedback.csv")
    cleaned = clean_feedback(raw)
    print(f"Loaded {len(raw)} raw rows -> {len(cleaned)} cleaned rows")
    print(cleaned[["review_id", "clean_text"]].head())
