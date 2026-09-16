"""
End-to-end demo of the pipeline components built so far:
raw feedback -> cleaning -> theme extraction -> sentiment ->
candidate feature table -> RICE score -> Weighted score.

Business-impact and effort values below are SIMULATED placeholders
(no real product team exists to supply them), as disclosed in the
project proposal.
"""

import sys
import random
import pandas as pd

sys.path.insert(0, "src")
from preprocessing.clean import load_feedback, clean_feedback
from nlp.theming import extract_themes, summarize_themes
from nlp.sentiment import score_sentiment
from scoring.rice import score_features as rice_score_features
from scoring.weighted import score_features as weighted_score_features


def build_candidate_features(themed_df: pd.DataFrame) -> pd.DataFrame:
    """Turn each theme into a candidate 'feature' row with scoring inputs."""
    summary = summarize_themes(themed_df)

    # average sentiment per theme (more negative -> more urgent to fix)
    sentiment_by_theme = (
        themed_df.assign(sent=themed_df["clean_text"].apply(score_sentiment))
        .groupby("theme_id")["sent"].mean()
    )
    summary["avg_sentiment"] = summary["theme_id"].map(sentiment_by_theme)
    summary["sentiment_severity"] = summary["avg_sentiment"].apply(lambda s: max(0, -s))

    random.seed(42)  # reproducible simulated business inputs
    summary["affected_users"] = summary["size"]
    summary["reach"] = summary["size"] * 50          # simulated: users/month reached
    summary["impact"] = summary["sentiment_severity"].apply(lambda s: round(1 + s * 2, 2))
    summary["confidence"] = [round(random.uniform(0.6, 0.9), 2) for _ in range(len(summary))]
    summary["effort"] = [random.choice([1, 2, 3, 5, 8]) for _ in range(len(summary))]
    summary["business_impact"] = summary["impact"]  # reuse for weighted model

    return summary


def main():
    raw = load_feedback("data/sample/sample_feedback.csv")
    cleaned = clean_feedback(raw)
    print(f"[preprocessing] {len(raw)} raw rows -> {len(cleaned)} cleaned rows\n")

    themed = extract_themes(cleaned, n_clusters=5)
    features = build_candidate_features(themed)

    print("=== Candidate features (from theme clustering) ===")
    print(features[["theme_id", "size", "top_keywords", "avg_sentiment"]].to_string(index=False))

    print("\n=== RICE ranking ===")
    rice_ranked = rice_score_features(features)
    print(rice_ranked[["theme_id", "top_keywords", "rice_score"]].to_string(index=False))

    print("\n=== Weighted-scoring ranking ===")
    weighted_ranked = weighted_score_features(features)
    print(weighted_ranked[["theme_id", "top_keywords", "weighted_score"]].to_string(index=False))


if __name__ == "__main__":
    main()
