"""
<<<<<<< HEAD
End-to-end demo, Progress Report 2 version:
raw feedback -> cleaning -> SQLite ingest -> theme extraction -> sentiment
-> candidate feature table -> RICE / Weighted / AI / Hybrid scores
-> 4-way rank correlation + disagreement -> explanations.

Business-impact, effort, and AI reference labels below are SIMULATED
placeholders (disclosed in the proposal and both progress reports).
=======
End-to-end demo of the pipeline components built so far:
raw feedback -> cleaning -> theme extraction -> sentiment ->
candidate feature table -> RICE score -> Weighted score.

Business-impact and effort values below are SIMULATED placeholders
(no real product team exists to supply them), as disclosed in the
project proposal.
>>>>>>> origin/main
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
<<<<<<< HEAD
from scoring.ai_scorer import score_features as ai_score_features, train_ai_scorer, FEATURE_COLUMNS
from scoring.hybrid import score_features as hybrid_score_features
from scoring.correlation import rank_table, pairwise_spearman, top_k_disagreement
from explain import explainer
from persistence.db import init_db, upsert_raw_feedback


def build_candidate_features(themed_df: pd.DataFrame) -> pd.DataFrame:
    summary = summarize_themes(themed_df)
=======


def build_candidate_features(themed_df: pd.DataFrame) -> pd.DataFrame:
    """Turn each theme into a candidate 'feature' row with scoring inputs."""
    summary = summarize_themes(themed_df)

    # average sentiment per theme (more negative -> more urgent to fix)
>>>>>>> origin/main
    sentiment_by_theme = (
        themed_df.assign(sent=themed_df["clean_text"].apply(score_sentiment))
        .groupby("theme_id")["sent"].mean()
    )
    summary["avg_sentiment"] = summary["theme_id"].map(sentiment_by_theme)
    summary["sentiment_severity"] = summary["avg_sentiment"].apply(lambda s: max(0, -s))

<<<<<<< HEAD
    random.seed(42)
    summary["affected_users"] = summary["size"]
    summary["reach"] = summary["size"] * 50
    summary["impact"] = summary["sentiment_severity"].apply(lambda s: round(1 + s * 2, 2))
    summary["confidence"] = [round(random.uniform(0.6, 0.9), 2) for _ in range(len(summary))]
    summary["effort"] = [random.choice([1, 2, 3, 5, 8]) for _ in range(len(summary))]
    summary["business_impact"] = summary["impact"]
=======
    random.seed(42)  # reproducible simulated business inputs
    summary["affected_users"] = summary["size"]
    summary["reach"] = summary["size"] * 50          # simulated: users/month reached
    summary["impact"] = summary["sentiment_severity"].apply(lambda s: round(1 + s * 2, 2))
    summary["confidence"] = [round(random.uniform(0.6, 0.9), 2) for _ in range(len(summary))]
    summary["effort"] = [random.choice([1, 2, 3, 5, 8]) for _ in range(len(summary))]
    summary["business_impact"] = summary["impact"]  # reuse for weighted model

>>>>>>> origin/main
    return summary


def main():
    raw = load_feedback("data/sample/sample_feedback.csv")
    cleaned = clean_feedback(raw)
    print(f"[preprocessing] {len(raw)} raw rows -> {len(cleaned)} cleaned rows\n")

<<<<<<< HEAD
    init_db("data/product_priority.db")
    inserted = upsert_raw_feedback("data/product_priority.db", cleaned)
    print(f"[persistence] upserted into SQLite, {inserted} new row(s) this run\n")

    themed = extract_themes(cleaned, n_clusters=5)
    features = build_candidate_features(themed)

    print("=== Candidate features ===")
    print(features[["theme_id", "size", "top_keywords", "avg_sentiment"]].to_string(index=False))

    rice_ranked = rice_score_features(features)
    weighted_ranked = weighted_score_features(features)

    # ai_scorer and hybrid need weighted_score present
    merged = features.merge(
        weighted_ranked[["theme_id", "weighted_score"]], on="theme_id"
    )
    ai_ranked = ai_score_features(merged)
    ai_model = train_ai_scorer(merged)  # re-fit for explainer access to model object
    hybrid_ranked = hybrid_score_features(ai_ranked, alpha=0.5)

    print("\n=== RICE ranking ===")
    print(rice_ranked[["theme_id", "top_keywords", "rice_score"]].to_string(index=False))

    print("\n=== Weighted ranking ===")
    print(weighted_ranked[["theme_id", "top_keywords", "weighted_score"]].to_string(index=False))

    print("\n=== AI ranking ===")
    print(ai_ranked[["theme_id", "top_keywords", "ai_score"]].to_string(index=False))

    print("\n=== Hybrid ranking (alpha=0.5) ===")
    print(hybrid_ranked[["theme_id", "top_keywords", "hybrid_score"]].to_string(index=False))

    # --- 4-way correlation ---
    all_scores = hybrid_ranked.merge(
        rice_ranked[["theme_id", "rice_score"]], on="theme_id"
    )
    ranks = rank_table(all_scores)
    print("\n=== Rank table (1 = highest priority) ===")
    print(ranks.to_string(index=False))

    corr = pairwise_spearman(ranks)
    print("\n=== Pairwise Spearman rank correlation ===")
    print(corr.to_string(index=False))

    disagreement = top_k_disagreement(ranks, k=2)
    print("\n=== Top-2 disagreement (rice_vs_hybrid) ===")
    print(disagreement["rice_vs_hybrid"])

    # --- explanations ---
    print("\n=== Example explanations (top hybrid-ranked theme) ===")
    top_row = hybrid_ranked.iloc[0]
    top_idx_in_merged = merged.index[merged["theme_id"] == top_row["theme_id"]][0]

    print(explainer.explain_rice(rice_ranked[rice_ranked["theme_id"] == top_row["theme_id"]].iloc[0]))
    print(explainer.explain_weighted(
        weighted_ranked[weighted_ranked["theme_id"] == top_row["theme_id"]].iloc[0],
        {"affected_users": 0.35, "business_impact": 0.35, "sentiment_severity": 0.15, "effort": -0.15},
    ))
    print(explainer.explain_hybrid(top_row, alpha=0.5))
    for line in explainer.explain_ai_perturbation(merged, ai_model, top_idx_in_merged):
        print("  AI factor ->", line)
    print("  Representative quote:", explainer.representative_quote(themed, top_row["theme_id"]))

=======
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

>>>>>>> origin/main

if __name__ == "__main__":
    main()
