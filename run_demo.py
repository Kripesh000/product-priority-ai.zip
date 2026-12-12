"""
End-to-end demo, Week 7 version:
raw feedback -> cleaning -> SQLite ingest -> theme extraction -> sentiment
-> candidate feature table -> RICE / Weighted / AI / Hybrid scores
-> 4-way rank correlation + disagreement -> explanations.

Business-impact, effort, and AI reference-label-generation inputs below are
SIMULATED placeholders (disclosed in the proposal and all progress reports).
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
from scoring.ai_scorer import score_features as ai_score_features, train_ai_scorer, FEATURE_COLUMNS
from scoring.hybrid import score_features as hybrid_score_features
from scoring.correlation import rank_table, pairwise_spearman, top_k_disagreement
from explain import explainer
from persistence.db import (
    init_db, upsert_raw_feedback, start_run, persist_clusters,
    persist_feature_candidates, persist_scores,
)


def build_candidate_features(themed_df: pd.DataFrame) -> pd.DataFrame:
    """Turn each theme into a candidate 'feature' row with scoring inputs."""
    summary = summarize_themes(themed_df)

    sentiment_by_theme = (
        themed_df.assign(sent=themed_df["clean_text"].apply(score_sentiment))
        .groupby("theme_id")["sent"].mean()
    )
    summary["avg_sentiment"] = summary["theme_id"].map(sentiment_by_theme)
    summary["sentiment_severity"] = summary["avg_sentiment"].apply(lambda s: max(0, -s))

    random.seed(42)  # reproducible simulated business inputs
    summary["affected_users"] = summary["size"]
    summary["reach"] = summary["size"] * 50
    summary["impact"] = summary["sentiment_severity"].apply(lambda s: round(1 + s * 2, 2))
    summary["confidence"] = [round(random.uniform(0.6, 0.9), 2) for _ in range(len(summary))]
    summary["effort"] = [random.choice([1, 2, 3, 5, 8]) for _ in range(len(summary))]
    summary["business_impact"] = summary["impact"]

    return summary


def main(csv_path: str = "data/sample/sample_feedback.csv",
         db_path: str = "data/product_priority.db",
         n_clusters: int = 5,
         run_notes: str = "run_demo.py end-to-end pipeline run"):
    """
    Runs the full pipeline against csv_path/db_path. Defaults are the
    original 20-row placeholder sample and the shared demo database, so
    `python run_demo.py` with no arguments behaves exactly as before.
    Pass a different csv_path/db_path (see run_real_data_demo.py) to run
    the same pipeline against a different, real dataset without touching
    the placeholder demo's own database.
    """
    raw = load_feedback(csv_path)
    cleaned = clean_feedback(raw)
    print(f"[preprocessing] {len(raw)} raw rows -> {len(cleaned)} cleaned rows\n")

    init_db(db_path)
    inserted = upsert_raw_feedback(db_path, cleaned)
    print(f"[persistence] upserted into SQLite, {inserted} new row(s) this run\n")

    run_id = start_run(db_path, notes=run_notes)
    print(f"[persistence] started scoring_runs row, run_id={run_id}\n")

    n_clusters = min(n_clusters, cleaned["clean_text"].nunique())
    themed = extract_themes(cleaned, n_clusters=n_clusters)
    features = build_candidate_features(themed)
    persist_clusters(db_path, run_id, features)
    print(f"[persistence] wrote {len(features)} rows to clusters\n")

    print("=== Candidate features ===")
    print(features[["theme_id", "size", "top_keywords", "avg_sentiment"]].to_string(index=False))

    rice_ranked = rice_score_features(features)
    weighted_ranked = weighted_score_features(features)

    merged = features.merge(weighted_ranked[["theme_id", "weighted_score"]], on="theme_id")
    ai_ranked = ai_score_features(merged)
    ai_model = train_ai_scorer(merged)
    hybrid_ranked = hybrid_score_features(ai_ranked, alpha=0.5)

    theme_to_feature_id = persist_feature_candidates(db_path, run_id, merged)
    print(f"[persistence] wrote {len(theme_to_feature_id)} rows to feature_candidates\n")

    print("\n=== RICE ranking ===")
    print(rice_ranked[["theme_id", "top_keywords", "rice_score"]].to_string(index=False))

    print("\n=== Weighted ranking ===")
    print(weighted_ranked[["theme_id", "top_keywords", "weighted_score"]].to_string(index=False))

    print("\n=== AI ranking ===")
    print(ai_ranked[["theme_id", "top_keywords", "ai_score"]].to_string(index=False))

    print("\n=== Hybrid ranking (alpha=0.5) ===")
    print(hybrid_ranked[["theme_id", "top_keywords", "hybrid_score"]].to_string(index=False))

    all_scores = hybrid_ranked.merge(rice_ranked[["theme_id", "rice_score"]], on="theme_id")
    ranks = rank_table(all_scores)
    print("\n=== Rank table (1 = highest priority) ===")
    print(ranks.to_string(index=False))

    score_specs = [
        ("rice", rice_ranked.merge(ranks[["theme_id", "rice_rank"]], on="theme_id"), "rice_score", "rice_rank"),
        ("weighted", weighted_ranked.merge(ranks[["theme_id", "weighted_rank"]], on="theme_id"), "weighted_score", "weighted_rank"),
        ("ai", ai_ranked.merge(ranks[["theme_id", "ai_rank"]], on="theme_id"), "ai_score", "ai_rank"),
        ("hybrid", hybrid_ranked.merge(ranks[["theme_id", "hybrid_rank"]], on="theme_id"), "hybrid_score", "hybrid_rank"),
    ]
    for method, scored_df, score_col, rank_col in score_specs:
        persist_scores(db_path, run_id, theme_to_feature_id, method, scored_df, score_col, rank_col)
    print(f"[persistence] wrote scores for 4 methods x {len(theme_to_feature_id)} themes\n")

    corr = pairwise_spearman(ranks)
    print("\n=== Pairwise Spearman rank correlation ===")
    print(corr.to_string(index=False))

    disagreement = top_k_disagreement(ranks, k=2)
    print("\n=== Top-2 disagreement (rice_vs_hybrid) ===")
    print(disagreement["rice_vs_hybrid"])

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


if __name__ == "__main__":
    main()
