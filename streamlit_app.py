"""
Interactive decision dashboard, reading from the SQLite database produced
by ingest.py / run_demo.py.

STATUS (Week 7): written but NOT YET RUN -- `streamlit` is not installed
in this dev sandbox (no network access to install it). This file has been
checked for obvious import/logic errors by reading it carefully, but
"reads correctly" and "runs correctly" are different claims, and only the
first one is true here. Running `streamlit run streamlit_app.py` on a
machine with streamlit installed, and fixing whatever that surfaces, is
real remaining work for Milestone 5 -- not a finished deliverable yet.

Usage (on a machine with streamlit installed and the pipeline already run
at least once, so data/product_priority.db exists):
    streamlit run streamlit_app.py
"""

import sys
import sqlite3

import pandas as pd
import streamlit as st

sys.path.insert(0, "src")
from scoring.hybrid import score_features as hybrid_score_features
from scoring.correlation import rank_table, pairwise_spearman
from explain import explainer
from scoring.ai_scorer import train_ai_scorer

DB_PATH = "data/product_priority.db"


@st.cache_data
def load_latest_features() -> pd.DataFrame:
    """
    Pull the most recent scoring run's feature_candidates + scores joined
    together. Assumes run_demo.py (or ingest.py + a scoring run) has
    already populated the database at least once.
    """
    with sqlite3.connect(DB_PATH) as conn:
        latest_run = pd.read_sql(
            "SELECT run_id FROM scoring_runs ORDER BY run_id DESC LIMIT 1", conn
        )
        if latest_run.empty:
            return pd.DataFrame()
        run_id = int(latest_run.iloc[0]["run_id"])

        features = pd.read_sql(
            "SELECT * FROM feature_candidates WHERE run_id = ?", conn, params=(run_id,)
        )
        clusters = pd.read_sql(
            "SELECT * FROM clusters WHERE run_id = ?", conn, params=(run_id,)
        )
    if features.empty:
        return pd.DataFrame()
    return features.merge(clusters, on=["theme_id", "run_id"], how="left")


def main():
    st.set_page_config(page_title="Product Priority AI", layout="wide")
    st.title("Product Priority AI — Decision Dashboard")

    features = load_latest_features()
    if features.empty:
        st.warning(
            "No scored run found in data/product_priority.db yet. "
            "Run `python run_demo.py` at least once first, then reload this page."
        )
        return

    st.sidebar.header("Hybrid blend")
    alpha = st.sidebar.slider(
        "Weighted vs. AI trust (alpha)", min_value=0.0, max_value=1.0, value=0.5, step=0.05,
        help="1.0 = pure Weighted Scoring, 0.0 = pure AI scorer.",
    )

    # Re-derive the four scores at the chosen alpha so the slider is live,
    # not baked into whatever was last written to SQLite.
    from scoring.rice import score_features as rice_score_features
    from scoring.weighted import score_features as weighted_score_features
    from scoring.ai_scorer import score_features as ai_score_features

    rice_ranked = rice_score_features(features)
    weighted_ranked = weighted_score_features(features)
    merged = features.merge(weighted_ranked[["theme_id", "weighted_score"]], on="theme_id")
    ai_ranked = ai_score_features(merged)
    hybrid_ranked = hybrid_score_features(ai_ranked, alpha=alpha)

    st.subheader("4-way ranking")
    display_cols = ["theme_id", "top_keywords", "rice_score"]
    table = hybrid_ranked.merge(rice_ranked[display_cols], on="theme_id")
    st.dataframe(
        table.assign(
        top_keywords=table["top_keywords"]
        if "top_keywords" in table.columns
        else next(
            (table[c] for c in ("keywords", "top_terms", "cluster_keywords", "theme_label") if c in table.columns),
            table["theme_id"].map(
                candidates.drop_duplicates("theme_id").set_index("theme_id")["top_keywords"]
            )
            if "candidates" in locals() and "top_keywords" in candidates.columns and "theme_id" in table.columns
            else "",
        )
    )[[
        c
        for c in ("theme_id", "top_keywords", "rice_score", "weighted_score", "ai_score", "hybrid_score")
        if c in table.columns or c == "top_keywords"
    ]],
        use_container_width=True,
    )

    st.subheader("Rank correlation (this run, this alpha)")
    all_scores = hybrid_ranked.merge(rice_ranked[["theme_id", "rice_score"]], on="theme_id")
    ranks = rank_table(all_scores)
    corr = pairwise_spearman(ranks)
    st.dataframe(corr, use_container_width=True)

    st.subheader("Per-feature explanation drill-down")
    theme_options = hybrid_ranked["theme_id"].tolist()
    selected_theme = st.selectbox("Pick a theme to explain", theme_options)

    ai_model = train_ai_scorer(merged)
    row_idx = merged.index[merged["theme_id"] == selected_theme][0]

    rice_row = rice_ranked[rice_ranked["theme_id"] == selected_theme].iloc[0]
    weighted_row = weighted_ranked[weighted_ranked["theme_id"] == selected_theme].iloc[0]
    hybrid_row = hybrid_ranked[hybrid_ranked["theme_id"] == selected_theme].iloc[0]

    st.text(explainer.explain_rice(rice_row))
    st.text(explainer.explain_weighted(
        weighted_row,
        {"affected_users": 0.35, "business_impact": 0.35, "sentiment_severity": 0.15, "effort": -0.15},
    ))
    st.text(explainer.explain_hybrid(hybrid_row, alpha=alpha))
    for line in explainer.explain_ai(merged, ai_model, row_idx):
        st.text(f"AI factor -> {line}")


if __name__ == "__main__":
    main()
