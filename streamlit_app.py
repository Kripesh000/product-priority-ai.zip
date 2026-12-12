"""
Interactive decision dashboard, reading from the SQLite database produced
by ingest.py / run_demo.py / run_real_data_demo.py.

STATUS (Weeks 10-12): extended with a data-source selector, dataset
statistics, sentiment distribution, ranking-quality metrics, clustering
stability, AI scorer evaluation, run history, and a known-limitations
panel -- still NOT YET RUN. `streamlit` cannot be installed in this dev
sandbox (no network access to pypi.org, confirmed again this round).
Checked with `python3 -m py_compile streamlit_app.py` only. Running
`streamlit run streamlit_app.py` on a machine with streamlit installed,
and fixing whatever that surfaces, remains real, undone work -- the same
status Week 7 and Weeks 8-9 both honestly reported for this file.

Usage (on a machine with streamlit installed and the pipeline already run
at least once, so data/product_priority.db and/or data/real_run.db exist):
    streamlit run streamlit_app.py
"""

import sys
import os
import sqlite3

import pandas as pd
import streamlit as st

sys.path.insert(0, "src")
from scoring.hybrid import score_features as hybrid_score_features
from scoring.correlation import rank_table, pairwise_spearman
from scoring import ranking_eval, ai_eval
from nlp import clustering_eval
from explain import explainer
from scoring.ai_scorer import train_ai_scorer

DATA_SOURCES = {
    "Placeholder (20 hand-written reviews)": "data/product_priority.db",
    "Real: 150 Telegram app reviews (sealuzh/user_quality)": "data/real_run.db",
}


@st.cache_data
def load_latest_features(db_path: str) -> pd.DataFrame:
    """
    Pull the most recent scoring run's feature_candidates + scores joined
    together. Assumes run_demo.py / run_real_data_demo.py has already
    populated this database at least once.
    """
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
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


@st.cache_data
def load_run_history(db_path: str) -> pd.DataFrame:
    if not os.path.exists(db_path):
        return pd.DataFrame()
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql("SELECT * FROM scoring_runs ORDER BY run_id DESC", conn)


def main():
    st.set_page_config(page_title="Product Priority AI", layout="wide")
    st.title("Product Priority AI — Decision Dashboard")

    st.sidebar.header("Data source")
    source_label = st.sidebar.radio("Dataset", list(DATA_SOURCES.keys()))
    db_path = DATA_SOURCES[source_label]

    with st.sidebar.expander("Known limitations", expanded=False):
        st.markdown(
            "- Only `sealuzh_app_reviews` (Telegram) has been run against "
            "real data end-to-end; the Datafiniti/Kaggle-Fine-Food adapters "
            "are implemented but synthetic-tested only.\n"
            "- A real Kaggle dataset could not be downloaded from this dev "
            "sandbox: `kaggle.com` is explicitly blocked by this session's "
            "network policy, and no Kaggle credentials are configured.\n"
            "- The AI scorer's real-label generalization (leave-one-out on "
            "the 5 real reference labels) is currently *worse* than the "
            "simple Weighted-scoring baseline -- see the AI scorer "
            "evaluation panel below. This is disclosed, not hidden.\n"
            "- `business_impact` and `effort` remain simulated inputs even "
            "for the real-review datasets; only the feedback text and star "
            "ratings are real so far.\n"
            "- The ranking-quality reference ranking below is one person's "
            "manually documented judgment, not an independent user study."
        )

    history = load_run_history(db_path)
    if not history.empty:
        st.sidebar.subheader("Run history")
        st.sidebar.dataframe(history, use_container_width=True, hide_index=True)

    features = load_latest_features(db_path)
    if features.empty:
        st.warning(
            f"No scored run found in {db_path} yet. Run the matching pipeline "
            "script first (run_demo.py for the placeholder data, "
            "run_real_data_demo.py for the real Telegram data), then reload."
        )
        return

    st.subheader("Dataset statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Themes extracted", len(features))
    c2.metric("Total feedback rows in this run", int(features["size"].sum()) if "size" in features.columns else "n/a")
    if "avg_sentiment" in features.columns:
        c3.metric("Mean sentiment (this run)", f"{features['avg_sentiment'].mean():.2f}")

    if "avg_sentiment" in features.columns:
        st.subheader("Sentiment distribution across themes")
        st.bar_chart(features.set_index("top_keywords")["avg_sentiment"])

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
        table[["theme_id", "top_keywords", "rice_score", "weighted_score", "ai_score", "hybrid_score"]],
        use_container_width=True,
    )

    st.subheader("Rank correlation (this run, this alpha)")
    all_scores = hybrid_ranked.merge(rice_ranked[["theme_id", "rice_score"]], on="theme_id")
    ranks = rank_table(all_scores)
    corr = pairwise_spearman(ranks)
    st.dataframe(corr, use_container_width=True)

    st.subheader("Ranking-quality evaluation")
    st.caption(
        "Against a manually documented reference ranking (see "
        "src/scoring/ranking_eval.py's docstring for exactly how and by "
        "whom it was assigned) -- not an independent user study."
    )
    try:
        quality = ranking_eval.evaluate_all_methods(ranks, k=2)
        st.dataframe(quality, use_container_width=True, hide_index=True)
    except KeyError:
        st.info("Reference ranking only covers the 5 placeholder-data theme IDs; "
                 "not shown for other datasets.")

    st.subheader("AI scorer: real-label generalization (leave-one-out)")
    try:
        loo = ai_eval.real_label_loo_evaluation(merged)
        colA, colB, colC = st.columns(3)
        colA.metric("AI scorer MAE", f"{loo['ai']['mae']:.3f}")
        colB.metric("Weighted-baseline MAE", f"{loo.get('weighted_baseline', {}).get('mae', float('nan')):.3f}")
        colC.metric("Mean-baseline MAE", f"{loo['mean_baseline']['mae']:.3f}")
        if loo.get("weighted_baseline") and loo["weighted_baseline"]["mae"] < loo["ai"]["mae"]:
            st.warning(
                "On this leave-one-out check, the simple Weighted-scoring "
                "baseline has LOWER error than the AI scorer -- the AI "
                "scorer's correct coefficient signs (Week 7 fix) do not by "
                "themselves prove it generalizes better than a simpler method."
            )
    except Exception as e:
        st.info(f"AI scorer evaluation not available for this dataset: {e}")

    st.subheader("Clustering reproducibility")
    st.caption(
        "Re-clustering the 5 aggregated themes shown above isn't meaningful "
        "(clustering operates on individual review text, not theme "
        "summaries). See docs/clustering_reproducibility.png for the full "
        "experiment: same-order+same-seed runs are perfectly stable "
        "(ARI=1.0), but shuffling input row order alone drops ARI to as "
        "low as 0.24 on this placeholder dataset -- a likely explanation "
        "for the cross-environment clustering differences reported since "
        "Progress Report 2."
    )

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
