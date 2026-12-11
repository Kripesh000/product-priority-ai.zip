"""
Theme extraction: groups cleaned feedback text into candidate feature/issue
clusters using TF-IDF + KMeans. Cluster size is used later as a proxy for
"number of affected users" in the scoring stage.
"""

from typing import List
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


def extract_themes(df: pd.DataFrame, n_clusters: int = 5, random_state: int = 42) -> pd.DataFrame:
<<<<<<< HEAD
=======
    """
    Cluster df['clean_text'] into n_clusters themes.
    Returns df with an added 'theme_id' column and, separately, the top
    keywords per theme for labeling.
    """
>>>>>>> origin/main
    df = df.copy()
    vectorizer = TfidfVectorizer(max_features=200, stop_words="english")
    X = vectorizer.fit_transform(df["clean_text"])

<<<<<<< HEAD
    n_clusters = min(n_clusters, len(df))
=======
    n_clusters = min(n_clusters, len(df))  # can't have more clusters than rows
>>>>>>> origin/main
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df["theme_id"] = km.fit_predict(X)

    terms = vectorizer.get_feature_names_out()
    theme_keywords = {}
    for i, center in enumerate(km.cluster_centers_):
        top_idx = center.argsort()[::-1][:5]
        theme_keywords[i] = [terms[j] for j in top_idx]

    df.attrs["theme_keywords"] = theme_keywords
    return df


def summarize_themes(df: pd.DataFrame) -> pd.DataFrame:
<<<<<<< HEAD
=======
    """Produce one row per theme: size (affected-user proxy) and top keywords."""
>>>>>>> origin/main
    keywords = df.attrs.get("theme_keywords", {})
    rows: List[dict] = []
    for theme_id, group in df.groupby("theme_id"):
        rows.append({
            "theme_id": theme_id,
            "size": len(group),
            "top_keywords": ", ".join(keywords.get(theme_id, [])),
            "example_review": group["clean_text"].iloc[0],
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)
<<<<<<< HEAD
=======


if __name__ == "__main__":
    import sys
    sys.path.insert(0, "src")
    from preprocessing.clean import load_feedback, clean_feedback

    raw = load_feedback("data/sample/sample_feedback.csv")
    cleaned = clean_feedback(raw)
    themed = extract_themes(cleaned, n_clusters=5)
    print(summarize_themes(themed).to_string(index=False))
>>>>>>> origin/main
