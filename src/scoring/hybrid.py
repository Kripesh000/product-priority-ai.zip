"""
Hybrid scorer: calibrated blend of the normalized traditional Weighted score
(domain-grounded prior) and the AI scorer's output.

hybrid_score = alpha * weighted_score_norm + (1 - alpha) * ai_score

alpha defaults to 0.5 (equal trust). Exposed as a parameter so the planned
Streamlit dashboard (Milestone 5) can later expose it as a slider.
"""

import pandas as pd


def _normalize(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span == 0:
        return series.apply(lambda _: 0.5)
    return (series - series.min()) / span


def score_features(features: pd.DataFrame, alpha: float = 0.5) -> pd.DataFrame:
    """
    features must already contain 'weighted_score' and 'ai_score' columns
    (i.e. run after both scoring/weighted.py and scoring/ai_scorer.py).
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    df = features.copy()
    w_norm = _normalize(df["weighted_score"])
    df["hybrid_score"] = alpha * w_norm + (1 - alpha) * df["ai_score"]
    return df.sort_values("hybrid_score", ascending=False).reset_index(drop=True)
