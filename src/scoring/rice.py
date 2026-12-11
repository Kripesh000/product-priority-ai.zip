<<<<<<< HEAD
"""Traditional RICE scoring: Reach x Impact x Confidence / Effort."""
=======
"""
Traditional RICE scoring: Reach x Impact x Confidence / Effort.
"""
>>>>>>> origin/main

import pandas as pd


def rice_score(reach: float, impact: float, confidence: float, effort: float) -> float:
    if effort <= 0:
        raise ValueError("effort must be > 0")
    return (reach * impact * confidence) / effort


def score_features(features: pd.DataFrame) -> pd.DataFrame:
<<<<<<< HEAD
=======
    """
    features must have columns: reach, impact, confidence, effort
    Returns features with an added 'rice_score' column, sorted descending.
    """
>>>>>>> origin/main
    df = features.copy()
    df["rice_score"] = df.apply(
        lambda r: rice_score(r["reach"], r["impact"], r["confidence"], r["effort"]),
        axis=1,
    )
    return df.sort_values("rice_score", ascending=False).reset_index(drop=True)
