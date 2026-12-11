"""Traditional weighted scoring: a linear combination of normalized factors."""

import pandas as pd

DEFAULT_WEIGHTS = {
    "affected_users": 0.35,
    "business_impact": 0.35,
    "sentiment_severity": 0.15,
    "effort": -0.15,
}


def _normalize(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span == 0:
        return series.apply(lambda _: 0.5)
    return (series - series.min()) / span


def score_features(features: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    weights = weights or DEFAULT_WEIGHTS
    df = features.copy()
    norm = pd.DataFrame({col: _normalize(df[col]) for col in weights.keys()})
    df["weighted_score"] = sum(norm[col] * w for col, w in weights.items())
    return df.sort_values("weighted_score", ascending=False).reset_index(drop=True)
