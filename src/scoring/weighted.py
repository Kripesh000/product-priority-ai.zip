"""
Traditional weighted scoring: a linear combination of normalized factors.
Default weights sum to 1.0 and can be adjusted per business priorities.

Weeks 10-12: removed an accidental duplicated module docstring, a
duplicated "effort" key in DEFAULT_WEIGHTS, and a duplicated function body
in score_features() (the same harmless-but-real copy/concatenation defect
pattern independently found and fixed in run_demo.py in Week 7 and
clean_text() in Weeks 8-9 -- this is the third time this exact pattern has
turned up in this codebase, which is itself worth flagging rather than
just silently fixing again; see Progress Report 4).
"""

import pandas as pd

DEFAULT_WEIGHTS = {
    "affected_users": 0.35,
    "business_impact": 0.35,
    "sentiment_severity": 0.15,
    "effort": -0.15,  # negative: higher effort should lower priority
}


def _normalize(series: pd.Series) -> pd.Series:
    span = series.max() - series.min()
    if span == 0:
        return series.apply(lambda _: 0.5)
    return (series - series.min()) / span


def score_features(features: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    """features must have columns: affected_users, business_impact, sentiment_severity, effort."""
    weights = weights or DEFAULT_WEIGHTS
    df = features.copy()
    norm = pd.DataFrame({col: _normalize(df[col]) for col in weights.keys()})
    df["weighted_score"] = sum(norm[col] * w for col, w in weights.items())
    return df.sort_values("weighted_score", ascending=False).reset_index(drop=True)
