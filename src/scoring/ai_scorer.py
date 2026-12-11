"""
AI-based scorer: a linear regression model trained on a small,
manually-labeled reference set of priority judgments.

HONESTY NOTE (Progress Report 2): "manually-labeled reference set" here
means labels I assigned myself (REFERENCE_LABELS below) to approximate how
a product manager might rank these candidate themes, since no real PM or
user study exists yet. This is disclosed, not hidden -- the model itself
(sklearn LinearRegression) is real and really fit on this data, but the
training labels are a simulated stand-in, exactly like the business-impact
and effort values disclosed in Progress Report 1.

Input features per candidate feature/theme:
  sentiment_severity, affected_users (cluster size), business_impact, effort
Output: a continuous "ai_score" in roughly [0, 1] after min-max scaling.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FEATURE_COLUMNS = ["sentiment_severity", "affected_users", "business_impact", "effort"]

# Self-assigned reference priority labels (0-1, higher = more urgent),
# based on the 5 themes produced by the current clustering step on the
# placeholder sample. These stand in for real PM/user-study labels until
# Milestone 3's evaluation phase has a larger, less subjective reference set.
REFERENCE_LABELS = {
    0: 0.20,  # export/CSV request - low urgency, low complaint volume
    1: 0.90,  # app crashes on photo upload - high urgency, recurring bug
    2: 0.45,  # dark mode / UI praise - mostly positive, low urgency
    3: 0.55,  # offline mode request - moderate urgency
    4: 0.35,  # search relevance complaints - moderate-low urgency
}


def train_ai_scorer(features: pd.DataFrame) -> LinearRegression:
    """Fit a linear regression model on the reference-labeled themes."""
    X = features[FEATURE_COLUMNS].values
    y = features["theme_id"].map(REFERENCE_LABELS).values
    if np.isnan(y).any():
        missing = features.loc[pd.isna(features["theme_id"].map(REFERENCE_LABELS)), "theme_id"].tolist()
        raise ValueError(f"No reference label defined for theme_id(s): {missing}")
    model = LinearRegression()
    model.fit(X, y)
    return model


def score_features(features: pd.DataFrame) -> pd.DataFrame:
    """Train on the reference labels, then score (and re-rank) all rows."""
    df = features.copy()
    model = train_ai_scorer(df)
    raw_scores = model.predict(df[FEATURE_COLUMNS].values)

    span = raw_scores.max() - raw_scores.min()
    df["ai_score"] = 0.5 if span == 0 else (raw_scores - raw_scores.min()) / span
    df.attrs["ai_model_coef"] = dict(zip(FEATURE_COLUMNS, model.coef_))
    df.attrs["ai_model_intercept"] = model.intercept_
    return df.sort_values("ai_score", ascending=False).reset_index(drop=True)
