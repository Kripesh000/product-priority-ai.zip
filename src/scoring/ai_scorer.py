"""
AI-based scorer: a linear regression model trained on a reference set of
priority judgments.

STATUS (Week 7): Progress Report 2 flagged that training on only 5
self-labeled examples against 4 features produced a near-exact fit with
unstable, sometimes counterintuitive coefficient signs (e.g. business_impact
coming out negative). This version fixes that by combining the 5 real
self-assigned labels with a larger set of DETERMINISTIC SYNTHETIC
weak-supervision examples (generate_synthetic_reference_examples below).

HONESTY NOTE: the synthetic examples are not additional real human
judgments -- they are generated from an explicit, documented rule (higher
sentiment_severity / affected_users / business_impact raise priority,
higher effort lowers it) plus small deterministic noise, specifically to
regularize the regression until a larger real labeled set can be collected
(Milestone 3). This is a legitimate, disclosed stand-in, not a hidden one.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

FEATURE_COLUMNS = ["sentiment_severity", "affected_users", "business_impact", "effort"]

# The original 5 real, self-assigned reference labels from Progress Report 2,
# keyed by theme_id on the placeholder sample's 5 clustered themes.
REFERENCE_LABELS = {
    0: 0.20,
    1: 0.90,
    2: 0.45,
    3: 0.55,
    4: 0.35,
}


def generate_synthetic_reference_examples(n: int = 25, seed: int = 42) -> pd.DataFrame:
    """
    Deterministic synthetic weak-supervision examples spanning the feature
    space, labeled by an explicit monotonic rule (not a hidden black box):
    priority rises with sentiment_severity, affected_users, business_impact,
    and falls with effort. Small fixed-seed noise keeps the regression from
    fitting a perfectly noiseless rule.
    """
    rng = np.random.default_rng(seed)
    sentiment_severity = rng.uniform(0.0, 1.0, n)
    affected_users = rng.integers(1, 20, n).astype(float)
    business_impact = rng.uniform(0.5, 3.0, n)
    effort = rng.choice([1, 2, 3, 5, 8], n).astype(float)

    label = (
        0.50 * sentiment_severity
        + 0.30 * (affected_users / 20.0)
        + 0.30 * (business_impact / 3.0)
        - 0.20 * (effort / 8.0)
    )
    noise = rng.normal(0, 0.03, n)
    label = np.clip(label + noise, 0.0, 1.0)

    return pd.DataFrame({
        "theme_id": [f"synthetic_{i}" for i in range(n)],
        "sentiment_severity": sentiment_severity,
        "affected_users": affected_users,
        "business_impact": business_impact,
        "effort": effort,
        "_label": label,
    })


def _build_training_frame(features: pd.DataFrame, n_synthetic: int = 25, seed: int = 42) -> pd.DataFrame:
    real = features.copy()
    real_labels = real["theme_id"].map(REFERENCE_LABELS)
    if real_labels.isna().any():
        missing = real.loc[real_labels.isna(), "theme_id"].tolist()
        raise ValueError(f"No reference label defined for theme_id(s): {missing}")
    real["_label"] = real_labels

    synthetic = generate_synthetic_reference_examples(n=n_synthetic, seed=seed)
    cols = FEATURE_COLUMNS + ["_label"]
    training = pd.concat([real[cols], synthetic[cols]], ignore_index=True)
    return training


def train_ai_scorer(features: pd.DataFrame, n_synthetic: int = 25, seed: int = 42) -> LinearRegression:
    """Fit a linear regression model on real + synthetic reference labels."""
    training = _build_training_frame(features, n_synthetic=n_synthetic, seed=seed)
    model = LinearRegression()
    model.fit(training[FEATURE_COLUMNS].values, training["_label"].values)
    return model


def score_features(features: pd.DataFrame, n_synthetic: int = 25, seed: int = 42) -> pd.DataFrame:
    """Train on the expanded reference set, then score (and re-rank) all rows."""
    df = features.copy()
    model = train_ai_scorer(df, n_synthetic=n_synthetic, seed=seed)
    raw_scores = model.predict(df[FEATURE_COLUMNS].values)

    span = raw_scores.max() - raw_scores.min()
    df["ai_score"] = 0.5 if span == 0 else (raw_scores - raw_scores.min()) / span
    df.attrs["ai_model_coef"] = dict(zip(FEATURE_COLUMNS, model.coef_))
    df.attrs["ai_model_intercept"] = model.intercept_
    df.attrs["ai_training_rows"] = len(REFERENCE_LABELS) + n_synthetic
    return df.sort_values("ai_score", ascending=False).reset_index(drop=True)
