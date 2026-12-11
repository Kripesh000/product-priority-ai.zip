"""
Explainable ranking engine.

HONESTY NOTE (Progress Report 2): the proposal/roadmap called for SHAP-based
attribution for the AI scorer. The `shap` package cannot be installed in
this dev sandbox (no network access), so this module implements
leave-one-feature-out PERTURBATION attribution instead -- a standard,
dependency-free approximation of the same idea (how much does the score
move when one input is replaced by the population mean?). Swapping in real
SHAP once the package is installable is a one-function change, noted in
Next Steps.

For RICE, Weighted, and Hybrid, the explanation is an exact decomposition
of the scoring formula itself (no approximation needed, since those
formulas are fully transparent by construction).
"""

from typing import List
import pandas as pd
from scoring.ai_scorer import FEATURE_COLUMNS


def explain_rice(row: pd.Series) -> str:
    return (
        f"RICE = (Reach {row['reach']:.0f} x Impact {row['impact']:.2f} x "
        f"Confidence {row['confidence']:.2f}) / Effort {row['effort']:.0f} "
        f"= {row['rice_score']:.2f}"
    )


def explain_weighted(row: pd.Series, weights: dict) -> str:
    terms = ", ".join(f"{k}={v:+.2f}" for k, v in weights.items())
    return f"Weighted = sum(normalized_factor * weight) over ({terms}) = {row['weighted_score']:.3f}"


def explain_hybrid(row: pd.Series, alpha: float) -> str:
    return (
        f"Hybrid = {alpha:.2f} * Weighted_norm + {1 - alpha:.2f} * AI_score "
        f"= {row['hybrid_score']:.3f}"
    )


def explain_ai_perturbation(df: pd.DataFrame, model, row_idx: int) -> List[str]:
    """
    Leave-one-feature-out perturbation attribution: for the given row,
    replace each feature in turn with the column mean, re-predict, and
    report how much the score drops (a positive drop = that feature was
    pushing the score up).
    """
    row = df.loc[row_idx, FEATURE_COLUMNS].copy()
    means = df[FEATURE_COLUMNS].mean()
    base_pred = model.predict([row.values])[0]

    contributions = []
    for col in FEATURE_COLUMNS:
        perturbed = row.copy()
        perturbed[col] = means[col]
        perturbed_pred = model.predict([perturbed.values])[0]
        delta = base_pred - perturbed_pred
        contributions.append((col, delta))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return [f"{col}: {delta:+.3f} contribution to AI score" for col, delta in contributions]


def representative_quote(theming_df: pd.DataFrame, theme_id: int) -> str:
    """Pull one example cleaned review text from the theme as a grounding quote."""
    match = theming_df[theming_df["theme_id"] == theme_id]
    if match.empty:
        return ""
    return match["clean_text"].iloc[0]
