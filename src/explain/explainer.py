"""
Explainable ranking engine.

STATUS (Week 7): adds an optional shap.LinearExplainer path. Since `shap`
cannot be installed in this dev sandbox (no network access), only the
FALLBACK path (leave-one-feature-out perturbation, unchanged from Progress
Report 2) has actually been exercised here. The SHAP branch is written
against shap's documented LinearExplainer API and guarded by a try/except
ImportError so it degrades safely, but it still needs to be run once on a
machine with `shap` installed before it can be called verified.

For RICE, Weighted, and Hybrid, the explanation is an exact decomposition
of the scoring formula itself (no approximation needed).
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


def _shap_available() -> bool:
    try:
        import shap  # noqa: F401
        return True
    except ImportError:
        return False


def explain_ai_perturbation(df: pd.DataFrame, model, row_idx: int) -> List[str]:
    """
    Leave-one-feature-out perturbation attribution (dependency-free fallback).

    row is cast to float explicitly: when every FEATURE_COLUMNS value for
    this row happens to be a whole number, pandas infers an int64 Series,
    and assigning a float column mean into it then raises
    pandas.errors.LossySetitemError under pandas 2.x's stricter dtype
    rules. This surfaced only once real data (Weeks 8-9) produced a row
    where that all-integer condition actually occurred -- the 20-row
    placeholder never happened to trigger it.
    """
    row = df.loc[row_idx, FEATURE_COLUMNS].astype(float).copy()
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


def explain_ai_shap(df: pd.DataFrame, model, row_idx: int) -> List[str]:
    """
    SHAP-based attribution for the (linear) AI scorer, using shap's
    LinearExplainer. NOT YET RUN in this sandbox -- shap isn't installable
    here (no network). Written against shap's documented API; needs to be
    executed on a machine with shap installed before it's verified.
    """
    import shap  # raises ImportError here; caller should catch and fall back

    background = df[FEATURE_COLUMNS]
    explainer = shap.LinearExplainer(model, background)
    row = df.loc[[row_idx], FEATURE_COLUMNS]
    shap_values = explainer.shap_values(row)[0]

    contributions = list(zip(FEATURE_COLUMNS, shap_values))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return [f"{col}: {val:+.3f} SHAP contribution to AI score" for col, val in contributions]


def explain_ai(df: pd.DataFrame, model, row_idx: int) -> List[str]:
    """
    Preferred entry point: use real SHAP if available, otherwise fall back
    to perturbation attribution. Callers that don't care which ran should
    use this; callers writing tests/reports that need to know which path
    actually executed should call the two functions above directly.
    """
    if _shap_available():
        try:
            return explain_ai_shap(df, model, row_idx)
        except Exception:
            pass  # fall through to perturbation on any SHAP runtime failure
    return explain_ai_perturbation(df, model, row_idx)


def representative_quote(theming_df: pd.DataFrame, theme_id) -> str:
    """Pull one example cleaned review text from the theme as a grounding quote."""
    match = theming_df[theming_df["theme_id"] == theme_id]
    if match.empty:
        return ""
    return match["clean_text"].iloc[0]
