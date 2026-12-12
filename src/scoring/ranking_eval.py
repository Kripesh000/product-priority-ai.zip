"""
Weeks 10-12: independent ranking-quality evaluation, in response to the
Progress Report 2 / Week 7 concern that measuring agreement between RICE,
Weighted, AI, and Hybrid (Spearman correlation) never established which
method actually produces BETTER priorities.

HONESTY NOTE ON THE REFERENCE RANKING: there is no independent user study
or real product-manager panel behind this project. The reference ranking
used below (REFERENCE_RANKING_PLACEHOLDER) was manually assigned by me
(the AI assistant working on this project with the student), by reading
the 20 placeholder reviews' actual text and ranking the 5 resulting themes
by: (1) whether the complaint describes a functional bug/failure
(crashes, broken search) vs. a feature request (dark mode, CSV export,
offline mode) -- bugs ranked above feature requests; (2) how many of the
20 reviews mention the issue; (3) whether the review text itself signals
severity/frequency ("constantly", "months now", "five times today").
This is NOT an independent reference standard -- it is one person's
documented, disclosed, qualitative judgment call, produced by reading
text rather than reusing any of the project's own numeric scoring
formulas. Treat every metric below as "agreement with one disclosed
opinion," not "proof of correctness." This exact limitation is repeated
in Progress Report 4.
"""

from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

# 1 = highest priority. Documented reasoning: see module docstring.
REFERENCE_RANKING_PLACEHOLDER = {
    1: 1,  # photo upload crashes -- functional bug, most-mentioned (6/20), "constantly"/"months"
    4: 2,  # search broken/irrelevant -- functional bug, 3/20 mentions
    2: 3,  # dark mode -- popular feature request, 5/20 mentions, not broken
    0: 4,  # CSV export -- feature request, 4/20 mentions
    3: 5,  # offline mode -- feature request, fewest mentions (2/20)
}


def _dcg(relevances):
    relevances = np.asarray(relevances, dtype=float)
    discounts = np.log2(np.arange(2, len(relevances) + 2))
    return float(np.sum(relevances / discounts))


def ndcg_at_k(predicted_rank_by_theme: dict, reference_rank_by_theme: dict, k: int) -> float:
    """
    NDCG@K: how well the predicted top-K ordering matches reference
    priority, with relevance = (n_themes - reference_rank) so the
    reference's #1 theme has the highest relevance.
    """
    n = len(reference_rank_by_theme)
    relevance = {t: n - r for t, r in reference_rank_by_theme.items()}

    predicted_order = sorted(predicted_rank_by_theme, key=lambda t: predicted_rank_by_theme[t])[:k]
    actual_dcg = _dcg([relevance[t] for t in predicted_order])

    ideal_order = sorted(reference_rank_by_theme, key=lambda t: reference_rank_by_theme[t])[:k]
    ideal_dcg = _dcg([relevance[t] for t in ideal_order])

    return float(actual_dcg / ideal_dcg) if ideal_dcg > 0 else float("nan")


def precision_recall_at_k(predicted_rank_by_theme: dict, reference_rank_by_theme: dict, k: int) -> dict:
    predicted_top_k = set(sorted(predicted_rank_by_theme, key=lambda t: predicted_rank_by_theme[t])[:k])
    reference_top_k = set(sorted(reference_rank_by_theme, key=lambda t: reference_rank_by_theme[t])[:k])
    hits = len(predicted_top_k & reference_top_k)
    return {
        "precision_at_k": hits / k,
        "recall_at_k": hits / len(reference_top_k) if reference_top_k else float("nan"),
        "overlap": sorted(predicted_top_k & reference_top_k),
    }


def kendalls_tau(predicted_rank_by_theme: dict, reference_rank_by_theme: dict) -> dict:
    themes = sorted(reference_rank_by_theme)
    tau, pval = kendalltau(
        [predicted_rank_by_theme[t] for t in themes],
        [reference_rank_by_theme[t] for t in themes],
    )
    return {"tau": float(tau), "p_value": float(pval)}


def evaluate_all_methods(rank_table: pd.DataFrame, reference_rank_by_theme: dict = None, k: int = 2) -> pd.DataFrame:
    """
    rank_table: output of scoring.correlation.rank_table (columns
    theme_id, rice_rank, weighted_rank, ai_rank, hybrid_rank).
    Returns one row per method with NDCG@k, Precision@k, Recall@k, and
    Kendall's Tau against the disclosed reference ranking.
    """
    reference_rank_by_theme = reference_rank_by_theme or REFERENCE_RANKING_PLACEHOLDER
    methods = [c.replace("_rank", "") for c in rank_table.columns if c.endswith("_rank")]
    rows = []
    for method in methods:
        predicted = dict(zip(rank_table["theme_id"], rank_table[f"{method}_rank"]))
        pr = precision_recall_at_k(predicted, reference_rank_by_theme, k)
        tau = kendalls_tau(predicted, reference_rank_by_theme)
        rows.append({
            "method": method,
            f"ndcg_at_{k}": ndcg_at_k(predicted, reference_rank_by_theme, k),
            f"precision_at_{k}": pr["precision_at_k"],
            f"recall_at_{k}": pr["recall_at_k"],
            "kendall_tau": tau["tau"],
            "kendall_p": tau["p_value"],
        })
    return pd.DataFrame(rows).sort_values(f"ndcg_at_{k}", ascending=False).reset_index(drop=True)


def rank_stability(score_fn, features: pd.DataFrame, score_col: str, n_runs: int = 3) -> dict:
    """
    Sanity check: re-running the same deterministic scoring function on
    the same input should always produce the same ranking. Not a deep
    experiment, but a cheap, concrete, verifiable reproducibility claim
    per theme_id ordering.
    """
    orderings = []
    for _ in range(n_runs):
        result = score_fn(features.copy())
        orderings.append(tuple(result.sort_values(score_col, ascending=False)["theme_id"]))
    return {
        "n_runs": n_runs,
        "all_identical_order": len(set(orderings)) == 1,
        "orderings": orderings,
    }
