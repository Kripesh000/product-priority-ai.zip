"""
4-way rank correlation and top-K disagreement diagnostics across
RICE, Weighted, AI, and Hybrid scoring methods.
"""

from itertools import combinations
import pandas as pd
from scipy.stats import spearmanr

METHODS = {
    "rice": "rice_score",
    "weighted": "weighted_score",
    "ai": "ai_score",
    "hybrid": "hybrid_score",
}


def rank_table(scored_df: pd.DataFrame) -> pd.DataFrame:
    """One row per theme, one rank column per method (1 = highest priority)."""
    ranks = pd.DataFrame({"theme_id": scored_df["theme_id"]})
    for method, col in METHODS.items():
        ranks[f"{method}_rank"] = scored_df[col].rank(ascending=False, method="min").astype(int)
    return ranks.sort_values("theme_id").reset_index(drop=True)


def pairwise_spearman(ranks: pd.DataFrame) -> pd.DataFrame:
    """Spearman rank correlation for every pair of the 4 methods."""
    rows = []
    for m1, m2 in combinations(METHODS.keys(), 2):
        corr, pval = spearmanr(ranks[f"{m1}_rank"], ranks[f"{m2}_rank"])
        rows.append({"method_a": m1, "method_b": m2, "spearman_r": corr, "p_value": pval})
    return pd.DataFrame(rows)


def top_k_disagreement(ranks: pd.DataFrame, k: int = 2) -> dict:
    """For each method pair, which themes are in one method's top-K but not the other's."""
    disagreements = {}
    for m1, m2 in combinations(METHODS.keys(), 2):
        top1 = set(ranks.loc[ranks[f"{m1}_rank"] <= k, "theme_id"])
        top2 = set(ranks.loc[ranks[f"{m2}_rank"] <= k, "theme_id"])
        disagreements[f"{m1}_vs_{m2}"] = {
            "only_in_" + m1: sorted(top1 - top2),
            "only_in_" + m2: sorted(top2 - top1),
            "agreed": sorted(top1 & top2),
        }
    return disagreements
