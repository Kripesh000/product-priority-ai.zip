"""
Weeks 10-12: measures KMeans clustering stability, in response to the
Progress Report 2 / Week 7 finding that clustering produced different
theme groupings across environments despite a fixed random_state.

A fixed random_state controls KMeans' own internal randomness (centroid
initialization), but it does NOT guarantee the same result across:
  - different row orderings of the same input data
  - different library/environment versions (the original cross-machine
    finding -- not something this module can test directly, since it only
    has this one environment, but row-order and multi-seed sensitivity are
    real, measurable proxies for the same underlying fragility)

This module runs extract_themes repeatedly under controlled perturbations
and reports the Adjusted Rand Index (ARI) between pairs of runs. ARI is
1.0 for identical clusterings, ~0.0 for random/independent ones, so it
directly answers "how stable are the theme groupings" rather than just
re-asserting a fixed seed was used.
"""

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .theming import extract_themes


def repeated_same_order_runs(df: pd.DataFrame, n_clusters: int = 5, n_runs: int = 5, random_state: int = 42) -> dict:
    """
    Same data, same row order, same random_state, run n_runs times.
    This is the strongest-possible stability test: if ARI isn't 1.0 here,
    something about the pipeline itself (not just KMeans' seeding) is
    non-deterministic.
    """
    labelings = []
    for _ in range(n_runs):
        themed = extract_themes(df, n_clusters=n_clusters, random_state=random_state)
        labelings.append(themed["theme_id"].values)

    pairwise_ari = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            pairwise_ari.append(adjusted_rand_score(labelings[i], labelings[j]))

    return {
        "n_runs": n_runs,
        "all_identical": all(a == 1.0 for a in pairwise_ari),
        "pairwise_ari": pairwise_ari,
        "min_ari": min(pairwise_ari) if pairwise_ari else float("nan"),
    }


def row_order_sensitivity(df: pd.DataFrame, n_clusters: int = 5, n_shuffles: int = 5, random_state: int = 42, shuffle_seed: int = 123) -> dict:
    """
    Same data, same random_state, but the INPUT ROW ORDER is shuffled
    before clustering. Measures whether theme assignments are stable to
    something that has nothing to do with KMeans' own random_state --
    a plausible, testable stand-in for "something about the environment
    changed the effective input ordering" (e.g. file read order, pandas
    version differences in groupby/sort stability).
    """
    import numpy as np
    rng = np.random.default_rng(shuffle_seed)

    baseline = extract_themes(df, n_clusters=n_clusters, random_state=random_state)
    baseline_labels_by_text = dict(zip(baseline["clean_text"], baseline["theme_id"]))

    pairwise_ari = []
    for _ in range(n_shuffles):
        shuffled = df.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)
        themed = extract_themes(shuffled, n_clusters=n_clusters, random_state=random_state)
        # realign by clean_text so ARI compares the same rows regardless of order
        aligned_labels = themed.set_index("clean_text")["theme_id"]
        common = [t for t in baseline["clean_text"] if t in aligned_labels.index]
        a = [baseline_labels_by_text[t] for t in common]
        b = [aligned_labels.loc[t] if not isinstance(aligned_labels.loc[t], pd.Series) else aligned_labels.loc[t].iloc[0] for t in common]
        pairwise_ari.append(adjusted_rand_score(a, b))

    return {
        "n_shuffles": n_shuffles,
        "pairwise_ari": pairwise_ari,
        "min_ari": min(pairwise_ari) if pairwise_ari else float("nan"),
        "mean_ari": sum(pairwise_ari) / len(pairwise_ari) if pairwise_ari else float("nan"),
    }


def random_state_sensitivity(df: pd.DataFrame, n_clusters: int = 5, seeds=(0, 1, 42, 99, 2024)) -> dict:
    """
    Same data, same row order, DIFFERENT KMeans random_state values.
    This is the one source of variation a fixed random_state is actually
    designed to eliminate -- used here as a contrast case: if ARI is much
    lower here than in repeated_same_order_runs, that confirms the fixed
    seed genuinely matters, which is useful context for interpreting why
    a different environment (with no seed difference, just library/version
    differences) still produced different clusters in Progress Report 2.
    """
    labelings = {}
    for seed in seeds:
        themed = extract_themes(df, n_clusters=n_clusters, random_state=seed)
        labelings[seed] = themed["theme_id"].values

    pairwise_ari = []
    seed_list = list(seeds)
    for i in range(len(seed_list)):
        for j in range(i + 1, len(seed_list)):
            pairwise_ari.append(adjusted_rand_score(labelings[seed_list[i]], labelings[seed_list[j]]))

    return {
        "seeds": seed_list,
        "pairwise_ari": pairwise_ari,
        "min_ari": min(pairwise_ari) if pairwise_ari else float("nan"),
        "mean_ari": sum(pairwise_ari) / len(pairwise_ari) if pairwise_ari else float("nan"),
    }
