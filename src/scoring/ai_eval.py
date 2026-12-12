"""
Weeks 10-12: honest evaluation of the AI scorer's generalization, in
response to the Progress Report 2 / Week 7 concern that "coefficient signs
look correct" is not evidence of real-world generalization.

THE CORE HONESTY PROBLEM THIS MODULE IS DESIGNED AROUND: the AI scorer has
only 5 real, self-assigned reference labels (REFERENCE_LABELS in
ai_scorer.py) -- there is no independent, larger, real-labeled dataset.
Training on a held-out split of the 25+ SYNTHETIC examples and evaluating
on the rest would mostly just test whether a linear regression can recover
the known linear rule it was generated from -- not whether the model
generalizes to real human judgments. That check is included below
(`synthetic_recovery_check`) but is explicitly labeled as a sanity check,
not a generalization result.

The one honest "unseen real data" evaluation available with only 5 real
labels is leave-one-out cross-validation ACROSS THOSE 5 REAL LABELS
specifically (`real_label_loo_evaluation`): for each of the 5 real themes,
train on the other 4 real labels plus all synthetic examples, then predict
the held-out real theme's label. This is a genuine held-out evaluation,
just a very small one (n=5) -- that smallness is itself disclosed as a
limitation, not hidden.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .ai_scorer import FEATURE_COLUMNS, REFERENCE_LABELS, generate_synthetic_reference_examples


def _mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def _r2(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")  # R^2 is undefined with a single held-out point / no variance
    return float(1 - ss_res / ss_tot)


def real_label_loo_evaluation(features: pd.DataFrame, n_synthetic: int = 25, seed: int = 42) -> dict:
    """
    Leave-one-out CV across the 5 real reference labels. For each real
    theme, trains on {other 4 real labels + n_synthetic synthetic rows} and
    predicts the held-out theme. Also computes two baselines on the exact
    same folds so the AI scorer's error can be compared to something:
      - "mean_baseline": predict the mean of the other 4 real labels
      - "weighted_baseline": the project's existing Weighted Scoring
        formula's score for that theme (expected in a `weighted_score`
        column, already in roughly a 0-1 range since it is a weighted sum
        of min-max-normalized factors)
    """
    real = features.copy()
    real["_label"] = real["theme_id"].map(REFERENCE_LABELS)
    if real["_label"].isna().any():
        raise ValueError("real_label_loo_evaluation requires every row to have a REFERENCE_LABELS entry")

    synthetic = generate_synthetic_reference_examples(n=n_synthetic, seed=seed)
    rows = []
    for held_out_idx in real.index:
        train_real = real.drop(index=held_out_idx)
        test_row = real.loc[[held_out_idx]]

        train_frame = pd.concat(
            [train_real[FEATURE_COLUMNS + ["_label"]], synthetic[FEATURE_COLUMNS + ["_label"]]],
            ignore_index=True,
        )
        model = LinearRegression()
        model.fit(train_frame[FEATURE_COLUMNS].values, train_frame["_label"].values)
        ai_pred = float(model.predict(test_row[FEATURE_COLUMNS].values)[0])

        mean_pred = float(train_real["_label"].mean())

        weighted_pred = (
            float(test_row["weighted_score"].iloc[0])
            if "weighted_score" in test_row.columns
            else float("nan")
        )

        rows.append({
            "theme_id": test_row["theme_id"].iloc[0],
            "true_label": float(test_row["_label"].iloc[0]),
            "ai_pred": ai_pred,
            "mean_baseline_pred": mean_pred,
            "weighted_baseline_pred": weighted_pred,
        })

    results = pd.DataFrame(rows)
    out = {
        "n_folds": len(results),
        "fold_detail": results,
        "ai": {
            "mae": _mae(results["true_label"], results["ai_pred"]),
            "rmse": _rmse(results["true_label"], results["ai_pred"]),
            "r2": _r2(results["true_label"], results["ai_pred"]),
        },
        "mean_baseline": {
            "mae": _mae(results["true_label"], results["mean_baseline_pred"]),
            "rmse": _rmse(results["true_label"], results["mean_baseline_pred"]),
            "r2": _r2(results["true_label"], results["mean_baseline_pred"]),
        },
    }
    if results["weighted_baseline_pred"].notna().all():
        out["weighted_baseline"] = {
            "mae": _mae(results["true_label"], results["weighted_baseline_pred"]),
            "rmse": _rmse(results["true_label"], results["weighted_baseline_pred"]),
            "r2": _r2(results["true_label"], results["weighted_baseline_pred"]),
        }
    return out


def synthetic_recovery_check(n_synthetic: int = 200, seed: int = 42, test_fraction: float = 0.3) -> dict:
    """
    SANITY CHECK, NOT A GENERALIZATION RESULT: holds out a fraction of the
    synthetic weak-supervision examples (generated from a known linear
    rule) and checks the regression recovers that rule with low error.
    A good score here only proves LinearRegression can fit a linear rule
    it was generated from -- it says nothing about real human judgments.
    """
    rng = np.random.default_rng(seed)
    data = generate_synthetic_reference_examples(n=n_synthetic, seed=seed)
    idx = rng.permutation(len(data))
    n_test = int(len(data) * test_fraction)
    test_idx, train_idx = idx[:n_test], idx[n_test:]

    model = LinearRegression()
    model.fit(data.iloc[train_idx][FEATURE_COLUMNS].values, data.iloc[train_idx]["_label"].values)
    pred = model.predict(data.iloc[test_idx][FEATURE_COLUMNS].values)
    true = data.iloc[test_idx]["_label"].values

    return {
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "mae": _mae(true, pred),
        "rmse": _rmse(true, pred),
        "r2": _r2(true, pred),
    }


def training_size_sensitivity(features: pd.DataFrame, synthetic_sizes=(0, 5, 10, 25, 50, 100), seed: int = 42) -> pd.DataFrame:
    """
    Re-runs real_label_loo_evaluation at several n_synthetic values to show
    how the AI scorer's held-out error and coefficient signs change with
    training-set size -- directly answering "investigate sensitivity to
    training-set size" from the Weeks 10-12 requirements.
    """
    rows = []
    for n in synthetic_sizes:
        if n == 0:
            # with zero synthetic rows, LOO trains on only 4 real points --
            # still runs, but is the clearest illustration of the original
            # Progress-Report-2 instability problem.
            pass
        result = real_label_loo_evaluation(features, n_synthetic=n, seed=seed)
        # also fit once on ALL 5 real + n synthetic to report coefficient signs at this size
        real = features.copy()
        real["_label"] = real["theme_id"].map(REFERENCE_LABELS)
        synthetic = generate_synthetic_reference_examples(n=n, seed=seed) if n > 0 else None
        train_frame = real[FEATURE_COLUMNS + ["_label"]]
        if synthetic is not None:
            train_frame = pd.concat([train_frame, synthetic[FEATURE_COLUMNS + ["_label"]]], ignore_index=True)
        model = LinearRegression()
        model.fit(train_frame[FEATURE_COLUMNS].values, train_frame["_label"].values)
        coefs = dict(zip(FEATURE_COLUMNS, model.coef_))

        rows.append({
            "n_synthetic": n,
            "loo_mae": result["ai"]["mae"],
            "loo_rmse": result["ai"]["rmse"],
            "coef_sentiment_severity": coefs["sentiment_severity"],
            "coef_affected_users": coefs["affected_users"],
            "coef_business_impact": coefs["business_impact"],
            "coef_effort": coefs["effort"],
            "signs_all_sane": (
                coefs["sentiment_severity"] > 0
                and coefs["affected_users"] > 0
                and coefs["business_impact"] > 0
                and coefs["effort"] < 0
            ),
        })
    return pd.DataFrame(rows)
