"""Fairness audit: does the model treat groups differently?

SEX, MARRIAGE and AGE are never given to the model. We still check the outcome per group,
because other features can act as hidden proxies for them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from credit_copilot.data import TARGET

GROUPS = {
    "SEX": {1: "Male", 2: "Female"},
    "MARRIAGE": {1: "Married", 2: "Single", 3: "Other"},
}
AGE_BINS = [0, 30, 45, 200]
AGE_LABELS = ["Under 30", "30-44", "45+"]
MIN_GROUP_SIZE = 200


def _group_labels(df: pd.DataFrame) -> dict[str, pd.Series]:
    labels = {col: df[col].map(mapping) for col, mapping in GROUPS.items()}
    labels["AGE"] = pd.cut(
        df["AGE"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    ).astype(str)
    return labels


def fairness_report(
    df: pd.DataFrame, pd_scores: np.ndarray, decisions: np.ndarray
) -> dict:
    """Approval rate and true default rate per group, plus the disparate-impact ratio.

    Disparate impact = lowest group approval rate / highest group approval rate.
    The common "four-fifths rule" flags values below 0.8.
    """
    approved = decisions == "APPROVE"
    y = df[TARGET].to_numpy()
    report = {}
    for attr, labels in _group_labels(df).items():
        rows = {}
        for group in sorted(labels.dropna().unique()):
            mask = (labels == group).to_numpy()
            # Among clients who did NOT default, how many did we approve? (equal opportunity)
            good = mask & (y == 0)
            rows[group] = {
                "clients": int(mask.sum()),
                "approval_rate": round(float(approved[mask].mean()), 3),
                "actual_default_rate": round(float(y[mask].mean()), 3),
                "mean_predicted_pd": round(float(pd_scores[mask].mean()), 3),
                "approval_rate_good_clients": round(float(approved[good].mean()), 3),
            }
        # Groups that are too small give noisy rates, so they are reported but not compared.
        rates = [
            r["approval_rate"] for r in rows.values() if r["clients"] >= MIN_GROUP_SIZE
        ]
        di = round(min(rates) / max(rates), 3) if rates and max(rates) > 0 else None
        report[attr] = {
            "groups": rows,
            "disparate_impact": di,
            "passes_four_fifths_rule": di is not None and di >= 0.8,
            "small_groups_excluded": [
                g for g, r in rows.items() if r["clients"] < MIN_GROUP_SIZE
            ],
        }
    return report
