"""Why are young clients approved less often, and which fix works?

1. Proxy check: can the model's features guess "under 30" without seeing age?
2. Compare mitigations over 3 random splits, at the SAME 30% approval rate
   (otherwise an option can look fairer just because it approves more people).
   Includes Fairlearn's ExponentiatedGradient (fairness-constrained training): age group is
   used only during training, never when a client is scored.

Run:  uv run python -m experiments.age_gap      (a few minutes)
Writes reports/age_gap_experiment.csv
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from fairlearn.reductions import (
    DemographicParity,
    ExponentiatedGradient,
    FalsePositiveRateParity,
)
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from credit_copilot.data import (
    BILL,
    PAY_AMT,
    ROOT,
    TARGET,
    fair_features,
    load_dataset,
    model_features,
)
from credit_copilot.fairness import AGE_BINS, AGE_LABELS
from credit_copilot.train import train_lightgbm

APPROVAL_RATE = 0.30
SEEDS = [42, 7, 2024]


def reweighing_weights(train: pd.DataFrame) -> np.ndarray:
    """Kamiran & Calders (2012): weight = P(group) * P(label) / P(group, label)."""
    p_g = train["age_group"].value_counts(normalize=True)
    p_y = train[TARGET].value_counts(normalize=True)
    p_gy = train.groupby(["age_group", TARGET]).size() / len(train)
    return np.array(
        [
            p_g[g] * p_y[y] / p_gy[(g, y)]
            for g, y in zip(train["age_group"], train[TARGET])
        ]
    )


def fairlearn_constrained(
    train: pd.DataFrame, features: list[str], constraint, seed: int
) -> ExponentiatedGradient:
    """Fairlearn reductions: retrain LightGBM with reweighted data until the constraint holds.

    The label is "default", so for age groups:
    - DemographicParity equalises the share of clients predicted to default (approval rates)
    - FalsePositiveRateParity equalises it among clients who repaid (equal opportunity)
    A fixed number of trees is used because the reduction refits the model many times.
    """
    base = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )
    mitigator = ExponentiatedGradient(base, constraints=constraint, max_iter=30)
    mitigator.fit(train[features], train[TARGET], sensitive_features=train["age_group"])
    return mitigator


def constrained_pd(mitigator: ExponentiatedGradient, X: pd.DataFrame) -> np.ndarray:
    """The mitigator is a weighted mix of models: average their PDs with those weights."""
    return sum(
        w * model.predict_proba(X)[:, 1]
        for w, model in zip(mitigator.weights_, mitigator.predictors_)
        if w > 0
    )


def age_fairness(test: pd.DataFrame, approved: np.ndarray) -> dict:
    groups = test["age_group"].to_numpy()
    good = test[TARGET].to_numpy() == 0
    rate = [approved[groups == g].mean() for g in AGE_LABELS]
    rate_good = [approved[(groups == g) & good].mean() for g in AGE_LABELS]
    return {
        "disparate_impact": min(rate) / max(rate),
        "equal_opportunity_ratio": min(rate_good) / max(rate_good),
        "approved_default_rate": test[TARGET].to_numpy()[approved].mean(),
    }


def main() -> None:
    df = load_dataset()
    df["age_group"] = pd.cut(
        df["AGE"], bins=AGE_BINS, labels=AGE_LABELS, right=False
    ).astype(str)
    full = model_features(df.drop(columns="age_group"))

    print("Median credit limit by age group (NT$):")
    print(df.groupby("age_group")["LIMIT_BAL"].median().to_string(), "\n")

    young = (df["age_group"] == "Under 30").astype(int)
    a, b = train_test_split(df.index, test_size=0.3, random_state=0)
    proxy = train_lightgbm(df.loc[a, full], young[a], df.loc[b, full], young[b])
    proxy_auc = roc_auc_score(young[b], proxy.predict_proba(df.loc[b, full])[:, 1])
    print(f"Proxy AUC (model features -> 'under 30'): {proxy_auc:.3f}\n")

    # option name -> (features, mitigation)
    options = {
        "Baseline (all features)": (full, None),
        "Reweighing (Kamiran & Calders)": (full, "reweigh"),
        "Drop credit limit only": ([c for c in full if c != "LIMIT_BAL"], None),
        "Ratios only (drop NT$ amounts)": (
            [c for c in full if c not in ["LIMIT_BAL", *BILL, *PAY_AMT]],
            None,
        ),
        "Ratios only, no education (deployed)": (
            fair_features(df.drop(columns="age_group")),
            None,
        ),
        "Fairlearn: demographic parity (all features)": (full, DemographicParity),
        "Fairlearn: equal opportunity (all features)": (full, FalsePositiveRateParity),
    }
    rows = []
    for seed in SEEDS:
        train, rest = train_test_split(
            df, test_size=0.4, stratify=df[TARGET], random_state=seed
        )
        valid, test = train_test_split(
            rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
        )
        for name, (features, mitigation) in options.items():
            if mitigation in (DemographicParity, FalsePositiveRateParity):
                mitigator = fairlearn_constrained(train, features, mitigation(), seed)
                pd_scores = constrained_pd(mitigator, test[features])
            else:
                model = train_lightgbm(
                    train[features],
                    train[TARGET],
                    valid[features],
                    valid[TARGET],
                    sample_weight=reweighing_weights(train)
                    if mitigation == "reweigh"
                    else None,
                )
                pd_scores = model.predict_proba(test[features])[:, 1]
            approved = pd_scores <= np.quantile(pd_scores, APPROVAL_RATE)
            rows.append(
                {
                    "option": name,
                    "seed": seed,
                    "auc": roc_auc_score(test[TARGET], pd_scores),
                    **age_fairness(test, approved),
                }
            )

    results = (
        pd.DataFrame(rows)
        .drop(columns="seed")
        .groupby("option", sort=False)
        .agg(["mean", "std"])
        .round(3)
    )
    results.to_csv(ROOT / "reports" / "age_gap_experiment.csv")
    pd.set_option("display.width", 200)
    print(
        f"Mean (std) over {len(SEEDS)} splits, at a fixed {APPROVAL_RATE:.0%} approval rate:"
    )
    print(results.to_string())


if __name__ == "__main__":
    main()
