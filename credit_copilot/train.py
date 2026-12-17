"""Train and compare credit-scoring models, pick decision thresholds, save everything.

Three models:
- Logistic regression on all features (classic bank scorecard baseline)
- LightGBM on all features ("accuracy-first")
- LightGBM on behaviour + ratios only ("fairness-aware", the one deployed in the app)

Run:  uv run python -m credit_copilot.train
"""

from __future__ import annotations

import json

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_copilot.data import (
    ROOT,
    TARGET,
    fair_features,
    load_dataset,
    model_features,
)
from credit_copilot.fairness import fairness_report
from credit_copilot.scoring import decide

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
SEED = 42

# Business assumption: approving a client who then defaults costs 5x more than
# wrongly rejecting a good client (lost principal vs. lost interest margin).
COST_FALSE_APPROVAL = 5.0
COST_FALSE_REJECTION = 1.0

LOGREG = "Logistic regression"
GBM_FULL = "LightGBM (all features)"
GBM_FAIR = "LightGBM (fairness-aware)"
DEPLOYED = GBM_FAIR


def ks_statistic(y_true, scores) -> float:
    """Kolmogorov-Smirnov: max gap between the score distributions of good and bad clients."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.max(tpr - fpr))


def evaluate(y_true, pd_scores) -> dict:
    auc = roc_auc_score(y_true, pd_scores)
    return {
        "auc": round(float(auc), 4),
        "gini": round(float(2 * auc - 1), 4),
        "ks": round(ks_statistic(y_true, pd_scores), 4),
        "brier": round(float(brier_score_loss(y_true, pd_scores)), 4),
    }


def choose_thresholds(y_true, pd_scores) -> dict:
    """Pick the PD cut-off that minimises expected cost, then put a manual-review band around it."""
    y_true = np.asarray(y_true)
    grid = np.linspace(0.05, 0.95, 181)
    costs = [
        COST_FALSE_APPROVAL * np.sum((pd_scores < t) & (y_true == 1))
        + COST_FALSE_REJECTION * np.sum((pd_scores >= t) & (y_true == 0))
        for t in grid
    ]
    best = float(grid[int(np.argmin(costs))])
    return {
        "cost_optimal": round(best, 3),
        "approve_below": round(best * 0.7, 3),
        "reject_above": round(min(best * 1.3, 0.95), 3),
    }


def train_lightgbm(X_tr, y_tr, X_va, y_va, sample_weight=None) -> lgb.LGBMClassifier:
    gbm = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=15,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        verbose=-1,
    )
    gbm.fit(
        X_tr,
        y_tr,
        sample_weight=sample_weight,
        eval_X=X_va,
        eval_y=y_va,
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return gbm


def decision_summary(y_true, decisions) -> dict:
    y_true = np.asarray(y_true)
    return {
        d: {
            "share_of_clients": round(float(np.mean(decisions == d)), 3),
            "default_rate": round(float(y_true[decisions == d].mean()), 3)
            if np.any(decisions == d)
            else None,
        }
        for d in ["APPROVE", "MANUAL REVIEW", "REJECT"]
    }


def plot_curves(y_test, scores: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_test, s)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_test, s):.3f})")
        frac_pos, mean_pred = calibration_curve(
            y_test, s, n_bins=10, strategy="quantile"
        )
        axes[1].plot(mean_pred, frac_pos, marker="o", label=name)
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(
        title="ROC curve (test set)",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axes[1].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[1].set(
        title="Calibration (test set)",
        xlabel="Predicted PD",
        ylabel="Observed default rate",
    )
    for ax in axes:
        ax.legend(loc="best", frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_calibration.png", dpi=120)
    plt.close(fig)


def plot_global_importance(model, X_sample) -> None:
    """Mean |SHAP| per feature: which inputs drive the model's decisions overall."""
    import shap

    from credit_copilot.data import FEATURE_LABELS

    values = shap.TreeExplainer(model)(X_sample).values
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[-12:]
    labels = [
        FEATURE_LABELS.get(X_sample.columns[i], X_sample.columns[i]) for i in order
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, importance[order], color="#3b6ea8")
    ax.set(
        title="What drives the deployed model's score (mean |SHAP|)",
        xlabel="Average impact on log-odds of default",
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "shap_importance.png", dpi=120)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_dataset()
    feature_sets = {
        LOGREG: model_features(df),
        GBM_FULL: model_features(df),
        GBM_FAIR: fair_features(df),
    }
    # 60% train / 20% validation (thresholds, early stopping) / 20% test (final, untouched numbers)
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=SEED
    )
    valid, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=SEED
    )
    y_tr, y_va, y_te = train[TARGET], valid[TARGET], test[TARGET]

    models = {}
    full = feature_sets[LOGREG]
    models[LOGREG] = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)
    ).fit(train[full], y_tr)
    for name in (GBM_FULL, GBM_FAIR):
        f = feature_sets[name]
        models[name] = train_lightgbm(train[f], y_tr, valid[f], y_va)

    scores_test = {
        n: m.predict_proba(test[feature_sets[n]])[:, 1] for n, m in models.items()
    }
    metrics = {n: evaluate(y_te, s) for n, s in scores_test.items()}

    # Business + fairness view for both LightGBM variants, each with its own cost-based thresholds.
    comparison = {}
    for name in (GBM_FULL, GBM_FAIR):
        f = feature_sets[name]
        thresholds = choose_thresholds(y_va, models[name].predict_proba(valid[f])[:, 1])
        decisions = np.array([decide(p, thresholds) for p in scores_test[name]])
        comparison[name] = {
            "thresholds": thresholds,
            "decisions_on_test": decision_summary(y_te, decisions),
            "fairness": fairness_report(test, scores_test[name], decisions),
        }

    deployed_features = feature_sets[DEPLOYED]
    plot_curves(y_te, scores_test)
    plot_global_importance(
        models[DEPLOYED], test[deployed_features].sample(2000, random_state=SEED)
    )
    joblib.dump(
        {
            "model": models[DEPLOYED],
            "model_name": DEPLOYED,
            "features": deployed_features,
            "thresholds": comparison[DEPLOYED]["thresholds"],
        },
        MODELS_DIR / "credit_model.joblib",
    )
    # A small background sample for SHAP and the app's "example clients".
    test.sample(500, random_state=SEED).to_parquet(
        MODELS_DIR / "reference_sample.parquet"
    )

    report = {
        "dataset": {
            "rows": len(df),
            "default_rate": round(float(df[TARGET].mean()), 4),
            "split": {"train": len(train), "valid": len(valid), "test": len(test)},
        },
        "feature_sets": feature_sets,
        "test_metrics": metrics,
        "deployed_model": DEPLOYED,
        "comparison": comparison,
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    summary = {
        "test_metrics": metrics,
        **{
            n: {
                "thresholds": c["thresholds"],
                "decisions": c["decisions_on_test"],
                "age_disparate_impact": c["fairness"]["AGE"]["disparate_impact"],
                "sex_disparate_impact": c["fairness"]["SEX"]["disparate_impact"],
                "marriage_disparate_impact": c["fairness"]["MARRIAGE"][
                    "disparate_impact"
                ],
            }
            for n, c in comparison.items()
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
