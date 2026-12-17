"""Score one applicant: probability of default (PD), decision, and SHAP explanation."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from credit_copilot.data import FEATURE_LABELS, ROOT, add_features, clean

MODEL_PATH = ROOT / "models" / "credit_model.joblib"
SAMPLE_PATH = ROOT / "models" / "reference_sample.parquet"


@dataclass
class Factor:
    feature: str
    label: str
    value: float
    impact: float  # SHAP value in log-odds: > 0 raises the risk, < 0 lowers it

    @property
    def direction(self) -> str:
        return "increases risk" if self.impact > 0 else "decreases risk"


@dataclass
class ScoreResult:
    pd: float
    decision: str
    thresholds: dict
    model_name: str
    factors: list[Factor] = field(default_factory=list)

    def top(self, n: int = 5) -> list[Factor]:
        return sorted(self.factors, key=lambda f: abs(f.impact), reverse=True)[:n]


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No trained model found. Run: uv run python -m credit_copilot.train"
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def reference_sample() -> pd.DataFrame:
    return pd.read_parquet(SAMPLE_PATH)


@lru_cache(maxsize=1)
def _explainer() -> shap.Explainer:
    bundle = load_bundle()
    background = reference_sample()[bundle["features"]].sample(100, random_state=0)
    if bundle["model_name"] == "LightGBM":
        return shap.TreeExplainer(bundle["model"], background, model_output="raw")
    # Logistic regression pipeline: explain the log-odds output.
    return shap.Explainer(
        lambda x: bundle["model"].decision_function(
            pd.DataFrame(x, columns=bundle["features"])
        ),
        background,
    )


def decide(pd_score: float, thresholds: dict) -> str:
    if pd_score < thresholds["approve_below"]:
        return "APPROVE"
    if pd_score >= thresholds["reject_above"]:
        return "REJECT"
    return "MANUAL REVIEW"


def prepare(raw_applicant: dict) -> pd.DataFrame:
    """Turn raw form inputs (same columns as the UCI data) into the model's feature row."""
    return add_features(clean(pd.DataFrame([raw_applicant])))


def score(raw_applicant: dict) -> ScoreResult:
    bundle = load_bundle()
    row = prepare(raw_applicant)[bundle["features"]]
    pd_score = float(bundle["model"].predict_proba(row)[0, 1])
    shap_values = np.asarray(_explainer()(row).values)[0]
    factors = [
        Factor(
            feature=f,
            label=FEATURE_LABELS.get(f, f),
            value=float(row.iloc[0][f]),
            impact=float(v),
        )
        for f, v in zip(bundle["features"], shap_values)
    ]
    return ScoreResult(
        pd=pd_score,
        decision=decide(pd_score, bundle["thresholds"]),
        thresholds=bundle["thresholds"],
        model_name=bundle["model_name"],
        factors=factors,
    )
