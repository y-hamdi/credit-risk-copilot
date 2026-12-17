"""Fast unit tests: no download, no training, no LLM call."""

import numpy as np
import pandas as pd
import pytest

from credit_copilot.data import (
    AGE_PROXIES,
    add_features,
    clean,
    fair_features,
    model_features,
)
from credit_copilot.fairness import fairness_report
from credit_copilot.memo import check_memo
from credit_copilot.scoring import MODEL_PATH, ScoreResult, decide, score

THRESHOLDS = {"cost_optimal": 0.15, "approve_below": 0.10, "reject_above": 0.20}


def applicant(**overrides) -> dict:
    row = {
        "LIMIT_BAL": 100_000,
        "EDUCATION": 2,
        "SEX": 1,
        "MARRIAGE": 1,
        "AGE": 35,
        "default": 0,
    }
    row |= {c: 0 for c in ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]}
    row |= {f"BILL_AMT{i}": 50_000 for i in range(1, 7)}
    row |= {f"PAY_AMT{i}": 5_000 for i in range(1, 7)}
    return row | overrides


def test_features_are_computed_correctly():
    df = add_features(
        clean(pd.DataFrame([applicant(PAY_0=3, PAY_2=1, BILL_AMT1=80_000)]))
    )
    row = df.iloc[0]
    assert row["utilization_last"] == pytest.approx(0.8)
    assert row["months_delayed"] == 2
    assert row["max_delay"] == 3
    assert row["payment_ratio_last"] == pytest.approx(
        0.1
    )  # 5,000 paid on a 50,000 bill


def test_undocumented_codes_are_mapped_to_other():
    df = clean(pd.DataFrame([applicant(EDUCATION=6, MARRIAGE=0)]))
    assert df.loc[0, "EDUCATION"] == 4
    assert df.loc[0, "MARRIAGE"] == 3


def test_protected_attributes_never_reach_the_model():
    df = add_features(clean(pd.DataFrame([applicant()])))
    features = model_features(df)
    assert not {"SEX", "MARRIAGE", "AGE", "default"} & set(features)


def test_fair_model_drops_age_proxies():
    df = add_features(clean(pd.DataFrame([applicant()])))
    features = fair_features(df)
    assert not set(AGE_PROXIES) & set(features)
    # Behaviour and ratios are still there
    assert {"PAY_0", "utilization_avg", "payment_ratio_avg"} <= set(features)


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
def test_deployed_model_scores_without_protected_or_proxy_inputs():
    raw = {
        k: v
        for k, v in applicant().items()
        if k not in {"SEX", "MARRIAGE", "AGE", "EDUCATION", "default"}
    }
    result = score(raw)
    assert 0 <= result.pd <= 1
    assert result.decision in {"APPROVE", "MANUAL REVIEW", "REJECT"}
    assert not {f.feature for f in result.factors} & {"LIMIT_BAL", "EDUCATION", "AGE"}


@pytest.mark.parametrize(
    ("pd_score", "expected"),
    [(0.05, "APPROVE"), (0.15, "MANUAL REVIEW"), (0.20, "REJECT")],
)
def test_decision_bands(pd_score, expected):
    assert decide(pd_score, THRESHOLDS) == expected


FACTS = "Probability of default: 30.7%\nModel decision: REJECT\n- Longest payment delay (months): value 2"


def test_memo_guardrail_accepts_grounded_memo():
    memo = "Summary: PD is 30.7%. Decision: REJECT. Longest delay was 2 months."
    assert check_memo(memo, FACTS, "REJECT") == []


def test_memo_guardrail_catches_invented_number():
    issues = check_memo(
        "PD is 30.7%, income is 45,000. Decision: REJECT.", FACTS, "REJECT"
    )
    assert any("45,000" in i for i in issues)


def test_memo_guardrail_catches_changed_decision():
    issues = check_memo("PD is 30.7%. We recommend to APPROVE.", FACTS, "REJECT")
    assert any("decision" in i for i in issues)


def test_memo_guardrail_catches_protected_attribute():
    issues = check_memo("The single applicant has PD 30.7%. REJECT.", FACTS, "REJECT")
    assert any("protected" in i for i in issues)


def test_fairness_disparate_impact():
    df = pd.DataFrame([applicant(SEX=1)] * 300 + [applicant(SEX=2)] * 300)
    decisions = np.array(
        ["APPROVE"] * 150 + ["REJECT"] * 150 + ["APPROVE"] * 60 + ["REJECT"] * 240
    )
    report = fairness_report(df, np.full(len(df), 0.2), decisions)
    assert report["SEX"]["disparate_impact"] == pytest.approx(0.4)  # 20% / 50%
    assert report["SEX"]["passes_four_fifths_rule"] is False


def test_top_factors_sorted_by_absolute_impact():
    from credit_copilot.scoring import Factor

    result = ScoreResult(
        pd=0.3,
        decision="REJECT",
        thresholds=THRESHOLDS,
        model_name="test",
        factors=[
            Factor("a", "A", 1, 0.1),
            Factor("b", "B", 1, -0.9),
            Factor("c", "C", 1, 0.5),
        ],
    )
    assert [f.feature for f in result.top(2)] == ["b", "c"]
