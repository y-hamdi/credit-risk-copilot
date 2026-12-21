"""Credit Risk Copilot: Streamlit demo.

Run:  uv run streamlit run app.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from credit_copilot.data import BILL, PAY_AMT, PAY_STATUS, ROOT, TARGET
from credit_copilot.memo import DISCLAIMER, build_facts, generate_memo, llm_configured
from credit_copilot.scoring import reference_sample, score

st.set_page_config(page_title="Credit Risk Copilot", page_icon="💳", layout="wide")

REPORT = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
DECISION_COLORS = {
    "APPROVE": "#2e7d32",
    "MANUAL REVIEW": "#ef6c00",
    "REJECT": "#c62828",
}
PAY_STATUS_HELP = (
    "-2 = no consumption, -1 = paid in full, 0 = minimum paid, 1..9 = months late"
)
COMPARISON = REPORT["comparison"]
DEPLOYED = REPORT["deployed_model"]

st.title("💳 Credit Risk Copilot")
st.caption(
    "Predicts a client's probability of default, explains why with SHAP, and drafts a credit memo "
    "with an LLM under guardrails. Data: UCI *Default of Credit Card Clients* (30,000 clients, NT$)."
)

tab_score, tab_model, tab_fair = st.tabs(
    ["Score an applicant", "Model performance", "Fairness audit"]
)

# ---------------------------------------------------------------- scoring
with tab_score:
    sample = reference_sample().reset_index(drop=True)
    left, right = st.columns([1, 1.3], gap="large")

    with left:
        st.subheader("Applicant")
        pick = st.selectbox(
            "Start from a real test-set client",
            options=range(len(sample)),
            format_func=lambda i: (
                f"Client #{i + 1} (actually {'defaulted' if sample.loc[i, TARGET] else 'repaid'})"
            ),
        )
        base = sample.loc[pick]
        applicant = {}
        applicant["LIMIT_BAL"] = st.number_input(
            "Credit limit (NT$)",
            1_000,
            1_000_000,
            int(base["LIMIT_BAL"]),
            10_000,
            help="Only used to compute utilization ratios, never as a raw amount.",
        )
        with st.expander("Repayment status, last 6 months", expanded=True):
            st.caption(PAY_STATUS_HELP)
            cols = st.columns(6)
            for i, (c, col) in enumerate(zip(PAY_STATUS, cols)):
                applicant[c] = col.number_input(
                    f"M-{i + 1}", -2, 9, int(base[c]), key=f"{c}_{pick}"
                )
        with st.expander("Bills and payments, last 6 months (NT$)"):
            for i in range(6):
                b, p = st.columns(2)
                applicant[BILL[i]] = b.number_input(
                    f"Bill M-{i + 1}",
                    value=int(base[BILL[i]]),
                    step=1000,
                    key=f"b{i}_{pick}",
                )
                applicant[PAY_AMT[i]] = p.number_input(
                    f"Paid M-{i + 1}",
                    min_value=0,
                    value=int(base[PAY_AMT[i]]),
                    step=1000,
                    key=f"p{i}_{pick}",
                )
        st.info(
            "Sex, age, marital status and education are **not** inputs, and raw NT$ amounts "
            "are turned into ratios: amounts and education acted as hidden proxies for age.",
            icon="⚖️",
        )

    with right:
        result = score(applicant)
        color = DECISION_COLORS[result.decision]
        st.subheader("Decision")
        m1, m2 = st.columns(2)
        m1.metric("Probability of default", f"{result.pd:.1%}")
        m2.markdown(
            f"<div style='padding:0.6rem 1rem;border-radius:8px;background:{color};color:white;"
            f"font-size:1.4rem;font-weight:600;text-align:center;margin-top:0.4rem'>{result.decision}</div>",
            unsafe_allow_html=True,
        )
        t = result.thresholds
        st.caption(
            f"Policy: approve below {t['approve_below']:.1%} · manual review · reject from {t['reject_above']:.1%}"
        )

        st.subheader("Why? (SHAP)")
        top = result.top(8)[::-1]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.barh(
            [f"{f.label} = {f.value:,.2f}".rstrip("0").rstrip(".") for f in top],
            [f.impact for f in top],
            color=["#c62828" if f.impact > 0 else "#2e7d32" for f in top],
        )
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("← lowers risk   |   raises risk →  (log-odds)")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)

        st.subheader("Credit memo")
        st.caption(
            "Gemini (free tier) via an OpenAI-compatible API"
            if llm_configured()
            else "No LLM key set: template memo"
        )
        if st.button("✍️ Draft memo", type="primary"):
            with st.spinner("Writing..."):
                memo = generate_memo(result)
            st.markdown(memo.text)
            st.caption(f"Source: {memo.source}. {DISCLAIMER}")
            for issue in memo.issues:
                st.warning(issue)
            with st.expander("Exactly what was sent to the LLM"):
                st.code(build_facts(result))

# ---------------------------------------------------------------- model
with tab_model:
    st.subheader("Test-set results (6,000 clients never seen in training)")
    st.dataframe(pd.DataFrame(REPORT["test_metrics"]).T, width="stretch")
    st.caption(
        "AUC: ranking quality · Gini = 2·AUC − 1 and KS: the usual credit-scoring metrics · "
        "Brier: calibration error (lower is better)"
    )
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "reports" / "roc_calibration.png"))
    c2.image(str(ROOT / "reports" / "shap_importance.png"))
    st.subheader("Model comparison (each with its own cost-based thresholds)")
    rows = {}
    for name, c in COMPARISON.items():
        dec = c["decisions_on_test"]
        rows[name + (" ✔ deployed" if name == DEPLOYED else "")] = {
            "AUC": REPORT["test_metrics"][name]["auc"],
            "Approved": f"{dec['APPROVE']['share_of_clients']:.1%}",
            "Default rate of approved": f"{dec['APPROVE']['default_rate']:.1%}",
            "Rejected": f"{dec['REJECT']['share_of_clients']:.1%}",
            "Age disparate impact": c["fairness"]["AGE"]["disparate_impact"],
        }
    st.dataframe(pd.DataFrame(rows).T, width="stretch")
    st.caption(
        "Each model gets its own thresholds, chosen to minimise expected cost on the validation set "
        "(a wrongly approved defaulter costs 5× more than a wrongly rejected good client)."
    )
    st.subheader("Glass-box alternative: Explainable Boosting Machine (InterpretML)")
    st.image(str(ROOT / "reports" / "ebm_explanation.png"))
    st.caption(
        "An EBM adds up one learned curve per feature (plus a few pairs), so these charts are the "
        "model itself, not an approximation like SHAP."
    )

# ---------------------------------------------------------------- fairness
with tab_fair:
    st.subheader("Is the model fair across groups?")
    st.write(
        "Protected attributes are excluded from the model, but other features can act as proxies. "
        "**Disparate impact** = lowest approval rate ÷ highest; the *four-fifths rule* flags values below 0.8."
    )
    st.markdown(
        "**Finding:** with all features, clients under 30 were approved less often even when they "
        "repaid, because their lower credit limits let the model infer their age. "
        "Removing raw NT$ amounts and education fixed it (see `experiments/age_gap.py`)."
    )
    choice = st.radio(
        "Model",
        list(COMPARISON),
        index=list(COMPARISON).index(DEPLOYED),
        horizontal=True,
    )
    for attr, info in COMPARISON[choice]["fairness"].items():
        di = info["disparate_impact"]
        ok = "✅ passes" if info["passes_four_fifths_rule"] else "⚠️ below 0.8"
        st.markdown(f"#### {attr.title()}: disparate impact {di} ({ok})")
        st.dataframe(pd.DataFrame(info["groups"]).T, width="stretch")
        if info["small_groups_excluded"]:
            st.caption(
                f"Too small to compare (under 200 clients): {', '.join(info['small_groups_excluded'])}"
            )
    st.subheader("Mitigation experiment (3 splits, same 30% approval rate)")
    st.dataframe(
        pd.read_csv(
            ROOT / "reports" / "age_gap_experiment.csv", header=[0, 1], index_col=0
        ),
        width="stretch",
    )
