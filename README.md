# 💳 Credit Risk Copilot

**Explainable credit scoring with an LLM-drafted credit memo and guardrails.**

A small end-to-end prototype of what a credit-decision platform does for a bank:

1. **Score**: predict a client's **probability of default (PD)** with a gradient-boosting model.
2. **Decide**: turn the PD into **APPROVE / MANUAL REVIEW / REJECT** with cost-based thresholds.
3. **Explain**: show *why* with **SHAP** (banks must be able to justify credit decisions).
4. **Draft a memo**: an LLM (Gemini, free tier) writes a short credit memo for the analyst, under **guardrails**.
5. **Audit fairness**: check that approval rates stay comparable across sex, marital status and age.

Built with Python, LightGBM, scikit-learn, SHAP, Streamlit and Gemini (OpenAI-compatible API).

![ROC and calibration](reports/roc_calibration.png)

---

## Results (test set: 6,000 clients never seen during training)

| Model | AUC | Gini | KS | Brier ↓ |
|---|---|---|---|---|
| Logistic regression (scorecard baseline) | 0.763 | 0.525 | 0.420 | 0.139 |
| **LightGBM (chosen)** | **0.791** | **0.581** | **0.447** | **0.132** |

*Gini and KS are the standard metrics in credit risk. Brier measures how well the probabilities are calibrated.*

**Decision policy.** Thresholds minimise expected cost on a separate validation set, assuming that
approving a client who later defaults costs **5×** more than rejecting a good client.

| Decision | Share of clients | Observed default rate |
|---|---|---|
| APPROVE (PD < 10.1%) | 28.9% | **6.3%** |
| MANUAL REVIEW | 34.2% | 13.6% |
| REJECT (PD ≥ 18.9%) | 36.9% | **42.3%** |

The default rate is 22.1% across the whole portfolio. Among approved clients it drops to 6.3%.

![What drives the score](reports/shap_importance.png)

The biggest risk drivers are the most recent repayment status, payment delays and credit
utilization. A credit analyst would look at the same things.

## Responsible AI

### Fairness audit
Sex, marital status and age are **never given to the model**. Other features can still act as
hidden proxies for them, so the outcomes are audited per group. *Disparate impact* is the lowest
group approval rate divided by the highest. The "four-fifths rule" flags values below 0.8.

| Attribute | Disparate impact | Result |
|---|---|---|
| Sex | 0.93 | ✅ passes |
| Marital status | 0.98 | ✅ passes (the "other" group has only 73 clients and is too small to compare) |
| Age | **0.77** | ⚠️ below 0.8 |

**Finding:** clients **under 30** are approved less often (25.0%) than clients aged 30-44 (32.7%),
**even among clients who actually repaid** (30.0% vs 38.7%). Their real default rate is close to
the 30-44 group's (21.9% vs 20.8%), so the gap is not fully justified by risk. The likely cause is
that young clients have lower credit limits and higher utilization, which work as proxies for age.
Possible mitigations: per-group threshold review, reweighting, or monotonic constraints. These are
left as next steps and are documented rather than hidden.

### LLM guardrails (`credit_copilot/memo.py`)
- **Data minimisation:** the LLM receives only the PD, the decision and the top SHAP factors. It
  never sees an ID, sex, age or marital status. The app shows exactly what was sent.
- **Grounding:** the prompt forbids any fact or number that is not in the input.
- **Output validation:** every number in the memo must appear in the input, the memo must
  state the model's decision unchanged, and it must not mention protected attributes.
  If any check fails, the app falls back to a deterministic template memo.
- **Human in the loop:** every memo is labelled as a draft that an analyst must review.
- **Graceful degradation:** with no API key, quota reached or no network, the template memo is used.

These checks are covered by unit tests (`tests/test_core.py`).

## Project structure

```
credit_copilot/
  data.py       download + clean the UCI data, credit-analyst features (utilization, delays, payment ratios)
  train.py      train/validation/test split, 2 models, metrics, cost-based thresholds, charts
  scoring.py    score one applicant: PD, decision, SHAP factors
  memo.py       LLM credit memo + guardrails (standard-library HTTP, any OpenAI-compatible endpoint)
  fairness.py   disparate impact and equal-opportunity audit
app.py          Streamlit demo (scoring, model performance, fairness audit)
tests/          unit tests (no network, no training needed)
reports/        metrics.json and charts produced by train.py
```

## Run it

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 automatically).

```bash
uv sync                                   # install dependencies
uv run python -m credit_copilot.train     # downloads the data (~5 MB) and trains (~1 min)
uv run python -m streamlit run app.py     # open http://localhost:8501
uv run python -m pytest                   # tests
```

Optional, for the LLM memo: copy `.env.example` to `.env` and add a free Gemini key from
[Google AI Studio](https://aistudio.google.com/apikey). Without it, the app uses the template memo.

> **Windows note:** if the project lives in a very long folder path, set
> `UV_PROJECT_ENVIRONMENT` to a short path (e.g. `C:\venvs\credit-risk-copilot`) to avoid the
> 260-character path limit.

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients),
UCI Machine Learning Repository (Yeh, 2009). 30,000 credit card clients in Taiwan (2005),
amounts in NT$, with a 6-month repayment history. Licence: CC BY 4.0. The full dataset is downloaded
at training time. Only a 500-row test sample (`models/reference_sample.parquet`) is committed, so the demo
runs without retraining.

## Limitations

- The data is from 2005 and from one market. A real model would need local, recent data and monitoring for drift.
- The cost ratio (5:1) is an assumption. In practice it comes from the bank's loss-given-default and margin figures.
- The memo explains the model. It does not replace an analyst's judgement or collateral and income checks.

## Possible next steps

- Fix the age gap (reweighting or threshold review) and re-run the audit.
- Expose the scoring as a REST API (FastAPI) so a loan-origination system could call it.
- Add probability calibration and a population-stability (PSI) drift check.
