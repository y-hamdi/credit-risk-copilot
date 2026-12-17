# 💳 Credit Risk Copilot

**Explainable, fairness-audited credit scoring with an LLM-drafted credit memo and guardrails.**

A small end-to-end prototype of what a credit-decision platform does for a bank:

1. **Score**: predict a client's **probability of default (PD)** with a gradient-boosting model.
2. **Decide**: turn the PD into **APPROVE / MANUAL REVIEW / REJECT** with cost-based thresholds.
3. **Explain**: show *why* with **SHAP** (banks must be able to justify credit decisions).
4. **Draft a memo**: an LLM (Gemini, free tier) writes a short credit memo for the analyst, under **guardrails**.
5. **Audit and fix fairness**: an age bias hidden in proxy features was found, explained and removed.

Built with Python, LightGBM, scikit-learn, SHAP, Streamlit and Gemini (OpenAI-compatible API).

![ROC and calibration](reports/roc_calibration.png)

---

## Results (test set: 6,000 clients never seen during training)

| Model | Features | AUC | Gini | KS | Brier ↓ | Age disparate impact |
|---|---|---|---|---|---|---|
| Logistic regression (scorecard baseline) | all | 0.763 | 0.525 | 0.420 | 0.139 | – |
| LightGBM, accuracy-first | all | 0.791 | 0.581 | 0.447 | 0.132 | 0.77 ⚠️ |
| **LightGBM, fairness-aware (deployed)** | behaviour + ratios | **0.779** | **0.558** | **0.434** | **0.133** | **0.86 ✅** |

*Gini and KS are the standard metrics in credit risk. Brier measures how well the probabilities are calibrated.*

**Decision policy (deployed model).** Thresholds minimise expected cost on a separate validation set,
assuming that approving a client who later defaults costs **5×** more than rejecting a good client.

| Decision | Share of clients | Observed default rate |
|---|---|---|
| APPROVE (PD < 10.8%) | 33.5% | **7.8%** |
| MANUAL REVIEW | 32.3% | 14.1% |
| REJECT (PD ≥ 20.1%) | 34.2% | **43.7%** |

The default rate is 22.1% across the whole portfolio. Among approved clients it drops to 7.8%.

![What drives the score](reports/shap_importance.png)

The most recent repayment status, payment delays, credit utilization and the share of each bill
actually paid drive the score. A credit analyst would look at the same things.

## Responsible AI

### Fairness: finding and fixing a hidden age bias
Sex, marital status and age are **never given to the model**. The outcomes are still audited per
group, because other features can act as hidden proxies. *Disparate impact* is the lowest group
approval rate divided by the highest. The "four-fifths rule" flags values below 0.8.

**1. The problem.** The first model (all features) passed the audit for sex and marital status
but **failed it for age (0.77)**. Clients **under 30 who actually repaid** were approved only
30.0% of the time, against 38.7% for clients aged 30-44. Yet their real default rates are close
(21.9% vs 20.8%).

**2. The cause: proxies.** Young clients get much lower credit limits (median 90k NT$, against
180k for ages 30-44). From the model's features alone, a classifier can guess "under 30" with an
**AUC of 0.70**. The raw NT$ amounts, and to a lesser extent education, let the model infer age
without ever seeing it.

**3. The fix: compared fairly.** [`experiments/age_gap.py`](experiments/age_gap.py) tests 5 options
over 3 random splits. All options are compared **at the same 30% approval rate**, because an option
can look fairer just by approving more people.

| Option (fixed 30% approval rate) | AUC | Age disparate impact | Equal-opportunity ratio | Default rate of approved |
|---|---|---|---|---|
| Baseline (all features) | 0.787 | 0.755 | 0.776 | 6.2% |
| Reweighing (Kamiran & Calders) | 0.787 | 0.770 | 0.784 | 6.1% |
| Drop credit limit only | 0.786 | 0.765 | 0.781 | 6.0% |
| Ratios only (drop NT$ amounts) | 0.778 | 0.795 | 0.826 | 7.4% |
| **Ratios only, no education (deployed)** | **0.776** | **0.814** | **0.848** | **7.5%** |

*Mean over 3 splits. Standard deviations are in `reports/age_gap_experiment.csv`.*

Reweighing and dropping only the limit **do not work**: the other amounts take over the proxy
role. Only removing every absolute amount and education passes the four-fifths rule on all splits.

**4. Result.** In the deployed model, the approval rate for good clients under 30 rises from 30.0%
to **37.9%**, against 41.6% for ages 30-44. Age disparate impact goes from 0.77 to **0.86**, and
sex (0.96) and marital status (0.97) still pass. Age is still never used at decision time, and
there are no per-group thresholds: every client is judged by the same rule.

**5. The cost, stated openly.** AUC drops by about 0.01, and at the same approval rate the default
rate of approved loans rises by about 1.3 points. A side benefit: a model built on ratios doesn't
depend on the currency or the year, so it is easier to transfer to another market (for example
from NT$ to TND).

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
  data.py       download + clean the UCI data, credit-analyst features, full vs fair feature sets
  train.py      train/validation/test split, 3 models, metrics, cost-based thresholds, charts
  scoring.py    score one applicant: PD, decision, SHAP factors
  memo.py       LLM credit memo + guardrails (standard-library HTTP, any OpenAI-compatible endpoint)
  fairness.py   disparate impact and equal-opportunity audit
experiments/
  age_gap.py    proxy analysis + comparison of 5 bias-mitigation options
app.py          Streamlit demo (scoring, model comparison, fairness audit)
tests/          unit tests (no network, no training needed)
reports/        metrics.json, experiment results and charts
```

## Run it

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 automatically).

```bash
uv sync                                   # install dependencies
uv run python -m credit_copilot.train     # downloads the data (~5 MB) and trains (~1 min)
uv run python -m experiments.age_gap      # optional: re-run the fairness experiment (~1 min)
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
- The fairness results come from one dataset and 3 splits. Under-30 approval is still slightly lower, so it should be monitored in production.
- The memo explains the model. It does not replace an analyst's judgement or collateral and income checks.

## Possible next steps

- Expose the scoring as a REST API (FastAPI) so a loan-origination system could call it.
- Add probability calibration and a population-stability (PSI) drift check.
- Try fairness-constrained training (for example `fairlearn`'s exponentiated gradient) and compare it with the feature-based fix.
