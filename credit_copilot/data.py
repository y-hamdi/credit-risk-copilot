"""Download, clean and feature-engineer the UCI "Default of Credit Card Clients" dataset.

Source: Yeh, I-Cheng (2009). UCI Machine Learning Repository, dataset 350.
30,000 credit card clients in Taiwan (2005), amounts in NT dollars.
Target: did the client default on the next month's payment?
"""

from __future__ import annotations

import io
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "default_of_credit_card_clients.xls"
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)

TARGET = "default"

# Protected / sensitive attributes: never used by the model, only for the fairness audit.
PROTECTED = ["SEX", "MARRIAGE", "AGE"]

PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]  # most recent first
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT = [f"PAY_AMT{i}" for i in range(1, 7)]

# Human-readable names, used in charts and in the credit memo.
FEATURE_LABELS = {
    "LIMIT_BAL": "Credit limit",
    "EDUCATION": "Education level",
    "PAY_0": "Repayment status, last month",
    "PAY_2": "Repayment status, 2 months ago",
    "PAY_3": "Repayment status, 3 months ago",
    "PAY_4": "Repayment status, 4 months ago",
    "PAY_5": "Repayment status, 5 months ago",
    "PAY_6": "Repayment status, 6 months ago",
    "BILL_AMT1": "Bill amount, last month",
    "PAY_AMT1": "Amount paid, last month",
    **{f"BILL_AMT{i}": f"Bill amount, {i} months ago" for i in range(2, 7)},
    **{f"PAY_AMT{i}": f"Amount paid, {i} months ago" for i in range(2, 7)},
    "utilization_last": "Credit utilization, last month",
    "utilization_avg": "Average credit utilization (6 months)",
    "months_delayed": "Months with a late payment (of 6)",
    "max_delay": "Longest payment delay (months)",
    "payment_ratio_last": "Share of last bill that was paid",
    "payment_ratio_avg": "Average share of bills paid (6 months)",
    "bill_trend": "Bill growth over 6 months",
}


def download(force: bool = False) -> Path:
    """Download the dataset from UCI once and keep the .xls in data/."""
    if RAW_PATH.exists() and not force:
        return RAW_PATH
    DATA_DIR.mkdir(exist_ok=True)
    with urllib.request.urlopen(UCI_URL, timeout=60) as resp:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
    xls_name = next(n for n in archive.namelist() if n.endswith(".xls"))
    RAW_PATH.write_bytes(archive.read(xls_name))
    return RAW_PATH


def load_raw() -> pd.DataFrame:
    with warnings.catch_warnings():  # pandas warns that the xlrd engine is deprecated
        warnings.simplefilter("ignore")
        df = pd.read_excel(download(), header=1, engine="xlrd")
    df = df.rename(columns={"default payment next month": TARGET})
    return df.drop(columns=["ID"])


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the known undocumented codes in the raw data."""
    df = df.copy()
    # EDUCATION: 1=grad school, 2=university, 3=high school, 4=others; 0/5/6 are undocumented -> others.
    # (Both may be absent when scoring a new applicant: the deployed model uses neither.)
    if "EDUCATION" in df:
        df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].between(1, 4), 4)
    # MARRIAGE: 1=married, 2=single, 3=others; 0 is undocumented -> others.
    if "MARRIAGE" in df:
        df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].between(1, 3), 3)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Credit-analyst style ratios built from the raw 6-month history."""
    df = df.copy()
    limit = df["LIMIT_BAL"].clip(lower=1)
    bills = df[BILL].clip(lower=0)
    paid = df[PAY_AMT]

    df["utilization_last"] = bills["BILL_AMT1"] / limit
    df["utilization_avg"] = bills.mean(axis=1) / limit
    # PAY_x >= 1 means "paid x months late"; -2, -1 and 0 mean no delay.
    delays = df[PAY_STATUS].clip(lower=0)
    df["months_delayed"] = (delays > 0).sum(axis=1)
    df["max_delay"] = delays.max(axis=1)
    # PAY_AMT1 is the payment made towards BILL_AMT2 (the previous statement).
    df["payment_ratio_last"] = np.where(
        bills["BILL_AMT2"] > 0,
        (paid["PAY_AMT1"] / bills["BILL_AMT2"]).clip(upper=1.5),
        1.0,
    )
    ratios = [
        np.where(
            bills[BILL[i + 1]] > 0,
            (paid[PAY_AMT[i]] / bills[BILL[i + 1]]).clip(upper=1.5),
            1.0,
        )
        for i in range(5)
    ]
    df["payment_ratio_avg"] = np.mean(ratios, axis=0)
    df["bill_trend"] = (bills["BILL_AMT1"] - bills["BILL_AMT6"]) / limit
    return df


def model_features(df: pd.DataFrame) -> list[str]:
    """Every column the model may use: everything except the target and protected attributes."""
    return [c for c in df.columns if c not in PROTECTED + [TARGET]]


# Raw NT$ amounts and education act as proxies for age: young clients get lower credit
# limits, so absolute amounts let the model infer "young" without ever seeing age
# (see experiments/age_gap.py). The fairness-aware model only uses repayment behaviour
# and ratios, which also makes it independent of the currency and the year.
AGE_PROXIES = ["LIMIT_BAL", "EDUCATION", *BILL, *PAY_AMT]


def fair_features(df: pd.DataFrame) -> list[str]:
    return [c for c in model_features(df) if c not in AGE_PROXIES]


def load_dataset() -> pd.DataFrame:
    return add_features(clean(load_raw()))


if __name__ == "__main__":
    data = load_dataset()
    print(data.shape)
    print(f"Default rate: {data[TARGET].mean():.1%}")
