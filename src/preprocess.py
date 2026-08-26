"""
preprocess.py
--------------
Loads the raw Statlog German Credit dataset, assigns human-readable
column names, decodes categorical codes, engineers new features, and
writes a clean, model-ready CSV to data/processed_credit.csv.

Dataset source: UCI Machine Learning Repository - Statlog (German Credit Data)
https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
"""

import pandas as pd
import numpy as np
import os

RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "german_credit.csv")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed_credit.csv")

# Official column names for the 20 attributes + target (class)
COLUMNS = [
    "checking_account_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_account", "employment_since", "installment_rate_pct",
    "personal_status_sex", "other_debtors", "present_residence_since", "property",
    "age", "other_installment_plans", "housing", "num_existing_credits",
    "job", "num_dependents", "telephone", "foreign_worker", "target"
]

# Human-readable decode maps for the coded categorical values (A11, A34, etc.)
DECODE_MAPS = {
    "checking_account_status": {
        "A11": "< 0 DM", "A12": "0-200 DM", "A13": ">= 200 DM", "A14": "no account"
    },
    "credit_history": {
        "A30": "no credits taken", "A31": "all credits paid duly",
        "A32": "existing credits paid duly", "A33": "delay in past",
        "A34": "critical account"
    },
    "purpose": {
        "A40": "car (new)", "A41": "car (used)", "A42": "furniture/equipment",
        "A43": "radio/TV", "A44": "domestic appliances", "A45": "repairs",
        "A46": "education", "A47": "vacation", "A48": "retraining",
        "A49": "business", "A410": "other"
    },
    "savings_account": {
        "A61": "< 100 DM", "A62": "100-500 DM", "A63": "500-1000 DM",
        "A64": ">= 1000 DM", "A65": "unknown/none"
    },
    "employment_since": {
        "A71": "unemployed", "A72": "< 1 year", "A73": "1-4 years",
        "A74": "4-7 years", "A75": ">= 7 years"
    },
    "personal_status_sex": {
        "A91": "male:divorced", "A92": "female:divorced/married",
        "A93": "male:single", "A94": "male:married/widowed", "A95": "female:single"
    },
    "other_debtors": {
        "A101": "none", "A102": "co-applicant", "A103": "guarantor"
    },
    "property": {
        "A121": "real estate", "A122": "building society savings/insurance",
        "A123": "car/other", "A124": "unknown/none"
    },
    "other_installment_plans": {
        "A141": "bank", "A142": "stores", "A143": "none"
    },
    "housing": {
        "A151": "rent", "A152": "own", "A153": "for free"
    },
    "job": {
        "A171": "unemployed/unskilled-non-resident", "A172": "unskilled-resident",
        "A173": "skilled", "A174": "management/self-employed/highly-qualified"
    },
    "telephone": {
        "A191": "none", "A192": "yes"
    },
    "foreign_worker": {
        "A201": "yes", "A202": "no"
    },
}


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    return df


def decode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, mapping in DECODE_MAPS.items():
        df[col] = df[col].map(mapping)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that improve model signal."""
    df = df.copy()

    # Target: original encoding is 1 = Good, 2 = Bad -> convert to 0/1 (1 = Bad/Default)
    df["target"] = df["target"].map({1: 0, 2: 1})

    # Debt-to-duration ratio: how much credit per month of repayment
    df["credit_per_month"] = df["credit_amount"] / df["duration_months"]

    # Age buckets - risk profile often differs by age group
    df["age_group"] = pd.cut(
        df["age"], bins=[18, 25, 35, 45, 55, 75],
        labels=["18-25", "26-35", "36-45", "46-55", "56+"]
    )

    # Binary flag: applicant has no savings account (higher risk signal)
    df["has_no_savings"] = (df["savings_account"] == "unknown/none").astype(int)

    # Binary flag: long-term employment (lower risk signal)
    df["is_long_term_employed"] = df["employment_since"].isin(
        ["4-7 years", ">= 7 years"]
    ).astype(int)

    return df


def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all categorical columns, keep numerics as-is."""
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # XGBoost rejects feature names containing [, ], < -- sanitize all column names
    df_encoded.columns = (
        df_encoded.columns
        .str.replace("<", "lt", regex=False)
        .str.replace(">=", "gte", regex=False)
        .str.replace(">", "gt", regex=False)
        .str.replace("[", "", regex=False)
        .str.replace("]", "", regex=False)
        .str.replace(" ", "_", regex=False)
        .str.replace("/", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace(":", "_", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )
    return df_encoded


def run():
    print("Loading raw data...")
    df = load_raw()
    print(f"  {df.shape[0]} rows, {df.shape[1]} columns")

    print("Decoding categorical codes...")
    df = decode_categoricals(df)

    print("Engineering features...")
    df = engineer_features(df)

    print("One-hot encoding...")
    df_encoded = one_hot_encode(df)

    df_encoded.to_csv(OUT_PATH, index=False)
    print(f"Saved processed dataset -> {OUT_PATH}")
    print(f"  Final shape: {df_encoded.shape}")
    print(f"  Target balance: {df_encoded['target'].value_counts(normalize=True).round(3).to_dict()}")

    return df, df_encoded


if __name__ == "__main__":
    run()
