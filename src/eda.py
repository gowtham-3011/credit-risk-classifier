"""
eda.py
------
Exploratory Data Analysis on the German Credit dataset.
Generates and saves plots to outputs/ that reveal patterns behind
credit risk: class balance, feature distributions, correlations.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from preprocess import load_raw, decode_categoricals, engineer_features

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
sns.set_theme(style="whitegrid")


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load_raw()
    df = decode_categoricals(df)
    df = engineer_features(df)

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["target"].map({0: "Good (repaid)", 1: "Bad (default)"}).value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=["#1D9E75", "#D85A30"], ax=ax, legend=False)
    ax.set_title("Class balance: Good vs Bad credit risk")
    ax.set_ylabel("Number of applicants")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "01_class_balance.png"), dpi=120)
    plt.close()

    # 2. Credit amount distribution by target
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(data=df, x="credit_amount", hue=df["target"].map({0: "Good", 1: "Bad"}),
                fill=True, alpha=0.4, ax=ax, palette=["#1D9E75", "#D85A30"])
    ax.set_title("Credit amount distribution: Good vs Bad")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "02_credit_amount_dist.png"), dpi=120)
    plt.close()

    # 3. Default rate by checking account status
    fig, ax = plt.subplots(figsize=(7, 4))
    rate = df.groupby("checking_account_status")["target"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, hue=rate.index, palette="Reds_r", ax=ax, legend=False)
    ax.set_title("Default rate by checking account status")
    ax.set_ylabel("Default rate")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "03_default_by_checking_status.png"), dpi=120)
    plt.close()

    # 4. Correlation heatmap (numeric features only)
    numeric_df = df.select_dtypes(include=["int64", "float64"])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), cmap="RdBu_r", center=0, annot=False, ax=ax)
    ax.set_title("Correlation matrix - numeric features")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "04_correlation_heatmap.png"), dpi=120)
    plt.close()

    # 5. Age vs default rate
    fig, ax = plt.subplots(figsize=(6, 4))
    age_rate = df.groupby("age_group", observed=True)["target"].mean()
    sns.barplot(x=age_rate.index, y=age_rate.values, hue=age_rate.index, palette="Oranges", ax=ax, legend=False)
    ax.set_title("Default rate by age group")
    ax.set_ylabel("Default rate")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "05_default_by_age.png"), dpi=120)
    plt.close()

    print(f"Saved 5 EDA plots to {OUT_DIR}")

    # Print a few key stats to console (useful for README / interview talking points)
    print("\n--- Key EDA findings ---")
    print(f"Overall default rate: {df['target'].mean():.1%}")
    print(f"Default rate with no savings account: {df[df['savings_account']=='unknown/none']['target'].mean():.1%}")
    print(f"Default rate with savings >= 1000 DM: {df[df['savings_account']=='>= 1000 DM']['target'].mean():.1%}")
    print(f"Mean credit amount (Bad): {df[df['target']==1]['credit_amount'].mean():.0f} DM")
    print(f"Mean credit amount (Good): {df[df['target']==0]['credit_amount'].mean():.0f} DM")


if __name__ == "__main__":
    run()
