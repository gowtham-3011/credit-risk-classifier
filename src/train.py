"""
train.py
--------
Trains three models on the processed credit dataset and compares them:
  1. Logistic Regression (baseline, linear)
  2. Random Forest (non-linear, ensemble)
  3. XGBoost (gradient boosted trees - typically best for tabular credit data)

Evaluation follows banking industry standard: AUC-ROC is the primary
metric (not accuracy) because the classes are imbalanced (70/30).
5-fold stratified cross-validation is used to get a robust estimate.
"""

import pandas as pd
import numpy as np
import json
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix, roc_curve, classification_report
)
from xgboost import XGBClassifier

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed_credit.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "best_model.joblib")


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y


def evaluate_model(name, model, X_test, y_test, scaled=False, scaler=None):
    X_eval = scaler.transform(X_test) if scaled else X_test
    y_pred = model.predict(X_eval)
    y_proba = model.predict_proba(X_eval)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    return metrics, y_proba


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading processed data...")
    X, y = load_data()
    print(f"  Features: {X.shape[1]}, Samples: {X.shape[0]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    results = []
    roc_data = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # --- Model 1: Logistic Regression (baseline) ---
    print("\nTraining Logistic Regression (baseline)...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")
    lr.fit(X_train_scaled, y_train)
    metrics, proba = evaluate_model("Logistic Regression", lr, X_test, y_test, scaled=True, scaler=scaler)
    cv_scores = cross_val_score(lr, scaler.transform(X), y, cv=skf, scoring="roc_auc")
    metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_auc_std"] = round(cv_scores.std(), 4)
    results.append(metrics)
    roc_data["Logistic Regression"] = roc_curve(y_test, proba)
    print(f"  {metrics}")

    # --- Model 2: Random Forest ---
    print("\nTraining Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5,
        random_state=42, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    metrics, proba = evaluate_model("Random Forest", rf, X_test, y_test)
    cv_scores = cross_val_score(rf, X, y, cv=skf, scoring="roc_auc")
    metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_auc_std"] = round(cv_scores.std(), 4)
    results.append(metrics)
    roc_data["Random Forest"] = roc_curve(y_test, proba)
    print(f"  {metrics}")

    # --- Model 3: XGBoost ---
    print("\nTraining XGBoost...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42, eval_metric="logloss"
    )
    xgb.fit(X_train, y_train)
    metrics, proba = evaluate_model("XGBoost", xgb, X_test, y_test)
    cv_scores = cross_val_score(xgb, X, y, cv=skf, scoring="roc_auc")
    metrics["cv_auc_mean"] = round(cv_scores.mean(), 4)
    metrics["cv_auc_std"] = round(cv_scores.std(), 4)
    results.append(metrics)
    roc_data["XGBoost"] = roc_curve(y_test, proba)
    print(f"  {metrics}")

    # --- Save comparison table ---
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(OUT_DIR, "model_comparison.csv"), index=False)
    print("\n=== Model comparison ===")
    print(results_df.to_string(index=False))

    # --- Plot ROC curves ---
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = {"Logistic Regression": "#888780", "Random Forest": "#378ADD", "XGBoost": "#D85A30"}
    for name, (fpr, tpr, _) in roc_data.items():
        auc = results_df.loc[results_df["model"] == name, "roc_auc"].values[0]
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=colors[name], linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves - model comparison")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_roc_curves.png"), dpi=120)
    plt.close()

    # --- Confusion matrix for best model (XGBoost) ---
    y_pred_xgb = xgb.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_xgb)
    fig, ax = plt.subplots(figsize=(5, 4))
    import seaborn as sns
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix - XGBoost (test set)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "07_confusion_matrix.png"), dpi=120)
    plt.close()

    # --- Save best model + test split for downstream SHAP analysis ---
    joblib.dump(xgb, MODEL_PATH)
    X_test.to_csv(os.path.join(OUT_DIR, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(OUT_DIR, "y_test.csv"), index=False)
    print(f"\nBest model (XGBoost) saved -> {MODEL_PATH}")

    with open(os.path.join(OUT_DIR, "classification_report.txt"), "w") as f:
        f.write(classification_report(y_test, y_pred_xgb, target_names=["Good", "Bad"]))

    return results_df, xgb, X_test, y_test


if __name__ == "__main__":
    run()
