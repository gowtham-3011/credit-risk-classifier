"""
explain.py
----------
Generates SHAP explainability outputs for the trained XGBoost model:
  1. Global feature importance (summary plot) - which features matter most overall
  2. Individual prediction explanation (waterfall plot) - why THIS applicant
     was flagged as high risk, in a format a loan officer or regulator can read.
"""

import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MODEL_PATH = os.path.join(OUT_DIR, "best_model.joblib")


def run():
    print("Loading trained model and test data...")
    model = joblib.load(MODEL_PATH)
    X_test = pd.read_csv(os.path.join(OUT_DIR, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(OUT_DIR, "y_test.csv")).squeeze()

    print("Computing SHAP values (TreeExplainer)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    # --- 1. Global summary plot: which features drive predictions overall ---
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False, max_display=12)
    plt.title("Global feature importance (SHAP)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "08_shap_summary.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print("  Saved global SHAP summary plot")

    # --- 2. Individual explanation for a high-risk applicant ---
    model_pred_proba = model.predict_proba(X_test)[:, 1]
    # Find a confidently-predicted "Bad" applicant to explain
    high_risk_idx = model_pred_proba.argmax()

    plt.figure()
    shap.plots.waterfall(shap_values[high_risk_idx], max_display=10, show=False)
    plt.title(f"Why applicant #{high_risk_idx} was flagged high-risk")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "09_shap_waterfall_highrisk.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved individual explanation for applicant #{high_risk_idx} "
          f"(predicted default probability: {model_pred_proba[high_risk_idx]:.1%})")

    # --- 3. Individual explanation for a low-risk (safe) applicant, for contrast ---
    low_risk_idx = model_pred_proba.argmin()
    plt.figure()
    shap.plots.waterfall(shap_values[low_risk_idx], max_display=10, show=False)
    plt.title(f"Why applicant #{low_risk_idx} was flagged low-risk")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "10_shap_waterfall_lowrisk.png"), dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved individual explanation for applicant #{low_risk_idx} "
          f"(predicted default probability: {model_pred_proba[low_risk_idx]:.1%})")

    # --- 4. Top global drivers as a text summary (useful for README / interview) ---
    mean_abs_shap = pd.DataFrame({
        "feature": X_test.columns,
        "mean_abs_shap": abs(shap_values.values).mean(axis=0)
    }).sort_values("mean_abs_shap", ascending=False)

    mean_abs_shap.head(10).to_csv(os.path.join(OUT_DIR, "shap_top_features.csv"), index=False)
    print("\nTop 10 global risk drivers (by mean |SHAP value|):")
    print(mean_abs_shap.head(10).to_string(index=False))


if __name__ == "__main__":
    run()
