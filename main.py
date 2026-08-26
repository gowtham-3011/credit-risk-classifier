"""
main.py
-------
Runs the full credit risk pipeline end-to-end:
  preprocess -> EDA -> train (3 models) -> SHAP explainability

Usage:
    python main.py
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import preprocess
import eda
import train
import explain


def main():
    print("=" * 60)
    print("STEP 1/4: Preprocessing")
    print("=" * 60)
    preprocess.run()

    print("\n" + "=" * 60)
    print("STEP 2/4: Exploratory Data Analysis")
    print("=" * 60)
    eda.run()

    print("\n" + "=" * 60)
    print("STEP 3/4: Model training and evaluation")
    print("=" * 60)
    train.run()

    print("\n" + "=" * 60)
    print("STEP 4/4: SHAP explainability")
    print("=" * 60)
    explain.run()

    print("\n" + "=" * 60)
    print("DONE. Check the outputs/ folder for all plots and results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
