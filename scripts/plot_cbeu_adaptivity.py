"""
Plot CBEU interval-width adaptivity: Width vs Predicted Flyrock and Width vs Ensemble sigma.
Supports real Excel/CSV output (--input) or out-of-the-box synthetic mode (--synthetic).
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from train_cbeu_flyrock import generate_synthetic_blasting_data, CBEUFlyrockPredictor
from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=None, help="Optional Excel/CSV with CBEU_Median, Width, Ensemble_Std")
    parser.add_argument("--output", default="Figure_cbeu_adaptivity.png")
    args = parser.parse_args()

    if args.input and os.path.exists(args.input):
        data = pd.read_excel(args.input) if args.input.endswith(".xlsx") else pd.read_csv(args.input)
    else:
        df = generate_synthetic_blasting_data()
        X, y = df.drop(columns=["Flyrock"]).values, df["Flyrock"].values
        X_tmp, X_test, y_tmp, _ = train_test_split(X, y, test_size=0.22, random_state=42)
        X_tr, X_cal, y_tr, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=42)
        data = CBEUFlyrockPredictor(n_bootstraps=12).fit(X_tr, y_tr, X_cal, y_cal).predict_intervals(X_test, 0.90)

    y_pred = data["CBEU_Median"].values
    width = data["Width"].values
    sigma = data["Ensemble_Std"].values

    r_wp = np.corrcoef(y_pred, width)[0, 1]
    r_ws = np.corrcoef(sigma, width)[0, 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    ax1.scatter(y_pred, width, color="#1B365D", alpha=0.75, edgecolors="white", lw=0.4)
    z1 = np.polyfit(y_pred, width, 1)
    xs1 = np.sort(y_pred)
    ax1.plot(xs1, np.poly1d(z1)(xs1), "--", color="#D97706", lw=2)
    ax1.set_xlabel("CBEU Median Predicted Flyrock (m)")
    ax1.set_ylabel("90% Interval Width (m)")
    ax1.set_title(f"Width vs. Predicted Distance (r = {r_wp:.2f})")

    ax2.scatter(sigma, width, color="#0D9488", alpha=0.8, edgecolors="white", lw=0.4)
    z2 = np.polyfit(sigma, width, 1)
    xs2 = np.sort(sigma)
    ax2.plot(xs2, np.poly1d(z2)(xs2), "--", color="#1B365D", lw=2)
    ax2.set_xlabel("Ensemble Standard Deviation, sigma (m)")
    ax2.set_ylabel("90% Interval Width (m)")
    ax2.set_title(f"Width vs. Ensemble Uncertainty (r = {r_ws:.2f})")

    fig.tight_layout()
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", args.output)


if __name__ == "__main__":
    main()
