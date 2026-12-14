import os, sys
import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from train_cbeu_flyrock import generate_synthetic_blasting_data, CBEUFlyrockPredictor


def test_cbeu_flyrock_pipeline():
    df = generate_synthetic_blasting_data(n_samples=160, seed=7)
    X, y = df.drop(columns=["Flyrock"]).values, df["Flyrock"].values
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.25, random_state=7)
    X_tr, X_cal, y_tr, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.3, random_state=7)

    model = CBEUFlyrockPredictor(n_bootstraps=9, random_state=7).fit(X_tr, y_tr, X_cal, y_cal)
    out = model.predict_intervals(X_te, alpha=0.90)

    assert np.all(out["CBEU_Median"] > 0)
    assert np.all(out["Upper"] >= out["Lower"])
    assert np.all(out["Safety_Clearance_Upper"] >= out["CBEU_Median"])
    r_adapt = np.corrcoef(out["Ensemble_Std"], out["Width"])[0, 1]
    assert r_adapt > 0.90, f"Expected strong adaptivity correlation, got {r_adapt}"


if __name__ == "__main__":
    test_cbeu_flyrock_pipeline()
    print("PASS: flyrock-cbeu-conformal-safety")
