"""
Conformal-Calibrated Bootstrap Ensemble Uncertainty (CBEU) for Blast-Induced Flyrock
and Adaptive Open-Pit Safety-Zone Design.

Code-only reference implementation with synthetic blasting benchmark (--synthetic)
or user-supplied CSV (--csv). No proprietary mine datasets are included.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, root_mean_squared_error


def generate_synthetic_blasting_data(n_samples: int = 320, seed: int = 42) -> pd.DataFrame:
    """Generate physically realistic open-pit bench blasting records (synthetic demo)."""
    rng = np.random.default_rng(seed)
    burden = rng.uniform(2.0, 5.5, n_samples)
    spacing = burden * rng.uniform(1.05, 1.45, n_samples)
    stemming = burden * rng.uniform(0.65, 1.25, n_samples)
    hole_diam = rng.choice([76.0, 115.0, 140.0, 165.0, 251.0], size=n_samples)
    hole_len = rng.uniform(7.5, 16.5, n_samples)
    powder_factor = rng.uniform(0.28, 0.85, n_samples)  # kg/m^3
    max_charge = rng.uniform(45.0, 420.0, n_samples)    # kg/delay
    rock_factor = rng.uniform(0.18, 0.34, n_samples)

    # Ballistic-inspired throw distance (m) with heteroscedastic scatter at high energy / low stemming
    energy_ratio = (powder_factor ** 0.72) * (max_charge ** 0.34) / ((stemming / burden) ** 0.55)
    base_throw = 22.0 * energy_ratio * (1.0 + 0.65 * rock_factor) * ((hole_diam / 115.0) ** 0.12)
    hetero_sigma = 0.08 + 0.09 * np.clip((powder_factor - 0.35) / 0.5, 0.0, 1.0)
    flyrock = np.clip(base_throw * np.exp(rng.normal(0.0, hetero_sigma)), 18.0, 420.0)

    return pd.DataFrame({
        "B": burden,
        "S": spacing,
        "St": stemming,
        "D": hole_diam,
        "L": hole_len,
        "PF": powder_factor,
        "MC": max_charge,
        "K": rock_factor,
        "S_B": spacing / burden,
        "St_B": stemming / burden,
        "Flyrock": flyrock,
    })


def richards_moore_baseline(df: pd.DataFrame) -> np.ndarray:
    """Simple empirical scaled-burden ballistic prior for benchmarking."""
    scaled = (df["MC"].values ** 0.5) / np.maximum(df["B"].values, 0.5)
    return 18.0 * (scaled ** 0.9)


class CBEUFlyrockPredictor:
    """
    Conformal-Calibrated Bootstrap Ensemble Uncertainty (CBEU).

    Combines bootstrap diversity across heterogeneous tree ensembles with
    locally adaptive split conformal calibration:
        [y_hat(x) - q_alpha * sigma(x),  y_hat(x) + q_alpha * sigma(x)]
    """

    def __init__(self, n_bootstraps: int = 15, random_state: int = 42):
        self.n_bootstraps = n_bootstraps
        self.random_state = random_state
        self.models = []
        self.q_two_sided = {}
        self.q_upper = {}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, X_cal: np.ndarray, y_cal: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        self.models = []
        n = len(X_train)
        for b in range(self.n_bootstraps):
            idx = rng.integers(0, n, size=n)
            if b % 3 == 0:
                m = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=self.random_state + b)
            elif b % 3 == 1:
                m = ExtraTreesRegressor(n_estimators=60, max_depth=8, random_state=self.random_state + b)
            else:
                m = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.06, random_state=self.random_state + b)
            m.fit(X_train[idx], np.log(np.maximum(y_train[idx], 1e-3)))
            self.models.append(m)

        med_cal, sig_cal = self._raw_predict(X_cal)
        scores_two = np.abs(y_cal - med_cal) / np.maximum(sig_cal, 1e-3)
        scores_up = (y_cal - med_cal) / np.maximum(sig_cal, 1e-3)

        n_cal = len(y_cal)
        for alpha in (0.90, 0.95):
            k_idx = min(int(np.ceil(alpha * (n_cal + 1))) - 1, n_cal - 1)
            self.q_two_sided[alpha] = float(np.sort(scores_two)[max(k_idx, 0)])
            self.q_upper[alpha] = float(np.sort(scores_up)[max(k_idx, 0)])
        return self

    def _raw_predict(self, X: np.ndarray):
        preds = np.vstack([np.exp(m.predict(X)) for m in self.models])
        median = np.median(preds, axis=0)
        sigma = np.std(preds, axis=0, ddof=1)
        return median, np.maximum(sigma, 1e-3)

    def predict_intervals(self, X: np.ndarray, alpha: float = 0.90) -> pd.DataFrame:
        med, sig = self._raw_predict(X)
        q2 = self.q_two_sided[alpha]
        qu = self.q_upper[alpha]
        lo = np.maximum(0.0, med - q2 * sig)
        hi = med + q2 * sig
        safety_upper = med + qu * sig
        return pd.DataFrame({
            "CBEU_Median": med,
            "Ensemble_Std": sig,
            "Lower": lo,
            "Upper": hi,
            "Width": hi - lo,
            "Safety_Clearance_Upper": safety_upper,
        })


def main():
    parser = argparse.ArgumentParser(description="CBEU Flyrock Safety-Zone Predictor")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV with blasting features and Flyrock column")
    parser.add_argument("--alpha", type=float, default=0.90, choices=[0.90, 0.95])
    args = parser.parse_args()

    df = pd.read_csv(args.csv) if args.csv else generate_synthetic_blasting_data()
    feature_cols = [c for c in df.columns if c != "Flyrock"]
    X = df[feature_cols].values
    y = df["Flyrock"].values

    X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.22, random_state=42)
    X_train, X_cal, y_train, y_cal = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=42)

    model = CBEUFlyrockPredictor(n_bootstraps=15, random_state=42).fit(X_train, y_train, X_cal, y_cal)
    out = model.predict_intervals(X_test, alpha=args.alpha)

    r2 = r2_score(y_test, out["CBEU_Median"])
    rmse = root_mean_squared_error(y_test, out["CBEU_Median"])
    cov = np.mean((y_test >= out["Lower"]) & (y_test <= out["Upper"])) * 100
    safe_cov = np.mean(y_test <= out["Safety_Clearance_Upper"]) * 100
    r_adapt = np.corrcoef(out["Ensemble_Std"], out["Width"])[0, 1]

    print(f"CBEU Flyrock Test R2={r2:.3f} | RMSE={rmse:.2f} m | {int(args.alpha*100)}% Cov={cov:.1f}% | Upper Safety Cov={safe_cov:.1f}% | r(sigma, width)={r_adapt:.3f}")


if __name__ == "__main__":
    main()
