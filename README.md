# Conformal-Calibrated Bootstrap Ensemble Uncertainty (CBEU) for Blast-Induced Flyrock

Code-only repository implementing **CBEU (Conformal-Calibrated Bootstrap Ensemble Uncertainty)** for open-pit bench blasting flyrock prediction and **adaptive safety-zone clearance design**.

![CBEU Flyrock Safety-Zone & Adaptivity Demo](docs/demo_figure.png)
*Synthetic demonstration: blast-induced flyrock parity with 90% CBEU upper safety-clearance envelope (left) and locally adaptive interval width scaling tightly with ensemble uncertainty $\sigma$ (right).*

## Key Capabilities
- **Heterogeneous Bootstrap Ensemble:** Combines Random Forest, ExtraTrees, and Gradient Boosting in log-distance space to capture non-linear blasting geometry ($B, S, S_t, D, L, PF, MC, K$).
- **Locally Adaptive Conformal Calibration:** Scales split-conformal residuals by local ensemble dispersion $\sigma(\mathbf{x})$, producing tighter bounds for routine blasts and wider clearance margins for high-energy or low-stemming rounds.
- **One-Sided Safety Clearance Bound:** Calibrates conservative 90% and 95% upper throw envelopes tailored for blast exclusion-zone engineering.
- **Adaptivity Diagnostics:** Includes `scripts/plot_cbeu_adaptivity.py` to verify interval-width scaling against predicted throw distance and ensemble $\sigma$.

## Usage

```bash
pip install -r requirements.txt
python src/train_cbeu_flyrock.py --alpha 0.90
python scripts/plot_cbeu_adaptivity.py --output Figure_cbeu_adaptivity.png
```

> **Note:** No proprietary mine blasting datasets or unpublished manuscripts are included. Running without `--csv` executes the built-in synthetic bench-blasting benchmark.
