# Financial Transaction Intelligence & Fraud Detection

A reproducible synthetic-data case study in temporal validation, feature ablation, and potential label leakage.

**Main result:** On 2025 data, the risk-only random forest reached 94.18% average precision. The no-risk random forest reached 1.621% against a 1.606% prevalence baseline. The score's provenance is unverified, so risk-inclusive metrics do not demonstrate a deployable fraud detector.

- Open [dashboard.html](dashboard.html) for the offline dashboard. No server, login, libraries or internet access are required.
- Read [REPORT.md](REPORT.md) for methods, findings and limits.
- Read [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) for the forward-year design.
- See [results/](results/) for aggregate CSVs and [src/](src/) for the reproducible analysis.
- Original datasets, individual predictions, model binaries and account-level files are not distributed in this portfolio. Confirm the original dataset's source and license before adding it to any public repo.

## Reproduce locally

Use the same original synthetic CSV and a fresh analysis directory. In PowerShell, from the extracted portfolio directory:

    python -m pip install -r requirements.txt
    $env:FRAUD_DATA_HOME = 'C:\path\to\new-analysis-folder'
    $env:FRAUD_SOURCE_CSV = 'C:\path\to\synthetic_financial.csv'
    python src/04_data_integrity_investigation.py
    python src/08_historical_feature_engineering.py
    python src/09_nonlinear_model_analysis.py
    python src/10_random_forest_xgboost_analysis.py
    python src/11_model_uncertainty_and_calibration.py
    python src/12_unsupervised_analysis.py
    python src/13_forward_evaluation.py

Steps 04, 08, 09 and 10 regenerate intermediate files when needed; the actual project continuation used the existing saved outputs for Phase 11. The earlier preprocessing and model-generation scripts can overwrite their own outputs, so use a fresh analysis directory. Phase 13 saves model binaries locally; never load arbitrary untrusted Joblib files. GPU access is not required. Runtime depends on hardware.

This research evaluates synthetic records only. The 2025 year was reserved for this final fitted-model comparison but appeared in earlier exploratory analyses.
