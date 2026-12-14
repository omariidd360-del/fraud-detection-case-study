# Reproduce the fraud detection case study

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
