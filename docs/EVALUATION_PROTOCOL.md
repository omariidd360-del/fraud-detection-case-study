# Forward-year evaluation protocol

Freeze this plan before computing 2025 model metrics.

- Fit only on 2023. Reconstruct Phase 10 RF without risk score (primary prospective feature ablation), RF risk score only (forensic probability comparator) and XGBoost all features (secondary ranking comparator) with saved features, parameters and seed 42. Verify predictions agree with the original saved 2024 predictions before accessing 2025 in this run. Also include the 2023 prevalence baseline and the raw risk score as ranking-only.
- Construct 2025 historical features from strictly earlier transactions using the original Phase 8 recipe; verify the reconstructed 2024 historical values match the saved development features. Do not fit preprocessing, tune thresholds, or recalibrate on 2025.
- Report average precision and ROC-AUC for all scores, plus Brier and log loss for probabilities. Show observed prevalence and fixed calibration bins. No operating threshold or production recommendation is specified.
- Disclose prior pooled 2023–2025 labeled risk-score exploration and prior inspection of aggregate 2025 prevalence. This is a forward-year model evaluation, not a fully blinded confirmation of the score-band pattern.
- The score's generator lineage and availability at decision time are unverified. Treat risk-inclusive results as forensic, not performance evidence for deployable fraud screening.
