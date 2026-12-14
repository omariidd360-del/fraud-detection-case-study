# Financial Transaction Intelligence & Fraud Detection
## Technical research report

### Finding
The strongest apparent signal in this synthetic dataset is the supplied risk score. In 2024, the risk-only random forest reached **94.41%** average precision, while the no-risk random forest reached **1.663%** against a **1.622%** baseline. In 2025 the corresponding figures were **94.18%**, **1.621%**, and **1.606%**. This documents dependence on the supplied score. The dataset does not establish the score's generation mechanism, its decision-time availability, or performance on real transactions.

### Data and split
The earlier investigation removed exact duplicate rows from 1,050,000 synthetic transactions. The resulting chronological split contains 347,184 fitting rows (2023), 348,206 validation rows (2024), and 346,946 forward-evaluation rows (2025). AP for a constant score equals label prevalence. All preprocessing and estimator fitting used 2023. Phase 8 constructed customer/account history from strictly earlier transactions; prior phases observed that entity attributes can change unexpectedly, so behavioral histories should not be read as verified profiles.

The deduplicated integrity audit flagged 249 scores above one; the raw score is therefore treated as a ranking, not a probability. The audit also flagged 51,967 negative transaction amounts. Negative amounts are flagged for interpretation, not automatically treated as errors, as they can represent reversals or signed flows. Aggregate integrity results and the yearly population are included in the portfolio.

### Phase 11 | Model uncertainty and calibration
The existing 2024 scores for 13 models and baselines were joined one-to-one by transaction ID and checked for label agreement. Point metrics were checked against scikit-learn. The paired stratified bootstrap used 500 draws and the same transaction resamples for each model, fixing the observed class counts. For the no-risk random forest, the 2024 AP gain over prevalence was **0.0414 percentage points** (exploratory 95% interval: 0.0003 to 0.0823); ROC-AUC was 0.508530. The AUC difference versus 0.5 was 0.008530 with interval 0.000540 to 0.015092. These small nominal gains came with worse Brier score and log loss than a constant forecast. This is not practically useful independent detection evidence.

Among the compared models, the risk-only random forest led AP, Brier score and log loss; XGBoost with all features led ROC-AUC on 2024. Fixed-bin reliability summaries are provided separately. A low average calibration error for a near-constant model does not demonstrate useful discrimination. These are exploratory transaction-level intervals conditional on the fitted models and the class mix. They are not adjusted for multiple comparisons and do not capture retraining uncertainty, entity dependence, or temporal shifts.

### Phase 12 | Structure without the risk score
A seeded sample of 50,000 2023 rows fit the encoders, a 20-component PCA, six mini-batch k-means clusters on the first 10 PCA dimensions, and Isolation Forest. Numeric variables were median-imputed and standardized; categorical variables were one-hot encoded without scaling. Fraud labels, the risk score, and raw entity IDs were not inputs. The first 20 components captured 70.0% of encoded fit-sample variance, which is representation-dependent, not a fraud finding. All 348,206 rows were scored in 2024 without tuning by label.

| Anomaly score | 2024 ROC-AUC | 2024 AP |
|---|---:|---:|
| cluster_distance | 0.502148 | 1.638% |
| pca_error | 0.506844 | 1.661% |
| isolation | 0.506215 | 1.652% |

| Cluster | Transactions | Flagged fraud | Fraud rate |
|---|---:|---:|---:|
| 0 | 3,399 | 47 | 1.383% |
| 1 | 19,004 | 305 | 1.605% |
| 2 | 131,990 | 2,101 | 1.592% |
| 3 | 153,573 | 2,567 | 1.672% |
| 4 | 31,858 | 495 | 1.554% |
| 5 | 8,382 | 133 | 1.587% |

Best exploratory anomaly AP was 1.661% versus 1.622% prevalence. Clustering described structure but did not yield a clearly useful fraud-screening signal.

### Phase 13 | Forward evaluation
The written evaluation protocol fixed three model recipes and two comparators before scoring 2025. The three models were rebuilt from the original 2023 configurations. Their saved 2024 probability predictions were reproduced within numerical tolerance, and the rebuilt 2024 history matched the saved features. The 2025 scoring did not retune models, refit preprocessing, or choose operational thresholds. Earlier pooled work had already examined labeled risk-score patterns across 2023–2025, and aggregate 2025 prevalence had been shown. This is a forward-year model evaluation, not a fully blinded test of the score relationship.

| Year | Model | ROC-AUC | AP | Brier | Log loss |
|---|---|---:|---:|---:|---:|
| 2024 | Prevalence baseline | 0.500000 | 1.622% | 0.015957 | 0.082940 |
| 2024 | Random forest, no risk score | 0.508530 | 1.663% | 0.015958 | 0.082976 |
| 2024 | Raw risk score (ranking only) | 0.970294 | 88.845% | n/a | n/a |
| 2024 | Random forest, risk score only | 0.969536 | 94.410% | 0.000968 | 0.007871 |
| 2024 | XGBoost, all features | 0.972348 | 94.128% | 0.001422 | 0.009273 |
| 2025 | Prevalence baseline | 0.500000 | 1.606% | 0.015799 | 0.082270 |
| 2025 | Random forest, no risk score | 0.502915 | 1.621% | 0.015803 | 0.082357 |
| 2025 | Raw risk score (ranking only) | 0.968474 | 88.160% | n/a | n/a |
| 2025 | Random forest, risk score only | 0.968710 | 94.176% | 0.001011 | 0.008123 |
| 2025 | XGBoost, all features | 0.967395 | 93.762% | 0.001504 | 0.009711 |

Raw scores are treated as rankings only. The Brier and log-loss columns are lower-is-better metrics. The 2025 metrics are descriptive point estimates rather than confirmatory tests.

### Model reliance
The selected development-year permutation checks measured the change in AP after shuffling individual features, with three permutations on the same 50,000-row 2024 sample. Positive drops mean the fitted model relied on the column in that sample. The listed no-risk features were selected from leading fitted importance terms; the results are exploratory, not causal explanations or a stable importance ranking.

| Model | Feature | Mean drop (pp) | Range (pp) |
|---|---|---:|---:|
| RF_without_risk | customer_age | +0.0263 | +0.0203 to +0.0293 |
| RF_without_risk | amount_usd | -0.0220 | -0.0420 to +0.0045 |
| RF_without_risk | balance_before | -0.0071 | -0.0178 to +0.0134 |
| RF_without_risk | credit_score | +0.0079 | -0.0007 to +0.0178 |
| RF_without_risk | customer_log_days_since_previous | -0.0020 | -0.0082 to +0.0015 |
| RF_without_risk | customer_historical_log_amount_mean | +0.0219 | +0.0097 to +0.0299 |
| RF_without_risk | customer_amount_deviation | -0.0018 | -0.0134 to +0.0144 |
| RF_without_risk | customer_absolute_amount_deviation | -0.0144 | -0.0359 to +0.0211 |
| RF_risk_only | risk_score | +93.3746 | +93.3306 to +93.4282 |

### Practical conclusion
Do not present these risk-inclusive scores as evidence of a production fraud detector. First establish who or what generated the score, which inputs it uses, whether they exist at decision time, and whether label information could be embedded in the score. A deployment claim would require independent real-world labels, a workflow-specific review budget, temporal and entity-aware validation, and checks for drift and subgroup harms. The portfolio contribution is the audit trail: a model can look excellent until a suspect input is isolated.
