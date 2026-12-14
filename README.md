# Financial Transaction Intelligence & Fraud Detection

## Overview

An exploratory Python study of synthetic transaction data. The project tests how much fraud-detection performance remains after removing the supplied risk score, using a 2023 training set, 2024 validation, and a 2025 forward evaluation.

## Exploratory Findings

- **With the risk score:** The risk-only random forest reached **94.18% average precision** in 2025.
- **Without the risk score:** The random forest reached **1.621%**, compared with a **1.606%** prevalence baseline.
- **Interpretation:** The score explains most of the apparent predictive power. Its origin and availability at the time of a transaction were not verified, so these findings do not establish a deployable detector.

![2025 fraud model average precision, with a separate zoomed comparison of the baseline and no-risk model](fraud_detection_results.png)

## Notebook & Data

- [fraud_detection_analysis.ipynb](fraud_detection_analysis.ipynb): Notebook with code, result tables, and the chart.
- [fraud_model_results.csv](fraud_model_results.csv): Aggregate 2024 and 2025 metrics. Raw transactions, individual predictions, and fitted models are not published.

## Supporting Work

- [Technical report](docs/REPORT.md) and [evaluation protocol](docs/EVALUATION_PROTOCOL.md)
- [Interactive dashboard](docs/dashboard.html) (download and open in a browser)
- [Python scripts](src/) and [phase results](results/)
- [Reproduction instructions](docs/REPRODUCE.md)
