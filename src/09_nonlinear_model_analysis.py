import os as _os

import polars as pl
import pandas as pd
import numpy as np

import json
import time
import sklearn

from pathlib import Path

from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

# ==================================================
# 1. FILE PATHS
# ==================================================

BASE = Path(_os.environ.get("FRAUD_DATA_HOME", str(Path.home())))

DATA_PATH = (
    BASE
    / "data_integrity"
    / "transactions_deduplicated.parquet"
)

HISTORY_PATH = (
    BASE
    / "historical_analysis"
    / "historical_features.parquet"
)

OUTPUT = BASE / "nonlinear_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("STARTING NONLINEAR MODEL ANALYSIS")

# ==================================================
# 2. FEATURE SELECTION
# ==================================================

numeric_features = [
    "customer_age",
    "amount_usd",
    "balance_before",
    "credit_score"
]

categorical_features = [
    "gender",
    "country",
    "currency",
    "account_type",
    "transaction_type",
    "transaction_category",
    "merchant_industry",
    "payment_method",
    "channel",
    "device_type",
    "income_bracket",
    "day_of_week",
    "hour",
    "month"
]

raw = pl.scan_parquet(DATA_PATH)

schema = raw.collect_schema().names()

for feature in ["has_loan", "has_investment"]:
    if feature in schema:
        categorical_features.append(feature)

required = [
    "transaction_id",
    "year",
    "fraud_flag",
    "risk_score"
] + numeric_features + categorical_features

# ==================================================
# 3. LOAD DEVELOPMENT DATA
# ==================================================

print("\nLoading transaction data...")

data = (
    raw.with_columns(
        pl.col("year").cast(pl.Int64)
    )
    .filter(pl.col("year").is_in([2023, 2024]))
    .select(required)
    .collect()
    .to_pandas()
)

print("Loading historical features...")

history = pd.read_parquet(HISTORY_PATH)

history_features = [
    c for c in history.columns
    if c.startswith("customer_")
    or c.startswith("account_")
]

assert len(history_features) == 22

assert data["transaction_id"].is_unique
assert history["transaction_id"].is_unique

assert len(data) == 695390
assert len(history) == 695390

# Merge and verify one-to-one alignment

pdf = data.merge(
    history[
        [
            "transaction_id",
            "year",
            "fraud_flag"
        ] + history_features
    ],
    on="transaction_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_history"),
    indicator=True
)

assert (pdf["_merge"] == "both").all()

assert (
    pdf["year"] == pdf["year_history"]
).all()

assert (
    pdf["fraud_flag"]
    == pdf["fraud_flag_history"]
).all()

pdf = pdf.drop(columns=[
    "_merge",
    "year_history",
    "fraud_flag_history"
])

del data, history

# Stable ordering for reproducibility

pdf = pdf.sort_values(
    "transaction_id"
).reset_index(drop=True)

# ==================================================
# 4. PREPROCESSING
# ==================================================

all_numeric = (
    numeric_features
    + history_features
    + ["risk_score"]
)

pdf[all_numeric] = (
    pdf[all_numeric]
    .astype(float)
    .replace([np.inf, -np.inf], np.nan)
)

for column in categorical_features:

    pdf[column] = (
        pdf[column]
        .astype("string")
        .fillna("__MISSING__")
        .astype(str)
    )

train = pdf[pdf["year"] == 2023].copy()
validation = pdf[pdf["year"] == 2024].copy()

del pdf

y_train = train["fraud_flag"].to_numpy()
y_val = validation["fraud_flag"].to_numpy()

assert len(train) == 347184
assert len(validation) == 348206

assert set(np.unique(y_train)) == {0, 1}
assert set(np.unique(y_val)) == {0, 1}

assert np.isfinite(train["risk_score"]).all()
assert np.isfinite(validation["risk_score"]).all()

print("Training records:", len(train))
print("Validation records:", len(validation))
print("Historical features:", len(history_features))

# Encode categorical variables using training data only

encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

cat_train = encoder.fit_transform(
    train[categorical_features]
)

cat_val = encoder.transform(
    validation[categorical_features]
)

for column, categories in zip(
    categorical_features,
    encoder.categories_
):

    if len(categories) > 255:

        raise ValueError(
            f"{column} exceeds categorical bin limit."
        )

# ==================================================
# 5. EVALUATION FUNCTION
# ==================================================

results = []

prediction_report = pd.DataFrame({
    "transaction_id":
        validation["transaction_id"].to_numpy(),
    "fraud_flag": y_val
})

def evaluate(
    name,
    scores,
    feature_count,
    probability=True,
    training_seconds=None,
    iterations=None
):

    auc = roc_auc_score(y_val, scores)

    ap = average_precision_score(
        y_val, scores
    )

    results.append({
        "model": name,
        "feature_count": feature_count,
        "training_records": len(train),
        "validation_records": len(validation),
        "validation_prevalence": float(y_val.mean()),
        "roc_auc": auc,
        "average_precision": ap,
        "ap_lift_over_prevalence":
            ap / y_val.mean(),
        "brier_score":
            brier_score_loss(y_val, scores)
            if probability else None,
        "log_loss":
            log_loss(y_val, scores, labels=[0, 1])
            if probability else None,
        "training_seconds": training_seconds,
        "boosting_iterations": iterations
    })

    prediction_report[name] = scores

    print("\nMODEL:", name)
    print("ROC-AUC:", auc)
    print("Average precision:", ap)

# ==================================================
# 6. BASELINE EXPERIMENTS
# ==================================================

evaluate(
    "N0_prevalence_baseline",
    np.full(len(validation), y_train.mean()),
    feature_count=0
)

evaluate(
    "N1_raw_risk_score",
    validation["risk_score"].to_numpy(),
    feature_count=1,
    probability=False
)

# ==================================================
# 7. NONLINEAR EXPERIMENTS
# ==================================================

experiments = [
    (
        "N2_current_features",
        numeric_features,
        True
    ),
    (
        "N3_historical_features",
        history_features,
        False
    ),
    (
        "N4_current_and_historical",
        numeric_features + history_features,
        True
    ),
    (
        "N5_risk_only",
        ["risk_score"],
        False
    ),
    (
        "N6_all_features",
        numeric_features
        + history_features
        + ["risk_score"],
        True
    )
]

parameters = {
    "learning_rate": 0.05,
    "max_iter": 150,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 100,
    "l2_regularization": 5.0,
    "max_bins": 255,
    "early_stopping": False,
    "random_state": 42
}

feature_sets = []

for name, numerical, use_categories in experiments:

    print("\nTRAINING:", name)

    X_train = train[numerical].to_numpy(
        dtype=float
    )

    X_val = validation[numerical].to_numpy(
        dtype=float
    )

    categorical_mask = [False] * len(numerical)

    selected = numerical.copy()

    if use_categories:

        X_train = np.column_stack([
            X_train,
            cat_train
        ])

        X_val = np.column_stack([
            X_val,
            cat_val
        ])

        categorical_mask += (
            [True] * len(categorical_features)
        )

        selected += categorical_features

    model = HistGradientBoostingClassifier(
        categorical_features=categorical_mask,
        **parameters
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    predictions = model.predict_proba(
        X_val
    )[:, 1]

    evaluate(
        name,
        predictions,
        feature_count=len(selected),
        training_seconds=elapsed,
        iterations=int(model.n_iter_)
    )

    for feature in selected:

        feature_sets.append({
            "model": name,
            "feature": feature,
            "feature_type": (
                "categorical"
                if feature in categorical_features
                else "numerical"
            )
        })

    del X_train, X_val, model

# ==================================================
# 8. EXPORT RESULTS
# ==================================================

comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT / "nonlinear_model_comparison.csv",
    index=False
)

pd.DataFrame(feature_sets).to_csv(
    OUTPUT / "feature_set_summary.csv",
    index=False
)

# Keep individual predictions locally for future
# uncertainty analysis and model comparisons.

prediction_report.to_parquet(
    OUTPUT / "validation_predictions.parquet",
    index=False
)

metadata = {
    "algorithm": "HistGradientBoostingClassifier",
    "sklearn_version": sklearn.__version__,
    "pandas_version": pd.__version__,
    "polars_version": pl.__version__,
    "numpy_version": np.__version__,
    "training_year": 2023,
    "validation_year": 2024,
    "reserved_year": 2025,
    "parameters": parameters
}

with open(
    OUTPUT / "experiment_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

print("\nFINAL MODEL COMPARISON")

print(comparison.to_string(index=False))

print("\nNONLINEAR ANALYSIS COMPLETED")
print("Reports saved in:", OUTPUT)
