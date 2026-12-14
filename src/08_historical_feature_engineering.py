import os as _os

import polars as pl
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

FILE_PATH = (
    Path(_os.environ.get("FRAUD_DATA_HOME", str(Path.home())))
    / "data_integrity"
    / "transactions_deduplicated.parquet"
)

OUTPUT = Path(_os.environ.get("FRAUD_DATA_HOME", str(Path.home()))) / "historical_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("STARTING HISTORICAL FEATURE ENGINEERING")

# ==================================================
# 1. LOAD DEVELOPMENT DATA
# ==================================================

df = (
    pl.scan_parquet(FILE_PATH)
    .with_columns(pl.col("year").cast(pl.Int64))
    .filter(pl.col("year").is_in([2023, 2024]))
)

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

schema = df.collect_schema().names()

for feature in ["has_loan", "has_investment"]:
    if feature in schema:
        categorical_features.append(feature)

required = [
    "transaction_id",
    "customer_id",
    "account_id",
    "transaction_timestamp",
    "year",
    "fraud_flag"
] + numeric_features + categorical_features

data = (
    df.select(required)
    .with_columns([
        pl.col(c)
        .cast(pl.String)
        .fill_null("__MISSING__")
        for c in categorical_features
    ])
    .collect()
)

pdf = pd.DataFrame({
    c: data[c].to_numpy()
    for c in data.columns
})

del data

pdf[numeric_features] = (
    pdf[numeric_features]
    .astype(float)
    .replace([np.inf, -np.inf], np.nan)
)

pdf["_timestamp"] = pd.to_datetime(
    pdf["transaction_timestamp"],
    errors="raise",
    utc=True
)

if pdf[
    ["customer_id", "account_id", "_timestamp"]
].isna().any().any():

    raise ValueError(
        "Missing identifiers or timestamps detected."
    )

if not (
    pdf["_timestamp"].dt.year == pdf["year"]
).all():

    raise ValueError("Timestamp and year mismatch.")

if set(pdf["fraud_flag"].unique()) != {0, 1}:
    raise ValueError("Invalid fraud labels.")

pdf = pdf.sort_values(
    ["_timestamp", "transaction_id"]
).reset_index(drop=True)

for entity in ["customer_id", "account_id"]:

    if pdf.duplicated(
        [entity, "_timestamp"]
    ).any():

        raise ValueError(
            f"Timestamp collisions detected for {entity}"
        )

if not np.isfinite(pdf["amount_usd"]).all():
    raise ValueError("Non-finite USD amounts detected.")

pdf["_log_amount"] = np.log1p(
    np.abs(pdf["amount_usd"])
)

pdf["_log_amount_squared"] = (
    pdf["_log_amount"] ** 2
)

# ==================================================
# 2. ENTITY CONSISTENCY INVESTIGATION
# ==================================================

print("\n1. Investigating identifier consistency...")

consistency_results = []

entity_attributes = {
    "customer_id": [
        "gender",
        "country",
        "income_bracket"
    ],
    "account_id": [
        "currency",
        "account_type",
        "country"
    ]
}

for entity, attributes in entity_attributes.items():

    for attribute in attributes:

        valid = pdf.loc[
            pdf[attribute] != "__MISSING__",
            [entity, attribute]
        ]

        summary = (
            valid.groupby(entity)[attribute]
            .agg(["size", "nunique"])
        )

        eligible = summary[summary["size"] >= 2]

        inconsistent = (
            eligible["nunique"] > 1
        ).sum()

        consistency_results.append({
            "entity": entity,
            "attribute": attribute,
            "entities_with_multiple_observations": len(eligible),
            "entities_with_multiple_values": int(inconsistent),
            "multiple_value_rate": (
                inconsistent / len(eligible)
                if len(eligible) else np.nan
            )
        })

age_summary = (
    pdf.groupby("customer_id")["customer_age"]
    .agg(["count", "min", "max"])
)

age_summary = age_summary[
    age_summary["count"] >= 2
]

age_range = (
    age_summary["max"] - age_summary["min"]
)

consistency_results.append({
    "entity": "customer_id",
    "attribute": "customer_age_range_above_2",
    "entities_with_multiple_observations": len(age_summary),
    "entities_with_multiple_values": int(
        (age_range > 2).sum()
    ),
    "multiple_value_rate": float(
        (age_range > 2).mean()
    )
})

pd.DataFrame(consistency_results).to_csv(
    OUTPUT / "entity_consistency.csv",
    index=False
)

# ==================================================
# 3. HISTORICAL BEHAVIORAL FEATURE ENGINEERING
# ==================================================

print("\n2. Generating historical features...")

history_features = []
coverage_results = []

for entity, prefix in [
    ("customer_id", "customer"),
    ("account_id", "account")
]:

    print("Processing:", entity)

    grouped = pdf.groupby(entity, sort=False)

    # Number of strictly earlier transactions
    n = grouped.cumcount()

    denominator = n.replace(0, np.nan)

    # Previous transaction time
    days_since_previous = (
        grouped["_timestamp"]
        .diff()
        .dt.total_seconds() / 86400
    )

    # Previous amounts only
    cumulative_sum = grouped[
        "_log_amount"
    ].cumsum()

    prior_sum = (
        cumulative_sum.groupby(
            pdf[entity], sort=False
        ).shift(fill_value=0)
    )

    cumulative_squares = grouped[
        "_log_amount_squared"
    ].cumsum()

    prior_squares = (
        cumulative_squares.groupby(
            pdf[entity], sort=False
        ).shift(fill_value=0)
    )

    prior_mean = prior_sum / denominator

    variance_numerator = (
        prior_squares
        - prior_sum ** 2 / denominator
    ).clip(lower=0)

    prior_std = np.sqrt(
        variance_numerator
        / (n - 1).where(n >= 2)
    )

    deviation = (
        pdf["_log_amount"] - prior_mean
    )

    zscore = (
        deviation
        / prior_std.where(prior_std > 1e-8)
    ).clip(-20, 20)

    # Previous transaction velocity
    count_7d = np.zeros(len(pdf), dtype=np.int32)
    count_30d = np.zeros(len(pdf), dtype=np.int32)

    for lag in range(1, int(n.max()) + 1):

        past_timestamp = grouped[
            "_timestamp"
        ].shift(lag)

        elapsed = (
            pdf["_timestamp"] - past_timestamp
        )

        count_7d += (
            elapsed <= pd.Timedelta(days=7)
        ).to_numpy(dtype=np.int32)

        count_30d += (
            elapsed <= pd.Timedelta(days=30)
        ).to_numpy(dtype=np.int32)

    # Previous frequency of the current country
    same_country_count = (
        pdf.groupby(
            [entity, "country"], sort=False
        ).cumcount()
    )

    # Previous frequency of current payment method
    same_payment_count = (
        pdf.groupby(
            [entity, "payment_method"], sort=False
        ).cumcount()
    )

    features = {
        "prior_transaction_count": n,

        "log_days_since_previous":
            np.log1p(days_since_previous),

        "historical_log_amount_mean":
            prior_mean,

        "historical_log_amount_std":
            prior_std,

        "amount_deviation":
            deviation,

        "absolute_amount_deviation":
            deviation.abs(),

        "amount_zscore":
            zscore,

        "transactions_last_7d":
            count_7d,

        "transactions_last_30d":
            count_30d,

        "prior_same_country_share":
            same_country_count / denominator,

        "prior_same_payment_share":
            same_payment_count / denominator
    }

    for name, values in features.items():

        column = f"{prefix}_{name}"

        pdf[column] = values

        history_features.append(column)

    # Verify feature coverage by year
    for year in [2023, 2024]:

        mask = pdf["year"] == year

        counts = n[mask]

        coverage_results.append({
            "year": year,
            "entity": entity,
            "transaction_count": int(mask.sum()),
            "no_prior_history": int((counts == 0).sum()),
            "at_least_one_prior": int((counts >= 1).sum()),
            "at_least_two_prior": int((counts >= 2).sum()),
            "at_least_three_prior": int((counts >= 3).sum()),
            "mean_prior_count": float(counts.mean()),
            "median_prior_count": float(counts.median()),
            "prior_history_rate": float(
                (counts >= 1).mean()
            ),
            "recent_30d_history_rate": float(
                (count_30d[mask.to_numpy()] > 0).mean()
            )
        })

pd.DataFrame(coverage_results).to_csv(
    OUTPUT / "history_coverage.csv",
    index=False
)

# ==================================================
# 4. SAVE ENGINEERED FEATURES
# ==================================================

print("\n3. Saving historical features...")

pdf[
    ["transaction_id", "year", "fraud_flag"]
    + history_features
].to_parquet(
    OUTPUT / "historical_features.parquet",
    index=False
)

feature_summary = (
    pdf.groupby("year")[history_features]
    .agg(["count", "mean", "std", "median"])
)

feature_summary.to_csv(
    OUTPUT / "historical_feature_statistics.csv"
)

# ==================================================
# 5. TEMPORAL TRAINING AND VALIDATION
# ==================================================

train = pdf[pdf["year"] == 2023]
validation = pdf[pdf["year"] == 2024]

y_train = train["fraud_flag"].to_numpy()
y_val = validation["fraud_flag"].to_numpy()

assert len(train) == 347184
assert len(validation) == 348206

print("\nTraining records:", len(train))
print("Validation records:", len(validation))
print("Historical features:", len(history_features))

# ==================================================
# 6. BUILD LOGISTIC REGRESSION PIPELINE
# ==================================================

def build_model(numeric, categorical):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            add_indicator=True
        )),
        ("scaler", StandardScaler())
    ])

    transformers = [
        ("numeric", numeric_pipeline, numeric)
    ]

    if categorical:

        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            categorical
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers,
        sparse_threshold=1.0
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=500
        ))
    ])

# ==================================================
# 7. MODEL EVALUATION
# ==================================================

results = []

def evaluate(name, probabilities, iterations=None):

    auc = roc_auc_score(y_val, probabilities)
    ap = average_precision_score(y_val, probabilities)

    results.append({
        "model": name,
        "training_records": len(train),
        "validation_records": len(validation),
        "roc_auc": auc,
        "average_precision": ap,
        "ap_lift_over_prevalence": ap / y_val.mean(),
        "brier_score": brier_score_loss(
            y_val, probabilities
        ),
        "log_loss": log_loss(
            y_val, probabilities,
            labels=[0, 1]
        ),
        "solver_iterations": iterations
    })

    print("\nMODEL:", name)
    print("ROC-AUC:", auc)
    print("Average precision:", ap)

evaluate(
    "B0_prevalence_baseline",
    np.full(len(validation), y_train.mean())
)

experiments = [
    (
        "B1_behavioral_only",
        history_features,
        []
    ),
    (
        "B2_current_features",
        numeric_features,
        categorical_features
    ),
    (
        "B3_current_and_behavioral",
        numeric_features + history_features,
        categorical_features
    )
]

coefficient_reports = []

for name, numeric, categorical in experiments:

    print("\nTRAINING:", name)

    selected = numeric + categorical

    model = build_model(numeric, categorical)

    model.fit(
        train[selected],
        y_train
    )

    predictions = model.predict_proba(
        validation[selected]
    )[:, 1]

    classifier = model.named_steps["classifier"]

    evaluate(
        name,
        predictions,
        int(classifier.n_iter_.max())
    )

    feature_names = (
        model.named_steps["preprocessing"]
        .get_feature_names_out()
    )

    coefficients = classifier.coef_[0]

    coefficient_reports.append(
        pd.DataFrame({
            "model": name,
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients)
        })
    )

# ==================================================
# 8. EXPORT RESULTS
# ==================================================

comparison = pd.DataFrame(results)

comparison.to_csv(
    OUTPUT / "behavior_model_comparison.csv",
    index=False
)

pd.concat(
    coefficient_reports,
    ignore_index=True
).to_csv(
    OUTPUT / "behavior_model_coefficients.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))

print("\nINVESTIGATION COMPLETED")
print("Reports saved in:", OUTPUT)
