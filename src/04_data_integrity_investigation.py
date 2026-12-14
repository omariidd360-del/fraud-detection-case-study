import os as _os

import polars as pl
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

# UPDATE TO YOUR ORIGINAL CSV PATH
FILE_PATH = _os.environ["FRAUD_SOURCE_CSV"]

OUTPUT = Path(_os.environ.get("FRAUD_DATA_HOME", str(Path.home()))) / "data_integrity"
OUTPUT.mkdir(parents=True, exist_ok=True)

PARQUET_PATH = OUTPUT / "transactions_deduplicated.parquet"

print("STARTING DATA INTEGRITY INVESTIGATION")

raw = pl.scan_csv(FILE_PATH)

# ==================================================
# 1. REMOVE EXACT DUPLICATES
# ==================================================

print("\n1. Removing exact duplicate records...")

raw.unique(maintain_order=False).sink_parquet(
    PARQUET_PATH,
    compression="zstd"
)

df = pl.scan_parquet(PARQUET_PATH)

def dataset_summary(frame, stage):
    return frame.select([
        pl.lit(stage).alias("dataset"),
        pl.len().alias("total_records"),
        pl.col("transaction_id")
        .n_unique().alias("unique_transaction_ids"),
        pl.col("transaction_id")
        .null_count().alias("missing_transaction_ids"),
        pl.col("fraud_flag").sum().alias("fraud_count"),
        (pl.col("fraud_flag") == 0)
        .sum().alias("non_fraud_count"),
        pl.col("fraud_flag").mean().alias("fraud_rate")
    ]).collect()

before = dataset_summary(raw, "original")
after = dataset_summary(df, "deduplicated")

summary = pl.concat([before, after])

summary.write_csv(
    OUTPUT / "deduplication_summary.csv"
)

print(summary)

if (
    after["total_records"].item() != 1042336
    or after["unique_transaction_ids"].item() != 1042336
    or after["missing_transaction_ids"].item() != 0
):
    raise ValueError(
        "Unexpected deduplication result. "
        "Investigate before continuing."
    )

# ==================================================
# 2. RECHECK RISK SCORE PERFORMANCE
# ==================================================

print("\n2. Rechecking risk score performance...")

risk_results = []

for stage, frame in [
    ("original", raw),
    ("deduplicated", df)
]:
    data = frame.select([
        "fraud_flag",
        "risk_score"
    ]).collect()

    y = data["fraud_flag"].to_numpy()
    scores = data["risk_score"].to_numpy()

    risk_results.append({
        "dataset": stage,
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "fraud_prevalence": float(y.mean())
    })

pl.DataFrame(risk_results).write_csv(
    OUTPUT / "risk_performance_comparison.csv"
)

# ==================================================
# 3. DATA QUALITY FLAGS
# ==================================================

print("\n3. Investigating unusual numerical values...")

checks = {
    "age_zero":
        pl.col("customer_age") == 0,

    "age_below_zero":
        pl.col("customer_age") < 0,

    "age_above_120":
        pl.col("customer_age") > 120,

    "negative_amount":
        pl.col("amount") < 0,

    "zero_amount":
        pl.col("amount") == 0,

    "negative_amount_usd":
        pl.col("amount_usd") < 0,

    "negative_balance_before":
        pl.col("balance_before") < 0,

    "negative_balance_after":
        pl.col("balance_after") < 0,

    "risk_score_below_zero":
        pl.col("risk_score") < 0,

    "risk_score_above_one":
        pl.col("risk_score") > 1,

    "non_positive_exchange_rate":
        pl.col("exchange_rate_to_usd") <= 0,

    "missing_exchange_rate":
        pl.col("exchange_rate_to_usd").is_null()
}

total_rows = after["total_records"].item()

quality_results = []

for name, condition in checks.items():

    subset = df.filter(condition)

    result = subset.select([
        pl.len().alias("affected_records"),
        pl.col("fraud_flag").sum().alias("fraud_count"),
        pl.col("fraud_flag").mean().alias("fraud_rate")
    ]).collect().row(0, named=True)

    quality_results.append({
        "quality_check": name,
        "affected_records": result["affected_records"],
        "percentage": (
            result["affected_records"] / total_rows * 100
        ),
        "fraud_count": result["fraud_count"],
        "fraud_rate": result["fraud_rate"]
    })

pl.DataFrame(quality_results).write_csv(
    OUTPUT / "data_quality_flags.csv"
)

# ==================================================
# 4. FINANCIAL BALANCE RECONCILIATION
# ==================================================

print("\n4. Investigating balance reconciliation...")

# Exploratory tolerance for rounding differences.
TOLERANCE = 0.02

balance = (
    df.with_columns([
        (
            pl.col("balance_after")
            - pl.col("balance_before")
            + pl.col("amount")
        ).abs().alias("debit_residual"),

        (
            pl.col("balance_after")
            - pl.col("balance_before")
            - pl.col("amount")
        ).abs().alias("credit_residual")
    ])
    .group_by([
        "transaction_type",
        "transaction_status"
    ])
    .agg([
        pl.len().alias("transaction_count"),

        (pl.col("debit_residual") <= TOLERANCE)
        .mean().alias("debit_reconciliation_rate"),

        (pl.col("credit_residual") <= TOLERANCE)
        .mean().alias("credit_reconciliation_rate"),

        pl.col("debit_residual")
        .median().alias("median_debit_residual"),

        pl.col("credit_residual")
        .median().alias("median_credit_residual"),

        pl.col("debit_residual")
        .mean().alias("mean_debit_residual"),

        pl.col("credit_residual")
        .mean().alias("mean_credit_residual")
    ])
    .sort(["transaction_type", "transaction_status"])
    .collect()
)

balance.write_csv(
    OUTPUT / "balance_reconciliation.csv"
)

# ==================================================
# 5. CURRENCY CONVERSION CONSISTENCY
# ==================================================

print("\n5. Investigating currency conversions...")

currency_analysis = (
    df.filter(
        pl.col("exchange_rate_to_usd").is_not_null()
        & (pl.col("exchange_rate_to_usd") > 0)
    )
    .with_columns(
        (
            pl.col("amount")
            * pl.col("exchange_rate_to_usd")
        ).alias("expected_amount_usd")
    )
    .with_columns(
        (
            pl.col("amount_usd")
            - pl.col("expected_amount_usd")
        ).abs().alias("conversion_error")
    )
    .group_by("currency")
    .agg([
        pl.len().alias("transaction_count"),

        pl.col("conversion_error")
        .mean().alias("mean_absolute_error"),

        pl.col("conversion_error")
        .median().alias("median_absolute_error"),

        pl.col("conversion_error")
        .quantile(0.95).alias("p95_absolute_error"),

        pl.col("conversion_error")
        .max().alias("max_absolute_error"),

        (pl.col("conversion_error") <= TOLERANCE)
        .mean().alias("conversion_consistency_rate")
    ])
    .sort("currency")
    .collect()
)

currency_analysis.write_csv(
    OUTPUT / "currency_consistency.csv"
)

print("\nDATA INTEGRITY INVESTIGATION COMPLETED")
print("Reports saved in:", OUTPUT)
print("Deduplicated dataset:", PARQUET_PATH)
