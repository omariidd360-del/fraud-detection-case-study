import os as _os

import polars as pl
import pandas as pd
import numpy as np
import sklearn
import xgboost
import json
import time

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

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
    BASE / "data_integrity"
    / "transactions_deduplicated.parquet"
)

HISTORY_PATH = (
    BASE / "historical_analysis"
    / "historical_features.parquet"
)

FEATURE_SPEC = (
    BASE / "nonlinear_analysis"
    / "feature_set_summary.csv"
)

OUTPUT = BASE / "ensemble_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

print("STARTING ENSEMBLE MODEL INVESTIGATION")

# ==================================================
# 2. RECOVER PREVIOUS FEATURE DEFINITIONS
# ==================================================

spec = pd.read_csv(FEATURE_SPEC)

combined = spec[
    spec["model"] == "N4_current_and_historical"
]

numeric_features = combined.loc[
    combined["feature_type"] == "numerical",
    "feature"
].tolist()

categorical_features = combined.loc[
    combined["feature_type"] == "categorical",
    "feature"
].tolist()

history = pd.read_parquet(HISTORY_PATH)

history_features = [
    c for c in numeric_features
    if c in history.columns
]

current_numeric = [
    c for c in numeric_features
    if c not in history_features
]

assert len(current_numeric) == 4
assert len(history_features) == 22
assert len(categorical_features) == 16

assert "risk_score" not in combined["feature"].tolist()

# ==================================================
# 3. LOAD DEVELOPMENT DATA
# ==================================================

print("\nLoading datasets...")

required = [
    "transaction_id",
    "year",
    "fraud_flag",
    "risk_score"
] + current_numeric + categorical_features

data = (
    pl.scan_parquet(DATA_PATH)
    .with_columns(
        pl.col("year").cast(pl.Int64)
    )
    .filter(
        pl.col("year").is_in([2023, 2024])
    )
    .select(required)
    .collect()
    .to_pandas()
)

assert len(data) == 695390
assert len(history) == 695390

assert data["transaction_id"].is_unique
assert history["transaction_id"].is_unique

pdf = data.merge(
    history[
        ["transaction_id", "year", "fraud_flag"]
        + history_features
    ],
    on="transaction_id",
    how="left",
    validate="one_to_one",
    suffixes=("", "_history"),
    indicator=True
)

assert (pdf["_merge"] == "both").all()
assert (pdf["year"] == pdf["year_history"]).all()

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

pdf = pdf.sort_values(
    "transaction_id"
).reset_index(drop=True)

# ==================================================
# 4. PREPARE FEATURES
# ==================================================

all_numeric = numeric_features + ["risk_score"]

pdf[all_numeric] = (
    pdf[all_numeric]
    .astype("float32")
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

# ==================================================
# 5. MODEL PARAMETERS
# ==================================================

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "min_samples_leaf": 50,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": 4
}

XGB_PARAMS = {
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.05,
    "min_child_weight": 10,
    "subsample": 0.8,
    "colsample_bytree": 1.0,
    "reg_lambda": 5.0,
    "max_bin": 512,
    "tree_method": "hist",
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 4
}

# ==================================================
# 6. EXPERIMENT DEFINITIONS
# ==================================================

experiments = [
    (
        "without_risk",
        numeric_features,
        categorical_features
    ),
    (
        "risk_only",
        ["risk_score"],
        []
    ),
    (
        "all_features",
        numeric_features + ["risk_score"],
        categorical_features
    )
]

results = []
importance_reports = []

predictions_report = pd.DataFrame({
    "transaction_id":
        validation["transaction_id"].to_numpy(),
    "fraud_flag": y_val
})

# ==================================================
# 7. MODEL EVALUATION
# ==================================================

def calculate_metrics(y, scores):

    return {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision":
            average_precision_score(y, scores),
        "brier_score":
            brier_score_loss(y, scores),
        "log_loss":
            log_loss(y, scores, labels=[0, 1])
    }

# ==================================================
# 8. TRAIN MODELS
# ==================================================

for feature_set, numerical, categorical in experiments:

    print("\nFEATURE SET:", feature_set)

    selected = numerical + categorical

    transformers = [
        (
            "numeric",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            ),
            numerical
        )
    ]

    if categorical:

        transformers.append((
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.float32
            ),
            categorical
        ))

    preprocessing = ColumnTransformer(
        transformers=transformers
    )

    # Fit preprocessing exclusively on 2023.

    X_train = preprocessing.fit_transform(
        train[selected]
    ).astype(np.float32, copy=False)

    X_val = preprocessing.transform(
        validation[selected]
    ).astype(np.float32, copy=False)

    transformed_names = (
        preprocessing.get_feature_names_out()
    )

    print("Original features:", len(selected))
    print("Transformed features:", X_train.shape[1])

    models = [
        (
            "RF",
            RandomForestClassifier(**RF_PARAMS)
        ),
        (
            "XGB",
            XGBClassifier(**XGB_PARAMS)
        )
    ]

    for algorithm, model in models:

        name = f"{algorithm}_{feature_set}"

        print("\nTRAINING:", name)

        start = time.perf_counter()

        model.fit(X_train, y_train)

        elapsed = time.perf_counter() - start

        # Training metrics help diagnose overfitting.

        train_scores = model.predict_proba(
            X_train
        )[:, 1]

        val_scores = model.predict_proba(
            X_val
        )[:, 1]

        train_metrics = calculate_metrics(
            y_train, train_scores
        )

        val_metrics = calculate_metrics(
            y_val, val_scores
        )

        result = {
            "model": name,
            "algorithm": algorithm,
            "feature_set": feature_set,
            "original_feature_count": len(selected),
            "transformed_feature_count":
                X_train.shape[1],
            "training_records": len(train),
            "validation_records": len(validation),
            "validation_prevalence": y_val.mean(),
            "training_seconds": elapsed
        }

        for metric, value in train_metrics.items():

            result[f"train_{metric}"] = value

        for metric, value in val_metrics.items():

            result[f"validation_{metric}"] = value

        result["auc_generalization_gap"] = (
            train_metrics["roc_auc"]
            - val_metrics["roc_auc"]
        )

        result["validation_ap_lift"] = (
            val_metrics["average_precision"]
            / y_val.mean()
        )

        results.append(result)

        predictions_report[name] = val_scores

        importance_reports.append(
            pd.DataFrame({
                "model": name,
                "feature": transformed_names,
                "importance": model.feature_importances_
            })
        )

        print("Training AUC:", train_metrics["roc_auc"])
        print("Validation AUC:", val_metrics["roc_auc"])

        print(
            "Validation AP:",
            val_metrics["average_precision"]
        )

        # Save completed model results incrementally.

        pd.DataFrame(results).to_csv(
            OUTPUT / "ensemble_model_comparison.csv",
            index=False
        )

        del train_scores, val_scores

    del X_train, X_val, models, preprocessing

# ==================================================
# 9. SAVE FEATURE IMPORTANCES
# ==================================================

pd.concat(
    importance_reports,
    ignore_index=True
).to_csv(
    OUTPUT / "ensemble_feature_importance.csv",
    index=False
)

# ==================================================
# 10. SAVE VALIDATION PREDICTIONS
# ==================================================

predictions_report.to_parquet(
    OUTPUT / "ensemble_validation_predictions.parquet",
    index=False
)

# ==================================================
# 11. EXPERIMENT METADATA
# ==================================================

metadata = {
    "sklearn_version": sklearn.__version__,
    "xgboost_version": xgboost.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__,
    "polars_version": pl.__version__,
    "training_year": 2023,
    "validation_year": 2024,
    "reserved_year": 2025,
    "random_forest_parameters": RF_PARAMS,
    "xgboost_parameters": XGB_PARAMS,
    "feature_specification": str(FEATURE_SPEC)
}

with open(
    OUTPUT / "ensemble_metadata.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metadata, file, indent=4)

# ==================================================
# 12. FINAL RESULTS
# ==================================================

comparison = pd.DataFrame(results)

print("\nFINAL ENSEMBLE MODEL COMPARISON")

print(comparison[[
    "model",
    "train_roc_auc",
    "validation_roc_auc",
    "validation_average_precision",
    "validation_brier_score",
    "auc_generalization_gap"
]].to_string(index=False))

print("\nINVESTIGATION COMPLETED")
print("Reports saved in:", OUTPUT)
