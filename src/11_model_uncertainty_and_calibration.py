import os as _os
import pandas as pd
import numpy as np

from pathlib import Path

# ==================================================
# 1. FILE PATHS AND CONFIGURATION
# ==================================================

BASE = Path(_os.environ.get("FRAUD_DATA_HOME", str(Path.home())))

NONLINEAR_PATH = (
    BASE / "nonlinear_analysis"
    / "validation_predictions.parquet"
)

ENSEMBLE_PATH = (
    BASE / "ensemble_analysis"
    / "ensemble_validation_predictions.parquet"
)

OUTPUT = BASE / "uncertainty_analysis"
if OUTPUT.exists():
    raise FileExistsError(f'Refusing to overwrite existing results: {OUTPUT}')


N_BOOTSTRAP = 500
RANDOM_STATE = 42

METRICS = [
    "roc_auc",
    "average_precision",
    "brier_score",
    "log_loss"
]

print("STARTING MODEL UNCERTAINTY ANALYSIS")

# ==================================================
# 2. LOAD AND ALIGN VALIDATION PREDICTIONS
# ==================================================

nonlinear = pd.read_parquet(NONLINEAR_PATH)
ensemble = pd.read_parquet(ENSEMBLE_PATH)

assert nonlinear["transaction_id"].is_unique
assert ensemble["transaction_id"].is_unique

assert nonlinear["transaction_id"].notna().all()
assert ensemble["transaction_id"].notna().all()

pdf = nonlinear.merge(
    ensemble,
    on="transaction_id",
    how="outer",
    validate="one_to_one",
    suffixes=("", "_ensemble"),
    indicator=True
)

assert (pdf["_merge"] == "both").all()

assert (
    pdf["fraud_flag"]
    == pdf["fraud_flag_ensemble"]
).all()

pdf = pdf.drop(columns=[
    "_merge",
    "fraud_flag_ensemble"
])

assert len(pdf) == 348206
assert set(pdf["fraud_flag"].unique()) == {0, 1}

y = pdf["fraud_flag"].to_numpy(dtype=int)

positive = y == 1
negative = y == 0

n_positive = int(positive.sum())
n_negative = int(negative.sum())

assert n_positive == 5648

print("Validation records:", len(pdf))
print("Fraud records:", n_positive)
print("Non-fraud records:", n_negative)

models = [
    c for c in pdf.columns
    if c not in ["transaction_id", "fraud_flag"]
]

assert len(models) == 13

print("Models and baselines:", len(models))

# The raw risk score is a ranking score,
# not a validated probability.

RAW_RISK_MODEL = "N1_raw_risk_score"

# ==================================================
# 3. PRECOMPUTE SCORE GROUPS
# ==================================================

print("\nPreparing ranked score groups...")

prepared = {}

for name in models:

    scores = pdf[name].to_numpy(dtype=float)

    if not np.isfinite(scores).all():
        raise ValueError(
            f"Non-finite scores in {name}"
        )

    probability = name != RAW_RISK_MODEL

    if probability:

        if ((scores < 0) | (scores > 1)).any():
            raise ValueError(
                f"Invalid probabilities in {name}"
            )

    # Unique scores sorted in ascending order.
    # Equal scores are grouped to handle ties.

    values, groups = np.unique(
        scores,
        return_inverse=True
    )

    group_count = len(values)

    g_pos = groups[positive]
    g_neg = groups[negative]

    entry = {
        "values": values,
        "positive_groups": g_pos,
        "negative_groups": g_neg,
        "group_count": group_count,
        "probability": probability
    }

    if probability:

        epsilon = np.finfo(float).eps

        clipped = np.clip(
            values,
            epsilon,
            1 - epsilon
        )

        entry["positive_brier"] = (1 - values) ** 2
        entry["negative_brier"] = values ** 2

        entry["positive_logloss"] = -np.log(clipped)
        entry["negative_logloss"] = -np.log1p(-clipped)

    prepared[name] = entry

# ==================================================
# 4. WEIGHTED METRIC CALCULATION
# ==================================================

def calculate_metrics(entry, w_pos=None, w_neg=None):

    p = np.bincount(
        entry["positive_groups"],
        weights=w_pos,
        minlength=entry["group_count"]
    ).astype(float)

    n = np.bincount(
        entry["negative_groups"],
        weights=w_neg,
        minlength=entry["group_count"]
    ).astype(float)

    P = p.sum()
    N = n.sum()

    # ROC-AUC using concordant pairs,
    # with half credit for tied scores.

    negative_below = np.cumsum(n) - 0.5 * n

    auc = np.sum(
        p * negative_below
    ) / (P * N)

    # Average precision using descending scores.

    p_desc = p[::-1]
    n_desc = n[::-1]

    cumulative_tp = np.cumsum(p_desc)
    cumulative_fp = np.cumsum(n_desc)

    cumulative_total = cumulative_tp + cumulative_fp

    precision = np.divide(
        cumulative_tp,
        cumulative_total,
        out=np.zeros_like(cumulative_tp),
        where=cumulative_total > 0
    )

    ap = np.sum(
        precision * p_desc / P
    )

    brier = np.nan
    loss = np.nan

    if entry["probability"]:

        brier = np.sum(
            p * entry["positive_brier"]
            + n * entry["negative_brier"]
        ) / (P + N)

        loss = np.sum(
            p * entry["positive_logloss"]
            + n * entry["negative_logloss"]
        ) / (P + N)

    return np.array([
        auc,
        ap,
        brier,
        loss
    ])

# ==================================================
# 5. ORIGINAL VALIDATION METRICS
# ==================================================

point_estimates = np.array([
    calculate_metrics(prepared[name])
    for name in models
])

# Verify our metric implementation against sklearn.

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss
)

for i, name in enumerate(models):

    scores = pdf[name].to_numpy(dtype=float)

    assert np.isclose(
        point_estimates[i, 0],
        roc_auc_score(y, scores),
        atol=1e-10
    )

    assert np.isclose(
        point_estimates[i, 1],
        average_precision_score(y, scores),
        atol=1e-10
    )

    if prepared[name]["probability"]:

        assert np.isclose(
            point_estimates[i, 2],
            brier_score_loss(y, scores),
            atol=1e-10
        )

        assert np.isclose(
            point_estimates[i, 3],
            log_loss(y, scores, labels=[0, 1]),
            atol=1e-10
        )

print("Metric calculations successfully validated.")

OUTPUT.mkdir(parents=True, exist_ok=False)

# ==================================================
# 6. PAIRED STRATIFIED BOOTSTRAP
# ==================================================

print("\nStarting paired bootstrap...")

rng = np.random.default_rng(RANDOM_STATE)

bootstrap = np.full(
    (N_BOOTSTRAP, len(models), len(METRICS)),
    np.nan
)

for b in range(N_BOOTSTRAP):

    # Resample separately within both fraud classes.

    sampled_pos = rng.integers(
        0, n_positive, size=n_positive
    )

    sampled_neg = rng.integers(
        0, n_negative, size=n_negative
    )

    weights_pos = np.bincount(
        sampled_pos,
        minlength=n_positive
    )

    weights_neg = np.bincount(
        sampled_neg,
        minlength=n_negative
    )

    # All models use the same resampled observations.

    for i, name in enumerate(models):

        bootstrap[b, i] = calculate_metrics(
            prepared[name],
            weights_pos,
            weights_neg
        )

    if (b + 1) % 25 == 0:

        print(
            f"Bootstrap progress: "
            f"{b + 1}/{N_BOOTSTRAP}"
        )

# ==================================================
# 7. INDIVIDUAL MODEL CONFIDENCE INTERVALS
# ==================================================

print("\nCalculating confidence intervals...")

intervals = []

for i, name in enumerate(models):

    for j, metric in enumerate(METRICS):

        estimate = point_estimates[i, j]

        if not np.isfinite(estimate):
            continue

        distribution = bootstrap[:, i, j]

        lower, upper = np.quantile(
            distribution,
            [0.025, 0.975]
        )

        intervals.append({
            "model": name,
            "metric": metric,
            "estimate": estimate,
            "bootstrap_std": np.std(
                distribution, ddof=1
            ),
            "ci_lower_95": lower,
            "ci_upper_95": upper,
            "bootstrap_repetitions": N_BOOTSTRAP
        })

pd.DataFrame(intervals).to_csv(
    OUTPUT / "model_confidence_intervals.csv",
    index=False
)

# ==================================================
# 8. PAIRED MODEL COMPARISONS
# ==================================================

comparisons = [

    # Models without risk versus random baseline

    ("N2_current_features",
     "N0_prevalence_baseline"),

    ("N3_historical_features",
     "N0_prevalence_baseline"),

    ("N4_current_and_historical",
     "N0_prevalence_baseline"),

    ("RF_without_risk",
     "N0_prevalence_baseline"),

    ("XGB_without_risk",
     "N0_prevalence_baseline"),

    # Compare leading risk-based models

    ("RF_risk_only",
     "N5_risk_only"),

    ("RF_risk_only",
     "XGB_risk_only"),

    ("RF_risk_only",
     "XGB_all_features"),

    # Does adding more features improve performance?

    ("RF_all_features",
     "RF_risk_only"),

    ("XGB_all_features",
     "XGB_risk_only"),

    ("N6_all_features",
     "N5_risk_only")
]

paired_results = []

for model_a, model_b in comparisons:

    i = models.index(model_a)
    k = models.index(model_b)

    for j, metric in enumerate(METRICS):

        difference = (
            point_estimates[i, j]
            - point_estimates[k, j]
        )

        if not np.isfinite(difference):
            continue

        distribution = (
            bootstrap[:, i, j]
            - bootstrap[:, k, j]
        )

        lower, upper = np.quantile(
            distribution,
            [0.025, 0.975]
        )

        paired_results.append({
            "model_a": model_a,
            "model_b": model_b,
            "metric": metric,
            "difference_a_minus_b": difference,
            "ci_lower_95": lower,
            "ci_upper_95": upper,
            "ci_excludes_zero": bool(
                lower > 0 or upper < 0
            ),
            "higher_is_better": metric in [
                "roc_auc",
                "average_precision"
            ]
        })

pd.DataFrame(paired_results).to_csv(
    OUTPUT / "paired_model_comparisons.csv",
    index=False
)

# ==================================================
# 9. CALIBRATION ANALYSIS
# ==================================================

print("\nInvestigating probability calibration...")

# Finer probability bins near zero, because
# the dataset has a low fraud prevalence.

edges = np.array([
    0.0,
    0.001,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.40,
    0.60,
    0.80,
    0.90,
    0.95,
    0.99,
    1.0
])

calibration_bins = []
calibration_summary = []

for name in models:

    if not prepared[name]["probability"]:
        continue

    scores = pdf[name].to_numpy(dtype=float)

    bin_ids = np.searchsorted(
        edges[1:-1],
        scores,
        side="right"
    )

    ece = 0.0

    for k in range(len(edges) - 1):

        mask = bin_ids == k

        count = int(mask.sum())

        if count == 0:
            continue

        predicted = float(scores[mask].mean())
        observed = float(y[mask].mean())

        gap = abs(predicted - observed)

        ece += count / len(y) * gap

        calibration_bins.append({
            "model": name,
            "bin_lower": edges[k],
            "bin_upper": edges[k + 1],
            "transaction_count": count,
            "fraud_count": int(y[mask].sum()),
            "mean_predicted_probability": predicted,
            "observed_fraud_rate": observed,
            "absolute_calibration_gap": gap
        })

    calibration_summary.append({
        "model": name,
        "mean_predicted_probability": scores.mean(),
        "observed_fraud_prevalence": y.mean(),
        "expected_calibration_error": ece
    })

pd.DataFrame(calibration_bins).to_csv(
    OUTPUT / "calibration_bins.csv",
    index=False
)

pd.DataFrame(calibration_summary).to_csv(
    OUTPUT / "calibration_summary.csv",
    index=False
)

# ==================================================
# 10. SAVE BOOTSTRAP DISTRIBUTIONS LOCALLY
# ==================================================

np.savez_compressed(
    OUTPUT / "bootstrap_distributions.npz",
    bootstrap=bootstrap,
    point_estimates=point_estimates,
    models=np.array(models),
    metrics=np.array(METRICS),
    random_state=RANDOM_STATE
)

# ==================================================
# 11. FINAL OUTPUT
# ==================================================

print("\nMODEL CONFIDENCE INTERVALS")

report = pd.DataFrame(intervals)

print(
    report[report["metric"] == "roc_auc"]
    .to_string(index=False)
)

print("\nCALIBRATION SUMMARY")

print(
    pd.DataFrame(calibration_summary)
    .to_string(index=False)
)

print("\nINVESTIGATION COMPLETED")
print("Reports saved in:", OUTPUT)
