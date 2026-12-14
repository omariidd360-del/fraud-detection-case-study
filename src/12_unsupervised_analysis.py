import os as _os

import polars as pl
import pandas as pd
import numpy as np
import sklearn
import json
import time

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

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

OUTPUT = BASE / "fraud_case_study" / "structure_analysis"

print("STARTING UNSUPERVISED INVESTIGATION")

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


from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest

assert "risk_score" not in numeric_features + categorical_features
OUTPUT.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(42)
num = [
    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ("scale", StandardScaler())
]
from sklearn.pipeline import Pipeline
transform = ColumnTransformer([
    ("num", Pipeline(num), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), categorical_features)
])
fit = train.iloc[np.sort(rng.choice(len(train), 50000, replace=False))]
Z = transform.fit_transform(fit).astype(np.float32)
assert np.isfinite(Z).all()
dim = min(20, Z.shape[1])
pca = PCA(n_components=dim, svd_solver="randomized", random_state=42)
P = pca.fit_transform(Z)
cluster_dim = min(10, dim)
kmeans = MiniBatchKMeans(n_clusters=6, batch_size=2048, n_init=10, random_state=42)
kmeans.fit(P[:, :cluster_dim])
isolation = IsolationForest(n_estimators=100, max_samples=512, random_state=42, n_jobs=4)
isolation.fit(Z)
print("Fitted unsupervised models on 50,000 sampled 2023 rows.")
part = []
for start in range(0, len(validation), 25000):
    z = transform.transform(validation.iloc[start:start+25000]).astype(np.float32)
    p = pca.transform(z)
    part.append(pd.DataFrame({
        "cluster": kmeans.predict(p[:, :cluster_dim]),
        "cluster_distance": kmeans.transform(p[:, :cluster_dim]).min(axis=1),
        "pca_error": np.square(z - pca.inverse_transform(p)).mean(axis=1),
        "isolation": -isolation.score_samples(z),
        "fraud_flag": y_val[start:start+len(z)]
    }))
scores = pd.concat(part, ignore_index=True)
assert len(scores) == 348206 and scores.fraud_flag.sum() == 5648
cl = scores.groupby("cluster").fraud_flag.agg(transactions="size", fraud_count="sum", fraud_rate="mean")
cl.to_csv(OUTPUT / "cluster_summary.csv")
diagnostics = []
for name in ["cluster_distance", "pca_error", "isolation"]:
    s = scores[name].to_numpy()
    assert np.isfinite(s).all()
    diagnostics.append({"score": name, "roc_auc":roc_auc_score(y_val,s), "average_precision":average_precision_score(y_val,s), "baseline_ap":float(y_val.mean())})
pd.DataFrame(diagnostics).to_csv(OUTPUT / "anomaly_metrics.csv",index=False)
pd.DataFrame({"component":np.arange(1,dim+1),"explained_variance_ratio":pca.explained_variance_ratio_,"cumulative_variance":np.cumsum(pca.explained_variance_ratio_)}).to_csv(OUTPUT / "pca_variance.csv",index=False)
names = transform.get_feature_names_out()
loads=[]
for i,w in enumerate(pca.components_[:5]):
    for j in np.argsort(np.abs(w))[-8:][::-1]:
        loads.append({"component":i+1,"feature":names[j],"loading":w[j]})
pd.DataFrame(loads).to_csv(OUTPUT / "pca_top_loadings.csv",index=False)
(OUTPUT / "method.json").write_text(json.dumps({"fit_year":2023,"validation_year":2024,"fit_rows":len(fit),"validation_rows":len(validation),"seed":42,"excludes_risk_score":True,"encoding":"numerical z-scaled and categorical unscaled one-hot","pca_dimensions":dim,"cluster_dimensions":cluster_dim,"k":6},indent=2),encoding="utf-8")
print(cl.to_string())
print(pd.DataFrame(diagnostics).to_string(index=False))
print("Cumulative PCA variance:",pca.explained_variance_ratio_.cumsum()[-1])
