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

OUTPUT = BASE / "fraud_case_study" / "forward_evaluation"

print("STARTING FORWARD EVALUATION")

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


import hashlib
import joblib
from sklearn.pipeline import Pipeline

def rebuilt_history():
    df = pl.scan_parquet(DATA_PATH).with_columns(pl.col("year").cast(pl.Int64)).filter(pl.col("year").is_in([2023, 2024, 2025]))
    numeric_features = ["amount_usd"]
    categorical_features = ["country", "payment_method"]
    required = ["transaction_id","customer_id","account_id","transaction_timestamp","year","fraud_flag"] + numeric_features + categorical_features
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
    return pdf[["transaction_id","year","fraud_flag"]+history_features]

def metrics(y, p, ranking=False):
    return {"roc_auc":float(roc_auc_score(y,p)), "average_precision":float(average_precision_score(y,p)),
            "brier_score":None if ranking else float(brier_score_loss(y,p)),
            "log_loss":None if ranking else float(log_loss(y,p,labels=[0,1]))}

metadata_path=BASE/"ensemble_analysis"/"ensemble_metadata.json"
metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
stored=pd.read_parquet(BASE/"ensemble_analysis"/"ensemble_validation_predictions.parquet").set_index("transaction_id").loc[validation.transaction_id]
assert np.array_equal(stored.fraud_flag.to_numpy(),y_val)
settings=[
    ("RF_without_risk",numeric_features,categorical_features,RandomForestClassifier(**metadata["random_forest_parameters"])),
    ("RF_risk_only",["risk_score"],[],RandomForestClassifier(**metadata["random_forest_parameters"])),
    ("XGB_all_features",numeric_features+["risk_score"],categorical_features,XGBClassifier(**metadata["xgboost_parameters"]))
]
OUTPUT.mkdir(parents=True,exist_ok=False)
models={}
parity={}
scores24={}
for name,num,cat,est in settings:
    print("Reproducing",name,flush=True)
    blocks=[("numeric",SimpleImputer(strategy="median",add_indicator=True),num)]
    if cat:
        blocks.append(("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=False,dtype=np.float32),cat))
    prep=ColumnTransformer(blocks)
    cols=num+cat
    xt=prep.fit_transform(train[cols]).astype(np.float32,copy=False)
    est.fit(xt,y_train)
    del xt
    xv=prep.transform(validation[cols]).astype(np.float32,copy=False)
    p=est.predict_proba(xv)[:,1]
    del xv
    max_abs=float(np.max(np.abs(p-stored[name].to_numpy())))
    if not np.allclose(p,stored[name].to_numpy(),atol=2e-7,rtol=1e-6):
        raise RuntimeError(f"2024 reproduction failed for {name}: max difference {max_abs}")
    parity[name]=max_abs
    models[name]=(prep,est,cols)
    scores24[name]=p
    print(name,"verified on 2024:",max_abs,flush=True)
(OUTPUT/"2024_reproduction.json").write_text(json.dumps(parity,indent=2),encoding="utf-8")
for name,(prep,est,cols) in models.items():
    joblib.dump({"preprocessing":prep,"estimator":est,"features":cols}, OUTPUT/(name+".joblib"),compress=3)
def measure_pr(y,p): return average_precision_score(y,p)
rng=np.random.default_rng(42)
ix=np.sort(rng.choice(len(validation),50000,replace=False))
explain=[]
for name,(prep,est,cols) in models.items():
    if name=="XGB_all_features": continue
    frame=validation.iloc[ix][cols].copy()
    ys=y_val[ix]
    base=measure_pr(ys,scores24[name][ix])
    f_names=prep.get_feature_names_out()
    rank=sorted(zip(est.feature_importances_,f_names),reverse=True)
    originals=[c for c in cols if any(t.split("__",1)[-1]==c for _,t in rank[:12])]
    originals=originals[:8] if originals else cols[:1]
    for col in originals:
        rng2=np.random.default_rng(42)
        drops=[]
        for _ in range(3):
            shuffled=frame.copy()
            shuffled[col]=shuffled[col].iloc[rng2.permutation(len(frame))].array
            ps=est.predict_proba(prep.transform(shuffled).astype(np.float32,copy=False))[:,1]
            drops.append(base-measure_pr(ys,ps))
        explain.append({"model":name,"feature":col,"sample_rows":len(ix),"sample_fraud_count":int(ys.sum()),"baseline_average_precision":base,"mean_ap_drop":float(np.mean(drops)),"min_ap_drop":float(np.min(drops)),"max_ap_drop":float(np.max(drops))})
pd.DataFrame(explain).to_csv(OUTPUT/"2024_permutation_ap.csv",index=False)
print("Frozen models reproduced on 2024; generating 2025 history.",flush=True)
big=rebuilt_history()
check=big[big.year<2025].set_index("transaction_id").loc[validation.transaction_id,history_features]
assert np.allclose(check.to_numpy(dtype="float32"),validation[history_features].to_numpy(dtype="float32"),atol=1e-7,rtol=1e-6,equal_nan=True)
del check
test=(pl.scan_parquet(DATA_PATH).with_columns(pl.col("year").cast(pl.Int64)).filter(pl.col("year")==2025).select(required).collect().to_pandas())
test=test.merge(big[big.year==2025],on=["transaction_id","year","fraud_flag"],how="outer",validate="one_to_one",indicator=True)
assert len(test)==346946 and (test["_merge"]=="both").all()
assert test["transaction_id"].is_unique and test["transaction_id"].notna().all()
assert not test.transaction_id.isin(train.transaction_id).any() and not test.transaction_id.isin(validation.transaction_id).any()
del big,train
test=test.sort_values("transaction_id").reset_index(drop=True)
test[all_numeric]=test[all_numeric].astype("float32").replace([np.inf,-np.inf],np.nan)
for c in categorical_features:
    test[c]=test[c].astype("string").fillna("__MISSING__").astype(str)
yt=test.fraud_flag.to_numpy()
assert set(yt)=={0,1} and yt.sum()==5571 and np.isfinite(test["risk_score"]).all()
years={2024:(y_val,scores24),2025:(yt,{})}
for name,(prep,est,cols) in models.items():
    years[2025][1][name]=np.concatenate([est.predict_proba(prep.transform(test.iloc[s:s+50000][cols]).astype(np.float32,copy=False))[:,1] for s in range(0,len(test),50000)])
for year,df in [(2024,validation),(2025,test)]:
    y,sc=years[year]
    sc["prevalence_baseline"]=np.full(len(y),y_train.mean())
    sc["raw_risk_score"]=df["risk_score"].to_numpy()
rows=[]; cal=[]
edges=np.array([0,.001,.005,.01,.02,.05,.10,.20,.40,.60,.80,.90,.95,.99,1.0])
for year,(y,sc) in years.items():
    for name,p in sc.items():
        ranking=name=="raw_risk_score"
        rows.append({"year":year,"model":name,"rows":len(y),"fraud_count":int(y.sum()),"prevalence":float(y.mean()),**metrics(y,p,ranking)})
        if ranking: continue
        ix=np.searchsorted(edges[1:-1],p,side="right")
        for i in np.unique(ix):
            m=ix==i
            cal.append({"year":year,"model":name,"bin_lower":edges[i],"bin_upper":edges[i+1],"rows":int(m.sum()),"fraud_count":int(y[m].sum()),"predicted":float(p[m].mean()),"observed":float(y[m].mean())})
out=pd.DataFrame(rows)
out.to_csv(OUTPUT/"forward_metrics.csv",index=False)
pd.DataFrame(cal).to_csv(OUTPUT/"forward_calibration.csv",index=False)
print(out.to_string(index=False),flush=True)
