
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

print("Loading Adult dataset...", flush=True)

adult = fetch_openml(
    data_id=1590,
    as_frame=True
)

X = adult.data.copy()
y = (
    adult.target.astype(str)
    .str.strip()
    .str.rstrip(".") == ">50K"
).astype(int).to_numpy()

sensitive = X[["sex", "race"]].copy()

# Exclude sensitive attributes from model features.
X = X.drop(columns=["sex", "race"])

for column in X.select_dtypes(
    exclude="number"
).columns:
    X[column] = X[column].astype(object)
    X[column] = X[column].replace("?", np.nan)

(
    X_train, X_test,
    y_train, y_test,
    s_train, s_test
) = train_test_split(
    X, y, sensitive,
    test_size=0.30,
    random_state=42,
    stratify=y
)

numeric = X.select_dtypes(
    include="number"
).columns.tolist()

categorical = X.select_dtypes(
    exclude="number"
).columns.tolist()

preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        numeric
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]),
        categorical
    )
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

print("Training baseline model...", flush=True)

baseline = clone(pipeline)
baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

# Reweight training samples using intersectional
# sensitive groups and class labels.
weights_data = s_train.reset_index(drop=True).copy()

weights_data["group"] = (
    weights_data["sex"].astype(str)
    + "|"
    + weights_data["race"].astype(str)
)

weights_data["label"] = y_train

group_count = weights_data.groupby(
    "group"
)["label"].transform("size")

label_count = weights_data.groupby(
    "label"
)["group"].transform("size")

joint_count = weights_data.groupby(
    ["group", "label"]
)["label"].transform("size")

weights = (
    group_count * label_count /
    (len(weights_data) * joint_count)
).to_numpy()

weights = weights / weights.mean()

print("Training reweighted model...", flush=True)

mitigated = clone(pipeline)

mitigated.fit(
    X_train,
    y_train,
    classifier__sample_weight=weights
)

mitigated_predictions = mitigated.predict(X_test)


def safe_rate(numerator, denominator):
    return (
        numerator / denominator
        if denominator > 0 else np.nan
    )


def evaluate_groups(predictions, model_name):
    rows = []

    for attribute in ["sex", "race"]:
        groups = s_test[attribute].astype(str).to_numpy()

        for group in sorted(np.unique(groups)):
            mask = groups == group

            actual = y_test[mask]
            predicted = predictions[mask]

            tp = np.sum((actual == 1) & (predicted == 1))
            fp = np.sum((actual == 0) & (predicted == 1))
            tn = np.sum((actual == 0) & (predicted == 0))
            fn = np.sum((actual == 1) & (predicted == 0))

            rows.append({
                "model": model_name,
                "attribute": attribute,
                "group": group,
                "samples": len(actual),
                "accuracy": accuracy_score(
                    actual, predicted
                ),
                "positive_rate": predicted.mean(),
                "TPR": safe_rate(tp, tp + fn),
                "FPR": safe_rate(fp, fp + tn)
            })

    return rows


rows = evaluate_groups(
    baseline_predictions, "Baseline"
)

rows.extend(
    evaluate_groups(
        mitigated_predictions, "Reweighted"
    )
)

metrics = pd.DataFrame(rows)

metrics.to_csv(
    RESULTS / "fairness_group_metrics.csv",
    index=False
)

summary = []

for model_name, predictions in [
    ("Baseline", baseline_predictions),
    ("Reweighted", mitigated_predictions)
]:
    for attribute in ["sex", "race"]:

        subset = metrics[
            (metrics["model"] == model_name) &
            (metrics["attribute"] == attribute)
        ]

        dp = (
            subset["positive_rate"].max()
            - subset["positive_rate"].min()
        )

        tpr_gap = (
            subset["TPR"].max()
            - subset["TPR"].min()
        )

        fpr_gap = (
            subset["FPR"].max()
            - subset["FPR"].min()
        )

        eo = (
            max(tpr_gap, fpr_gap)
            if subset[["TPR", "FPR"]].notna().all().all()
            else np.nan
        )

        summary.append({
            "model": model_name,
            "attribute": attribute,
            "overall_accuracy": accuracy_score(
                y_test, predictions
            ),
            "demographic_parity_difference": dp,
            "equalized_odds_difference": eo
        })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    RESULTS / "fairness_summary.csv",
    index=False
)

print("\nPER-GROUP METRICS")
print(metrics.round(4).to_string(index=False))

print("\nFAIRNESS COMPARISON")
print(summary_df.round(4).to_string(index=False))

print("\nOVERALL ACCURACY")
print(
    f"Baseline: "
    f"{accuracy_score(y_test, baseline_predictions):.2%}"
)
print(
    f"Reweighted: "
    f"{accuracy_score(y_test, mitigated_predictions):.2%}"
)

print("\nTask 3 completed.")
print("Results saved:", RESULTS)
