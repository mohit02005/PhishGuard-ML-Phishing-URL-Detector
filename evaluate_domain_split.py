from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from features import extract_feature_matrix, FEATURE_NAMES


DATA_FILE = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
MODEL_FILE = Path("models/phishguard_domain_model.joblib")
METRICS_FILE = Path("reports/domain_model_metrics.json")

SAMPLE_PER_CLASS = 30000
RANDOM_STATE = 42


def main():
    print("[1/6] Loading dataset...")

    df = pd.read_csv(
        DATA_FILE,
        usecols=["URL", "Domain", "label"]
    )

    df = df.dropna(subset=["URL", "Domain", "label"]).copy()
    df["URL"] = df["URL"].astype(str).str.strip()
    df["Domain"] = df["Domain"].astype(str).str.strip().str.lower()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]
    df = df[(df["URL"] != "") & (df["Domain"] != "")]

    # Remove URLs associated with conflicting labels.
    label_counts = df.groupby("URL")["label"].nunique()
    conflicts = label_counts[label_counts > 1].index
    df = df[~df["URL"].isin(conflicts)].copy()
    df = df.drop_duplicates(subset=["URL"])

    print("Clean URLs:", len(df))
    print("Unique domains:", df["Domain"].nunique())
    print("Conflicting URLs removed:", len(conflicts))

    print("\n[2/6] Creating balanced sample...")

    available = df["label"].value_counts()
    per_class = min(SAMPLE_PER_CLASS, int(available.min()))

    sampled = (
        df.groupby("label", group_keys=False)
        .sample(n=per_class, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    print("Sample size:", len(sampled))
    print("Class distribution:")
    print(sampled["label"].value_counts().sort_index())

    print("\n[3/6] Extracting URL features...")

    X = extract_feature_matrix(sampled["URL"].tolist())
    y = sampled["label"]
    groups = sampled["Domain"]

    if X.columns.tolist() != FEATURE_NAMES:
        raise ValueError("Feature columns do not match the model schema.")

    print("Feature count:", len(FEATURE_NAMES))

    print("\n[4/6] Creating domain-separated split...")

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    train_domains = set(groups.iloc[train_idx])
    test_domains = set(groups.iloc[test_idx])
    shared_domains = train_domains.intersection(test_domains)

    print("Training URLs:", len(train_idx))
    print("Testing URLs:", len(test_idx))
    print("Training domains:", len(train_domains))
    print("Testing domains:", len(test_domains))
    print("Shared domains:", len(shared_domains))

    if shared_domains:
        raise RuntimeError(
            "Domain overlap detected. Evaluation stopped."
        )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("\n[5/6] Training candidate Random Forest...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        output_dict=True,
        zero_division=0
    )

    print("\nDomain-separated accuracy:", round(accuracy, 4))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    ))

    print("Confusion matrix (actual rows, predicted columns):")
    print(matrix)

    print("\n[6/6] Saving candidate model and metrics...")

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "label_mapping": {
                0: "Phishing",
                1: "Legitimate"
            }
        },
        MODEL_FILE
    )

    metrics = {
        "evaluation_type": "Domain-separated evaluation",
        "dataset": "UCI PhiUSIIL Phishing URL Dataset",
        "unique_urls_used": len(sampled),
        "training_records": len(train_idx),
        "testing_records": len(test_idx),
        "training_domains": len(train_domains),
        "testing_domains": len(test_domains),
        "shared_domains": len(shared_domains),
        "random_state": RANDOM_STATE,
        "features": FEATURE_NAMES,
        "test_accuracy": float(accuracy),
        "confusion_matrix_labels": ["Phishing", "Legitimate"],
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print("\nCandidate model saved:", MODEL_FILE)
    print("Metrics saved:", METRICS_FILE)
    print("Shared domains verified:", len(shared_domains))
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
