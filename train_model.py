import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from features import extract_feature_matrix, FEATURE_NAMES


DATA_FILE = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
MODEL_DIR = Path("models")
MODEL_FILE = MODEL_DIR / "phishguard_model.joblib"
METRICS_FILE = Path("reports/model_metrics.json")

SAMPLE_PER_CLASS = 30000
RANDOM_STATE = 42


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    MODEL_DIR.mkdir(exist_ok=True)
    METRICS_FILE.parent.mkdir(exist_ok=True)

    print("[1/6] Loading URL and label columns...")

    df = pd.read_csv(DATA_FILE, usecols=["URL", "label"])
    df = df.dropna(subset=["URL", "label"]).copy()

    df["URL"] = df["URL"].astype(str).str.strip()
    df = df[df["URL"] != ""]

    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # Remove URLs that have conflicting labels.
    label_counts = df.groupby("URL")["label"].nunique()
    conflicting_urls = label_counts[label_counts > 1].index
    df = df[~df["URL"].isin(conflicting_urls)].copy()

    # Remove exact duplicate URLs.
    df = df.drop_duplicates(subset=["URL"])

    df = df[df["label"].isin([0, 1])]

    print(f"Clean unique URLs: {len(df):,}")
    print(f"Conflicting URLs removed: {len(conflicting_urls):,}")

    print("\n[2/6] Creating balanced sample...")

    available = df["label"].value_counts()
    per_class = min(SAMPLE_PER_CLASS, int(available.min()))

    sampled = (
        df.groupby("label", group_keys=False)
        .sample(n=per_class, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    print(f"Training dataset size: {len(sampled):,}")
    print("Class distribution:")
    print(sampled["label"].value_counts().sort_index())

    print("\n[3/6] Extracting URL features...")

    X = extract_feature_matrix(sampled["URL"].tolist())
    y = sampled["label"]

    if X.columns.tolist() != FEATURE_NAMES:
        raise ValueError("Feature column mismatch.")

    print(f"Features extracted: {len(FEATURE_NAMES)}")

    print("\n[4/6] Splitting training and testing data...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print(f"Training records: {len(X_train):,}")
    print(f"Testing records: {len(X_test):,}")

    print("\n[5/6] Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=2
    )

    model.fit(X_train, y_train)

    print("\n[6/6] Evaluating model...")

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Phishing", "Legitimate"],
        zero_division=0
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix (actual rows, predicted columns):")
    print(matrix)

    # Save the model together with its feature schema.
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
        "dataset": "UCI PhiUSIIL Phishing URL Dataset",
        "unique_urls_used": len(sampled),
        "features": FEATURE_NAMES,
        "random_state": RANDOM_STATE,
        "test_accuracy": float(accuracy),
        "confusion_matrix_labels": ["Phishing", "Legitimate"],
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            output_dict=True,
            zero_division=0
        )
    }

    METRICS_FILE.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print(f"\nModel saved: {MODEL_FILE}")
    print(f"Metrics saved: {METRICS_FILE}")
    print("\nTraining completed successfully!")


if __name__ == "__main__":
    main()
