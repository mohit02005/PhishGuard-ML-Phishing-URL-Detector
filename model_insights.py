from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "models" / "phishguard_model.joblib"


def load_feature_importance():
    """Return global Random Forest feature importance values."""

    if not MODEL_PATH.is_file():
        return []

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict):
        raise ValueError("Unexpected model bundle format.")

    model = bundle.get("model")
    names = bundle.get("feature_names")

    if model is None or names is None:
        raise ValueError("Model or feature names are missing.")

    values = model.feature_importances_

    if len(names) != len(values):
        raise ValueError("Feature names do not match model importance values.")

    records = [
        {
            "name": name.replace("_", " ").title(),
            "value": float(value),
            "percent": float(value * 100)
        }
        for name, value in zip(names, values)
    ]

    records.sort(key=lambda item: item["value"], reverse=True)

    maximum = max((item["value"] for item in records), default=0)

    for item in records:
        item["bar_width"] = (
            item["value"] / maximum * 100 if maximum else 0
        )

    return records[:12]


if __name__ == "__main__":
    for feature in load_feature_importance():
        print(
            f"{feature['name']:<32}"
            f"{feature['percent']:>8.3f}%"
        )
