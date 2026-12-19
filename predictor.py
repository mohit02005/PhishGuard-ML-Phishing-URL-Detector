from pathlib import Path
import ipaddress

import joblib

from features import extract_feature_matrix, extract_features


MODEL_PATH = Path("models/phishguard_model.joblib")


def validate_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a URL.")

    if len(url) > 2048:
        raise ValueError("URL is too long (maximum 2048 characters).")

    url = url.strip()

    if any(ord(char) < 32 for char in url):
        raise ValueError("URL contains invalid control characters.")

    return url


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Trained model not found. Run python train_model.py first."
        )

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Unexpected model file format.")

    return bundle


def predict_url(url):
    url = validate_url(url)
    bundle = load_model()

    model = bundle["model"]
    expected_features = bundle["feature_names"]

    features = extract_feature_matrix([url])

    if features.columns.tolist() != expected_features:
        raise ValueError("Model and feature extractor do not match.")

    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    class_probabilities = dict(
        zip(model.classes_.tolist(), probabilities.tolist())
    )

    phishing_probability = class_probabilities.get(0, 0.0)
    legitimate_probability = class_probabilities.get(1, 0.0)

    indicators = extract_features(url)

    risk_indicators = []

    if indicators["has_ip_address"]:
        risk_indicators.append("Hostname uses an IP address")

    if indicators["has_suspicious_keyword"]:
        risk_indicators.append("Contains a potentially suspicious keyword")

    if indicators["has_punycode"]:
        risk_indicators.append("Contains punycode in the hostname")

    if indicators["is_shortened_url"]:
        risk_indicators.append("Uses a known URL-shortening domain")

    if indicators["has_at_symbol"]:
        risk_indicators.append("Contains an @ symbol")

    if not indicators["has_https"]:
        risk_indicators.append("Does not use HTTPS")

    return {
        "url": url,
        "prediction": (
            "Phishing" if prediction == 0 else "Legitimate"
        ),
        "phishing_probability": round(phishing_probability * 100, 2),
        "legitimate_probability": round(legitimate_probability * 100, 2),
        "risk_indicators": risk_indicators,
        "features": indicators,
        "warning": (
            "This is a machine-learning estimate, not proof that a "
            "website is malicious or safe."
        )
    }


if __name__ == "__main__":
    test_url = "http://secure-account-verify.example.com/login"

    result = predict_url(test_url)

    print("\nPHISHGUARD URL ANALYSIS")
    print("-" * 40)
    print("URL:", result["url"])
    print("Prediction:", result["prediction"])
    print("Phishing probability:", result["phishing_probability"], "%")
    print("Legitimate probability:", result["legitimate_probability"], "%")
    print("\nRisk indicators:")

    for indicator in result["risk_indicators"]:
        print("-", indicator)

    print("\nWARNING:", result["warning"])
