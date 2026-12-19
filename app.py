import csv
import io
import json
from pathlib import Path

from flask import Flask, render_template, request, Response

from predictor import predict_url
from model_insights import load_feature_importance
from database import initialize_database, save_scan, get_scans

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4096

BASE_DIR = Path(__file__).resolve().parent
METRICS_FILE = BASE_DIR / "reports" / "model_metrics.json"

# Create the database and scans table at startup.
initialize_database()


def load_metrics():
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def prepare_history(search="", verdict="ALL"):
    records = get_scans()

    # Add a template-friendly probability field.
    for record in records:
        record["probability"] = record["phishing_probability"]

    if search:
        query = search.casefold()
        records = [
            row for row in records
            if query in row["url"].casefold()
        ]

    if verdict in {"Phishing", "Legitimate"}:
        records = [
            row for row in records
            if row["prediction"] == verdict
        ]

    return records


@app.route("/", methods=["GET", "POST"])
def dashboard():
    result = None
    error = None
    submitted_url = ""

    if request.method == "POST":
        submitted_url = request.form.get("url", "")

        try:
            result = predict_url(submitted_url)

            # Save each successful prediction permanently in SQLite.
            save_scan(result)

        except ValueError as exc:
            error = str(exc)

        except Exception:
            app.logger.exception("URL prediction failed")
            error = "Analysis failed. Check the model and application logs."

    search = request.args.get("search", "").strip()[:200]
    verdict = request.args.get("verdict", "ALL")

    history = prepare_history(search, verdict)

    return render_template(
        "index.html",
        result=result,
        error=error,
        submitted_url=submitted_url,
        history=history,
        search_query=search,
        verdict_filter=verdict,
        model_metrics=load_metrics(),
        feature_importances=load_feature_importance()
    )


@app.route("/export-history.csv")
def export_history():
    records = get_scans()

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow([
        "Scan ID",
        "URL",
        "Prediction",
        "Phishing Probability",
        "Legitimate Probability",
        "Scanned At (UTC)"
    ])

    for row in records:
        writer.writerow([
            row["id"],
            row["url"],
            row["prediction"],
            row["phishing_probability"],
            row["legitimate_probability"],
            row["scanned_at"]
        ])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={
            "Content-Disposition":
                "attachment; filename=phishguard_investigation_history.csv"
        }
    )


if __name__ == "__main__":
    print("Starting PhishGuard Threat Intelligence Console...")
    print("Database:", BASE_DIR / "phishguard.db")
    print("Open http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=False)
