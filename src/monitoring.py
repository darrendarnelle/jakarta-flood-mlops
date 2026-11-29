
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = ROOT_DIR / "data" / "monitoring" / "reference.csv"
CURRENT_PATH = ROOT_DIR / "data" / "monitoring" / "current_simulated.csv"

REPORT_DIR = ROOT_DIR / "reports" / "monitoring"

HTML_REPORT = REPORT_DIR / "drift_report.html"
JSON_REPORT = REPORT_DIR / "drift_report.json"

# Minimal 30% fitur harus mengalami drift
DRIFT_THRESHOLD = 0.30


def load_data():
    """Load reference and current datasets."""

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Reference dataset not found: {REFERENCE_PATH}"
        )

    if not CURRENT_PATH.exists():
        raise FileNotFoundError(
            f"Current dataset not found: {CURRENT_PATH}"
        )

    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)

    # Exclude target and date from drift detection
    excluded_columns = ["flood", "date"]

    feature_columns = [
        col for col in reference.columns
        if col in current.columns
        and col not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError("No common feature columns available.")

    reference = reference[feature_columns]
    current = current[feature_columns]

    # Ensure numeric columns have consistent data types
    for col in feature_columns:
        if pd.api.types.is_numeric_dtype(reference[col]):
            current[col] = pd.to_numeric(
                current[col], errors="coerce"
            )

    return reference, current


def extract_drift_results(report_data):
    """Extract drift information from Evidently report."""

    metrics = report_data.get("metrics", [])

    drifted_columns = []
    total_columns = 0
    drift_share = None

    for metric in metrics:
        result = metric.get("result", {})

        # Search for column-level drift information
        drift_by_columns = result.get("drift_by_columns")

        if isinstance(drift_by_columns, dict):
            total_columns = len(drift_by_columns)

            drifted_columns = [
                column
                for column, details in drift_by_columns.items()
                if isinstance(details, dict)
                and details.get("drift_detected") is True
            ]

            if total_columns > 0:
                drift_share = len(drifted_columns) / total_columns

        # Support a direct drift-share result if provided
        if drift_share is None:
            share = result.get("share_of_drifted_columns")

            if share is not None:
                drift_share = float(share)

    if drift_share is None:
        raise RuntimeError(
            "Unable to extract drift results. "
            "Inspect Evidently report JSON structure."
        )

    return {
        "drift_share": float(drift_share),
        "drifted_columns": drifted_columns,
        "total_columns": total_columns,
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading monitoring datasets...")

    reference, current = load_data()

    print(f"Reference rows: {len(reference)}")
    print(f"Current rows: {len(current)}")

    print("\nRunning Evidently data drift analysis...")

    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current,
        reference_data=reference
    )

    # Save complete Evidently HTML report
    snapshot.save_html(str(HTML_REPORT))

    # Convert Evidently result into JSON-compatible data
    report_data = snapshot.dict()

    # Save raw Evidently report for debugging and auditing
    raw_report_path = REPORT_DIR / "evidently_raw_report.json"

    raw_report_path.write_text(
        json.dumps(report_data, indent=2, default=str),
        encoding="utf-8"
    )

    # Extract drift metrics
    drift_results = extract_drift_results(report_data)

    drift_share = drift_results["drift_share"]
    drifted_columns = drift_results["drifted_columns"]

    # IF-ELSE decision
    if drift_share >= DRIFT_THRESHOLD:
        status = "DRIFT DETECTED"
        retraining_required = True
    else:
        status = "NO DRIFT"
        retraining_required = False

    # Monitoring summary
    monitoring_result = {
        "status": status,
        "retraining_required": retraining_required,
        "drift_share": round(drift_share, 4),
        "drift_threshold": DRIFT_THRESHOLD,
        "total_features": drift_results["total_columns"],
        "drifted_features": drifted_columns,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "modified_features_in_simulation": [
            "RR",
            "RH_avg"
        ],
        "target_column": "flood",
        "target_modified": False,
        "html_report": str(HTML_REPORT),
        "raw_report": str(raw_report_path)
    }

    JSON_REPORT.write_text(
        json.dumps(monitoring_result, indent=2),
        encoding="utf-8"
    )

    print("\n========== MONITORING RESULT ==========")
    print(json.dumps(monitoring_result, indent=2))

    print("\n========== IF-ELSE DECISION ==========")

    if retraining_required:
        print("DRIFT DETECTED!")
        print("Action: Retraining is required.")
    else:
        print("NO DRIFT DETECTED.")
        print("Action: Existing model remains in use.")

    print("\nMonitoring completed successfully.")
    print(f"HTML report : {HTML_REPORT}")
    print(f"JSON report : {JSON_REPORT}")


if __name__ == "__main__":
    main()
