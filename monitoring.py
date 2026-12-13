
import json
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT_DIR = Path(__file__).resolve().parent.parent

REFERENCE_PATH = ROOT_DIR / "data" / "monitoring" / "reference.csv"
CURRENT_PATH = ROOT_DIR / "data" / "monitoring" / "current_simulated.csv"

REPORT_DIR = ROOT_DIR / "reports" / "monitoring"

HTML_REPORT = REPORT_DIR / "drift_report.html"
JSON_REPORT = REPORT_DIR / "drift_report.json"
RAW_REPORT = REPORT_DIR / "evidently_raw_report.json"

# Monitoring configuration
P_VALUE_THRESHOLD = 0.05
DRIFT_THRESHOLD = 0.20


def load_data():
    """Load and validate reference and current datasets."""

    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(
            f"Reference not found: {REFERENCE_PATH}"
        )

    if not CURRENT_PATH.exists():
        raise FileNotFoundError(
            f"Current data not found: {CURRENT_PATH}"
        )

    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)

    # Exclude target, date, and station identity
    excluded_columns = ["flood", "date", "station_id"]

    common_columns = [
        col for col in reference.columns
        if col in current.columns
        and col not in excluded_columns
    ]

    if not common_columns:
        raise ValueError("No common features found.")

    reference = reference[common_columns].copy()
    current = current[common_columns].copy()

    # Convert numeric columns consistently
    for col in common_columns:
        if pd.api.types.is_numeric_dtype(reference[col]):
            reference[col] = pd.to_numeric(
                reference[col], errors="coerce"
            )
            current[col] = pd.to_numeric(
                current[col], errors="coerce"
            )

    return reference, current


def detect_drift(reference, current):
    """
    Detect numerical feature drift using
    the two-sample Kolmogorov-Smirnov test.
    """

    results = []

    numeric_columns = reference.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        raise ValueError(
            "No numerical features available for drift detection."
        )

    for col in numeric_columns:
        reference_values = reference[col].dropna()
        current_values = current[col].dropna()

        if len(reference_values) < 2 or len(current_values) < 2:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values
        )

        drift_detected = p_value < P_VALUE_THRESHOLD

        results.append({
            "feature": col,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(drift_detected)
        })

    if not results:
        raise ValueError(
            "No numerical features could be tested."
        )

    drifted_features = [
        item["feature"]
        for item in results
        if item["drift_detected"]
    ]

    drift_share = len(drifted_features) / len(results)

    return {
        "total_features_tested": len(results),
        "drifted_features": drifted_features,
        "drift_share": drift_share,
        "feature_results": results
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading monitoring datasets...")

    reference, current = load_data()

    print(f"Reference rows: {len(reference)}")
    print(f"Current rows: {len(current)}")

    # Run Evidently report
    print("\nRunning Evidently data drift analysis...")

    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current,
        reference_data=reference
    )

    snapshot.save_html(str(HTML_REPORT))

    # Save raw Evidently output
    raw_data = snapshot.dict()

    RAW_REPORT.write_text(
        json.dumps(raw_data, indent=2, default=str),
        encoding="utf-8"
    )

    print("Evidently HTML report saved.")

    # Run statistical drift detection
    print("\nRunning statistical drift detection...")

    drift_results = detect_drift(reference, current)

    drift_share = drift_results["drift_share"]

    # IF-ELSE decision
    if drift_share >= DRIFT_THRESHOLD:
        status = "DRIFT DETECTED"
        retraining_required = True
    else:
        status = "NO DRIFT"
        retraining_required = False

    monitoring_result = {
        "status": status,
        "retraining_required": retraining_required,
        "method": "Kolmogorov-Smirnov two-sample test",
        "p_value_threshold": P_VALUE_THRESHOLD,
        "drift_share": round(drift_share, 4),
        "drift_threshold": DRIFT_THRESHOLD,
        "total_features_tested": drift_results["total_features_tested"],
        "drifted_features": drift_results["drifted_features"],
        "feature_results": drift_results["feature_results"],
        "reference_rows": len(reference),
        "current_rows": len(current),
        "modified_features_in_simulation": ["RR", "RH_avg"],
        "target_column": "flood",
        "target_modified": False,
        "html_report": str(HTML_REPORT),
        "raw_report": str(RAW_REPORT)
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
    print(f"HTML report: {HTML_REPORT}")
    print(f"JSON report: {JSON_REPORT}")


if __name__ == "__main__":
    main()
