
import json
from pathlib import Path

import joblib
import pandas as pd
from scipy.stats import ks_2samp

from evidently import Report
from evidently.presets import DataDriftPreset

from src.preprocess import preprocess_dataframe
from src.inference_store import (
    get_unprocessed_inferences,
    mark_inferences_processed,
)


ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "data_finish.csv"

MODEL_PATH = ROOT_DIR / "models" / "deployment" / "champion_model.joblib"

REPORT_DIR = ROOT_DIR / "reports" / "monitoring"

JSON_REPORT = REPORT_DIR / "drift_report.json"
HTML_REPORT = REPORT_DIR / "drift_report.html"

MINIMUM_CURRENT_ROWS = 100
P_VALUE_THRESHOLD = 0.05
DRIFT_THRESHOLD = 0.20


def load_reference_data(feature_columns):
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {RAW_DATA_PATH}"
        )

    historical = pd.read_csv(RAW_DATA_PATH)

    processed = preprocess_dataframe(historical)

    if "flood" in processed.columns:
        processed = processed.drop(columns=["flood"])

    reference = processed.reindex(
        columns=feature_columns,
        fill_value=0,
    )

    for column in feature_columns:
        reference[column] = pd.to_numeric(
            reference[column],
            errors="coerce",
        )

    reference = reference.dropna(how="all")

    if len(reference) < 2:
        raise ValueError(
            "Not enough historical reference rows for monitoring."
        )

    return reference


def load_current_data(records, feature_columns):
    rows = [
        record["features"]
        for record in records
    ]

    current = pd.DataFrame(rows)

    current = current.reindex(
        columns=feature_columns,
        fill_value=0,
    )

    for column in feature_columns:
        current[column] = pd.to_numeric(
            current[column],
            errors="coerce",
        )

    current = current.dropna(how="all")

    if current.empty:
        raise ValueError(
            "No valid API inference features found."
        )

    return current


def detect_drift(reference, current):
    results = []

    for column in reference.columns:
        reference_values = pd.to_numeric(
            reference[column],
            errors="coerce",
        ).dropna()

        current_values = pd.to_numeric(
            current[column],
            errors="coerce",
        ).dropna()

        if len(reference_values) < 2:
            continue

        if len(current_values) < 2:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values,
        )

        results.append({
            "feature": column,
            "ks_statistic": float(statistic),
            "p_value": float(p_value),
            "drift_detected": bool(
                p_value < P_VALUE_THRESHOLD
            ),
        })

    if not results:
        raise ValueError(
            "No features could be tested for drift."
        )

    drifted_features = [
        item["feature"]
        for item in results
        if item["drift_detected"]
    ]

    drift_share = (
        len(drifted_features) / len(results)
    )

    return {
        "total_features_tested": len(results),
        "drifted_features": drifted_features,
        "drift_share": drift_share,
        "feature_results": results,
    }


def save_evidently_report(reference, current):
    try:
        report = Report([
            DataDriftPreset()
        ])

        snapshot = report.run(
            current_data=current,
            reference_data=reference,
        )

        snapshot.save_html(str(HTML_REPORT))

        return "SUCCESS"

    except Exception as error:
        print(
            "WARNING: Evidently HTML report could not be generated:",
            str(error),
        )

        return f"ERROR: {error}"


def main():
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("JAKARTA FLOOD - REAL INFERENCE DATA MONITORING")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Champion model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    feature_columns = list(model.feature_names_in_)

    records = get_unprocessed_inferences()

    current_count = len(records)

    print(f"\nUnprocessed API inputs: {current_count}")
    print(
        f"Minimum inputs required: {MINIMUM_CURRENT_ROWS}"
    )

    if current_count < MINIMUM_CURRENT_ROWS:
        print(
            "\nNot enough API inputs yet. "
            "Monitoring will wait for more real predictions."
        )
        return

    reference = load_reference_data(feature_columns)

    current = load_current_data(
        records,
        feature_columns,
    )

    print(f"\nHistorical reference rows: {len(reference)}")
    print(f"Actual API input rows: {len(current)}")

    print("\nRunning statistical drift detection...")

    drift_results = detect_drift(
        reference,
        current,
    )

    drift_share = drift_results["drift_share"]

    drift_detected = (
        drift_share >= DRIFT_THRESHOLD
    )

    status = (
        "DRIFT DETECTED"
        if drift_detected
        else "NO DRIFT"
    )

    evidently_status = save_evidently_report(
        reference,
        current,
    )

    monitoring_result = {
        "status": status,
        "monitoring_type": "REAL_API_INFERENCE_DATA",
        "data_source": "SQLite inference_logs",
        "reference_source": "Historical labeled dataset features",
        "minimum_current_rows": MINIMUM_CURRENT_ROWS,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "processed_inference_ids": [
            record["id"]
            for record in records
        ],
        "method": "Kolmogorov-Smirnov two-sample test",
        "p_value_threshold": P_VALUE_THRESHOLD,
        "drift_threshold": DRIFT_THRESHOLD,
        "drift_share": round(drift_share, 4),
        "total_features_tested": (
            drift_results["total_features_tested"]
        ),
        "drifted_features": (
            drift_results["drifted_features"]
        ),
        "feature_results": (
            drift_results["feature_results"]
        ),
        "evidently_report_status": evidently_status,
        "html_report": str(HTML_REPORT),
        "retraining_required": drift_detected,
        "retraining_executed": False,
        "note": (
            "Input drift monitoring only. "
            "API predictions are not verified ground-truth labels "
            "and must not be used as flood training labels."
        ),
    }

    JSON_REPORT.write_text(
        json.dumps(
            monitoring_result,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Mark records as processed only after the monitoring JSON
    # has been successfully written.
    mark_inferences_processed([
        record["id"]
        for record in records
    ])

    print("\n========== MONITORING RESULT ==========")
    print(
        json.dumps(
            monitoring_result,
            indent=2,
        )
    )

    if drift_detected:
        print("\nDRIFT DETECTED!")
        print(
            "Action: Review incoming data and investigate "
            "whether model evaluation or retraining is needed."
        )
    else:
        print("\nNO DRIFT DETECTED.")
        print("Action: Keep the current model under monitoring.")

    print("\nMonitoring completed.")
    print(f"JSON report: {JSON_REPORT}")
    print(f"HTML report: {HTML_REPORT}")


if __name__ == "__main__":
    main()
