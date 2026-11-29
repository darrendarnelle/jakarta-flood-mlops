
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

# Batas persentase fitur yang mengalami drift
DRIFT_THRESHOLD = 0.30


def load_data():
    if not REFERENCE_PATH.exists():
        raise FileNotFoundError(f"Reference dataset not found: {REFERENCE_PATH}")

    if not CURRENT_PATH.exists():
        raise FileNotFoundError(f"Current dataset not found: {CURRENT_PATH}")

    reference = pd.read_csv(REFERENCE_PATH)
    current = pd.read_csv(CURRENT_PATH)

    # Kolom target dan tanggal tidak digunakan untuk deteksi drift
    excluded_columns = ["flood", "date"]

    feature_columns = [
        col for col in reference.columns
        if col in current.columns and col not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError("No common feature columns available.")

    reference = reference[feature_columns]
    current = current[feature_columns]

    return reference, current


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    reference, current = load_data()

    # Evidently membandingkan current terhadap reference
    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        current_data=current,
        reference_data=reference
    )

    # Simpan laporan HTML
    snapshot.save_html(str(HTML_REPORT))

    # Simpan hasil laporan JSON
    report_data = snapshot.dict()

    JSON_REPORT.write_text(
        json.dumps(report_data, indent=2, default=str),
        encoding="utf-8"
    )

    # Ambil jumlah fitur yang mengalami drift
    metrics = report_data.get("metrics", [])

    drift_share = None
    drifted_columns = []

    for metric in metrics:
        result = metric.get("result", {})

        if "share_of_drifted_columns" in result:
            drift_share = result["share_of_drifted_columns"]

        if "drift_by_columns" in result:
            drifted_columns = [
                column
                for column, details in result["drift_by_columns"].items()
                if details.get("drift_detected", False)
            ]

    if drift_share is None:
        raise RuntimeError(
            "Could not extract drift share from Evidently report."
        )

    # IF-ELSE: keputusan monitoring
    if drift_share >= DRIFT_THRESHOLD:
        status = "DRIFT DETECTED"
        retraining_required = True
    else:
        status = "NO DRIFT"
        retraining_required = False

    result = {
        "status": status,
        "retraining_required": retraining_required,
        "drift_share": drift_share,
        "drift_threshold": DRIFT_THRESHOLD,
        "drifted_columns": drifted_columns,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "html_report": str(HTML_REPORT),
        "json_report": str(JSON_REPORT)
    }

    JSON_REPORT.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

