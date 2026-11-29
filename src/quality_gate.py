import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

F1_THRESHOLD = float(os.getenv("F1_THRESHOLD", "0.30"))
RECALL_THRESHOLD = float(os.getenv("RECALL_THRESHOLD", "0.70"))


def evaluate_quality_gate(results: dict) -> dict:
    best_model_name = results.get("best_model")
    models = results.get("models", {})

    if not best_model_name or best_model_name not in models:
        raise ValueError("Best model or its metrics are missing.")

    metrics = models[best_model_name]

    f1 = float(metrics["f1_score"])
    recall = float(metrics["recall"])

    f1_passed = f1 >= F1_THRESHOLD
    recall_passed = recall >= RECALL_THRESHOLD

    approved = f1_passed and recall_passed

    return {
        "status": "APPROVED" if approved else "REJECTED",
        "best_model": best_model_name,
        "metrics": {
            "f1_score": f1,
            "recall": recall
        },
        "thresholds": {
            "f1_score": F1_THRESHOLD,
            "recall": RECALL_THRESHOLD
        },
        "checks": {
            "f1_passed": f1_passed,
            "recall_passed": recall_passed
        }
    }


def main():
    results_path = ROOT_DIR / "training_results.json"
    model_path = ROOT_DIR / "models" / "best_flood_model.joblib"
    report_path = ROOT_DIR / "reports" / "quality_gate_report.json"

    try:
        if not results_path.is_file():
            raise FileNotFoundError("training_results.json not found.")

        if not model_path.is_file():
            raise FileNotFoundError("Trained model file not found.")

        results = json.loads(results_path.read_text(encoding="utf-8"))
        report = evaluate_quality_gate(results)

    except (OSError, ValueError, KeyError, TypeError) as error:
        report = {
            "status": "ERROR",
            "reason": str(error)
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    if report["status"] != "APPROVED":
        print("QUALITY GATE FAILED: model is not approved.")
        sys.exit(1)

    print("QUALITY GATE PASSED: model approved for delivery.")


if __name__ == "__main__":
    main()
