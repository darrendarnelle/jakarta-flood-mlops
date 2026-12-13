

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Quality Gate thresholds
F1_THRESHOLD = 0.30
RECALL_THRESHOLD = 0.70

RESULTS_PATH = (
    ROOT_DIR
    / "reports"
    / "retraining"
    / "retraining_results.json"
)

MODEL_PATH = (
    ROOT_DIR
    / "models"
    / "retraining"
    / "best_flood_model_retrained.joblib"
)

REPORT_PATH = (
    ROOT_DIR
    / "reports"
    / "retraining"
    / "quality_gate_report.json"
)


def evaluate_retraining_quality(results: dict) -> dict:
    """Evaluate retrained model against quality thresholds."""

    best_model = results.get("best_model")
    models = results.get("models", {})

    if not best_model or best_model not in models:
        raise ValueError(
            "Retrained model metrics are missing."
        )

    metrics = models[best_model]

    f1 = float(metrics["f1_score"])
    recall = float(metrics["recall"])

    f1_passed = f1 >= F1_THRESHOLD
    recall_passed = recall >= RECALL_THRESHOLD

    approved = f1_passed and recall_passed

    return {
        "status": "APPROVED" if approved else "REJECTED",
        "best_model": best_model,
        "metrics": {
            "f1_score": f1,
            "recall": recall,
        },
        "thresholds": {
            "f1_score": F1_THRESHOLD,
            "recall": RECALL_THRESHOLD,
        },
        "checks": {
            "f1_passed": f1_passed,
            "recall_passed": recall_passed,
        },
        "promotion_allowed": approved,
    }


def main():
    try:
        if not RESULTS_PATH.exists():
            raise FileNotFoundError(
                "Retraining results not found."
            )

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Retrained model file not found."
            )

        results = json.loads(
            RESULTS_PATH.read_text(encoding="utf-8")
        )

        report = evaluate_retraining_quality(results)

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as error:
        report = {
            "status": "ERROR",
            "reason": str(error),
            "promotion_allowed": False,
        }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== RETRAINING QUALITY GATE ==========")
    print(json.dumps(report, indent=2))

    if report["status"] == "APPROVED":
        print("\nQUALITY GATE PASSED.")
        print("Retrained model is approved for promotion.")
        sys.exit(0)

    if report["status"] == "REJECTED":
        print("\nQUALITY GATE FAILED.")
        print("Retrained model is not approved.")
        print("Existing baseline model remains unchanged.")
        sys.exit(1)

    print("\nQUALITY GATE ERROR.")
    print("Model promotion is blocked.")
    sys.exit(1)


if __name__ == "__main__":
    main()
