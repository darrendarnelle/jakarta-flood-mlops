
import hashlib
import json
import os
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent

F1_THRESHOLD = float(os.getenv("F1_THRESHOLD", "0.30"))
RECALL_THRESHOLD = float(os.getenv("RECALL_THRESHOLD", "0.70"))
MAX_F1_DROP = float(os.getenv("MAX_F1_DROP", "0.01"))
MAX_RECALL_DROP = float(os.getenv("MAX_RECALL_DROP", "0.01"))

RESULTS_PATH = (
    ROOT_DIR / "reports" / "retraining" / "retraining_results.json"
)

MODEL_PATH = (
    ROOT_DIR / "models" / "retraining" / "best_flood_model_retrained.joblib"
)

REPORT_PATH = (
    ROOT_DIR / "reports" / "retraining" / "quality_gate_report.json"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def evaluate_retraining_quality(results: dict) -> dict:
    models = results.get("models", {})
    best_model = results.get("best_model")

    if not isinstance(models, dict) or not models:
        raise ValueError("Retraining results contain no model metrics.")

    if not best_model or best_model not in models:
        raise ValueError("Retraining results missing valid best_model.")

    candidate = models[best_model]
    champion = results.get("champion_metrics")

    if not isinstance(candidate, dict):
        raise ValueError("Candidate model metrics are invalid.")

    if not isinstance(champion, dict):
        raise ValueError("Champion metrics are missing or invalid.")

    required_metrics = ("f1_score", "recall")

    for metric in required_metrics:
        if candidate.get(metric) is None:
            raise ValueError(f"Candidate {metric} is missing.")

        if champion.get(metric) is None:
            raise ValueError(f"Champion {metric} is missing.")

    candidate_f1 = float(candidate["f1_score"])
    candidate_recall = float(candidate["recall"])
    champion_f1 = float(champion["f1_score"])
    champion_recall = float(champion["recall"])

    f1_threshold_passed = candidate_f1 >= F1_THRESHOLD
    recall_threshold_passed = candidate_recall >= RECALL_THRESHOLD

    f1_comparison_passed = (
        candidate_f1 >= champion_f1 - MAX_F1_DROP
    )

    recall_comparison_passed = (
        candidate_recall >= champion_recall - MAX_RECALL_DROP
    )

    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Retrained model artifact not found.")

    actual_hash = sha256_file(MODEL_PATH)
    expected_hash = results.get("model_sha256")
    hash_passed = bool(expected_hash) and actual_hash == expected_hash

    evaluation_passed = (
        results.get("evaluation", {}).get("same_test_set") is True
    )

    champion_version = results.get("champion_version")

    if not champion_version:
        raise ValueError(
            "Champion version is missing from evaluation results."
        )

    checks = {
        "f1_threshold_passed": f1_threshold_passed,
        "recall_threshold_passed": recall_threshold_passed,
        "f1_comparison_passed": f1_comparison_passed,
        "recall_comparison_passed": recall_comparison_passed,
        "model_hash_passed": hash_passed,
        "same_test_set_passed": evaluation_passed,
    }

    approved = all(checks.values())

    return {
        "status": "APPROVED" if approved else "REJECTED",
        "promotion_allowed": approved,
        "champion_version_at_evaluation": str(champion_version),
        "model_sha256": actual_hash,
        "candidate_metrics": {
            "f1_score": candidate_f1,
            "recall": candidate_recall,
        },
        "champion_metrics": {
            "f1_score": champion_f1,
            "recall": champion_recall,
        },
        "thresholds": {
            "minimum_f1": F1_THRESHOLD,
            "minimum_recall": RECALL_THRESHOLD,
            "maximum_f1_drop": MAX_F1_DROP,
            "maximum_recall_drop": MAX_RECALL_DROP,
        },
        "checks": checks,
    }


def main():
    try:
        if not RESULTS_PATH.is_file():
            raise FileNotFoundError("Retraining results not found.")

        if not MODEL_PATH.is_file():
            raise FileNotFoundError("Retrained model artifact not found.")

        results = json.loads(
            RESULTS_PATH.read_text(encoding="utf-8")
        )

        report = evaluate_retraining_quality(results)

    except Exception as error:
        report = {
            "status": "ERROR",
            "reason": str(error),
            "promotion_allowed": False,
        }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== RETRAINING QUALITY GATE ==========")
    print(json.dumps(report, indent=2))

    if report["status"] == "APPROVED":
        print("\nQUALITY GATE PASSED.")
        sys.exit(0)

    print("\nQUALITY GATE FAILED.")
    print("Existing champion will remain active.")
    sys.exit(1)


if __name__ == "__main__":
    main()
