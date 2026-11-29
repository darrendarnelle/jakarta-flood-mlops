import pytest
from src.quality_gate import evaluate_quality_gate


def make_results(f1, recall):
    return {
        "best_model": "logistic_regression",
        "models": {
            "logistic_regression": {
                "f1_score": f1,
                "recall": recall
            }
        }
    }


def test_model_approved_when_both_metrics_pass():
    result = evaluate_quality_gate(make_results(0.35, 0.82))
    assert result["status"] == "APPROVED"


def test_model_rejected_when_f1_fails():
    result = evaluate_quality_gate(make_results(0.25, 0.82))
    assert result["status"] == "REJECTED"


def test_model_rejected_when_recall_fails():
    result = evaluate_quality_gate(make_results(0.35, 0.60))
    assert result["status"] == "REJECTED"


def test_model_rejected_when_both_metrics_fail():
    result = evaluate_quality_gate(make_results(0.20, 0.40))
    assert result["status"] == "REJECTED"


def test_missing_best_model_raises_error():
    with pytest.raises(ValueError):
        evaluate_quality_gate({"models": {}})
