"""Retraining gate + pipeline orchestration.

Key rule under test: a retrained model is promoted to champion ONLY when
the retraining quality gate approves it.
"""

import hashlib
import json
import subprocess

import pytest

from src.retraining_quality_gate import (
    F1_THRESHOLD,
    RECALL_THRESHOLD,
    evaluate_retraining_quality,
)


def make_results(f1, recall, model_hash):
    return {
        "best_model": "rf",
        "models": {
            "rf": {
                "f1_score": f1,
                "recall": recall,
            }
        },
        "champion_metrics": {
            "f1_score": 0.38,
            "recall": 0.76,
        },
        "model_sha256": model_hash,
        "evaluation": {
            "same_test_set": True,
        },
        "champion_version": "1",
    }


# ---------- gate fixtures ----------

@pytest.fixture
def gate_model(tmp_path, monkeypatch):
    import src.retraining_quality_gate as gate

    model_path = tmp_path / "model.joblib"
    model_path.write_bytes(b"test-model")

    digest = hashlib.sha256(b"test-model").hexdigest()

    monkeypatch.setattr(gate, "MODEL_PATH", model_path)

    return digest


# ---------- gate logic ----------

def test_gate_approves_when_both_pass(gate_model):
    results = make_results(
        F1_THRESHOLD,
        RECALL_THRESHOLD,
        gate_model,
    )

    # Candidate must also stay within the allowed drop
    # compared with the champion.
    results["models"]["rf"]["f1_score"] = 0.38
    results["models"]["rf"]["recall"] = 0.76

    r = evaluate_retraining_quality(results)

    assert r["status"] == "APPROVED"
    assert r["promotion_allowed"] is True


@pytest.mark.parametrize(
    "f1,recall",
    [
        (0.1, 0.9),
        (0.5, 0.5),
        (0.1, 0.1),
    ],
)
def test_gate_rejects_when_any_metric_fails(
    f1,
    recall,
    gate_model,
):
    results = make_results(f1, recall, gate_model)

    r = evaluate_retraining_quality(results)

    assert r["status"] == "REJECTED"
    assert r["promotion_allowed"] is False


def test_gate_raises_when_metrics_missing():
    with pytest.raises(ValueError):
        evaluate_retraining_quality({"models": {}})


def test_gate_rejects_when_model_hash_does_not_match(gate_model):
    results = make_results(0.38, 0.76, "wrong-hash")

    r = evaluate_retraining_quality(results)

    assert r["status"] == "REJECTED"
    assert r["checks"]["model_hash_passed"] is False


def test_gate_rejects_when_different_test_set_used(gate_model):
    results = make_results(0.38, 0.76, gate_model)
    results["evaluation"]["same_test_set"] = False

    r = evaluate_retraining_quality(results)

    assert r["status"] == "REJECTED"
    assert r["checks"]["same_test_set_passed"] is False


# ---------- pipeline orchestration ----------

pytest.importorskip("mlflow")

import pipeline  # noqa: E402


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    """Patch pipeline paths + subprocess calls. Returns a controller."""

    ctrl = {
        "calls": [],
        "drift": False,
        "gate": "APPROVED",
    }

    reports = tmp_path / "reports"

    monkeypatch.setattr(pipeline, "ROOT_DIR", tmp_path)

    monkeypatch.setattr(
        pipeline,
        "MONITORING_REPORT",
        reports / "monitoring" / "drift_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "QUALITY_REPORT",
        reports / "retraining" / "quality_gate_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "PIPELINE_REPORT",
        reports / "pipeline" / "pipeline_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "RETRAINED_MODEL",
        tmp_path / "models" / "retraining" / "m.joblib",
    )

    monkeypatch.setattr(
        pipeline,
        "get_champion_version",
        lambda: "7",
    )

    def fake_run_script(script_path, args=None):
        name = script_path.name
        ctrl["calls"].append(name)

        if name == "monitoring.py":
            pipeline.MONITORING_REPORT.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            pipeline.MONITORING_REPORT.write_text(
                json.dumps({
                    "status": (
                        "DRIFT DETECTED"
                        if ctrl["drift"]
                        else "NO DRIFT"
                    ),
                    "retraining_required": ctrl["drift"],
                })
            )

        elif name == "train2.py":
            pipeline.RETRAINED_MODEL.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            pipeline.RETRAINED_MODEL.write_bytes(b"x")

        elif name == "retraining_quality_gate.py":
            approved = ctrl["gate"] == "APPROVED"

            pipeline.QUALITY_REPORT.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            pipeline.QUALITY_REPORT.write_text(
                json.dumps({
                    "status": ctrl["gate"],
                    "promotion_allowed": approved,
                })
            )

            if not approved:
                raise subprocess.CalledProcessError(1, name)

    monkeypatch.setattr(
        pipeline,
        "run_script",
        fake_run_script,
    )

    return ctrl


def run_pipeline():
    pipeline.main()

    return json.loads(
        pipeline.PIPELINE_REPORT.read_text()
    )


def test_no_drift_keeps_current_model(fake_pipeline):
    fake_pipeline["drift"] = False

    report = run_pipeline()

    assert report["action"] == "KEEP_CURRENT_MODEL"

    assert "train2.py" not in fake_pipeline["calls"]
    assert "model_registry.py" not in fake_pipeline["calls"]


def test_drift_and_approved_gate_promotes_model(fake_pipeline):
    fake_pipeline.update(
        drift=True,
        gate="APPROVED",
    )

    report = run_pipeline()

    assert report["action"] == "PROMOTE_RETRAINED_MODEL"
    assert report["model_registry_status"] == "PROMOTED"

    assert "model_registry.py" in fake_pipeline["calls"]


def test_drift_but_rejected_gate_does_not_promote(fake_pipeline):
    fake_pipeline.update(
        drift=True,
        gate="REJECTED",
    )

    report = run_pipeline()

    assert report["retraining_executed"] is True
    assert report["action"] == "KEEP_BASELINE_MODEL"
    assert report["model_promotion_allowed"] is False

    assert "model_registry.py" not in fake_pipeline["calls"]
