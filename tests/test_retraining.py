"""Retraining gate + pipeline orchestration.

Key rule under test: a retrained model is promoted to champion ONLY when
the retraining quality gate approves it.
"""
import json
import subprocess

import pytest

from src.retraining_quality_gate import (
    F1_THRESHOLD,
    RECALL_THRESHOLD,
    evaluate_retraining_quality,
)


def make_results(f1, recall):
    return {
        "best_model": "rf",
        "models": {"rf": {"f1_score": f1, "recall": recall}},
    }


# ---------- gate logic ----------

def test_gate_approves_when_both_pass():
    r = evaluate_retraining_quality(make_results(F1_THRESHOLD, RECALL_THRESHOLD))
    assert r["status"] == "APPROVED"
    assert r["promotion_allowed"] is True


@pytest.mark.parametrize("f1,recall", [(0.1, 0.9), (0.5, 0.5), (0.1, 0.1)])
def test_gate_rejects_when_any_metric_fails(f1, recall):
    r = evaluate_retraining_quality(make_results(f1, recall))
    assert r["status"] == "REJECTED"
    assert r["promotion_allowed"] is False


def test_gate_raises_when_metrics_missing():
    with pytest.raises(ValueError):
        evaluate_retraining_quality({"models": {}})


# ---------- pipeline orchestration ----------

pytest.importorskip("mlflow")
import pipeline  # noqa: E402  (src/ is on sys.path via conftest)


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    """Patch pipeline paths + subprocess calls. Returns a controller."""
    ctrl = {"calls": [], "drift": False, "gate": "APPROVED"}

    reports = tmp_path / "reports"
    monkeypatch.setattr(pipeline, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "MONITORING_REPORT", reports / "monitoring" / "drift_report.json")
    monkeypatch.setattr(pipeline, "QUALITY_REPORT", reports / "retraining" / "quality_gate_report.json")
    monkeypatch.setattr(pipeline, "PIPELINE_REPORT", reports / "pipeline" / "pipeline_report.json")
    monkeypatch.setattr(pipeline, "RETRAINED_MODEL", tmp_path / "models" / "retraining" / "m.joblib")
    monkeypatch.setattr(pipeline, "get_champion_version", lambda: "7")

    def fake_run_script(script_path, args=None):
        name = script_path.name
        ctrl["calls"].append(name)

        if name == "monitoring.py":
            pipeline.MONITORING_REPORT.parent.mkdir(parents=True, exist_ok=True)
            pipeline.MONITORING_REPORT.write_text(json.dumps({
                "status": "DRIFT DETECTED" if ctrl["drift"] else "NO DRIFT",
                "retraining_required": ctrl["drift"],
            }))
        elif name == "train2.py":
            pipeline.RETRAINED_MODEL.parent.mkdir(parents=True, exist_ok=True)
            pipeline.RETRAINED_MODEL.write_bytes(b"x")
        elif name == "retraining_quality_gate.py":
            approved = ctrl["gate"] == "APPROVED"
            pipeline.QUALITY_REPORT.parent.mkdir(parents=True, exist_ok=True)
            pipeline.QUALITY_REPORT.write_text(json.dumps({
                "status": ctrl["gate"],
                "promotion_allowed": approved,
            }))
            if not approved:  # real script exits 1 on REJECTED
                raise subprocess.CalledProcessError(1, name)

    monkeypatch.setattr(pipeline, "run_script", fake_run_script)
    return ctrl


def run_pipeline(path_holder=None):
    pipeline.main()
    return json.loads(pipeline.PIPELINE_REPORT.read_text())


def test_no_drift_keeps_current_model(fake_pipeline):
    fake_pipeline["drift"] = False
    report = run_pipeline()
    assert report["action"] == "KEEP_CURRENT_MODEL"
    assert "train2.py" not in fake_pipeline["calls"]
    assert "model_registry.py" not in fake_pipeline["calls"]


def test_drift_and_approved_gate_promotes_model(fake_pipeline):
    fake_pipeline.update(drift=True, gate="APPROVED")
    report = run_pipeline()
    assert report["action"] == "PROMOTE_RETRAINED_MODEL"
    assert report["model_registry_status"] == "PROMOTED"
    assert "model_registry.py" in fake_pipeline["calls"]


def test_drift_but_rejected_gate_does_not_promote(fake_pipeline):
    fake_pipeline.update(drift=True, gate="REJECTED")
    report = run_pipeline()
    assert report["retraining_executed"] is True
    assert report["action"] == "KEEP_BASELINE_MODEL"
    assert report["model_promotion_allowed"] is False
    assert "model_registry.py" not in fake_pipeline["calls"]
