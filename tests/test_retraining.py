import json
import subprocess

import pytest

import pipeline


@pytest.fixture
def fake_pipeline(tmp_path, monkeypatch):
    ctrl = {
        "calls": [],
        "drift": False,
        "gate": "APPROVED",
        "champion_version": "7",
    }

    monkeypatch.setattr(pipeline, "ROOT_DIR", tmp_path)

    monkeypatch.setattr(
        pipeline,
        "MONITORING_REPORT",
        tmp_path / "reports" / "monitoring" / "drift_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "QUALITY_REPORT",
        tmp_path / "reports" / "retraining" / "quality_gate_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "PIPELINE_REPORT",
        tmp_path / "reports" / "pipeline" / "pipeline_report.json",
    )

    monkeypatch.setattr(
        pipeline,
        "RETRAINED_MODEL",
        tmp_path / "models" / "retraining" / "best_flood_model_retrained.joblib",
    )

    monkeypatch.setattr(
        pipeline,
        "get_champion_version",
        lambda: ctrl["champion_version"],
    )

    def fake_run_script(script_path, args=None):
        name = script_path.name
        ctrl["calls"].append(name)

        # 1. Simulate monitoring
        if name == "monitoring.py":
            report_path = pipeline.MONITORING_REPORT
            report_path.parent.mkdir(parents=True, exist_ok=True)

            report_path.write_text(
                json.dumps({
                    "status": (
                        "DRIFT DETECTED"
                        if ctrl["drift"]
                        else "NO DRIFT"
                    ),
                    "retraining_required": ctrl["drift"],
                    "drift_detected": ctrl["drift"],
                    "processed_inference_ids": [1, 2, 3],
                }),
                encoding="utf-8",
            )

        # 2. Simulate retraining
        elif name == "train2.py":
            model_path = pipeline.RETRAINED_MODEL
            model_path.parent.mkdir(parents=True, exist_ok=True)
            model_path.write_bytes(b"fake retrained model")

        # 3. Simulate Quality Gate
        elif name == "retraining_quality_gate.py":
            report_path = pipeline.QUALITY_REPORT
            report_path.parent.mkdir(parents=True, exist_ok=True)

            approved = ctrl["gate"] == "APPROVED"

            report_path.write_text(
                json.dumps({
                    "status": "APPROVED" if approved else "REJECTED",
                    "promotion_allowed": approved,
                    "champion_version_at_evaluation": "7",
                }),
                encoding="utf-8",
            )

            if not approved:
                raise subprocess.CalledProcessError(1, name)

        # 4. Simulate successful MLflow promotion
        elif name == "model_registry.py":
            ctrl["champion_version"] = "8"

    monkeypatch.setattr(
        pipeline,
        "run_script",
        fake_run_script,
    )

    return ctrl


def run_pipeline():
    pipeline.main()

    return json.loads(
        pipeline.PIPELINE_REPORT.read_text(encoding="utf-8")
    )


def test_no_drift_keeps_current_model(fake_pipeline):
    fake_pipeline["drift"] = False

    report = run_pipeline()

    assert report["pipeline_status"] == "COMPLETED"
    assert report["action"] == "KEEP_CURRENT_MODEL"
    assert report["model_registry_status"] == "UNCHANGED"
    assert report["registered_model_version"] == "7"
    assert report["active_model_alias"] == "champion"

    assert report["processed_inference_ids"] == [1, 2, 3]
    assert report["processed_input_count"] == 3

    assert "monitoring.py" in fake_pipeline["calls"]
    assert "train2.py" not in fake_pipeline["calls"]
    assert "retraining_quality_gate.py" not in fake_pipeline["calls"]
    assert "model_registry.py" not in fake_pipeline["calls"]


def test_drift_and_approved_gate_promotes_model(fake_pipeline):
    fake_pipeline["drift"] = True
    fake_pipeline["gate"] = "APPROVED"

    report = run_pipeline()

    assert report["pipeline_status"] == "COMPLETED"
    assert report["retraining_executed"] is True
    assert report["quality_gate_status"] == "APPROVED"
    assert report["model_promotion_allowed"] is True

    assert report["model_registry_status"] == "PROMOTED"
    assert report["registered_model"] == "workspace.default.JakartaFloodModel"
    assert report["previous_champion_version"] == "7"
    assert report["registered_model_version"] == "8"
    assert report["active_model_alias"] == "champion"
    assert report["action"] == "PROMOTE_RETRAINED_MODEL"

    assert report["processed_inference_ids"] == [1, 2, 3]
    assert report["processed_input_count"] == 3

    assert "monitoring.py" in fake_pipeline["calls"]
    assert "train2.py" in fake_pipeline["calls"]
    assert "retraining_quality_gate.py" in fake_pipeline["calls"]
    assert "model_registry.py" in fake_pipeline["calls"]


def test_drift_but_rejected_gate_does_not_promote(fake_pipeline):
    fake_pipeline["drift"] = True
    fake_pipeline["gate"] = "REJECTED"

    report = run_pipeline()

    assert report["pipeline_status"] == "COMPLETED"
    assert report["retraining_executed"] is True
    assert report["quality_gate_status"] == "REJECTED"
    assert report["model_promotion_allowed"] is False

    assert report["model_registry_status"] == "UNCHANGED"
    assert report["registered_model_version"] == "7"
    assert report["active_model_alias"] == "champion"
    assert report["action"] == "KEEP_BASELINE_MODEL"

    assert report["processed_inference_ids"] == [1, 2, 3]
    assert report["processed_input_count"] == 3

    assert "monitoring.py" in fake_pipeline["calls"]
    assert "train2.py" in fake_pipeline["calls"]
    assert "retraining_quality_gate.py" in fake_pipeline["calls"]
    assert "model_registry.py" not in fake_pipeline["calls"]
