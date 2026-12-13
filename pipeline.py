
import json
import subprocess
import sys
from pathlib import Path

from mlflow.tracking import MlflowClient

from mlflow_config import configure_mlflow


ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

MONITORING_SCRIPT = ROOT_DIR / "src" / "monitoring.py"
RETRAINING_SCRIPT = ROOT_DIR / "src" / "train2.py"
QUALITY_GATE_SCRIPT = ROOT_DIR / "src" / "retraining_quality_gate.py"
REGISTRY_SCRIPT = ROOT_DIR / "src" / "model_registry.py"

MONITORING_REPORT = ROOT_DIR / "reports" / "monitoring" / "drift_report.json"
QUALITY_REPORT = ROOT_DIR / "reports" / "retraining" / "quality_gate_report.json"
RETRAINED_MODEL = ROOT_DIR / "models" / "retraining" / "best_flood_model_retrained.joblib"
PIPELINE_REPORT = ROOT_DIR / "reports" / "pipeline" / "pipeline_report.json"

MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"


def run_script(script_path: Path, args=None):
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    command = [PYTHON, str(script_path)]

    if args:
        command.extend(args)

    print("\nExecuting:", script_path.name)

    subprocess.run(command, cwd=ROOT_DIR, check=True)


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Report not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_champion_version():
    db_uri = configure_mlflow(ROOT_DIR)

    client = MlflowClient(
        tracking_uri=db_uri,
        registry_uri=db_uri,
    )

    try:
        champion = client.get_model_version_by_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
        )
        return str(champion.version)

    except Exception:
        return None


def main():
    print("=" * 55)
    print("JAKARTA FLOOD MLOPS PIPELINE")
    print("=" * 55)

    report = {
        "pipeline_status": "STARTED",
        "monitoring_status": None,
        "retraining_executed": False,
        "quality_gate_status": None,
        "model_promotion_allowed": False,
        "model_registry_status": "NOT_EXECUTED",
        "registered_model": None,
        "registered_model_version": None,
        "active_model_alias": None,
        "action": None,
    }

    try:
        # STEP 1: DATA DRIFT MONITORING
        print("\n[STEP 1] DATA DRIFT MONITORING")

        run_script(MONITORING_SCRIPT)

        monitoring_result = read_json(MONITORING_REPORT)

        drift_detected = monitoring_result.get(
            "retraining_required",
            False,
        )

        report["monitoring_status"] = monitoring_result.get("status")

        # STEP 2: DRIFT DECISION
        print("\n[STEP 2] DRIFT DECISION")

        if not drift_detected:
            print("No drift detected.")
            print("Existing champion model remains active.")

            report["pipeline_status"] = "COMPLETED"
            report["model_registry_status"] = "UNCHANGED"
            report["action"] = "KEEP_CURRENT_MODEL"

        else:
            print("Drift detected. Retraining is required.")

            # STEP 3: MODEL RETRAINING
            print("\n[STEP 3] MODEL RETRAINING")

            run_script(
                RETRAINING_SCRIPT,
                ["--mode", "retraining"],
            )

            report["retraining_executed"] = True

            # STEP 4: RETRAINING QUALITY GATE
            print("\n[STEP 4] RETRAINING QUALITY GATE")

            # Remove previous report so stale results cannot be reused.
            if QUALITY_REPORT.exists():
                QUALITY_REPORT.unlink()

            try:
                run_script(QUALITY_GATE_SCRIPT)

            except subprocess.CalledProcessError:
                print("Quality Gate returned a non-zero exit code.")

            quality_result = read_json(QUALITY_REPORT)

            report["quality_gate_status"] = quality_result.get("status")
            report["model_promotion_allowed"] = quality_result.get(
                "promotion_allowed",
                False,
            )

            # STEP 5: MODEL REGISTRY
            if report["model_promotion_allowed"]:
                print("\n[STEP 5] MODEL REGISTRY PROMOTION")

                if not RETRAINED_MODEL.exists():
                    raise FileNotFoundError(
                        "Approved retrained model artifact is missing."
                    )

                run_script(
                    REGISTRY_SCRIPT,
                    [
                        "--model-path",
                        str(RETRAINED_MODEL.relative_to(ROOT_DIR)),
                        "--source",
                        "retraining",
                    ],
                )

                # Verify the champion alias from MLflow itself.
                champion_version = get_champion_version()

                if champion_version is None:
                    raise RuntimeError(
                        "Model registered, but champion alias could not be verified."
                    )

                report["model_registry_status"] = "PROMOTED"
                report["registered_model"] = MODEL_NAME
                report["registered_model_version"] = champion_version
                report["active_model_alias"] = CHAMPION_ALIAS
                report["action"] = "PROMOTE_RETRAINED_MODEL"

                print("Verified champion version:", champion_version)

            else:
                print("\n[STEP 5] MODEL PROMOTION REJECTED")
                print("Previous champion model remains active.")

                report["model_registry_status"] = "UNCHANGED"
                report["registered_model"] = MODEL_NAME
                report["registered_model_version"] = get_champion_version()
                report["active_model_alias"] = (
                    CHAMPION_ALIAS
                    if report["registered_model_version"] is not None
                    else None
                )
                report["action"] = "KEEP_BASELINE_MODEL"

            report["pipeline_status"] = "COMPLETED"

    except Exception as error:
        report["pipeline_status"] = "ERROR"
        report["error"] = str(error)

        print("\nPIPELINE ERROR:", error)

    finally:
        PIPELINE_REPORT.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        PIPELINE_REPORT.write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        print("\n" + "=" * 55)
        print("PIPELINE FINAL RESULT")
        print("=" * 55)
        print(json.dumps(report, indent=2))

        print("\nPipeline report saved:")
        print(PIPELINE_REPORT)

    if report["pipeline_status"] == "ERROR":
        sys.exit(1)


if __name__ == "__main__":
    main()
