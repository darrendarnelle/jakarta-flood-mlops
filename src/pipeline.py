
import json
import os
import subprocess
import sys
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

try:
    from .mlflow_config import configure_mlflow
    from .inference_store import mark_inferences_processed
except ImportError:
    from mlflow_config import configure_mlflow
    from inference_store import mark_inferences_processed


ROOT_DIR = Path(__file__).resolve().parent.parent

PYTHON = sys.executable

MONITORING_SCRIPT = ROOT_DIR / "src" / "monitoring.py"
RETRAINING_SCRIPT = ROOT_DIR / "src" / "train2.py"

QUALITY_GATE_SCRIPT = (
    ROOT_DIR / "src" / "retraining_quality_gate.py"
)

REGISTRY_SCRIPT = ROOT_DIR / "src" / "model_registry.py"

EXPORT_SCRIPT = ROOT_DIR / "src" / "export_champion.py"

MONITORING_REPORT = (
    ROOT_DIR / "reports" / "monitoring" / "drift_report.json"
)

QUALITY_REPORT = (
    ROOT_DIR / "reports" / "retraining" / "quality_gate_report.json"
)

RETRAINED_MODEL = (
    ROOT_DIR / "models" / "retraining" /
    "best_flood_model_retrained.joblib"
)

PIPELINE_REPORT = (
    ROOT_DIR / "reports" / "pipeline" / "pipeline_report.json"
)

LOCAL_MODEL_NAME = "JakartaFloodModel"
UC_MODEL_NAME = "workspace.default.JakartaFloodModel"

CHAMPION_ALIAS = "champion"


def get_model_name():
    registry_uri = mlflow.get_registry_uri()

    if registry_uri.startswith("databricks-uc"):
        return os.getenv(
            "MLFLOW_MODEL_NAME",
            UC_MODEL_NAME,
        )

    return os.getenv(
        "MLFLOW_MODEL_NAME",
        LOCAL_MODEL_NAME,
    )


def get_mlflow_client():
    tracking_uri = configure_mlflow(ROOT_DIR)

    registry_uri = mlflow.get_registry_uri()

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=registry_uri,
    )

    model_name = get_model_name()

    print("MLflow Tracking URI:", tracking_uri)
    print("MLflow Registry URI:", registry_uri)
    print("MLflow Model Name:", model_name)

    return client, model_name


def get_champion_version():
    client, model_name = get_mlflow_client()

    try:
        champion = client.get_model_version_by_alias(
            model_name,
            CHAMPION_ALIAS,
        )

        return str(champion.version)

    except MlflowException as error:
        message = str(error).lower()

        error_code = str(
            getattr(error, "error_code", "")
        )

        if (
            "RESOURCE_DOES_NOT_EXIST" in error_code
            or "not found" in message
            or "does not exist" in message
        ):
            return None

        raise


def run_script(script_path: Path, args=None):
    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    command = [
        PYTHON,
        str(script_path),
    ]

    if args:
        command.extend(args)

    print("\nExecuting:", script_path.name)

    subprocess.run(
        command,
        cwd=ROOT_DIR,
        check=True,
    )


def read_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Report not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def main():
    print("=" * 55)
    print("JAKARTA FLOOD AUTOMATIC MLOPS PIPELINE")
    print("=" * 55)

    report = {
        "pipeline_status": "STARTED",
        "monitoring_status": None,
        "retraining_executed": False,
        "quality_gate_status": None,
        "model_promotion_allowed": False,
        "model_registry_status": "NOT_EXECUTED",
        "registered_model": None,
        "previous_champion_version": None,
        "registered_model_version": None,
        "active_model_alias": None,
        "processed_inference_ids": [],
        "processed_input_count": 0,
        "action": None,
    }

    try:
        # STEP 1: MONITORING
        print("\n[STEP 1] DATA DRIFT MONITORING")

        MONITORING_REPORT.unlink(missing_ok=True)

        run_script(MONITORING_SCRIPT)

        monitoring_result = read_json(
            MONITORING_REPORT
        )

        drift_detected = monitoring_result.get(
            "retraining_required"
        )

        if not isinstance(drift_detected, bool):
            raise ValueError(
                "Invalid retraining_required value."
            )

        inference_ids = monitoring_result.get(
            "processed_inference_ids"
        )

        if not isinstance(inference_ids, list):
            raise ValueError(
                "Invalid processed inference IDs."
            )

        inference_ids = [
            int(item)
            for item in inference_ids
        ]

        monitoring_status = monitoring_result.get(
            "status"
        )

        report["monitoring_status"] = monitoring_status
        report["processed_inference_ids"] = inference_ids

        # STEP 2: DECISION
        print("\n[STEP 2] DRIFT DECISION")

        if monitoring_status == "INSUFFICIENT_DATA":
            print(
                "Not enough API inputs. "
                "Monitoring and retraining skipped."
            )

            champion_version = get_champion_version()

            report["pipeline_status"] = (
                "COMPLETED_WITHOUT_MONITORING"
            )

            report["model_registry_status"] = "UNCHANGED"

            report["registered_model"] = get_model_name()

            report["registered_model_version"] = (
                champion_version
            )

            report["active_model_alias"] = (
                CHAMPION_ALIAS
                if champion_version is not None
                else None
            )

            report["action"] = (
                "SKIP_MONITORING_KEEP_CURRENT_MODEL"
            )

        elif not drift_detected:
            print("No drift detected.")
            print("Retraining skipped.")

            champion_version = get_champion_version()

            report["pipeline_status"] = "COMPLETED"
            report["model_registry_status"] = "UNCHANGED"
            report["registered_model"] = get_model_name()

            report["registered_model_version"] = (
                champion_version
            )

            report["active_model_alias"] = (
                CHAMPION_ALIAS
                if champion_version is not None
                else None
            )

            report["action"] = "KEEP_CURRENT_MODEL"

        else:
            print("Drift detected. Starting retraining.")

            # STEP 3: RETRAINING
            print("\n[STEP 3] MODEL RETRAINING")

            run_script(
                RETRAINING_SCRIPT,
                [
                    "--mode",
                    "retraining",
                ],
            )

            report["retraining_executed"] = True

            # STEP 4: QUALITY GATE
            print("\n[STEP 4] RETRAINING QUALITY GATE")

            QUALITY_REPORT.unlink(missing_ok=True)

            try:
                run_script(QUALITY_GATE_SCRIPT)

            except subprocess.CalledProcessError as error:
                print(
                    "[PIPELINE] Quality Gate returned:",
                    error.returncode,
                )

            quality_result = read_json(
                QUALITY_REPORT
            )

            quality_status = quality_result.get(
                "status"
            )

            if quality_status == "ERROR":
                raise RuntimeError(
                    "Quality Gate error: "
                    + quality_result.get(
                        "reason",
                        "Unknown error",
                    )
                )

            if quality_status not in (
                "APPROVED",
                "REJECTED",
            ):
                raise ValueError(
                    "Invalid Quality Gate status."
                )

            report["quality_gate_status"] = quality_status

            report["model_promotion_allowed"] = (
                quality_status == "APPROVED"
                and quality_result.get(
                    "promotion_allowed"
                ) is True
            )

            # STEP 5: REGISTRY AND EXPORT
            if report["model_promotion_allowed"]:
                print("\n[STEP 5] MODEL REGISTRY PROMOTION")

                if not RETRAINED_MODEL.exists():
                    raise FileNotFoundError(
                        "Approved candidate model is missing."
                    )

                previous_champion_version = (
                    get_champion_version()
                )

                report["previous_champion_version"] = (
                    previous_champion_version
                )

                run_script(
                    REGISTRY_SCRIPT,
                    [
                        "--model-path",
                        str(
                            RETRAINED_MODEL.relative_to(
                                ROOT_DIR
                            )
                        ),
                        "--source",
                        "retraining",
                    ],
                )

                champion_version = get_champion_version()

                if champion_version is None:
                    raise RuntimeError(
                        "Champion alias could not be verified."
                    )

                if champion_version == previous_champion_version:
                    raise RuntimeError(
                        "Champion alias still points to "
                        "the previous model."
                    )

                report["model_registry_status"] = "PROMOTED"
                report["registered_model"] = get_model_name()
                report["registered_model_version"] = (
                    champion_version
                )

                report["active_model_alias"] = CHAMPION_ALIAS

                report["action"] = "PROMOTE_RETRAINED_MODEL"

                # STEP 6: EXPORT NEW CHAMPION
                print("\n[STEP 6] EXPORT NEW CHAMPION")

                run_script(EXPORT_SCRIPT)

                print(
                    "Previous champion:",
                    previous_champion_version,
                )

                print(
                    "New champion:",
                    champion_version,
                )

            else:
                print("\n[STEP 5] CANDIDATE REJECTED")

                print(
                    "Previous champion remains active."
                )

                champion_version = get_champion_version()

                report["model_registry_status"] = "UNCHANGED"

                report["registered_model"] = get_model_name()

                report["registered_model_version"] = (
                    champion_version
                )

                report["active_model_alias"] = (
                    CHAMPION_ALIAS
                    if champion_version is not None
                    else None
                )

                report["action"] = "KEEP_BASELINE_MODEL"

            report["pipeline_status"] = "COMPLETED"

        # STEP 7: MARK INPUTS AS PROCESSED
        # Do not mark anything when monitoring was skipped.
        print("\n[STEP 7] MARK INPUTS AS PROCESSED")

        if inference_ids:
            mark_inferences_processed(inference_ids)

        report["processed_input_count"] = len(
            inference_ids
        )

        print(
            "Processed API inputs:",
            len(inference_ids),
        )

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
            json.dumps(
                report,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 55)
        print("PIPELINE FINAL RESULT")
        print("=" * 55)

        print(
            json.dumps(
                report,
                indent=2,
            )
        )

        print("\nPipeline report:", PIPELINE_REPORT)

    if report["pipeline_status"] == "ERROR":
        sys.exit(1)


if __name__ == "__main__":
    main()
