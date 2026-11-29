
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable

MONITORING_SCRIPT = ROOT_DIR / "src" / "monitoring.py"
RETRAINING_SCRIPT = ROOT_DIR / "src" / "train2.py"
QUALITY_GATE_SCRIPT = (
    ROOT_DIR / "src" / "retraining_quality_gate.py"
)

MONITORING_REPORT = (
    ROOT_DIR
    / "reports"
    / "monitoring"
    / "drift_report.json"
)

PIPELINE_REPORT = (
    ROOT_DIR
    / "reports"
    / "pipeline"
    / "pipeline_report.json"
)


def run_script(script_path: Path, args=None):
    """Run a Python script and stop if it fails."""

    if not script_path.exists():
        raise FileNotFoundError(
            f"Script not found: {script_path}"
        )

    command = [PYTHON, str(script_path)]

    if args:
        command.extend(args)

    print("\nExecuting:", script_path.name)

    subprocess.run(
        command,
        cwd=ROOT_DIR,
        check=True,
    )


def load_monitoring_result():
    """Read the latest monitoring decision."""

    if not MONITORING_REPORT.exists():
        raise FileNotFoundError(
            "Monitoring report was not generated."
        )

    with MONITORING_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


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
        "action": None,
    }

    try:
        # STEP 1: Monitoring
        print("\n[STEP 1] DATA DRIFT MONITORING")

        run_script(MONITORING_SCRIPT)

        monitoring_result = load_monitoring_result()

        drift_detected = monitoring_result.get(
            "retraining_required",
            False,
        )

        report["monitoring_status"] = monitoring_result.get(
            "status"
        )

        # STEP 2: IF-ELSE decision
        print("\n[STEP 2] DRIFT DECISION")

        if not drift_detected:
            print("No drift detected.")
            print("Existing baseline model remains in use.")

            report["pipeline_status"] = "COMPLETED"
            report["action"] = "KEEP_BASELINE_MODEL"

        else:
            print("Drift detected!")
            print("Retraining is required.")

            # STEP 3: Retraining
            print("\n[STEP 3] MODEL RETRAINING")

            run_script(
                RETRAINING_SCRIPT,
                ["--mode", "retraining"],
            )

            report["retraining_executed"] = True

            # STEP 4: Retraining Quality Gate
            print("\n[STEP 4] RETRAINING QUALITY GATE")

            try:
                run_script(QUALITY_GATE_SCRIPT)

                quality_path = (
                    ROOT_DIR
                    / "reports"
                    / "retraining"
                    / "quality_gate_report.json"
                )

                with quality_path.open(
                    "r",
                    encoding="utf-8",
                ) as file:
                    quality_result = json.load(file)

                report["quality_gate_status"] = (
                    quality_result.get("status")
                )

                report["model_promotion_allowed"] = (
                    quality_result.get(
                        "promotion_allowed",
                        False,
                    )
                )

                if report["model_promotion_allowed"]:
                    report["action"] = (
                        "RETRAINED_MODEL_APPROVED"
                    )
                else:
                    report["action"] = (
                        "KEEP_BASELINE_MODEL"
                    )

            except subprocess.CalledProcessError:
                # A rejected model is an expected decision,
                # not a monitoring or training crash.
                quality_path = (
                    ROOT_DIR
                    / "reports"
                    / "retraining"
                    / "quality_gate_report.json"
                )

                if quality_path.exists():
                    with quality_path.open(
                        "r",
                        encoding="utf-8",
                    ) as file:
                        quality_result = json.load(file)

                    report["quality_gate_status"] = (
                        quality_result.get("status")
                    )

                report["model_promotion_allowed"] = False
                report["action"] = "KEEP_BASELINE_MODEL"

            report["pipeline_status"] = "COMPLETED"

    except (
        FileNotFoundError,
        ValueError,
        json.JSONDecodeError,
        subprocess.CalledProcessError,
    ) as error:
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
