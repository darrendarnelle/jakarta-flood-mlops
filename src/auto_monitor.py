
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from src.inference_store import (
    get_unprocessed_count,
)

ROOT_DIR = Path(__file__).resolve().parent.parent

PIPELINE_SCRIPT = ROOT_DIR / "src" / "pipeline.py"

MONITORING_REPORT = (
    ROOT_DIR / "reports" / "monitoring" / "drift_report.json"
)

LOCK_PATH = (
    ROOT_DIR / "data" / "monitoring" / "auto_monitor.lock"
)

MINIMUM_CURRENT_ROWS = 100
LOCK_TIMEOUT_HOURS = 2


def acquire_pipeline_lock():
    LOCK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    for _ in range(2):
        try:
            descriptor = os.open(
                str(LOCK_PATH),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )

            with os.fdopen(descriptor, "w") as file:
                file.write(str(os.getpid()))

            return True

        except FileExistsError:
            try:
                lock_age = (
                    time.time() - LOCK_PATH.stat().st_mtime
                )

                if lock_age > LOCK_TIMEOUT_HOURS * 3600:
                    LOCK_PATH.unlink(missing_ok=True)
                    continue

            except FileNotFoundError:
                continue

            return False

    return False


def release_pipeline_lock():
    LOCK_PATH.unlink(missing_ok=True)


def run_monitoring_pipeline():
    lock_acquired = False

    try:
        pending_count = get_unprocessed_count()

        if pending_count < MINIMUM_CURRENT_ROWS:
            return

        lock_acquired = acquire_pipeline_lock()

        if not lock_acquired:
            print(
                "[AUTO MONITOR] Another pipeline is running."
            )
            return

        # Recheck after obtaining the lock.
        pending_count = get_unprocessed_count()

        if pending_count < MINIMUM_CURRENT_ROWS:
            return

        print("=" * 55)
        print("[AUTO MONITOR] AUTOMATIC PIPELINE STARTED")
        print("Pending API inputs:", pending_count)
        print("=" * 55)

        MONITORING_REPORT.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Remove old report so stale results cannot be reused.
        MONITORING_REPORT.unlink(missing_ok=True)

        result = subprocess.run(
            [
                sys.executable,
                str(PIPELINE_SCRIPT),
            ],
            cwd=ROOT_DIR,
            check=False,
        )

        if result.returncode != 0:
            print(
                "[AUTO MONITOR] Pipeline failed. "
                "Pending inputs remain available for retry."
            )
            return

        if not MONITORING_REPORT.exists():
            raise FileNotFoundError(
                "Monitoring report was not generated."
            )

        with MONITORING_REPORT.open(
            "r",
            encoding="utf-8",
        ) as file:
            monitoring_result = json.load(file)

        print(
            "[AUTO MONITOR] Monitoring status:",
            monitoring_result.get("status"),
        )

        print(
            "[AUTO MONITOR] Retraining required:",
            monitoring_result.get("retraining_required"),
        )

        # The pipeline marks the exact processed IDs only
        # after all required steps have completed successfully.
        print(
            "[AUTO MONITOR] Pipeline completed successfully."
        )

        # Reload API model after a successful pipeline.
        try:
            from src.api import reload_model

            reload_model()

            print(
                "[AUTO MONITOR] API model reload completed."
            )

        except Exception as reload_error:
            print(
                "[AUTO MONITOR] Model reload warning:",
                str(reload_error),
            )

    except Exception as error:
        print(
            "[AUTO MONITOR] ERROR:",
            str(error),
        )

    finally:
        if lock_acquired:
            release_pipeline_lock()


if __name__ == "__main__":
    run_monitoring_pipeline()
