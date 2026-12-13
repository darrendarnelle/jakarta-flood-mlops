
import os
from pathlib import Path

import mlflow


def configure_mlflow(root: Path):
    """
    Configure MLflow Tracking and Model Registry.
    Uses SQLite locally unless a remote tracking URI
    is provided through environment variables.
    """

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        db_path = root / "mlflow.db"
        tracking_uri = f"sqlite:///{db_path.as_posix()}"

    registry_uri = os.getenv(
        "MLFLOW_REGISTRY_URI",
        tracking_uri,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)

    print("MLflow Tracking URI:", tracking_uri)
    print("MLflow Registry URI:", registry_uri)

    return tracking_uri
