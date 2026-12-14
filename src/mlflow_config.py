import os
from pathlib import Path

import mlflow


def configure_mlflow(root: Path):
    """
    Configure MLflow Tracking and Model Registry.

    Remote:
        Tracking: Databricks
        Registry: Databricks Unity Catalog

    Local:
        Tracking: SQLite
        Registry: SQLite
    """

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if not tracking_uri:
        db_path = root / "mlflow.db"
        tracking_uri = f"sqlite:///{db_path.as_posix()}"

    default_registry_uri = (
        "databricks-uc"
        if tracking_uri == "databricks"
        else tracking_uri
    )

    registry_uri = os.getenv(
        "MLFLOW_REGISTRY_URI",
        default_registry_uri,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)

    print("MLflow Tracking URI:", mlflow.get_tracking_uri())
    print("MLflow Registry URI:", mlflow.get_registry_uri())

    return tracking_uri
