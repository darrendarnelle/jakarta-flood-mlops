
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from mlflow_config import configure_mlflow


LOCAL_MODEL_NAME = "JakartaFloodModel"
UC_MODEL_NAME = "workspace.default.JakartaFloodModel"
CHAMPION_ALIAS = "champion"


def main():
    root = Path(__file__).resolve().parent.parent

    tracking_uri = configure_mlflow(root)
    registry_uri = mlflow.get_registry_uri()

    if registry_uri.startswith("databricks-uc"):
        model_name = os.getenv(
            "MLFLOW_MODEL_NAME",
            UC_MODEL_NAME,
        )
    else:
        model_name = os.getenv(
            "MLFLOW_MODEL_NAME",
            LOCAL_MODEL_NAME,
        )

    model_uri = (
        f"models:/{model_name}@{CHAMPION_ALIAS}"
    )

    print("Tracking URI:", tracking_uri)
    print("Registry URI:", registry_uri)
    print("Model name:", model_name)
    print("Loading champion:", model_uri)

    model = mlflow.sklearn.load_model(model_uri)

    output_dir = root / "models" / "deployment"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "champion_model.joblib"
    )

    joblib.dump(model, output_path)

    print("\n=== CHAMPION MODEL EXPORTED ===")
    print("Model:", model_name)
    print("Alias:", CHAMPION_ALIAS)
    print("Model class:", type(model))
    print(
        "Feature count:",
        getattr(model, "n_features_in_", "Unknown"),
    )
    print("Output:", output_path)


if __name__ == "__main__":
    main()
