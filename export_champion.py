
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

from mlflow_config import configure_mlflow


MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"


def main():
    root = Path(__file__).resolve().parent.parent

    # Configure local MLflow
    configure_mlflow(root)

    model_uri = (
        f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}"
    )

    print(f"Loading champion model: {model_uri}")

    # Load actual champion from MLflow Registry
    model = mlflow.sklearn.load_model(model_uri)

    # Save model for Docker deployment
    output_dir = root / "models" / "deployment"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "champion_model.joblib"

    joblib.dump(model, output_path)

    print("\n=== CHAMPION MODEL EXPORTED ===")
    print("Model:", MODEL_NAME)
    print("Alias:", CHAMPION_ALIAS)
    print("Model class:", type(model))
    print("Feature count:", len(model.feature_names_in_))
    print("Output:", output_path)


if __name__ == "__main__":
    main()
