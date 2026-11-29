
import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from mlflow_config import configure_mlflow


MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"


def promote_model(root: Path, model_path: Path, source: str):
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    configure_mlflow(root)

    client = MlflowClient()

    model = joblib.load(model_path)

    mlflow.set_experiment(
        "jakarta-flood-model-registry"
    )

    with mlflow.start_run(
        run_name=f"promotion_{source}"
    ) as run:

        mlflow.set_tags({
            "model_name": MODEL_NAME,
            "model_source": source,
            "promotion_status": "APPROVED",
        })

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
        )

        registered = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
            await_registration_for=60,
        )

        version = str(registered.version)

        client.set_model_version_tag(
            MODEL_NAME,
            version,
            "promotion_status",
            "APPROVED",
        )

        client.set_model_version_tag(
            MODEL_NAME,
            version,
            "source",
            source,
        )

        # Promote the approved version.
        client.set_registered_model_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
            version,
        )

        print("\nMODEL PROMOTION SUCCESSFUL")
        print("Model:", MODEL_NAME)
        print("Version:", version)
        print("Alias:", CHAMPION_ALIAS)
        print("Source:", source)
        print("Run ID:", run.info.run_id)

        return version


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        required=True,
    )

    parser.add_argument(
        "--source",
        required=True,
        choices=["baseline", "retraining"],
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent

    model_path = Path(args.model_path)

    if not model_path.is_absolute():
        model_path = root / model_path

    promote_model(
        root=root,
        model_path=model_path,
        source=args.source,
    )


if __name__ == "__main__":
    main()
