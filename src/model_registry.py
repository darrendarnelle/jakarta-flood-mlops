
import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"

TRUSTED_TYPES = [
    "numpy.dtype"
]


def configure_mlflow(root: Path):
    """Menggunakan database MLflow yang sama untuk tracking dan registry."""

    db_path = (root / "mlflow.db").resolve().as_posix()
    db_uri = f"sqlite:///{db_path}"

    mlflow.set_tracking_uri(db_uri)
    mlflow.set_registry_uri(db_uri)

    print("MLflow Tracking URI:", db_uri)
    print("MLflow Registry URI:", db_uri)

    return db_uri


def promote_model(root: Path, model_path: Path, source: str):
    """Log model, register model, dan mengatur alias champion."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    db_uri = configure_mlflow(root)

    client = MlflowClient(
        tracking_uri=db_uri,
        registry_uri=db_uri
    )

    model = joblib.load(model_path)

    mlflow.set_experiment("jakarta-flood-model-registry")

    with mlflow.start_run(
        run_name=f"register_{source}_model"
    ) as run:

        mlflow.set_tags({
            "model_source": source,
            "model_registry": MODEL_NAME,
            "model_file": model_path.name
        })

        print("\nLogging model to MLflow...")

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=TRUSTED_TYPES
        )

        print("Registering model...")

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
            await_registration_for=60
        )

        version = str(registered_model.version)

        client.set_model_version_tag(
            name=MODEL_NAME,
            version=version,
            key="source",
            value=source
        )

        client.set_model_version_tag(
            name=MODEL_NAME,
            version=version,
            key="run_id",
            value=run.info.run_id
        )

        # Baseline menjadi champion awal jika alias belum ada.
        if source == "baseline":

            try:
                champion = client.get_model_version_by_alias(
                    MODEL_NAME,
                    CHAMPION_ALIAS
                )

                promotion_status = "REGISTERED_NOT_PROMOTED"

                print(
                    "\nChampion sudah tersedia:",
                    champion.version
                )

            except Exception:

                client.set_registered_model_alias(
                    MODEL_NAME,
                    CHAMPION_ALIAS,
                    version
                )

                promotion_status = "INITIAL_CHAMPION"

        # Retraining hanya dipromosikan jika pipeline
        # memanggil script ini setelah Quality Gate APPROVED.
        elif source == "retraining":

            client.set_registered_model_alias(
                MODEL_NAME,
                CHAMPION_ALIAS,
                version
            )

            promotion_status = "PROMOTED"

        result = {
            "model_name": MODEL_NAME,
            "model_version": version,
            "source": source,
            "promotion_status": promotion_status,
            "champion_alias": CHAMPION_ALIAS,
            "model_uri": model_info.model_uri,
            "run_id": run.info.run_id
        }

        print("\n========== MODEL REGISTRY RESULT ==========")

        for key, value in result.items():
            print(f"{key}: {value}")

        return result


def main():
    parser = argparse.ArgumentParser(
        description="Jakarta Flood Model Registry"
    )

    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to trained model"
    )

    parser.add_argument(
        "--source",
        required=True,
        choices=["baseline", "retraining"],
        help="Model source"
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    model_path = root / args.model_path

    promote_model(
        root=root,
        model_path=model_path,
        source=args.source
    )


if __name__ == "__main__":
    main()
