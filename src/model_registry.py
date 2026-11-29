
import argparse
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from mlflow_config import configure_mlflow


MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"

TRUSTED_TYPES = [
    "numpy.dtype"
]


def promote_model(root: Path, model_path: Path, source: str):
    """
    Log model ke MLflow, register model version,
    dan mengatur alias champion.
    """

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {model_path}"
        )

    # Gunakan konfigurasi MLflow bersama.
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

        # Simpan informasi versi model.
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

        promotion_status = "REGISTERED_NOT_PROMOTED"

        # Baseline menjadi champion awal jika belum ada.
        if source == "baseline":

            try:
                champion = client.get_model_version_by_alias(
                    MODEL_NAME,
                    CHAMPION_ALIAS
                )

                print(
                    "\nChampion sudah tersedia:",
                    champion.version
                )

                promotion_status = "REGISTERED_NOT_PROMOTED"

            except MlflowException:

                client.set_registered_model_alias(
                    MODEL_NAME,
                    CHAMPION_ALIAS,
                    version
                )

                promotion_status = "INITIAL_CHAMPION"

                print("\nBaseline ditetapkan sebagai initial champion.")

        # Retraining hanya dipromosikan setelah Quality Gate APPROVED.
        elif source == "retraining":

            client.set_registered_model_alias(
                MODEL_NAME,
                CHAMPION_ALIAS,
                version
            )

            promotion_status = "PROMOTED"

            print("\nRetraining model berhasil dipromosikan.")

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
