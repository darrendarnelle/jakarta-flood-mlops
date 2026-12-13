
import argparse
import hashlib
import json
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
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def get_champion(client):
    try:
        return client.get_model_version_by_alias(
            MODEL_NAME,
            CHAMPION_ALIAS,
        )

    except MlflowException as error:
        error_code = str(
            getattr(error, "error_code", "")
        )

        if (
            "RESOURCE_DOES_NOT_EXIST" in error_code
            or "not found" in str(error).lower()
            or "does not exist" in str(error).lower()
        ):
            return None

        raise


def validate_quality_gate(
    root: Path,
    model_path: Path,
    source: str,
    client,
):
    if source == "baseline":
        report_path = (
            root / "reports" / "quality_gate_report.json"
        )

        if not report_path.is_file():
            raise RuntimeError(
                "Baseline Quality Gate report is missing."
            )

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        if report.get("status") != "APPROVED":
            raise RuntimeError(
                "Baseline Quality Gate has not approved this model."
            )

        if get_champion(client) is not None:
            print(
                "Champion already exists. "
                "Baseline will not replace it."
            )

        return

    if source == "retraining":
        report_path = (
            root
            / "reports"
            / "retraining"
            / "quality_gate_report.json"
        )

        if not report_path.is_file():
            raise RuntimeError(
                "Retraining Quality Gate report is missing."
            )

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        if (
            report.get("status") != "APPROVED"
            or report.get("promotion_allowed") is not True
        ):
            raise RuntimeError(
                "Retraining Quality Gate did not approve promotion."
            )

        actual_hash = sha256_file(model_path)

        if actual_hash != report.get("model_sha256"):
            raise RuntimeError(
                "Model artifact hash does not match the approved report."
            )

        evaluated_champion = report.get(
            "champion_version_at_evaluation"
        )

        current_champion = get_champion(client)

        if current_champion is None:
            raise RuntimeError(
                "Champion model is missing. Cannot promote retraining."
            )

        if str(current_champion.version) != str(
            evaluated_champion
        ):
            raise RuntimeError(
                "Champion version changed after evaluation. "
                "Run retraining and Quality Gate again."
            )

        return

    raise ValueError(f"Unsupported model source: {source}")


def promote_model(
    root: Path,
    model_path: Path,
    source: str,
):
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    db_uri = configure_mlflow(root)

    client = MlflowClient(
        tracking_uri=db_uri,
        registry_uri=db_uri,
    )

    # Validate before registering anything.
    validate_quality_gate(
        root,
        model_path,
        source,
        client,
    )

    model = joblib.load(model_path)

    mlflow.set_experiment(
        "jakarta-flood-model-registry"
    )

    with mlflow.start_run(
        run_name=f"register_{source}_model"
    ) as run:

        mlflow.set_tags({
            "model_source": source,
            "model_registry": MODEL_NAME,
            "model_file": model_path.name,
            "model_sha256": sha256_file(model_path),
        })

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=TRUSTED_TYPES,
        )

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=MODEL_NAME,
            await_registration_for=60,
        )

        version = str(registered_model.version)

        client.set_model_version_tag(
            name=MODEL_NAME,
            version=version,
            key="source",
            value=source,
        )

        client.set_model_version_tag(
            name=MODEL_NAME,
            version=version,
            key="run_id",
            value=run.info.run_id,
        )

        promotion_status = "REGISTERED_NOT_PROMOTED"

        if source == "baseline":
            # Baseline is only the initial champion.
            if get_champion(client) is None:
                client.set_registered_model_alias(
                    MODEL_NAME,
                    CHAMPION_ALIAS,
                    version,
                )

                promotion_status = "INITIAL_CHAMPION"

        elif source == "retraining":
            # Recheck champion immediately before promotion.
            validate_quality_gate(
                root,
                model_path,
                source,
                client,
            )

            client.set_registered_model_alias(
                MODEL_NAME,
                CHAMPION_ALIAS,
                version,
            )

            promotion_status = "PROMOTED"

        result = {
            "model_name": MODEL_NAME,
            "model_version": version,
            "source": source,
            "promotion_status": promotion_status,
            "champion_alias": CHAMPION_ALIAS,
            "model_uri": model_info.model_uri,
            "run_id": run.info.run_id,
        }

        print("\n========== MODEL REGISTRY RESULT ==========")
        print(json.dumps(result, indent=2))

        return result


def main():
    parser = argparse.ArgumentParser(
        description="Jakarta Flood Model Registry"
    )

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
    model_path = root / args.model_path

    promote_model(
        root=root,
        model_path=model_path,
        source=args.source,
    )


if __name__ == "__main__":
    main()
