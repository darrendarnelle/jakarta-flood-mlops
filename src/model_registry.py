import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from mlflow_config import configure_mlflow


LOCAL_MODEL_NAME = "JakartaFloodModel"
UC_MODEL_NAME = "workspace.default.JakartaFloodModel"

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


def get_model_name(registry_uri: str) -> str:
    if registry_uri.startswith("databricks-uc"):
        return os.getenv(
            "MLFLOW_MODEL_NAME",
            UC_MODEL_NAME,
        )

    return os.getenv(
        "MLFLOW_MODEL_NAME",
        LOCAL_MODEL_NAME,
    )


def get_experiment_name(tracking_uri: str) -> str:
    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME"
    )

    if experiment_name:
        return experiment_name

    if tracking_uri == "databricks":
        return (
            "/Users/wyyyaufar@gmail.com/"
            "mlflow-experiments/"
            "jakarta-flood-model-registry"
        )

    return "jakarta-flood-model-registry"


def get_champion(client, model_name: str):
    try:
        return client.get_model_version_by_alias(
            model_name,
            CHAMPION_ALIAS,
        )

    except MlflowException as error:
        error_code = str(
            getattr(error, "error_code", "")
        )

        message = str(error).lower()

        if (
            "RESOURCE_DOES_NOT_EXIST" in error_code
            or "not found" in message
            or "does not exist" in message
        ):
            return None

        raise


def validate_quality_gate(
    root: Path,
    model_path: Path,
    source: str,
    client,
    model_name: str,
):
    if source == "baseline":

        report_path = (
            root
            / "reports"
            / "quality_gate_report.json"
        )

        if not report_path.is_file():
            raise RuntimeError(
                "Baseline Quality Gate report is missing."
            )

        report = json.loads(
            report_path.read_text(
                encoding="utf-8"
            )
        )

        if report.get("status") != "APPROVED":
            raise RuntimeError(
                "Baseline Quality Gate has not approved this model."
            )

        if get_champion(client, model_name) is not None:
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
            report_path.read_text(
                encoding="utf-8"
            )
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
                "Model artifact hash does not match "
                "the approved report."
            )

        evaluated_champion = report.get(
            "champion_version_at_evaluation"
        )

        current_champion = get_champion(
            client,
            model_name,
        )

        if current_champion is None:
            raise RuntimeError(
                "Champion model is missing. "
                "Cannot promote retraining."
            )

        if str(current_champion.version) != str(
            evaluated_champion
        ):
            raise RuntimeError(
                "Champion version changed after evaluation. "
                "Run retraining and Quality Gate again."
            )

        return

    raise ValueError(
        f"Unsupported model source: {source}"
    )


def create_model_signature(
    root: Path,
    model,
):
    train_path = (
        root
        / "data"
        / "processed"
        / "train.csv"
    )

    if not train_path.is_file():
        raise FileNotFoundError(
            "Processed train.csv is required "
            "to generate the model signature. "
            "Run DVC pull and preprocessing first."
        )

    train_df = pd.read_csv(train_path)

    X_train = train_df.drop(
        columns=["flood", "date"],
        errors="ignore",
    )

    expected_features = getattr(
        model,
        "feature_names_in_",
        None,
    )

    if expected_features is not None:
        expected_features = list(expected_features)

        missing_features = [
            col
            for col in expected_features
            if col not in X_train.columns
        ]

        if missing_features:
            raise RuntimeError(
                "Training data is missing model features: "
                f"{missing_features}"
            )

        X_train = X_train.reindex(
            columns=expected_features
        )

    expected_count = getattr(
        model,
        "n_features_in_",
        None,
    )

    if (
        expected_count is not None
        and X_train.shape[1] != expected_count
    ):
        raise RuntimeError(
            f"Model expects {expected_count} features, "
            f"but training data contains {X_train.shape[1]}."
        )

    input_example = X_train.head(5)

    if input_example.empty:
        raise RuntimeError(
            "Cannot generate signature from empty training data."
        )

    predictions = model.predict(input_example)

    signature = infer_signature(
        input_example,
        predictions,
    )

    return input_example, signature


def promote_model(
    root: Path,
    model_path: Path,
    source: str,
):

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    tracking_uri = configure_mlflow(root)

    registry_uri = mlflow.get_registry_uri()

    model_name = get_model_name(registry_uri)

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=registry_uri,
    )

    print("Model name:", model_name)
    print("Tracking URI:", tracking_uri)
    print("Registry URI:", registry_uri)

    # Validate Quality Gate before registration.
    validate_quality_gate(
        root,
        model_path,
        source,
        client,
        model_name,
    )

    model = joblib.load(model_path)

    input_example, signature = create_model_signature(
        root,
        model,
    )

    experiment_name = get_experiment_name(
        tracking_uri
    )

    mlflow.set_experiment(
        experiment_name
    )

    model_hash = sha256_file(model_path)

    with mlflow.start_run(
        run_name=f"register_{source}_model"
    ) as run:

        mlflow.set_tags({
            "model_source": source,
            "model_registry": model_name,
            "model_file": model_path.name,
            "model_sha256": model_hash,
        })

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=input_example,
            skops_trusted_types=TRUSTED_TYPES,
        )

        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name=model_name,
            await_registration_for=120,
        )

        version = str(
            registered_model.version
        )

        client.set_model_version_tag(
            name=model_name,
            version=version,
            key="source",
            value=source,
        )

        client.set_model_version_tag(
            name=model_name,
            version=version,
            key="run_id",
            value=run.info.run_id,
        )

        promotion_status = (
            "REGISTERED_NOT_PROMOTED"
        )

        if source == "baseline":

            if get_champion(
                client,
                model_name,
            ) is None:

                client.set_registered_model_alias(
                    model_name,
                    CHAMPION_ALIAS,
                    version,
                )

                promotion_status = (
                    "INITIAL_CHAMPION"
                )

        elif source == "retraining":

            # Recheck Quality Gate before promotion.
            validate_quality_gate(
                root,
                model_path,
                source,
                client,
                model_name,
            )

            client.set_registered_model_alias(
                model_name,
                CHAMPION_ALIAS,
                version,
            )

            promotion_status = "PROMOTED"

        result = {
            "model_name": model_name,
            "model_version": version,
            "source": source,
            "promotion_status": promotion_status,
            "champion_alias": CHAMPION_ALIAS,
            "model_uri": model_info.model_uri,
            "run_id": run.info.run_id,
            "tracking_uri": tracking_uri,
            "registry_uri": registry_uri,
        }

        print(
            "\n========== MODEL REGISTRY RESULT =========="
        )

        print(
            json.dumps(
                result,
                indent=2,
            )
        )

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
        choices=[
            "baseline",
            "retraining",
        ],
    )

    args = parser.parse_args()

    root = (
        Path(__file__)
        .resolve()
        .parent
        .parent
    )

    model_path = root / args.model_path

    promote_model(
        root=root,
        model_path=model_path,
        source=args.source,
    )


if __name__ == "__main__":
    main()
