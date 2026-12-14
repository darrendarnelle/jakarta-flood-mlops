
import argparse
import hashlib
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from mlflow_config import configure_mlflow

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


TARGET_COL = "flood"
LOCAL_MODEL_NAME = "JakartaFloodModel"
UC_MODEL_NAME = "workspace.default.JakartaFloodModel"
CHAMPION_ALIAS = "champion"
RANDOM_STATE = 42

PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 4,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}


def get_model_name():
    if mlflow.get_registry_uri().startswith("databricks-uc"):
        return os.getenv("MLFLOW_MODEL_NAME", UC_MODEL_NAME)

    return os.getenv("MLFLOW_MODEL_NAME", LOCAL_MODEL_NAME)


def get_experiment_name():
    configured = os.getenv("MLFLOW_EXPERIMENT_NAME")

    if configured:
        return configured

    if mlflow.get_tracking_uri() == "databricks":
        return (
            "/Users/wyyyaufar@gmail.com/"
            "mlflow-experiments/"
            "jakarta-flood-retraining"
        )

    return "jakarta-flood-retraining"


def sha256_file(path: Path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            digest.update(chunk)

    return digest.hexdigest()


def create_model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "classifier",
            RandomForestClassifier(
                **PARAMS,
                n_jobs=-1,
            ),
        ),
    ])


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(
            precision_score(y_test, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }


def run_retraining(root: Path):
    tracking_uri = configure_mlflow(root)
    registry_uri = mlflow.get_registry_uri()
    model_name = get_model_name()

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=registry_uri,
    )

    print("Tracking URI:", tracking_uri)
    print("Registry URI:", registry_uri)
    print("Model name:", model_name)

    from preprocess import preprocess_dataframe

    current_path = (
        root / "data" / "monitoring" / "current_simulated.csv"
    )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Monitoring data missing: {current_path}"
        )

    output_dir = root / "reports" / "retraining"
    model_dir = root / "models" / "retraining"
    data_dir = root / "data" / "retraining"

    for directory in (output_dir, model_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Get champion from Unity Catalog or local registry.
    champion_version = client.get_model_version_by_alias(
        model_name,
        CHAMPION_ALIAS,
    )

    champion_version = str(champion_version.version)

    champion_model = mlflow.sklearn.load_model(
        f"models:/{model_name}@{CHAMPION_ALIAS}"
    )

    # 2. Preprocess monitoring data.
    raw_df = pd.read_csv(current_path)
    processed_df = preprocess_dataframe(raw_df)

    if TARGET_COL not in processed_df.columns:
        raise ValueError("Flood target column is missing.")

    processed_df = processed_df.dropna(subset=[TARGET_COL])
    processed_df[TARGET_COL] = pd.to_numeric(
        processed_df[TARGET_COL],
        errors="coerce",
    )
    processed_df = processed_df.dropna(subset=[TARGET_COL])
    processed_df[TARGET_COL] = processed_df[TARGET_COL].astype(int)

    if not set(processed_df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError("Flood target must contain only 0 and 1.")

    if processed_df[TARGET_COL].nunique() != 2:
        raise ValueError("Both flood classes are required for retraining.")

    X = processed_df.drop(columns=[TARGET_COL])
    y = processed_df[TARGET_COL]

    # 3. Align with champion feature schema.
    expected_features = getattr(
        champion_model,
        "feature_names_in_",
        None,
    )

    if expected_features is None:
        raise ValueError("Champion feature schema is unavailable.")

    X = X.reindex(
        columns=list(expected_features),
        fill_value=0,
    )

    for column in X.columns:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    # 4. Shared evaluation split.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train

    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test

    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)

    # 5. Train candidate.
    candidate_model = create_model()
    candidate_model.fit(X_train, y_train)

    candidate_metrics = evaluate_model(
        candidate_model,
        X_test,
        y_test,
    )

    champion_metrics = evaluate_model(
        champion_model,
        X_test,
        y_test,
    )

    # 6. Save candidate artifact.
    model_path = (
        model_dir / "best_flood_model_retrained.joblib"
    )

    joblib.dump(candidate_model, model_path)
    model_hash = sha256_file(model_path)

    results = {
        "training_type": "retraining",
        "dataset": "current_simulated.csv",
        "best_model": "random_forest",
        "champion_version": champion_version,
        "evaluation": {
            "random_state": RANDOM_STATE,
            "test_size": 0.20,
            "test_rows": int(len(X_test)),
            "train_rows": int(len(X_train)),
            "same_test_set": True,
        },
        "model_sha256": model_hash,
        "model_path": str(model_path.relative_to(root)),
        "models": {
            "random_forest": candidate_metrics,
        },
        "champion_metrics": champion_metrics,
    }

    results_path = output_dir / "retraining_results.json"

    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # 7. Log retraining to MLflow.
    mlflow.set_experiment(get_experiment_name())

    input_example = X_train.head(5)
    signature = infer_signature(
        input_example,
        candidate_model.predict(input_example),
    )

    with mlflow.start_run(
        run_name="rf_retraining_simulated"
    ):
        mlflow.log_params(PARAMS)

        mlflow.log_metrics({
            f"candidate_{key}": value
            for key, value in candidate_metrics.items()
        })

        mlflow.log_metrics({
            f"champion_{key}": value
            for key, value in champion_metrics.items()
        })

        mlflow.set_tags({
            "training_type": "retraining",
            "dataset": "current_simulated.csv",
            "champion_version": champion_version,
            "model_sha256": model_hash,
        })

        mlflow.sklearn.log_model(
            candidate_model,
            name="retrained_model",
            signature=signature,
            input_example=input_example,
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(data_dir / "test.csv"))

    print("\nCANDIDATE METRICS")
    print(json.dumps(candidate_metrics, indent=2))

    print("\nCHAMPION METRICS")
    print(json.dumps(champion_metrics, indent=2))

    print("\nChampion version:", champion_version)
    print("Model SHA-256:", model_hash)
    print("Saved model:", model_path)


def main():
    parser = argparse.ArgumentParser(
        description="Jakarta Flood Model Retraining"
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "retraining"],
        default="baseline",
    )

    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if args.mode == "retraining":
        run_retraining(root)
    else:
        raise ValueError(
            "This script is intended for retraining mode."
        )


if __name__ == "__main__":
    main()
