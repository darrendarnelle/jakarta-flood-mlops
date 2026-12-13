
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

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
MODEL_NAME = "JakartaFloodModel"
CHAMPION_ALIAS = "champion"
RANDOM_STATE = 42

PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 4,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}


def sha256_file(path: Path) -> str:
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
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),
    }


def run_baseline(root: Path):
    configure_mlflow(root)

    train_path = root / "data" / "processed" / "train.csv"
    test_path = root / "data" / "processed" / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed train.csv or test.csv is missing. "
            "Run src/preprocess.py first."
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL].astype(int)

    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL].astype(int)

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0,
    )

    model = create_model()

    mlflow.set_experiment("jakarta-flood-prediction")

    with mlflow.start_run(run_name="rf_baseline"):
        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)
        mlflow.set_tag("training_type", "baseline")

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

    print("BASELINE METRICS")
    print(json.dumps(metrics, indent=2))


def run_retraining(root: Path):
    configure_mlflow(root)

    from preprocess import preprocess_dataframe

    current_path = (
        root / "data" / "monitoring" / "current_simulated.csv"
    )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Simulated dataset not found: {current_path}"
        )

    output_dir = root / "reports" / "retraining"
    model_dir = root / "models" / "retraining"
    data_dir = root / "data" / "retraining"

    for directory in (output_dir, model_dir, data_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Get the current champion before training.
    client = MlflowClient()

    champion_version = client.get_model_version_by_alias(
        MODEL_NAME,
        CHAMPION_ALIAS,
    )

    champion_version = str(champion_version.version)

    champion_model = mlflow.sklearn.load_model(
        f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}"
    )

    # 2. Load and preprocess simulated current data.
    raw_df = pd.read_csv(current_path)
    processed_df = preprocess_dataframe(raw_df)

    if TARGET_COL not in processed_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' is missing."
        )

    processed_df = processed_df.dropna(
        subset=[TARGET_COL]
    )

    processed_df[TARGET_COL] = pd.to_numeric(
        processed_df[TARGET_COL],
        errors="coerce",
    )

    processed_df = processed_df.dropna(
        subset=[TARGET_COL]
    )

    processed_df[TARGET_COL] = (
        processed_df[TARGET_COL].astype(int)
    )

    if not set(processed_df[TARGET_COL].unique()).issubset({0, 1}):
        raise ValueError(
            "Target flood must contain only 0 and 1."
        )

    if processed_df[TARGET_COL].nunique() != 2:
        raise ValueError(
            "Retraining requires both flood classes: 0 and 1."
        )

    X = processed_df.drop(columns=[TARGET_COL])
    y = processed_df[TARGET_COL]

    # 3. Align features with the champion's original input schema.
    expected_features = getattr(
        champion_model,
        "feature_names_in_",
        None,
    )

    if expected_features is None:
        raise ValueError(
            "Champion model does not expose feature_names_in_. "
            "Cannot safely align retraining features."
        )

    X = X.reindex(
        columns=list(expected_features),
        fill_value=0,
    )

    # All model input columns must be numeric.
    for column in X.columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    # 4. One shared holdout split for both models.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    if y_test.nunique() != 2:
        raise ValueError(
            "Evaluation test set must contain both target classes."
        )

    # Save the exact evaluation split for traceability.
    train_df = X_train.copy()
    train_df[TARGET_COL] = y_train

    test_df = X_test.copy()
    test_df[TARGET_COL] = y_test

    train_df.to_csv(
        data_dir / "train.csv",
        index=False,
    )

    test_df.to_csv(
        data_dir / "test.csv",
        index=False,
    )

    # 5. Train candidate only on training rows.
    candidate_model = create_model()
    candidate_model.fit(X_train, y_train)

    # 6. Evaluate candidate and champion on the SAME test rows.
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

    # 7. Save candidate artifact.
    model_path = (
        model_dir / "best_flood_model_retrained.joblib"
    )

    joblib.dump(candidate_model, model_path)

    model_hash = sha256_file(model_path)

    # 8. Save evaluation results for the Quality Gate.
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
        "model_path": str(
            model_path.relative_to(root)
        ),
        "models": {
            "random_forest": candidate_metrics,
        },
        "champion_metrics": champion_metrics,
    }

    results_path = (
        output_dir / "retraining_results.json"
    )

    results_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # 9. Log experiment to MLflow.
    mlflow.set_experiment("jakarta-flood-retraining")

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
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(data_dir / "test.csv"))

    print("\nCANDIDATE METRICS")
    print(json.dumps(candidate_metrics, indent=2))

    print("\nCHAMPION METRICS ON THE SAME TEST SET")
    print(json.dumps(champion_metrics, indent=2))

    print("\nChampion version:", champion_version)
    print("Model SHA-256:", model_hash)
    print("Saved model:", model_path)
    print("Saved results:", results_path)


def main():
    parser = argparse.ArgumentParser(
        description="Jakarta Flood Model Training"
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "retraining"],
        default="baseline",
    )

    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent

    if args.mode == "baseline":
        run_baseline(root)
    else:
        run_retraining(root)


if __name__ == "__main__":
    main()
