
from pathlib import Path
import argparse
import json

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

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

PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_leaf": 4,
    "class_weight": "balanced",
    "random_state": 42,
}

SKOPS_TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "numpy.dtype",
]


def create_model():
    """Create Random Forest model with median imputation."""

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
    """Calculate classification evaluation metrics."""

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
        "f1": float(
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
    """
    Original Random Forest baseline experiment.
    Uses the existing processed train and test datasets.
    """

    configure_mlflow(root)

    train_path = (
        root / "data" / "processed" / "train.csv"
    )
    test_path = (
        root / "data" / "processed" / "test.csv"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {test_path}"
        )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]

    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    print("Training Random Forest baseline...")

    mlflow.set_experiment(
        "jakarta-flood-prediction"
    )

    with mlflow.start_run(
        run_name="rf_baseline_balanced"
    ):
        model = create_model()

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)

        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        print("\nBaseline metrics on test set:")

        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")

    print("\nBaseline experiment completed successfully.")


def run_retraining(root: Path):
    """
    Retrain Random Forest using simulated current data.
    Baseline model and results remain untouched.
    """

    configure_mlflow(root)

    from preprocess import preprocess_dataframe

    current_path = (
        root
        / "data"
        / "monitoring"
        / "current_simulated.csv"
    )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Simulated current data not found: {current_path}"
        )

    output_dir = (
        root / "reports" / "retraining"
    )

    model_dir = (
        root / "models" / "retraining"
    )

    data_dir = (
        root / "data" / "retraining"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading simulated current dataset...")

    raw_df = pd.read_csv(current_path)

    print(
        f"Current dataset rows: {len(raw_df)}"
    )

    # Reuse the project's original preprocessing.
    processed_df = preprocess_dataframe(raw_df)

    if TARGET_COL not in processed_df.columns:
        raise ValueError(
            f"Target column '{TARGET_COL}' is missing."
        )

    processed_df = processed_df.dropna(
        subset=[TARGET_COL]
    )

    X = processed_df.drop(
        columns=[TARGET_COL]
    )

    y = processed_df[TARGET_COL]

    if y.nunique() < 2:
        raise ValueError(
            "Retraining requires at least two target classes."
        )

    # Split the current simulated dataset.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Save retraining datasets separately.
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

    print(
        f"Retraining rows: {len(X_train)}"
    )

    print(
        f"Evaluation rows: {len(X_test)}"
    )

    print("\nStarting Random Forest retraining...")

    mlflow.set_experiment(
        "jakarta-flood-retraining"
    )

    with mlflow.start_run(
        run_name="rf_retraining_simulated"
    ):
        model = create_model()

        model.fit(X_train, y_train)

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        mlflow.log_params(PARAMS)
        mlflow.log_metrics(metrics)

        mlflow.set_tag(
            "training_type",
            "retraining",
        )

        mlflow.set_tag(
            "dataset",
            "current_simulated.csv",
        )

        mlflow.sklearn.log_model(
            model,
            name="retrained_model",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

        # Save retrained model separately.
        model_path = (
            model_dir
            / "best_flood_model_retrained.joblib"
        )

        joblib.dump(
            model,
            model_path,
        )

        # Save results for the retraining quality gate.
        results = {
            "training_type": "retraining",
            "dataset": "current_simulated.csv",
            "best_model": "random_forest",
            "models": {
                "random_forest": {
                    "accuracy": metrics["accuracy"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1"],
                    "roc_auc": metrics["roc_auc"],
                }
            },
            "model_path": str(model_path),
            "metrics": metrics,
        }

        results_path = (
            output_dir
            / "retraining_results.json"
        )

        results_path.write_text(
            json.dumps(
                results,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\nRetraining metrics:")

        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")

        print("\nRetrained model saved:")
        print(model_path)

        print("\nRetraining results saved:")
        print(results_path)

    print("\nRetraining completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Jakarta Flood Random Forest Training"
    )

    parser.add_argument(
        "--mode",
        choices=["baseline", "retraining"],
        default="baseline",
        help="Choose baseline training or retraining.",
    )

    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent

    if args.mode == "baseline":
        print("MODE: BASELINE TRAINING")
        run_baseline(root)

    elif args.mode == "retraining":
        print("MODE: RETRAINING")
        run_retraining(root)


if __name__ == "__main__":
    main()
