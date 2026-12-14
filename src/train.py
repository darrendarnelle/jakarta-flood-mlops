import os
import json
import joblib
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from mlflow_config import configure_mlflow
from mlflow.models import infer_signature

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGET_COL = "flood"


def evaluate_model(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]

    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_prob = 1.0 / (1.0 + np.exp(-scores))

    else:
        y_prob = y_pred.astype(float)

    metrics = {
        "accuracy": float(
            accuracy_score(y_test, y_pred)
        ),
        "precision": float(
            precision_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),
        "f1_score": float(
            f1_score(
                y_test,
                y_pred,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_test, y_prob)
        ),
    }

    cm = confusion_matrix(
        y_test,
        y_pred,
    ).tolist()

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0,
    )

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
    }


def main() -> None:

    root = Path(__file__).resolve().parent.parent

    processed_dir = root / "data" / "processed"

    train_path = processed_dir / "train.csv"
    test_path = processed_dir / "test.csv"

    manifest_path = (
        processed_dir / "dataset_manifest.json"
    )

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Processed datasets not found. "
            "Run preprocess.py first."
        )

    dataset_manifest = (
        json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )
        if manifest_path.exists()
        else {}
    )

    raw_dataset_sha256 = dataset_manifest.get(
        "raw_sha256",
        "unknown",
    )

    train_dataset_sha256 = dataset_manifest.get(
        "train_sha256",
        "unknown",
    )

    test_dataset_sha256 = dataset_manifest.get(
        "test_sha256",
        "unknown",
    )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    drop_cols = [
        col
        for col in [TARGET_COL, "date"]
        if col in train_df.columns
    ]

    X_train = train_df.drop(
        columns=drop_cols
    )

    y_train = train_df[TARGET_COL].astype(int)

    X_test = test_df.drop(
        columns=[
            col
            for col in [TARGET_COL, "date"]
            if col in test_df.columns
        ]
    )

    y_test = test_df[TARGET_COL].astype(int)

    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0,
    )

    numeric_cols = X_train.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    scaled_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        ),
                    ),
                    (
                        "scaler",
                        StandardScaler(),
                    ),
                ]),
                numeric_cols,
            )
        ],
        remainder="passthrough",
    )

    tree_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(
                    strategy="median"
                ),
                numeric_cols,
            ),
        ],
        remainder="passthrough",
    )

    models = {
        "logistic_regression": Pipeline([
            ("prep", scaled_prep),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]),

        "random_forest": Pipeline([
            ("prep", tree_prep),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]),

        "hist_gradient_boosting": Pipeline([
            ("prep", tree_prep),
            (
                "clf",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_iter=200,
                    random_state=42,
                ),
            ),
        ]),
    }

    tracking_uri = configure_mlflow(root)

    experiment_name = os.getenv(
        "MLFLOW_EXPERIMENT_NAME"
    )

    if not experiment_name:
        if tracking_uri == "databricks":
            experiment_name = (
                "/Users/wyyyaufar@gmail.com/"
                "mlflow-experiments/"
                "jakarta-flood-prediction"
            )
        else:
            experiment_name = (
                "jakarta-flood-prediction"
            )

    mlflow.set_experiment(experiment_name)

    results_summary = {}

    best_model_name = None
    best_model_pipeline = None
    best_f1 = -1.0

    artifacts_dir = (
        root / "reports" / "training_artifacts"
    )

    artifacts_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for model_name, pipeline in models.items():

        with mlflow.start_run(
            run_name=model_name
        ):

            pipeline.fit(
                X_train,
                y_train,
            )

            eval_result = evaluate_model(
                pipeline,
                X_test,
                y_test,
            )

            metrics = eval_result["metrics"]

            mlflow.log_params({
                "model_name": model_name,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "feature_count": X_train.shape[1],
                "raw_dataset_sha256": raw_dataset_sha256,
                "train_dataset_sha256": train_dataset_sha256,
                "test_dataset_sha256": test_dataset_sha256,
            })

            mlflow.log_metrics(metrics)

            eval_file = (
                artifacts_dir
                / f"{model_name}_evaluation.json"
            )

            eval_file.write_text(
                json.dumps(
                    eval_result,
                    indent=2,
                ),
                encoding="utf-8",
            )

            mlflow.log_artifact(
                str(eval_file)
            )

            # Generate MLflow Model Signature
            input_example = X_train.head(5)

            predictions = pipeline.predict(
                input_example
            )

            signature = infer_signature(
                input_example,
                predictions,
            )

            # Log model with signature and input example
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=input_example,
                skops_trusted_types=[
                    "numpy.dtype",
                    "sklearn.tree._tree.Tree",
                    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
                ],
            )

            results_summary[model_name] = metrics

            if metrics["f1_score"] > best_f1:

                best_f1 = metrics["f1_score"]

                best_model_name = model_name

                best_model_pipeline = pipeline

            print(f"\n=== {model_name} ===")

            for metric_name, value in metrics.items():
                print(
                    f"  {metric_name}: {value:.4f}"
                )

            print(
                "  confusion_matrix [[TN, FP], [FN, TP]]: "
                f"{eval_result['confusion_matrix']}"
            )

    models_dir = root / "models"

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = (
        models_dir / "best_flood_model.joblib"
    )

    if best_model_pipeline is not None:

        joblib.dump(
            best_model_pipeline,
            best_model_path,
        )

    summary_payload = {
        "best_model": best_model_name,
        "best_f1_score": best_f1,
        "saved_model_path": str(
            best_model_path.relative_to(root)
        ),
        "dataset": dataset_manifest,
        "models": results_summary,
    }

    summary_path = root / "training_results.json"

    summary_path.write_text(
        json.dumps(
            summary_payload,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"\nBest model: {best_model_name} "
        f"(F1={best_f1:.4f})"
    )

    print(
        f"Raw dataset SHA-256: {raw_dataset_sha256}"
    )

    print(
        f"Saved model to: {best_model_path}"
    )

    print(
        f"Saved summary to: {summary_path}"
    )


if __name__ == "__main__":
    main()
