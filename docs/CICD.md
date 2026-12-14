# CI/CD Documentation

Two workflows live in `.github/workflows/`.

## 1. `ci.yml` — CI/CD

Triggers: push to `main`, pull request to `main`, manual (`workflow_dispatch`).

```
                      ┌────────────── ml-pipeline (CI) ──────────────┐
push / PR ──▶ checkout ▶ install ▶ dvc pull ▶ validate raw data ▶ compile ▶ pytest
              ▶ preprocess ▶ train ▶ quality gate ▶ register baseline
              ▶ monitoring + retraining pipeline ▶ export champion ▶ upload artifacts
                                          │
                                          ▼
                      ┌──────── build-and-publish (CD) ────────┐
                      download champion ▶ docker build ▶ smoke test (/health, /predict)
                      ▶ [push/manual only] login GHCR ▶ push :sha + :latest
                                          │
                                          ▼  (push to main only)
                      ┌────────────── deploy ──────────────┐
                      trigger deploy hook ▶ poll /health until model_loaded
```

| Job | Runs on | Fails when |
|---|---|---|
| `ml-pipeline` | every trigger | dataset missing, a test fails, quality gate rejects the baseline, pipeline errors |
| `build-and-publish` | every trigger; pushes image only when not a PR | Docker build fails, container never becomes healthy, `/predict` errors |
| `deploy` | push to `main` | hook call fails or the deployed API never reports `model_loaded: true`. Skipped with a notice if `DEPLOY_HOOK_URL` is not set. |

### Quality gate
Baseline model must reach **F1 >= 0.30** and **recall >= 0.70** (`src/quality_gate.py`, thresholds overridable via `F1_THRESHOLD` / `RECALL_THRESHOLD`). A rejected model stops the workflow before registration, so nothing downstream (image, deploy) runs.

### Why the champion export matters
The API (`src/api.py`) loads `models/deployment/champion_model.joblib`. That file is produced from the MLflow registry (`alias: champion`) by `src/export_champion.py`, uploaded as the `champion-model` artifact, and baked into the Docker image by the `build-and-publish` job.

## 2. `monitoring-retraining.yml`

Triggers: manual, and every Monday 02:00 UTC.

1. `dvc pull` the raw dataset (it is not stored in git).
2. Rebuild the **baseline champion** in a fresh MLflow registry (the runner has no `mlflow.db`).
3. Simulate drifted data, run drift detection (KS test + Evidently).
4. If drift share >= 0.20: retrain (`train2.py`), run the retraining quality gate, and promote to `champion` **only if approved**. Otherwise the current champion stays.
5. Upload `reports/` and MLflow artifacts.

The registry in this workflow is rebuilt every run and is not persisted. To keep a long-lived registry, set `MLFLOW_TRACKING_URI` / `MLFLOW_REGISTRY_URI` to a remote server.

## Configuration

| Name | Kind | Needed for |
|---|---|---|
| `GDRIVE_CREDENTIALS_DATA` | secret | `dvc pull` from Google Drive (both workflows) |
| `GITHUB_TOKEN` | automatic | pushing to GHCR |
| `DEPLOY_HOOK_URL` | secret, optional | triggering a redeploy (Render, Railway, Coolify, Portainer, ...) |
| `DEPLOY_HEALTH_URL` | repository variable, optional | base URL of the deployed API, e.g. `https://flood-api.onrender.com`; enables the post-deploy health check |

For the deployment platform to pull the image, the GHCR package must be public (or the platform needs registry credentials).

## Tests

| File | Covers |
|---|---|
| `test_quality_gate.py` | baseline quality gate thresholds |
| `test_preprocess.py` | sentinel values, median fill, date features, one-hot encoding, no input mutation |
| `test_monitoring.py` | drift detection: no drift on same data, drift on shifted features |
| `test_retraining.py` | retraining gate + pipeline: a retrained model is promoted only if the gate approves |
| `test_api.py` | `/`, `/health`, `/predict` (valid, defaults, unknown station, bad wind direction, bad date) |
| `test_project_structure.py` | required scripts exist |

Run locally: `pytest -v`
