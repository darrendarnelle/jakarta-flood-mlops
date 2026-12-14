# Jakarta Flood MLOps

Flood prediction for Jakarta with a full MLOps loop: DVC data versioning, MLflow tracking and registry, a quality gate, drift monitoring with automatic retraining, and a FastAPI service shipped as a Docker image.

## CI/CD (GitHub Actions)

Full details: [docs/CICD.md](docs/CICD.md)

`.github/workflows/ci.yml`

| Job | Trigger | What it does |
|---|---|---|
| `ml-pipeline` | push / PR to `main`, manual | `dvc pull`, tests, preprocess, train, quality gate (F1 >= 0.30, recall >= 0.70), register model, drift monitoring + retraining, export champion |
| `build-and-publish` | every run | build Docker image, smoke test `/health` and `/predict`; push to `ghcr.io/<owner>/<repo>` (`latest` + commit SHA) unless it is a PR |
| `deploy` | push to `main` | trigger a deploy hook and verify `/health` on the live API (skipped until `DEPLOY_HOOK_URL` is set) |

`.github/workflows/monitoring-retraining.yml` runs weekly and on demand: pull data, rebuild the baseline champion, simulate drift, retrain and promote only if the quality gate approves.

Secrets and variables: `GDRIVE_CREDENTIALS_DATA` (required), `DEPLOY_HOOK_URL` and `DEPLOY_HEALTH_URL` (optional, for deployment).

## Run locally

```bash
pip install -r requirements.txt
dvc pull
python src/preprocess.py
python src/train.py
python src/quality_gate.py
python src/model_registry.py --model-path models/best_flood_model.joblib --source baseline
python src/pipeline.py
python src/export_champion.py      # writes models/deployment/champion_model.joblib

pytest -v
uvicorn src.api:app --port 8000
```

## Run the published image

```bash
docker pull ghcr.io/darrendarnelle/jakarta-flood-mlops:latest

docker run -d --name jakarta-flood-api -p 8000:8000 ghcr.io/darrendarnelle/jakarta-flood-mlops:latest
```

API: http://localhost:8000
Swagger UI: http://localhost:8000/docs
Health check: http://localhost:8000/health

## Deployment

Set the `DEPLOY_HOOK_URL` secret (and optionally the `DEPLOY_HEALTH_URL` variable) and every push to `main` redeploys the latest image and checks it is healthy. See [docs/CICD.md](docs/CICD.md#configuration).
