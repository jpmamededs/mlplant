# Deploying a generated API

```bash
mlplant build notebook.ipynb -o api --docker --ui --ci github --title "Churn API"
```

## Locally

```bash
cd api
pip install -r requirements-dev.txt
pytest -q                               # generated smoke tests
uvicorn main:app --port 8000            # or: mlplant serve api
```

The UI (with `--ui`): `cd ui && npm install && npm run dev` (proxies to the API), or
`npm run build` and the API serves it at `/`.

## Docker

```bash
docker compose up --build               # http://localhost:8000
```

The image:

- uses the same Python minor version you trained with (`python:<x.y>-slim`),
- builds the UI in a `node:22-alpine` stage (with `--ui`),
- runs as uid 10001, exposes a `HEALTHCHECK` on `/health`,
- reads `PORT` and `WORKERS` (defaults from `mlplant build --port/--workers`).

`artifacts/` is copied into the image, so build after training.

## Platforms

| Platform | Notes |
|---|---|
| Cloud Run | `gcloud run deploy --source .` — `PORT` is injected; set readiness to `/ready`. |
| Render / Railway | Docker deploy; health check path `/health`. |
| Fly.io | `fly launch` detects the Dockerfile; `[http_service] internal_port = 8000`. |
| Kubernetes / ECS | liveness `/health`, readiness `/ready`; scale with replicas, keep `WORKERS=1` per pod. |
| Bare VM | `uvicorn main:app --host 0.0.0.0 --port $PORT --workers $WORKERS --proxy-headers` behind a reverse proxy. |

Managed ML platforms (Azure ML, Vertex AI, SageMaker) with model registries and governance are covered in
[cloud-deployment.md](cloud-deployment.md) (`--cloud`).

## Configuration

| Variable | Default | |
|---|---|---|
| `MLPLANT_API_KEY` | empty (open) | require `X-API-Key` on `/predict*` and `/reload` |
| `MLPLANT_CORS_ORIGINS` | `*` | comma-separated origins |
| `MLPLANT_MAX_BATCH_SIZE` | 1000 | `/predict/batch` limit |
| `MLPLANT_DOCS_ENABLED` | true | disable `/docs` and `/redoc` in production if desired |
| `MLPLANT_ROOT_PATH` | empty | path prefix behind a proxy |
| `MLPLANT_ARTIFACTS_DIR` | `./artifacts` | mount models from a volume / bucket sync |
| `MLPLANT_MODEL` | selected | serve another trained candidate |
| `MLPLANT_LOG_LEVEL` | INFO | |

## Retraining in production

```bash
python train_pipeline.py --data-root /mnt/data
curl -X POST -H "X-API-Key: $KEY" https://api.example.com/reload
```

If the input contract changed (new columns), restart the process so `InputData`
and the OpenAPI schema are rebuilt.

## Checklist

- [ ] `pytest -q` passes in the generated project
- [ ] `requirements.txt` pins match the training environment (done automatically)
- [ ] `MLPLANT_API_KEY` set for public endpoints
- [ ] `MLPLANT_CORS_ORIGINS` restricted to your front-end origins
- [ ] readiness probe on `/ready`
- [ ] review `artifacts/metadata.json` › `warnings` (leakage, tiny datasets)
