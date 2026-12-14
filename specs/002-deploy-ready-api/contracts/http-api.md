# Contract: generated HTTP API

All bodies are JSON. Every response carries `X-Request-ID` (echoed from the
request when present) and `X-Process-Time-Ms`. Routes marked 🔑 require
`X-API-Key` when `MLPLANT_API_KEY` is set.

## GET /health → 200

```json
{"status": "ok"}
```

Liveness: 200 whenever the process can serve HTTP.

## GET /ready → 200 | 503

```json
{"ready": true, "detail": null}
{"ready": false, "detail": "Artifacts directory '.../models' not found. Run `python train_pipeline.py` first."}
```

## GET /info → 200

```json
{
  "title": "Iris API",
  "version": "1.0.0",
  "mlplant_version": "0.4.0",
  "uptime_seconds": 12.3,
  "ready": true,
  "model": {
    "name": "forest", "available": ["forest", "logreg"], "estimator": "RandomForestClassifier",
    "task": "classification", "target": "species", "classes": ["setosa", "versicolor", "virginica"],
    "metrics": {"accuracy": 0.967, "f1_macro": 0.967}, "feature_columns": ["..."],
    "trained_at": "2026-12-14T01:08:08+00:00", "training_rows": 120, "validation_rows": 30
  },
  "contract_source": "training-data",
  "input_fields": [
    {"name": "sepal length (cm)", "type": "float", "required": true, "example": 5.1,
     "default": null, "choices": null, "min": 4.3, "max": 7.9, "description": "..."}
  ]
}
```

`contract_source` ∈ `training-data` | `predict-signature` | `notebook-code`.

## POST /predict 🔑

Request: one `InputData` object keyed by **raw column names** (Python-safe names are also accepted).
Unknown fields are rejected.

```json
{"sepal length (cm)": 5.1, "sepal width (cm)": 3.5, "petal length (cm)": 1.4, "petal width (cm)": 0.2}
```

200:

```json
{"prediction": "setosa", "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0},
 "model": "forest", "model_version": "2026-12-14T01:08:08+00:00"}
```

`probabilities` is `null` for regressors and for estimators without `predict_proba`.

| Status | When |
|--------|------|
| 401 | key required and missing/wrong |
| 422 | schema validation error, or the record was dropped by preprocessing |
| 503 | model not loaded |
| 500 | unexpected failure (generic message; details in logs) |

## POST /predict/batch 🔑

```json
{"records": [{...}, {...}]}
```

200: `{"predictions": [{"prediction": ..., "probabilities": ...}], "count": 2, "model": "...", "model_version": "..."}`.
413 when `len(records) > MLPLANT_MAX_BATCH_SIZE` (default 1000).

## POST /reload 🔑

Reloads artifacts from disk. 200 `{"ready": true}` or 503 with the error.

## GET / (non-API)

Serves `ui/dist` when it exists (built UI), otherwise redirects to `/docs`.
