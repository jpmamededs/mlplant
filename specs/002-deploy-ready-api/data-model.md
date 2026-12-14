# Data Model: Deploy-ready API

## Artifact bundle (`artifacts/`)

```text
artifacts/
├── models/<name>.joblib     every fitted estimator from the train step
├── label_encoder.joblib     classification only
├── metadata.json
└── input_schema.json
```

Stale `models/*.joblib` files from earlier runs are deleted on save.

## metadata.json (`artifact_schema_version` 2.0.0)

| Field              | Type                 | Notes |
|--------------------|----------------------|-------|
| created_at_utc     | ISO-8601             | also returned as `model_version` |
| models             | list[str]            | persisted model names |
| selected_model     | str                  | served model (override with `MLPLANT_MODEL`) |
| task               | `classification` \| `regression` | |
| target             | str                  | |
| target_placeholder | any                  | mode of the target; injected at inference |
| classes            | list \| null         | label-encoder classes |
| feature_columns    | list[str]            | model input columns, in order |
| feature_dtypes     | dict[str, str]       | used to cast aligned inputs |
| metrics            | dict[str, float]     | built-in (`accuracy`, `f1_macro`, `roc_auc`, `r2`, `mae`, `rmse`), `notebook.*`, `evaluate.*` |
| model_comparison   | dict[str, float]     | primary validation metric per candidate |
| training_rows / validation_rows | int     | |
| warnings           | list[str]            | leakage, tiny datasets, evaluate failures |
| environment        | {python, packages}   | versions used for training |
| training_seconds   | float                | |

## input_schema.json

| Field          | Type            | Notes |
|----------------|-----------------|-------|
| target         | str             | |
| probed         | bool            | true when columns were selected by probing |
| fields[]       | InputField      | the API contract |
| raw_defaults   | dict[str, any]  | median (numeric) / mode (other) for every raw column |

### InputField

| Field       | Type          | Notes |
|-------------|---------------|-------|
| name        | str           | raw column name (API alias) |
| python_name | str           | safe identifier |
| type        | `int` \| `float` \| `bool` \| `str` | |
| required    | bool          | |
| nullable    | bool          | true when training data had missing values (field becomes optional) |
| example     | any           | first non-null training value |
| choices     | list[str]     | categorical values (≤ 50) |
| min / max   | number        | numeric training range |
| description | str           | |

## Settings (environment)

`MLPLANT_TITLE`, `MLPLANT_API_VERSION`, `MLPLANT_API_KEY`, `MLPLANT_CORS_ORIGINS`,
`MLPLANT_LOG_LEVEL`, `MLPLANT_MAX_BATCH_SIZE`, `MLPLANT_DOCS_ENABLED`,
`MLPLANT_ROOT_PATH`, `MLPLANT_ARTIFACTS_DIR`, `MLPLANT_MODEL`, `MLPLANT_DATA_ROOT`
(training), `HOST`, `PORT`, `WORKERS`.
