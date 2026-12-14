# Changelog

## 0.5.0 — 2026-12-14

### Added

- **Several notebooks as one pipeline** (spec 005): `build`/`inspect`/`doctor` accept files, folders and globs, plus `# %%` scripts. Unannotated notebooks get their step from the file name, EDA notebooks are ignored, file hand-offs between notebooks become in-memory data flow, and local helper modules (`utils.py`) are copied into the project. New: `mlplant init --multi`, `notebooks:` in `mlplant.yaml`.
- **Cloud provisioning** (spec 006): `--cloud azure|gcp|aws` generates `deploy/<cloud>/` scripts on the official SDKs (Azure ML, Vertex AI, SageMaker). They register versioned models with a governance model card, push the image and deploy it to managed endpoints. SageMaker gets an approval gate, and tracking goes to MLflow or Vertex Experiments. The API gains `/ping` and `/invocations`, and the container reads the model from `AZUREML_MODEL_DIR`, `/opt/ml/model` or `AIP_STORAGE_URI`, accepts `AIP_HTTP_PORT` and the `serve` start command. `MLPLANT_MLFLOW_REGISTERED_MODEL` registers the estimator in MLflow.

### Changed

- `train_test_split` in the train step is removed (mlplant performs the split).
- The API always exposes `GET /ping` and `POST /invocations` (managed-endpoint conventions), and the Docker image starts through `docker-entrypoint.sh` (`serve` by default; other commands pass through).

## 0.4.0 — 2026-12-13

### Added

- Annotation options: `mlplant.load_data(target=..., task=..., exclude=[...], features=[...])`.
- `mlplant.skip()`, `import mlplant as mp` aliases, `from mlplant import train` markers, Jupyter cell tags (`mlplant:train`).
- `def _():` wrappers run in the notebook namespace (they used to be silently skipped).
- Named-function steps (`def clean(df)`, `def load_data()`, `def predict(a: float, ...)`); a typed `predict` signature becomes the API contract.
- Shared `pipeline.py` used by training and serving; target placeholder at inference.
- Automatic task inference, label encoding only for classification, model selection, built-in metrics, evaluate step execution.
- Input contract learned from data by probing (`artifacts/input_schema.json`), with examples, ranges and category choices.
- Target leakage detection; ML package pinning; trained-vs-installed version check.
- API: `/ready`, `/info`, `/predict/batch`, `/reload`, API-key auth, request id/timing headers, GZip, env settings.
- Generated `tests/`, `README.md`, `.env.example`, `.gitignore`, `requirements-dev.txt`, `.dockerignore`, `docker-compose.yml`.
- Baseline model when the notebook has no train step.
- CLI: `init`, `serve`, `--yes`, `--api-version`; `inspect` shows cells, style, options and contract.
- New web UI served by the API, styled with **Sprout**, a design system built on Radix Primitives, Radix Icons and Radix Colors with Bricolage Grotesque / Geist / Geist Mono (`docs/design-system.md`, spec 004).
- Doctor checks: `target_not_declared`, `config_has_side_effects`, `stateful_transform`, `split_in_transform_step`, `missing_train_step`.
- Spec-Driven Development: spec-kit skills, constitution, specs 001–004, docs.
- Test-suite (unit + end-to-end).
- Notebook-wide import resolution: imports from any cell (even unannotated) reach the generated modules that use them.

### Fixed

See the full list in [specs/002-deploy-ready-api/spec.md](specs/002-deploy-ready-api/spec.md#bugs-fixed-v03--v04). Highlights:
`/predict` sent Python field names instead of column names; class labels were never decoded;
regression was broken; preprocessing/features ran in reverse order at inference; features
that referenced the target crashed the API; artifacts were resolved from the CWD; Windows
consoles crashed on `✓`; CI templates ran non-existent tests; builds hung waiting for input;
with several DataFrames in load_data, the one without the target could be used for training;
user helpers called on the frame (`clean = sanitize(df)`) were not recognised as the step's output.

### Changed

- `predict` step is optional (it is no longer reported as a warning); doctor no longer adds a `predict` stub that returned a constant.
- Comment lines with a bare PascalCase word (`# Features`) are prose; use `# @Features`.
- `pyyaml` is a core dependency; `[runtime]` and `[dev]` extras added.
