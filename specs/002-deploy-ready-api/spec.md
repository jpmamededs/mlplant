# Feature Specification: Deploy-ready FastAPI generation

**Feature Branch**: `feat/smart-api-sdd`

**Created**: 2026-12-13

**Status**: Implemented (v0.4.0)

**Input**: User description: "Fix the many errors in this application so that, from the annotations, a FastAPI API ready for deploy is created."

## Bugs fixed (v0.3 → v0.4)

| # | v0.3 behaviour | Impact | Fix |
|---|----------------|--------|-----|
| 1 | `/predict` sent `model_dump()` (Python names) instead of raw column names | every column with spaces/symbols raised `KeyError` | `model_dump(by_alias=True)` |
| 2 | Label encoder read from trainer `globals()` (always empty) | class labels never decoded; ints returned | encoder passed explicitly and persisted |
| 3 | Target always label-encoded and stratified | regression broken | task inference (`classification`/`regression`) |
| 4 | Inference ran `build_features` before `preprocess` (reverse of the documented order) | skew vs. notebook | single `pipeline.prepare()`: preprocessing → features |
| 5 | Features referencing the target (`df[[..., "target"]]`) crashed at inference | 500 on every request | target placeholder injected, then dropped |
| 6 | Artifacts dir relative to the CWD | API could not find models when started elsewhere | resolved from the project root or `MLPLANT_ARTIFACTS_DIR` |
| 7 | `from config import RANDOM_STATE` | ImportError without a config step | config defaults (`RANDOM_STATE`, `TEST_SIZE`) |
| 8 | numpy scalars in responses | 500 on serialization | `to_native` conversion |
| 9 | Decorated `def _():` cells never executed in the notebook | notebook broke after annotating | wrappers run in notebook globals |
| 10 | Line-based noise removal (e.g. `print` inside a loop) | generated code with empty blocks (SyntaxError) | statement-level removal + `pass` |
| 11 | Interactive prompt when no annotations | CI builds hung | `--yes` and non-TTY detection |
| 12 | `✓` printed on cp1252 consoles | CLI crash on Windows | ASCII fallback |
| 13 | CI workflow ran `pytest tests/` but no tests were generated | CI always red | generated `tests/test_api.py` |
| 14 | Help text promised a `.dockerignore` that was never generated | large, leaky images | `.dockerignore` + compose |
| 15 | Custom `predict()` referenced `model` that was never loaded | NameError | artifacts exposed as module globals |
| 16 | `evaluate` step generated but never called | metrics missing | evaluate runs after training; built-in metrics always |
| 17 | Absolute-path detector matched non-path code such as `a /b` | false warnings | only string literals are checked |
| 18 | `--ci` accepted any value | silent no-op | validated |

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Build, train and serve in one command (Priority: P1)

`mlplant build notebook.ipynb` produces a project, trains it, and the API answers `/predict` correctly.

**Independent Test**: `tests/test_e2e.py::test_iris_demo_end_to_end`.

**Acceptance Scenarios**:

1. **Given** the demo notebook, **When** built and trained, **Then** `POST /predict` with the example returns `setosa` with class probabilities.
2. **Given** a payload with a wrong type, **Then** the API answers 422 with a field-level message.
3. **Given** missing artifacts, **Then** `/health` is 200, `/ready` is 503 and `/predict` is 503 with a remediation hint.

---

### User Story 2 - Learned input contract (Priority: P1)

The request schema contains exactly the raw columns that influence the model, with real types, examples, ranges and category choices.

**Independent Test**: `test_regression_from_csv_with_categoricals_and_default_model` asserts `{"area", "rooms", "city"}`: `id` was excluded and `unused_note` was probed away.

**Acceptance Scenarios**:

1. **Given** a column read by the notebook but dropped before the model, **Then** it is not in the contract and is filled with its training default at inference.
2. **Given** a column that deterministically encodes the target and is used by the model, **Then** a leakage warning is recorded.

---

### User Story 3 - Production operations (Priority: P1)

Operators get liveness/readiness probes, a model card (`/info`), batch scoring, hot reload, env-driven settings, optional API-key auth, request IDs and timing headers.

**Independent Test**: generated `tests/test_api.py` passes inside the generated project.

---

### User Story 4 - Ship it (Priority: P2)

`--docker` yields a non-root image with a health check that honours `PORT`/`WORKERS` and serves the built UI; `--ci github|gitlab` yields a pipeline that runs the tests and smoke-tests the image.

---

### User Story 5 - No train step? Still a model (Priority: P3)

Without a train step, a baseline (imputation + one-hot + HistGradientBoosting) is trained so the API still works.

### Edge Cases

- `load_data` returning a DataFrame, a dict of locals, `(X, y)`, or `(df, "target")`.
- Rows without a target value are dropped (and reported).
- Fewer than 10 rows: trained without validation, with a warning.
- Preprocessing that drops rows: targets re-aligned by index; at inference, a dropped record yields a 422 explaining why.
- One-hot columns missing from a single request are filled with 0 and cast back to their training dtype.
- Trained-vs-installed package version drift is logged at startup.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The build MUST generate a runnable project for every detected step set, including none.
- **FR-002**: Training and inference MUST share `pipeline.prepare()` and `pipeline.align()`.
- **FR-003**: Training MUST resolve dataset and target as documented (option → variables → common names) and fail with an actionable message otherwise.
- **FR-004**: Training MUST select a model (`selected_model` variable → `best_model` → single → best validation score).
- **FR-005**: Training MUST persist models, label encoder, `metadata.json`, `input_schema.json`, and pin ML packages in `requirements.txt`.
- **FR-006**: The API MUST expose `/health`, `/ready`, `/info`, `/predict`, `/predict/batch`, `/reload` (see `contracts/http-api.md`).
- **FR-007**: Errors MUST map to 401 (bad key), 413 (batch too large), 422 (bad input), 503 (not ready), 500 (unexpected, generic message).
- **FR-008**: All runtime settings MUST come from environment variables.
- **FR-009**: The Docker image MUST run as non-root and define a `HEALTHCHECK`.

### Key Entities

See [data-model.md](data-model.md): artifact bundle, metadata, input schema.

## Success Criteria *(mandatory)*

- **SC-001**: 5/5 structurally different notebooks build, train and serve without manual edits.
- **SC-002**: The generated project's own test-suite passes right after `mlplant build`.
- **SC-003**: p50 `/predict` latency for the demo model < 50 ms on a laptop (measured: ~40 ms server time including RandomForest scoring).

## Assumptions

- Tabular, single-target supervised learning with scikit-learn-compatible estimators.
- Stateful transforms belong in an sklearn `Pipeline` within the train step (doctor warns otherwise).
