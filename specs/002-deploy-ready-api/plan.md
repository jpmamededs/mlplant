# Implementation Plan: Deploy-ready FastAPI generation

**Branch**: `feat/smart-api-sdd` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

## Summary

Rewrite the generated project around one shared transform (`pipeline.py`), a
training pipeline that resolves data/target/task automatically and learns the
input contract by probing, and a hardened FastAPI app with probes, batch, reload,
auth and env settings. Ship container, CI and tests with every build.

## Technical Context

**Language/Version**: Python ≥ 3.9 for the CLI; generated projects target the build machine's Python (pinned in the Dockerfile)

**Primary Dependencies**: FastAPI, Pydantic v2 (`create_model`), Uvicorn, pandas, scikit-learn, joblib

**Storage**: files under `artifacts/` (joblib + JSON)

**Testing**: pytest; e2e tests build → train → call API through `TestClient` in subprocesses

**Target Platform**: Linux containers (Cloud Run, Render, Railway, Fly.io, ECS, Kubernetes), any Python host

**Project Type**: code generator producing a web service

**Performance Goals**: single-record predict < 50 ms server time for tree models

**Constraints**: no network access needed at serve time; artifacts loaded once at startup

## Constitution Check

| Principle | Status |
|-----------|--------|
| I. Notebook is source of truth | ✅ notebook code is copied, not rewritten by hand; options declared in the notebook |
| II. One transform path | ✅ `pipeline.prepare/align` used by `train_pipeline.py`, probing and `predict.py` |
| III. Evidence-based contracts | ✅ `contract_source` exposed in `/info` and the OpenAPI schema |
| IV. Production-grade output | ✅ probes, errors, settings, auth, Docker non-root + healthcheck, pinned deps, tests |
| V. Test-first | ✅ 5 e2e scenarios + generated test-suite executed in e2e |
| VI. Simplicity | ✅ flat `src/` modules, mlplant-owned helpers isolated in `mlplant_runtime.py` |

## Project Structure

### Documentation

```text
specs/002-deploy-ready-api/
├── spec.md
├── plan.md
├── data-model.md
├── contracts/http-api.md
└── tasks.md
```

### Source Code

```text
mlplant/
├── builder.py                      # orchestration, adaptation, rendering
├── deps.py                         # dependency inference shared with doctor
├── cli.py                          # build / serve / init / inspect / doctor
└── templates/
    ├── main_api.py.j2              # FastAPI app
    ├── train_pipeline.py.j2        # training + probing + persistence
    ├── pipeline.py.j2              # shared transform
    ├── predict.py.j2               # inference runtime (+ custom predict)
    ├── schemas.py.j2               # dynamic InputData + response models
    ├── settings.py.j2              # env settings
    ├── artifacts.py.j2             # artifact contract
    ├── mlplant_runtime.py.j2       # helpers (task inference, metrics, baseline model)
    ├── <step>.py.j2                # notebook steps
    ├── test_api.py.j2, project_readme.md.j2, env_example.j2, project_gitignore.j2
    ├── Dockerfile.j2, dockerignore.j2, docker_compose.yml.j2
    └── github_workflow.yaml.j2, gitlab_ci.yaml.j2
```

## Key Design Decisions

1. **Target placeholder**: inference injects the training target's mode before transforms and drops it afterwards, so notebook code that selects or `dropna()`s with the target still runs without changing row counts.
2. **Contract probing**: for each raw column, roll its values on a 256-row sample; if the aligned model input changes, the column is required. Unused columns are filled with training defaults at inference. Constant columns are treated as defaults.
3. **Dynamic `InputData`**: built with `pydantic.create_model` from `input_schema.json` at import time; aliases keep raw column names in the API while Python names stay valid.
4. **Flat module layout**: generated modules keep the notebook's `from config import *` style; `main.py` and `train_pipeline.py` put `src/` on `sys.path`.
5. **Version pinning**: after training, `requirements.txt` ML packages are pinned to the installed versions and recorded in `metadata.environment`.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| Runtime `create_model` instead of a static Pydantic class | the contract is learned after the build | regenerating `schemas.py` from the training script would duplicate the renderer in every project |
