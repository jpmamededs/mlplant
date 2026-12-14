---
description: "Task list for deploy-ready FastAPI generation"
---

# Tasks: Deploy-ready FastAPI generation

**Input**: Design documents from `/specs/002-deploy-ready-api/`

## Phase 1: Setup

- [x] T001 Shared dependency knowledge in `mlplant/deps.py` (builder + doctor)
- [x] T002 Jinja environment with `StrictUndefined`, `trim_blocks`, `pyrepr` filter

## Phase 2: Foundational

- [x] T003 `templates/mlplant_runtime.py.j2`: `call_flexible`, `to_native`, `infer_task`, `collect_models`, `default_model`, `builtin_metrics`
- [x] T004 `templates/pipeline.py.j2`: `prepare` (placeholder target, defaults) and `align` (missing columns, dtype cast)
- [x] T005 `templates/artifacts.py.j2`: project-root resolution, bundle save/load, metadata, input schema
- [x] T006 `templates/settings.py.j2`: env settings

## Phase 3: User Story 1 — build, train, serve (P1) 🎯 MVP

- [x] T007 [US1] Step templates with inline/function entry points (`load_data`, `preprocessing`, `features`, `train`, `evaluate`)
- [x] T008 [US1] `train_pipeline.py.j2`: data root, dataset/target resolution, split, train, select, metrics, persist
- [x] T009 [US1] `predict.py.j2`: thread-safe loading, decoding, probabilities, custom predict globals
- [x] T010 [US1] `main_api.py.j2`: endpoints, error mapping, middleware
- [x] T011 [US1] CLI `build` runs training with `--data-root`; failures surface stdout/stderr
- [x] T012 [P] [US1] e2e `test_iris_demo_end_to_end`

## Phase 4: User Story 2 — learned contract (P1)

- [x] T013 [US2] Probing (`probe_required_columns`) and `build_input_schema`
- [x] T014 [US2] Dynamic `InputData` in `schemas.py.j2` (aliases, examples, `x-choices`, `x-min`, `x-max`)
- [x] T015 [US2] Leakage detection (`detect_leakage`) → metadata warnings
- [x] T016 [P] [US2] e2e `test_regression_from_csv_with_categoricals_and_default_model`, `test_legacy_notebook_style_with_leakage_and_target_in_features`

## Phase 5: User Story 3 — operations (P1)

- [x] T017 [US3] `/health`, `/ready`, `/info`, `/predict/batch`, `/reload`
- [x] T018 [US3] API key, CORS, GZip, request id + timing headers, structured logs
- [x] T019 [US3] Generated `tests/test_api.py`, `requirements-dev.txt`, `.env.example`, project README

## Phase 6: User Story 4 — ship it (P2)

- [x] T020 [US4] Dockerfile (multi-stage UI build, non-root, healthcheck, `PORT`/`WORKERS`), `.dockerignore`, compose
- [x] T021 [US4] GitHub/GitLab CI running the generated tests and container smoke test
- [x] T022 [US4] Pin ML packages after training (`pin_requirements`)

## Phase 7: User Story 5 — baseline model (P3)

- [x] T023 [US5] `default_model` when the notebook has no train step

## Phase 8: Polish

- [x] T024 CLI: `--yes`, `--ci` validation, ASCII fallback, `serve`, `init`, richer `inspect`
- [x] T025 Doctor: `target_not_declared`, `config_has_side_effects`, `stateful_transform`, `split_in_transform_step`, `missing_train_step`; predict no longer required
- [x] T026 Package the nested UI templates in the wheel (`templates/ui/**/*`)
- [x] T027 Docs: `README.md`, `docs/architecture.md`, `docs/deployment.md`
