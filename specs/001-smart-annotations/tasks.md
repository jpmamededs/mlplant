---
description: "Task list for smart notebook annotations"
---

# Tasks: Smart notebook annotations

**Input**: Design documents from `/specs/001-smart-annotations/`

**Prerequisites**: plan.md, spec.md, data-model.md

## Phase 1: Setup

- [x] T001 Install spec-kit skills (`.claude/skills/speckit-*`) and `.specify/` templates
- [x] T002 Add pytest configuration and `tests/conftest.py` notebook helpers

## Phase 2: Foundational

- [x] T003 AST-based `parse_annotation` + `AnnotationContext` in `mlplant/parser.py`
- [x] T004 [P] Options validation and `skip` marker in `mlplant/decorators.py`
- [x] T005 [P] Export `skip`, `Skip`, `registry` in `mlplant/__init__.py`

## Phase 3: User Story 1 — notebook stays runnable (P1) 🎯 MVP

- [x] T006 [US1] Execute `def _():` wrappers in caller globals (`_run_in_namespace`)
- [x] T007 [US1] `MLPLANT_EXECUTE_WRAPPED=0` escape hatch
- [x] T008 [P] [US1] Tests in `tests/test_decorators.py`

## Phase 4: User Story 2 — options (P1)

- [x] T009 [US2] Literal-evaluate keyword options; merge into `ParseResult.options`
- [x] T010 [US2] Honour `target`/`exclude` in `schema_gen.infer_fields`
- [x] T011 [US2] Pass options to the generated `train_pipeline.py` (`OPTIONS`)

## Phase 5: User Story 3 — every style (P2)

- [x] T012 [US3] Aliases (`import mlplant as mp`, `from mlplant import train as fit`)
- [x] T013 [US3] Cell tags `mlplant:<step>` via `annotation_from_tags`
- [x] T014 [US3] Reject prose comments (`# Features`)
- [x] T015 [P] [US3] Parametrised tests in `tests/test_parser.py`

## Phase 6: User Story 4 — skip (P2)

- [x] T016 [US4] `skip` resets the sticky step in `parse_notebook`

## Phase 7: User Story 5 — functions or inline code (P3)

- [x] T017 [US5] `step_entrypoint` in `mlplant/builder.py`
- [x] T018 [US5] `call_flexible` delegation in step templates
- [x] T019 [US5] Typed predict signature contract (`fields_from_predict_signature`)

## Phase 8: Polish

- [x] T020 Statement-level `clean_code` with `pass` insertion
- [x] T021 Tokenizer-based `rename_identifier`, `free_frame_variables`, `frame_return_variable`
- [x] T022 Inline anonymous wrappers while keeping code before the decorator
- [x] T023 Diagnostics for steps that do not parse after extraction
- [x] T024 Document in `docs/annotations.md`
