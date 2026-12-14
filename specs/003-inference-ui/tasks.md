---
description: "Task list for the inference web UI"
---

# Tasks: Inference web UI

**Input**: Design documents from `/specs/003-inference-ui/`

## Phase 1: Setup

- [x] T001 Scaffold `mlplant/templates/ui/` (Vite 8, React 19, Tailwind 4, lucide-react, Fontsource)
- [x] T002 Render only `*.j2` files; copy `src/` verbatim (`_generate_react_ui`)
- [x] T003 Vite dev proxy for API paths; `ui/dist` mounted by `main.py`

## Phase 2: Foundational

- [x] T004 Theme tokens, utilities and dark variant in `src/index.css`
- [x] T005 API client with key header and FastAPI error formatting in `src/lib/api.js`
- [x] T006 Expose `min`, `max`, `default`, `description` per field in `GET /info`

## Phase 3: User Story 1 — try the model (P1) 🎯 MVP

- [x] T007 [US1] `FieldInput` (number, select from choices, switch, text; range hint; errors)
- [x] T008 [US1] `PredictCard` (pre-filled example, validation, JSON mode, Ctrl+Enter)
- [x] T009 [US1] `ResultCard` (prediction, probability bars, response/cURL + copy)

## Phase 4: User Story 2 — responsive (P1)

- [x] T010 [US2] Single-column grid with `min-w-0`; sticky result column on desktop
- [x] T011 [US2] CDP check: no horizontal overflow at 375 px before/after predicting

## Phase 5: User Story 3 — model card (P2)

- [x] T012 [US3] `ModelCard` with metric tiles, facts and notebook metrics disclosure

## Phase 6: User Story 4 — developer affordances (P3)

- [x] T013 [US4] Header: status pill polling `/ready`, docs link, API-key popover, theme toggle
- [x] T014 [US4] Offline and loading states

## Phase 7: Polish

- [x] T015 Theme follows the OS until toggled (no write on first visit)
- [x] T016 English-only relative time; removed duplicated metric chips
- [x] T017 Dockerfile UI build stage
