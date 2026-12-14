# Feature Specification: Inference web UI

**Feature Branch**: `feat/smart-api-sdd`

**Created**: 2026-12-13

**Status**: Implemented (v0.4.0)

**Input**: User description: "For the frontend use modern asset libraries, prioritising responsiveness, simplicity and beauty."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Try the model in the browser (Priority: P1)

A stakeholder opens the API URL and gets a form built from the model's contract,
pre-filled with a real training example, and sees the prediction with class
probabilities after one click.

**Independent Test**: build the demo with `--ui`, `npm run build`, open `/`, press Predict → "setosa" with a probability bar chart.

**Acceptance Scenarios**:

1. **Given** a categorical field with known values, **Then** it renders as a select with those choices.
2. **Given** a numeric field, **Then** it shows the training range as a hint and validates numbers client-side.
3. **Given** a 422 from the API, **Then** field-level messages are shown inline in plain language.

---

### User Story 2 - Works on any screen (Priority: P1)

**Independent Test**: at a 375 px viewport, `document.documentElement.scrollWidth === 375` before and after a prediction (verified with headless Edge over CDP).

---

### User Story 3 - Understand the model (Priority: P2)

A model card shows task, target, classes, headline metrics, estimator, training size, trained time and where the input contract came from.

---

### User Story 4 - Developer affordances (Priority: P3)

JSON mode, copyable response, generated cURL snippet, API-key entry, link to Swagger/ReDoc/OpenAPI, light/dark theme following the OS unless toggled.

### Edge Cases

- API offline → friendly empty state with retry.
- Model not loaded (`/ready` 503) → status pill "Model not loaded" and a remediation hint; Predict disabled.
- No contract (free-form `InputData`) → JSON mode only.
- 401 → message pointing to the key button.

## Requirements *(mandatory)*

- **FR-001**: The UI MUST be generated from `GET /info` (no hard-coded fields).
- **FR-002**: The built UI MUST be served by the API from the same origin (`ui/dist` mounted at `/`); development MUST proxy API paths through Vite.
- **FR-003**: Fonts and icons MUST be bundled locally (no runtime CDN).
- **FR-004**: The layout MUST not overflow horizontally at 375 px.
- **FR-005**: Theme MUST follow `prefers-color-scheme` until the user toggles it; the choice persists in `localStorage`.
- **FR-006**: Interactive elements MUST be keyboard accessible with visible focus; results use `aria-live`.

## Success Criteria *(mandatory)*

- **SC-001**: Production bundle ≤ 100 KB gzip JS (measured: 80 KB with the original stack; revised to ≤ 140 KB in spec 004).
- **SC-002**: First prediction in ≤ 2 interactions (open page → Predict, form is pre-filled).

## Assumptions

- Node.js ≥ 20.19 is available for building (or the Docker build stage is used).
