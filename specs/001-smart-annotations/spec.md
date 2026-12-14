# Feature Specification: Smart notebook annotations

**Feature Branch**: `feat/smart-api-sdd`

**Created**: 2026-12-13

**Status**: Implemented (v0.4.0)

**Input**: User description: "Put decorators etc. in a notebook and, from them, intelligently create a deploy-ready FastAPI API."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Annotate without breaking the notebook (Priority: P1)

A data scientist marks the cells of an existing notebook with `mlplant.<step>()`
markers, decorators or comments and keeps running the notebook top to bottom
exactly as before.

**Why this priority**: if annotations change notebook behaviour, nobody adopts them.

**Independent Test**: execute an annotated notebook in Jupyter; all variables
created inside `@mlplant.<step> def _():` wrappers are visible to later cells.

**Acceptance Scenarios**:

1. **Given** a cell `@mlplant.features\ndef _():\n    df["area"] = df.w * df.h`, **When** it runs in Jupyter, **Then** `df` has the `area` column afterwards.
2. **Given** `mlplant.train(targett="y")` (typo), **When** it runs, **Then** a `TypeError` lists the valid options.
3. **Given** a named function decorated with `@mlplant.predict`, **When** it runs, **Then** the function is returned unchanged and callable.

---

### User Story 2 - Declare intent with options (Priority: P1)

The user tells mlplant what it cannot infer: `mlplant.load_data(target="price", exclude=["id"], task="regression", features=[...])`.

**Why this priority**: target detection is the most common build failure.

**Independent Test**: build a notebook whose target column is not named `target`; training succeeds and `metadata.json` records it.

**Acceptance Scenarios**:

1. **Given** `mlplant.load_data(target="species")`, **When** the project trains, **Then** `species` is the target and is not part of the API input.
2. **Given** `exclude=["id"]`, **Then** `id` is neither a model feature nor an API field.

---

### User Story 3 - Every annotation style, one meaning (Priority: P2)

Marker calls, bare expressions, decorators, comments, PascalCase aliases,
`import mlplant as mp`, `from mlplant import train`, and Jupyter cell tags
(`mlplant:train`) are all recognised; prose comments such as `# Features` are not.

**Independent Test**: `tests/test_parser.py::test_annotation_forms` and `test_non_annotations`.

---

### User Story 4 - Exclude exploration (Priority: P2)

`mlplant.skip()` excludes its cell and ends the sticky step, so EDA cells after it are ignored until the next annotation.

**Acceptance Scenarios**:

1. **Given** cells `load_data`, unannotated, `skip`, unannotated, `train`, **Then** only the first unannotated cell joins `load_data`.

---

### User Story 5 - Functions or inline code (Priority: P3)

A step may be inline code or a function. If the cell defines the canonical
function (`load_data`, `preprocess`, `build_features`, `train`, `evaluate`,
`predict`) or exactly one public function, that function becomes the step's
entry point and is called with the arguments it declares.

### Edge Cases

- Plotting/printing/display statements inside loops are removed without leaving empty blocks (`pass` is inserted).
- `%magics` and `!shell` lines are removed before parsing.
- Notebook-only `train_test_split` lines in preprocessing/features are stripped; mlplant splits the data itself.
- The notebook frame variable (`train_df`, `data`...) is renamed to `df` with the tokenizer, never inside strings or attributes.
- When a transform step ends in another frame (`X = df[[...]]`), that variable is returned.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The parser MUST detect annotations through the AST, supporting every form listed in User Story 3.
- **FR-002**: Annotation keyword options `target`, `task`, `features`, `exclude`, `name` MUST be literal-evaluated and exposed as `ParseResult.options`.
- **FR-003**: Unannotated cells MUST inherit the last annotated step (sticky rule); `skip` MUST reset it.
- **FR-004**: Anonymous `def _():` wrappers MUST run in the caller's globals at notebook time (disable with `MLPLANT_EXECUTE_WRAPPED=0`) and MUST be inlined at build time.
- **FR-005**: Noise removal MUST keep extracted code syntactically valid when the input was valid.
- **FR-006**: A typed `def predict(a: float, b: str = "x")` MUST become the API input contract.
- **FR-007**: Build diagnostics MUST report steps whose extracted code does not parse.

### Key Entities

- **Annotation**: `(step, options)` parsed from one line.
- **AnnotationContext**: module aliases and imported marker names for a notebook.
- **ParseResult**: `blocks` (step → code), `options`, `step_options`, `cell_map`, `diagnostics`.

## Success Criteria *(mandatory)*

- **SC-001**: The bundled demo notebook (`mlplant init`) builds, trains and serves predictions with zero manual edits.
- **SC-002**: Four structurally different notebooks (legacy `train_df`/`target_col`, CSV regression with categoricals, typed custom predict, `return X, y` loader) build and serve without edits (`tests/test_e2e.py`).
- **SC-003**: No regressions for v0.3 annotation syntax.

## Assumptions

- Notebooks use pandas DataFrames for tabular data and scikit-learn-compatible estimators.
- A single target column is predicted.
