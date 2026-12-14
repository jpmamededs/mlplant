# Implementation Plan: Smart notebook annotations

**Branch**: `feat/smart-api-sdd` | **Date**: 2026-12-13 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-smart-annotations/spec.md`

## Summary

Replace regex-only annotation matching with an AST-based parser that understands
options, aliases and cell tags; make decorator wrappers transparent at notebook
run time; adapt extracted code (frame renaming, return-variable inference, split
removal, entry-point detection) so any reasonable notebook style produces
working modules.

## Technical Context

**Language/Version**: Python ≥ 3.9 (developed on 3.12)

**Primary Dependencies**: nbformat, ast/tokenize (stdlib), Jinja2

**Storage**: N/A

**Testing**: pytest (`tests/test_parser.py`, `tests/test_decorators.py`, `tests/test_builder_helpers.py`)

**Target Platform**: Windows, macOS, Linux

**Project Type**: CLI / code generator (library + Typer CLI)

**Performance Goals**: parse a 200-cell notebook in < 1 s

**Constraints**: zero runtime footprint in notebooks other than the wrapper execution

**Scale/Scope**: 9 step markers, 5 options

## Constitution Check

| Principle | Status |
|-----------|--------|
| I. Notebook stays source of truth | ✅ wrappers execute in notebook globals; markers are no-ops; options are keyword args on markers |
| II. One transform path | ✅ the parser only extracts code; the shared pipeline is spec 002 |
| III. Evidence-based contracts | ✅ typed predict signature > `features` option > static inference |
| IV. Production-grade output | n/a |
| V. Test-first | ✅ unit tests for every form + e2e scenarios |
| VI. Simplicity | ✅ heuristics documented in `docs/annotations.md`, each overridable by an option |

## Project Structure

### Documentation (this feature)

```text
specs/001-smart-annotations/
├── spec.md
├── plan.md
├── data-model.md
└── tasks.md
```

### Source Code (repository root)

```text
mlplant/
├── __init__.py        # public markers (snake + Pascal), skip, registry
├── decorators.py      # runtime: _StepDecorator, options validation, wrapper execution
├── parser.py          # AST annotation parsing, sticky/skip rules, noise removal, extraction
├── builder.py         # _adapt_for_api, rename_identifier, frame_return_variable, step_entrypoint
└── schema_gen.py      # fields_from_predict_signature, infer_fields
tests/
├── test_parser.py
├── test_decorators.py
└── test_builder_helpers.py
```

**Structure Decision**: keep the existing single-package layout; add focused helpers rather than new modules.

## Key Design Decisions

1. **AST over regex for markers** — `ast.parse(line, mode="eval")` handles calls with options, attributes and names uniformly; prose comments are rejected because bare PascalCase names inside comments need `@`.
2. **Wrapper execution** — `inspect.getsource` + dedent + `exec` in `sys._getframe(1).f_globals`. Falls back to calling the function when source is unavailable.
3. **Statement-level noise removal** — walk every statement list; remove noisy simple statements; insert `pass` when a block would become empty.
4. **Tokenizer-based renaming** — `rename_identifier` skips strings, comments and attribute names.
5. **Return-variable lineage** — the last top-level assignment whose value is a DataFrame derived from `df` (excluding reductions and single-column selections).

## Complexity Tracking

None.
