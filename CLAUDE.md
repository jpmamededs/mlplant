# CLAUDE.md

mlplant: CLI that turns annotated Jupyter notebooks into deploy-ready FastAPI projects.

## Workflow: Spec-Driven Development

- Read `.specify/memory/constitution.md` before designing anything. Principle II (one
  transform path for training and serving) is non-negotiable.
- New capabilities go through the spec-kit skills: `/speckit-specify` → `/speckit-clarify`
  → `/speckit-plan` → `/speckit-tasks` → `/speckit-implement` (`/speckit-analyze` to check
  consistency). Specs live in `specs/NNN-name/`. See `docs/sdd.md`.
- Keep `README.md`, `docs/` and the relevant spec in sync with behaviour changes.

## Layout

- `mlplant/` — CLI and generator (`parser.py`, `builder.py`, `schema_gen.py`, `decorators.py`, `doctor.py`, `cli.py`).
- `mlplant/templates/*.j2` — generated project. `mlplant/templates/ui/` — React UI; only `*.j2`
  files there are rendered, `src/` is copied verbatim (JSX braces would clash with Jinja).
- UI styling: only Sprout tokens (`--sp-*`) and Radix Primitives/Icons/Colors; see `docs/design-system.md`.
- Jinja env uses `StrictUndefined` and `trim_blocks`/`lstrip_blocks`: every template variable must be in `base_context`.

## Commands

```bash
pip install -e ".[dev]"
pytest -q                                   # unit + e2e (~1 min)
pytest -q -m "not e2e"                      # fast unit tests
python -m mlplant init /tmp/demo.ipynb && python -m mlplant build /tmp/demo.ipynb -o /tmp/api --ui
cd /tmp/api/ui && npm install && npm run build   # validate UI changes
```

## Gotchas

- Generated modules use flat imports (`from config import *`), so e2e tests run generated
  projects in subprocesses (`tests/conftest.py::call_api`), never in-process.
- Console output must survive cp1252 consoles: use the `OK`/`ARROW` constants in `cli.py`.
- Version lives only in `pyproject.toml` (`mlplant.__version__` reads package metadata).
