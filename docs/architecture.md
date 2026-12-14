# Architecture

## Build pipeline (the CLI)

```text
notebook.ipynb  |  notebooks/ (one per stage)  |  # %% scripts  |  globs
   │  parser.py      source discovery/order, AST annotation parsing, per-file sticky/skip rules,
   │                 filename step inference, noise removal, wrapper inlining
   ▼
ParseResult {step → code, options, sources, step_sources}
   │  handoff.py     file hand-offs between notebooks → in-memory data flow
   │  local_modules  helper modules (utils.py) → copied into src/
   │  builder.py     adapt code per step (frame renaming, return variable, split removal,
   │                 entry points, import injection) and render Jinja templates
   │  schema_gen.py  build-time contract (predict signature > features option > code)
   │  deps.py        optional requirements from imports
   ▼
<output>/  generated project
   │  train_pipeline.py   (run automatically unless --no-train)
   ▼
<output>/artifacts/  models, metadata.json, input_schema.json
```

| Module | Responsibility |
|---|---|
| `mlplant/decorators.py` | Runtime markers: options validation, transparent `def _():` execution, registry |
| `mlplant/parser.py` | Sources (notebooks, `# %%` scripts, folders, globs) → steps |
| `mlplant/builder.py` | Steps → project files |
| `mlplant/schema_gen.py` | Build-time input contract |
| `mlplant/deps.py` | Dependency inference (shared with doctor) |
| `mlplant/doctor.py` | Preflight diagnostics and safe auto-fixes |
| `mlplant/handoff.py` | File hand-offs between notebooks → in-memory data flow |
| `mlplant/local_modules.py` | Finds and copies helper modules (`utils.py`) imported by the sources |
| `mlplant/templates/deploy/` | Cloud targets: Azure ML, Vertex AI, SageMaker scripts (`--cloud`) |
| `mlplant/examples.py` | Demo notebooks (`mlplant init`, `--multi`, tests) |
| `mlplant/plugins.py` | `pre_build` / `post_step` / `post_build` hooks |
| `mlplant/config_file.py` | `mlplant.yaml` defaults |
| `mlplant/cli.py` | `init`, `inspect`, `doctor`, `build`, `serve` |

## Generated project

```text
main.py ──► predict.py ──► pipeline.py ──► preprocessing.py, features.py
   │            │               ▲
   │            └► artifacts.py │ (same code path)
   └► schemas.py ◄── input_schema.json
                                 │
train_pipeline.py ──► data_loader.py ─► pipeline.prepare ─► trainer.py ─► evaluate.py ─► artifacts.py
```

### The shared transform

`pipeline.prepare(raw, target, target_placeholder, defaults)`:

1. fill raw columns the request did not send with training defaults (median/mode),
2. add the target column with a placeholder when absent (inference),
3. `preprocess(df)` then `build_features(df)`,
4. drop the target.

`pipeline.align(X, feature_columns, feature_dtypes)` reorders to the training
columns, fills missing ones (e.g. one-hot categories) with 0 and casts dtypes.

Training, contract probing and inference all use these two functions, so a model
never sees differently prepared data in production.

### Training

1. **Data root**: `--data-root` > `MLPLANT_DATA_ROOT` > the notebook folder (recorded at build) > CWD. `load_data()` runs with that as CWD, so notebook-relative paths work.
2. **Dataset & target**: see `docs/annotations.md` › Options; frames named `train_df`, `df`, `data`… or `X` + `y`.
3. **Task**: option > `config.TASK` > inference from the target.
4. **Leakage check**: columns that deterministically map to the target are flagged when the model uses them.
5. **Split**: stratified when possible (`config.TEST_SIZE`, `config.RANDOM_STATE`).
6. **Train → select → metrics**: built-in metrics + notebook variables (`notebook.*`) + evaluate step (`evaluate.*`).
7. **Contract probing**: each raw column is rolled on a 256-row sample; if the aligned model input changes, the column is part of the API contract.
8. **Persist**: artifacts, `predict_request_example.json` with a real row, ML packages pinned in `requirements.txt`.

### Serving

- Artifacts load once at startup (thread-safe, hot-reloadable via `POST /reload`).
- `schemas.InputData` is created with `pydantic.create_model` from `input_schema.json`
  (aliases = raw column names, `x-choices` / `x-min` / `x-max` hints).
- Errors: 401 key, 413 batch size, 422 validation or rejected record, 503 not ready, 500 generic.
- Middleware: GZip, CORS, `X-Request-ID`, `X-Process-Time-Ms`, one access-log line per request.

## Design rules

See the [constitution](../.specify/memory/constitution.md). In short: never break the
notebook, a single transform path, contracts from evidence, production defaults, tests
for every change, readable generated code.
