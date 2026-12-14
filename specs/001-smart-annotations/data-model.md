# Data Model: Smart notebook annotations

## Annotation

| Field   | Type             | Notes                                                         |
|---------|------------------|---------------------------------------------------------------|
| step    | str              | one of `config, load_data, preprocessing, features, train, evaluate, artifacts, predict, skip` |
| options | dict[str, Any]   | literal-evaluated keyword options; unknown keys are ignored by the parser and rejected at runtime |

### Options

| Option     | Type        | Effect                                                                  |
|------------|-------------|-------------------------------------------------------------------------|
| `target`   | str         | target column; excluded from the API input                              |
| `task`     | str         | `classification` / `regression`; otherwise inferred from the target     |
| `features` | list[str]   | explicit raw input columns (skips probing)                              |
| `exclude`  | list[str]   | raw columns dropped before training (ids, leakage)                      |
| `name`     | str         | reserved: human-readable step label                                     |

## AnnotationContext

| Field             | Type            | Source                                   |
|-------------------|-----------------|------------------------------------------|
| module_aliases    | set[str]        | `import mlplant as X` (always contains `mlplant`) |
| imported_markers  | dict[str, str]  | `from mlplant import train as fit` → `{"fit": "train"}` |

## ParseResult

| Field          | Type                          | Notes                                       |
|----------------|-------------------------------|---------------------------------------------|
| blocks         | dict[str, str]                | step → consolidated, cleaned code           |
| detected_steps | list[str]                     | ordered by pipeline order                   |
| options        | dict[str, Any]                | merged options from all annotations         |
| step_options   | dict[str, dict]               | options per step                            |
| cell_map       | dict[str, list[int]]          | step → notebook cell indexes                |
| diagnostics    | list[str]                     | runtime lines removed, unparsable steps     |
| metadata       | dict                          | notebook metadata                           |

## FieldSpec (build-time contract)

| Field       | Type   | Notes                                   |
|-------------|--------|-----------------------------------------|
| name        | str    | raw column / parameter name (API alias) |
| python_name | str    | safe identifier (keywords/reserved names suffixed `_field`) |
| python_type | str    | `float`, `int`, `bool`, `str`           |
| required    | bool   | False when the parameter has a default or is Optional |
| default     | Any    | literal default from the signature      |
