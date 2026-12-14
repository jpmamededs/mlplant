"""
builder.py — Turns a parsed notebook into a deploy-ready FastAPI project.

Pipeline:  parse notebook → adapt each step for production → render templates.

Generated layout (``<output>/``)::

    main.py                 FastAPI app (health, readiness, info, predict, batch, reload, UI)
    train_pipeline.py       load → transform → split → train → evaluate → persist
    src/config.py           notebook constants (+ safe defaults)
    src/data_loader.py      notebook load_data step
    src/preprocessing.py    notebook preprocessing step
    src/features.py         notebook features step
    src/trainer.py          notebook train step (+ default baseline when absent)
    src/evaluate.py         notebook evaluate step
    src/artifacts.py        artifact contract (models, metadata, input schema)
    src/pipeline.py         shared train/serve transform (prevents skew)
    src/predict.py          inference runtime (+ custom predict support)
    src/schemas.py          Pydantic request/response contract
    src/settings.py         environment-driven runtime settings
    tests/test_api.py       API smoke tests (pytest)
    requirements*.txt, README.md, .env.example, .gitignore
    Dockerfile, .dockerignore, docker-compose.yml   (--docker)
    .github/ or .gitlab-ci.yml                       (--ci)
    ui/                                              (--ui)
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import os
import re
import shutil
import sys
import tokenize
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from jinja2 import Environment, PackageLoader, StrictUndefined, select_autoescape

from mlplant.deps import infer_requirements
from mlplant.handoff import resolve_handoffs
from mlplant.local_modules import copy_local_modules, find_local_modules, module_sources
from mlplant.parser import parse_sources, split_module_body

# Mapping: step -> generated Python filename under src/
STEP_TO_FILENAME = {
    "config": "config.py",
    "load_data": "data_loader.py",
    "preprocessing": "preprocessing.py",
    "features": "features.py",
    "train": "trainer.py",
    "evaluate": "evaluate.py",
    "artifacts": "artifacts.py",
    "predict": "predict.py",
}

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
UI_TEMPLATE_DIR = TEMPLATES_DIR / "ui"
DEPLOY_TEMPLATE_DIR = TEMPLATES_DIR / "deploy"
SUPPORTED_CLOUDS = ("azure", "gcp", "aws")


@dataclass
class BuildOptions:
    notebook: str = ""                              # single source (kept for compatibility)
    output: str = "./output"
    port: int = 8000
    title: str = "mlplant API"
    workers: int = 1
    docker: bool = False
    mlflow: bool = False
    mlflow_tracking_uri: str = "http://localhost:5000"
    ci: Optional[str] = None                        # "github" | "gitlab" | None
    project: str = "mlplant-api"
    ui: bool = False
    mode: str = "flex"  # "flex" | "strict"
    emit_build_report: bool = True
    api_version: str = "1.0.0"
    plugins: List[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    # Several notebooks/scripts/folders/globs (one per experimentation stage). Wins over `notebook`.
    notebooks: List[str] = field(default_factory=list)
    # Cloud targets ("azure", "gcp", "aws") and their settings from mlplant.yaml (azure:/gcp:/aws:).
    clouds: List[str] = field(default_factory=list)
    cloud_settings: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    @property
    def sources(self) -> List[str]:
        return list(self.notebooks) or ([self.notebook] if self.notebook else [])


def _jinja_env() -> Environment:
    env = Environment(
        loader=PackageLoader("mlplant", "templates"),
        autoescape=select_autoescape([]),
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        undefined=StrictUndefined,
    )
    env.filters["pyrepr"] = repr
    env.filters["tojson_compact"] = lambda v: json.dumps(v, ensure_ascii=False)
    # YAML-safe scalar (JSON is valid YAML): strings get quoted, numbers stay numbers.
    env.filters["yaml"] = lambda v: json.dumps(v, ensure_ascii=False)
    return env


def _write_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "mlplant-api"


# ---------------------------------------------------------------------------
# Request example
# ---------------------------------------------------------------------------

def _example_value(field_name: str, python_type: str):
    lname = field_name.lower()
    if python_type == "str":
        if "city" in lname or "cidade" in lname:
            return "sao_paulo"
        if "state" in lname or "estado" in lname:
            return "sp"
        if "gender" in lname or "sexo" in lname:
            return "male"
        return "sample"
    if python_type == "bool":
        return False
    if python_type == "int":
        return 1
    return 0.0


def _build_request_example(fields) -> dict:
    example = {}
    for f in fields:
        if getattr(f, "default", None) is not None:
            example[f.name] = f.default
        else:
            example[f.name] = _example_value(f.name, f.python_type)
    return example


# ---------------------------------------------------------------------------
# Notebook → API adaptation helpers
# ---------------------------------------------------------------------------

_CLASSIFIER_IMPORT = re.compile(
    r"^\s*(from\s+(xgboost|catboost|lightgbm)\b"
    r"|from\s+sklearn\.(?:model_selection\b.*\btrain_test_split|.*import.*(?:Classifier|Regressor)\b)"
    r"|import\s+(?:xgboost|catboost|lightgbm)\b)",
    re.IGNORECASE,
)
_NOTEBOOK_MODEL_VAR = re.compile(r"\b(catboost_model|xgbc_model|xgb_model|lgbm_model|rf_model)\b")
_FOR_DFS_LOOP = re.compile(r"^\s*for\s+(\w+)\s+in\s+\[")
_TARGET_OR_SPLIT = re.compile(
    r"^\s*(y\s*=|y_\w+\s*=|target_col\s*=|X\s*=\s*\w+\s*$"
    r"|.*\btrain_test_split\b"
    r"|X_train\s*,|X_val\s*,|X_test\s*,)"
)
_FRAME_LIKE_NAME = re.compile(r"^(df|data|dataset|frame|train|test|raw|.*_df|df_.*|.*_data)$")
_REDUCTIONS = {
    "mean", "median", "sum", "std", "var", "min", "max", "count", "nunique", "unique",
    "value_counts", "mode", "quantile", "idxmax", "idxmin", "any", "all", "corr", "item", "tolist",
}
_FRAME_FACTORIES = {"get_dummies", "concat", "merge", "DataFrame"}
_BUILTIN_NAMES = set(dir(builtins))
_KNOWN_ESTIMATOR_IMPORTS = {
    "XGBClassifier": "from xgboost import XGBClassifier",
    "XGBRegressor": "from xgboost import XGBRegressor",
    "CatBoostClassifier": "from catboost import CatBoostClassifier",
    "CatBoostRegressor": "from catboost import CatBoostRegressor",
    "LGBMClassifier": "from lightgbm import LGBMClassifier",
    "LGBMRegressor": "from lightgbm import LGBMRegressor",
    "RandomForestClassifier": "from sklearn.ensemble import RandomForestClassifier",
    "RandomForestRegressor": "from sklearn.ensemble import RandomForestRegressor",
    "GradientBoostingClassifier": "from sklearn.ensemble import GradientBoostingClassifier",
    "GradientBoostingRegressor": "from sklearn.ensemble import GradientBoostingRegressor",
    "LogisticRegression": "from sklearn.linear_model import LogisticRegression",
    "LinearRegression": "from sklearn.linear_model import LinearRegression",
    "SVC": "from sklearn.svm import SVC",
}


def rename_identifier(code: str, old: str, new: str) -> str:
    """Rename a Python identifier using the tokenizer (strings/comments untouched)."""
    if old == new or not code.strip():
        return code
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return re.sub(rf"(?<![\w.'\"]){re.escape(old)}\b", new, code)

    lines = code.splitlines(keepends=True)
    # Apply replacements right-to-left per line so offsets stay valid.
    edits: Dict[int, List[Tuple[int, int]]] = {}
    previous = None
    for tok in tokens:
        if tok.type == tokenize.NAME and tok.string == old:
            is_attribute = previous is not None and previous.type == tokenize.OP and previous.string == "."
            if not is_attribute:
                edits.setdefault(tok.start[0], []).append((tok.start[1], tok.end[1]))
        if tok.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT):
            previous = tok
    for line_no, spans in edits.items():
        line = lines[line_no - 1]
        for start, end in sorted(spans, reverse=True):
            line = line[:start] + new + line[end:]
        lines[line_no - 1] = line
    return "".join(lines)


def _defined_names(code: str) -> Set[str]:
    names: Set[str] = set()
    if not code.strip():
        return names
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return names
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                names.add((alias.asname or alias.name).split(".", 1)[0])
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
    return names


_CANONICAL_ENTRYPOINTS = {
    "load_data": "load_data",
    "preprocessing": "preprocess",
    "features": "build_features",
    "train": "train",
    "evaluate": "evaluate",
    "predict": "predict",
}


def _public_functions(module_code: str) -> List[str]:
    try:
        tree = ast.parse(module_code) if module_code.strip() else None
    except SyntaxError:
        return []
    if tree is None:
        return []
    return [
        n.name for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("_")
    ]


def step_entrypoint(step: str, module_code: str, body_code: str) -> str:
    """Name of the notebook function that implements *step*, or "" for inline code.

    A step is function-based when the notebook defines the canonical function
    (``def preprocess(df)``) or when the cell only defines one public function
    (``@mlplant.preprocessing`` on ``def clean(df)``).
    """
    canonical = _CANONICAL_ENTRYPOINTS.get(step)
    if canonical is None:
        return ""
    functions = _public_functions(module_code)
    if canonical in functions:
        return canonical
    if not body_code.strip() and len(functions) == 1:
        return functions[0]
    return ""


def free_frame_variables(body: str, known: Set[str]) -> List[str]:
    """Names read before being assigned that are used like DataFrames (``x[...]`` / ``x.attr``)."""
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return []

    assigned: Set[str] = set()
    free: List[str] = []
    builtin_names = set(dir(builtins))
    for stmt in tree.body:
        comp_vars = {
            n.id
            for comp in ast.walk(stmt) if isinstance(comp, ast.comprehension)
            for n in ast.walk(comp.target) if isinstance(n, ast.Name)
        }
        frame_used: Set[str] = set()
        for node in ast.walk(stmt):
            if isinstance(node, (ast.Subscript, ast.Attribute)) and isinstance(node.value, ast.Name):
                frame_used.add(node.value.id)
            if isinstance(node, ast.Call):
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        frame_used.add(arg.id)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                name = node.id
                if (
                    name in assigned or name in known or name in builtin_names or name in comp_vars
                    or name.isupper() or name in free or name not in frame_used
                ):
                    continue
                free.append(name)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                assigned.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assigned.add(node.name)
    return free


def _root_name(node: ast.AST) -> Optional[str]:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _produces_frame(value: ast.AST, lineage: Set[str]) -> bool:
    """Heuristic: does *value* evaluate to a DataFrame derived from the lineage?"""
    if isinstance(value, ast.Name):
        return value.id in lineage
    if isinstance(value, ast.Subscript):
        # df["col"] is a Series; df[["a", "b"]] / df[mask] / df.loc[...] are frames.
        if isinstance(value.slice, ast.Constant) and isinstance(value.slice.value, str):
            return False
        return _root_name(value) in lineage
    if isinstance(value, ast.Call):
        func = value.func
        if isinstance(func, ast.Attribute):
            if func.attr in _REDUCTIONS:
                return False
            if func.attr in _FRAME_FACTORIES:
                return any(
                    isinstance(sub, ast.Name) and sub.id in lineage
                    for arg in value.args for sub in ast.walk(arg)
                )
            return _produces_frame(func.value, lineage)
        if isinstance(func, ast.Name) and func.id not in _BUILTIN_NAMES:
            # user helper called on the frame: sanitize(df), replace_scores(df.drop(...))
            return any(_produces_frame(arg, lineage) for arg in value.args)
        return False
    if isinstance(value, ast.Attribute):
        return False
    return False


def frame_return_variable(body: str, start: str = "df") -> str:
    """Return the variable holding the final DataFrame of a transform step."""
    try:
        tree = ast.parse(body)
    except SyntaxError:
        return start
    lineage = {start}
    result = start
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            name = stmt.targets[0].id
            if name in {"y", "target", "labels", "label"}:
                continue
            if _produces_frame(stmt.value, lineage):
                lineage.add(name)
                result = name
    return result


def _strip_target_and_split_lines(body_code: str) -> str:
    kept, seen = [], set()
    for line in body_code.splitlines():
        if _TARGET_OR_SPLIT.match(line) and not line.startswith((" ", "\t")):
            continue
        if line.strip() and line in seen and not line.startswith((" ", "\t")):
            continue  # identical top-level statements (e.g. duplicated get_dummies for train/test)
        seen.add(line)
        kept.append(line)
    return "\n".join(kept)


def _unwrap_frame_loop(body_code: str) -> str:
    """``for df in [train_df, test_df]: <body>`` → ``<body>`` applied to df."""
    lines = body_code.splitlines()
    if not lines:
        return body_code
    m = _FOR_DFS_LOOP.match(lines[0])
    if not m:
        return body_code
    inner = [l for l in lines[1:] if l.strip()]
    block = []
    for l in inner:
        if not l.startswith((" ", "\t")):
            break
        block.append(l)
    if not block:
        return body_code
    base = min(len(l) - len(l.lstrip()) for l in block)
    rest = lines[1 + len(block):]
    loop_var = m.group(1)
    unwrapped = "\n".join(l[base:] for l in block)
    unwrapped = rename_identifier(unwrapped, loop_var, "df")
    return "\n".join([unwrapped] + rest)


def _adapt_transform_step(module_code: str, body_code: str, known: Set[str]) -> Tuple[str, str, str]:
    cleaned_lines = [l for l in module_code.splitlines() if not _CLASSIFIER_IMPORT.match(l)]
    module_code = "\n".join(cleaned_lines).strip()

    body_code = _unwrap_frame_loop(body_code)
    body_code = _strip_target_and_split_lines(body_code)

    free = free_frame_variables(body_code, known | _defined_names(module_code))
    if "df" not in free:
        frames = [n for n in free if _FRAME_LIKE_NAME.match(n)] or (free if len(free) == 1 else [])
        for name in frames:
            body_code = rename_identifier(body_code, name, "df")
    return module_code, body_code, frame_return_variable(body_code)


def _drop_split_statements(body_code: str) -> str:
    """Remove top-level ``X_train, X_test, ... = train_test_split(...)``: mlplant performs the split."""
    try:
        tree = ast.parse(body_code)
    except SyntaxError:
        return body_code
    lines = body_code.splitlines()
    spans = [
        (node.lineno, node.end_lineno or node.lineno)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
        and _root_name(node.value.func) in {"train_test_split", "model_selection"}
        or (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "train_test_split")
    ]
    for start, end in sorted(spans, reverse=True):
        del lines[start - 1:end]
    return "\n".join(lines)


def _adapt_for_api(step: str, module_code: str, body_code: str, known: Optional[Set[str]] = None):
    """Rewrite notebook-extracted code to be production API-compatible.

    Returns ``(module_code, body_code, return_var)``.
    """
    known = set(known or set()) | {"pd", "np"}
    return_var = "df"

    if step in {"preprocessing", "features"}:
        module_code, body_code, return_var = _adapt_transform_step(module_code, body_code, known)

    elif step == "train":
        body_code = _drop_split_statements(body_code)
        missing = [
            imp for cls, imp in _KNOWN_ESTIMATOR_IMPORTS.items()
            if re.search(rf"\b{cls}\b", body_code) and imp not in module_code
        ]
        if missing:
            module_code = "\n".join(missing) + ("\n\n" + module_code if module_code else "")
        body_code = re.sub(
            r"eval_set\s*=\s*\[\(X_val,\s*y_val\)\]",
            "eval_set=[(X_val, y_val)] if X_val is not None else None",
            body_code,
        )
        body_code = re.sub(
            r"eval_set\s*=\s*\(X_val,\s*y_val\)",
            "eval_set=(X_val, y_val) if X_val is not None else None",
            body_code,
        )
        body_code = re.sub(
            r"\b(CatBoost(?:Classifier|Regressor))\s*\(",
            r"\1(train_dir=_mlplant_catboost_dir(), ",
            body_code,
        )

    elif step == "evaluate":
        if _NOTEBOOK_MODEL_VAR.search(body_code):
            body_code = ""

    elif step in {"predict", "artifacts"}:
        # Notebook batch-inference / dump code must not run at API import time;
        # the artifact contract is owned by mlplant.
        body_code = ""

    return module_code, body_code, return_var


def resolve_missing_imports(module_code: str, body_code: str, notebook_imports: Dict[str, str]) -> str:
    """Prepend imports (from any notebook cell) for names the step uses but never binds."""
    if not notebook_imports:
        return module_code
    try:
        trees = [ast.parse(code) for code in (module_code, body_code) if code.strip()]
    except SyntaxError:
        return module_code
    loaded: Set[str] = set()
    bound: Set[str] = set(_defined_names(module_code)) | set(_defined_names(body_code))
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                (loaded if isinstance(node.ctx, ast.Load) else bound).add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bound.update(a.arg for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs)
    missing = sorted(
        {notebook_imports[name] for name in loaded - bound if name in notebook_imports and name not in _BUILTIN_NAMES}
    )
    missing = [stmt for stmt in missing if stmt not in module_code]
    if not missing:
        return module_code
    return "\n".join(missing) + ("\n\n" + module_code if module_code.strip() else "")


def _has_absolute_path_reference(code: str) -> bool:
    """Detect hardcoded absolute paths inside string literals."""
    return bool(re.search(r"""['"](?:[A-Za-z]:[\\/]|/(?:home|Users|mnt|data|tmp|var|opt|content|kaggle)\b)""", code))


def _build_warnings(parse_result, extra_requirements: List[str]) -> List[str]:
    warnings: List[str] = list(getattr(parse_result, "diagnostics", []) or [])

    if not parse_result.detected_steps:
        warnings.append("No annotated mlplant steps were detected in the notebook.")
    else:
        if "load_data" not in parse_result.detected_steps:
            warnings.append("No load_data step was detected; train_pipeline.py cannot train until one is added.")
        if "train" not in parse_result.detected_steps:
            warnings.append("No train step was detected; a default baseline model will be trained.")

    combined_code = "\n\n".join(parse_result.blocks.values())
    if combined_code and _has_absolute_path_reference(combined_code):
        warnings.append("Absolute file paths were detected in notebook code; prefer relative paths for portability.")

    return warnings


def _data_root_dir(parse_result) -> Path:
    """Folder that load_data's relative paths refer to: the source that defines load_data."""
    by_name = {s.name: Path(s.path) for s in parse_result.sources}
    for name in parse_result.step_sources.get("load_data", []):
        if name in by_name:
            return by_name[name].resolve().parent
    first = next((Path(s.path) for s in parse_result.sources if s.mode != "ignored"), None)
    first = first or (Path(parse_result.sources[0].path) if parse_result.sources else Path.cwd() / "x")
    return first.resolve().parent


def _relative_data_root(notebook_dir: Path, destination: Path) -> str:
    notebook_dir = Path(notebook_dir).resolve()
    try:
        return Path(os.path.relpath(notebook_dir, destination.resolve())).as_posix()
    except ValueError:  # different drives on Windows
        return notebook_dir.as_posix()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _generate_react_ui(env: Environment, destination: Path, base_context: dict) -> None:
    """Copy the UI scaffold; ``*.j2`` files are rendered, everything else is copied verbatim."""
    ui_root = destination / "ui"
    for source in sorted(UI_TEMPLATE_DIR.rglob("*")):
        if source.is_dir() or "__pycache__" in source.parts:
            continue
        relative = source.relative_to(UI_TEMPLATE_DIR)
        if source.suffix == ".j2":
            target = ui_root / relative.with_suffix("")
            template_name = "ui/" + relative.as_posix()
            _write_file(target, env.get_template(template_name).render(**base_context))
        else:
            target = ui_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_project(options: BuildOptions) -> Path:
    """Generate the project and return the output directory."""
    from mlplant.plugins import fire, load as load_plugins
    from mlplant.schema_gen import fields_from_predict_signature, infer_fields

    if options.plugins:
        load_plugins(options.plugins)

    if not options.sources:
        raise ValueError("No notebook or source was given.")
    clouds = [c.strip().lower() for c in options.clouds if c and c.strip()]
    unknown = sorted(set(clouds) - set(SUPPORTED_CLOUDS))
    if unknown:
        raise ValueError(f"Unsupported cloud(s): {', '.join(unknown)}. Choose from {', '.join(SUPPORTED_CLOUDS)}.")
    clouds = [c for c in SUPPORTED_CLOUDS if c in clouds]
    if clouds:
        options.docker = True  # every cloud target deploys the generated image
    parse_result = parse_sources(options.sources)
    parse_result.blocks, handoffs, handoff_notes = resolve_handoffs(parse_result.blocks)
    parse_result.diagnostics.extend(handoff_notes)
    destination = Path(options.output)
    env = _jinja_env()

    source_paths = [Path(s.path) for s in parse_result.sources]
    local_modules, module_warnings = find_local_modules(source_paths, parse_result.notebook_imports.values())
    extra_requirements = infer_requirements(list(parse_result.blocks.values()) + module_sources(local_modules))
    if "gcp" in clouds:
        extra_requirements = sorted(set(extra_requirements) | {"google-cloud-storage>=2.16"})  # AIP_STORAGE_URI download
    warnings = _build_warnings(parse_result, extra_requirements) + module_warnings
    data_root_dir = _data_root_dir(parse_result)
    used_sources = [s.name for s in parse_result.sources if s.mode != "ignored"]
    sources_label = used_sources[0] if len(used_sources) == 1 else f"{len(used_sources)} sources ({', '.join(used_sources)})"

    if options.mode == "strict" and warnings:
        raise ValueError("Strict mode blocked the build due to warnings: " + " | ".join(warnings))

    predict_code = parse_result.blocks.get("predict", "")
    predict_module, predict_body = split_module_body(predict_code)
    predict_entry = step_entrypoint("predict", predict_module, predict_body)
    custom_predict = bool(predict_entry)
    signature_fields, call_style = fields_from_predict_signature(predict_module, predict_entry or "predict")
    fields = infer_fields(parse_result, predict_entry or "predict")
    pipeline_options = {
        k: v for k, v in (parse_result.options or {}).items() if k in {"target", "task", "features", "exclude"}
    }

    base_context: Dict[str, Any] = {
        "project": options.project,
        "project_slug": _slug(options.project),
        "title": options.title,
        "api_version": options.api_version,
        "port": options.port,
        "workers": options.workers,
        "mlflow": options.mlflow,
        "mlflow_tracking_uri": options.mlflow_tracking_uri,
        "docker": options.docker,
        "ui": options.ui,
        "ci": options.ci,
        "detected_steps": parse_result.detected_steps,
        "extra_requirements": extra_requirements,
        "pipeline_options": pipeline_options,
        "custom_predict": custom_predict,
        "predict_entry": predict_entry,
        "predict_call_style": call_style if custom_predict else "none",
        "signature_contract": bool(signature_fields) and custom_predict,
        "fields": fields,
        "data_root": _relative_data_root(data_root_dir, destination),
        "notebook_name": sources_label,
        "mlplant_version": _mlplant_version(),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
        "clouds": clouds,
        "cloud_settings": {c: dict((options.cloud_settings or {}).get(c) or {}) for c in SUPPORTED_CLOUDS},
    }

    fire("pre_build", options=options, parse_result=parse_result)

    config_names = _defined_names(parse_result.blocks.get("config", ""))

    # 1. src/<step>.py for every pipeline step (missing steps get safe defaults).
    for step, filename in STEP_TO_FILENAME.items():
        code = parse_result.blocks.get(step, "")
        module_code, body_code = split_module_body(code) if code else ("", "")
        module_code, body_code, return_var = _adapt_for_api(step, module_code, body_code, config_names)
        if step not in {"artifacts"} and (module_code or body_code):
            module_code = resolve_missing_imports(module_code, body_code, parse_result.notebook_imports)
        entrypoint = step_entrypoint(step, module_code, body_code)
        content = env.get_template(f"{step}.py.j2").render(
            **base_context,
            code=code,
            module_code=module_code,
            body_code=body_code,
            return_var=return_var,
            entrypoint=entrypoint,
        )
        path = destination / "src" / filename
        _write_file(path, content)
        fire("post_step", step=step, path=path, content=content)

    # 1b. Local helper modules imported by the sources (never over generated modules).
    copied_modules = copy_local_modules(local_modules, destination / "src")

    # 2. mlplant-owned runtime modules.
    for template_name, relative in (
        ("settings.py.j2", "src/settings.py"),
        ("mlplant_runtime.py.j2", "src/mlplant_runtime.py"),
        ("pipeline.py.j2", "src/pipeline.py"),
        ("schemas.py.j2", "src/schemas.py"),
        ("main_api.py.j2", "main.py"),
        ("train_pipeline.py.j2", "train_pipeline.py"),
        ("requirements.txt.j2", "requirements.txt"),
        ("requirements_dev.txt.j2", "requirements-dev.txt"),
        ("test_api.py.j2", "tests/test_api.py"),
        ("project_readme.md.j2", "README.md"),
        ("env_example.j2", ".env.example"),
        ("project_gitignore.j2", ".gitignore"),
    ):
        _write_file(destination / relative, env.get_template(template_name).render(**base_context))

    # 3. Request payload blueprint (refined with real values after training).
    example_path = destination / "predict_request_example.json"
    if not example_path.exists() or not (destination / "artifacts" / "input_schema.json").exists():
        _write_file(example_path, json.dumps(_build_request_example(fields), indent=2, ensure_ascii=False) + "\n")

    # 4. Container + CI (optional).
    if options.docker:
        _write_file(destination / "Dockerfile", env.get_template("Dockerfile.j2").render(**base_context))
        _write_file(destination / ".dockerignore", env.get_template("dockerignore.j2").render(**base_context))
        _write_file(destination / "docker-compose.yml", env.get_template("docker_compose.yml.j2").render(**base_context))
        _write_file(destination / "docker-entrypoint.sh", env.get_template("docker_entrypoint.sh.j2").render(**base_context))

    # 4b. Cloud provisioning (Azure ML / Vertex AI / SageMaker).
    if clouds:
        _write_file(destination / "deploy" / "README.md", env.get_template("deploy/README.md.j2").render(**base_context))
        _write_file(destination / "deploy" / "_common.py", env.get_template("deploy/_common.py.j2").render(**base_context))
        for cloud in clouds:
            for template, target in (
                (f"deploy/{cloud}/deploy_{cloud}.py.j2", f"deploy/{cloud}/deploy_{cloud}.py"),
                (f"deploy/{cloud}/config.yaml.j2", f"deploy/{cloud}/config.yaml"),
                (f"deploy/{cloud}/requirements.txt.j2", f"deploy/{cloud}/requirements.txt"),
            ):
                _write_file(destination / target, env.get_template(template).render(**base_context))

    if options.ci == "github":
        _write_file(
            destination / ".github" / "workflows" / "mlplant-ci.yaml",
            env.get_template("github_workflow.yaml.j2").render(**base_context),
        )
    elif options.ci == "gitlab":
        _write_file(destination / ".gitlab-ci.yml", env.get_template("gitlab_ci.yaml.j2").render(**base_context))

    # 5. React UI (optional).
    if options.ui:
        _generate_react_ui(env, destination, base_context)

    build_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlplant_version": base_context["mlplant_version"],
        "mode": options.mode,
        "notebook": str(source_paths[0].resolve()) if source_paths else None,
        "sources": [
            {"file": s.name, "path": str(Path(s.path).resolve()), "mode": s.mode, "step": s.step, "cells": s.cells}
            for s in parse_result.sources
        ],
        "step_sources": parse_result.step_sources,
        "handoffs": [h.__dict__ for h in handoffs],
        "local_modules": copied_modules,
        "data_root": str(data_root_dir),
        "output": str(destination.resolve()),
        "detected_steps": parse_result.detected_steps,
        "options": pipeline_options,
        "custom_predict": custom_predict,
        "predict_call_style": base_context["predict_call_style"],
        "inferred_fields": [f.name for f in fields],
        "extra_requirements": extra_requirements,
        "warnings": warnings,
        "flags": {"docker": options.docker, "mlflow": options.mlflow, "ui": options.ui, "ci": options.ci, "clouds": clouds},
    }

    options.extra["build_report"] = build_report
    options.extra["data_root"] = str(data_root_dir)
    if options.emit_build_report:
        _write_file(destination / "mlplant_build_report.json", json.dumps(build_report, indent=2, ensure_ascii=False) + "\n")

    fire("post_build", destination=destination, options=options)
    return destination


def _mlplant_version() -> str:
    try:
        from mlplant import __version__
        return __version__
    except Exception:  # pragma: no cover - defensive
        return "0.0.0"
