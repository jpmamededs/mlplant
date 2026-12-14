"""schema_gen.py: Infers the API input contract (Pydantic fields) from notebook code.

Evidence, strongest first:

1. A typed ``def predict(sepal_length: float, ...)`` signature in the predict step
   (see :func:`fields_from_predict_signature`) — used verbatim as the contract.
2. ``mlplant.load_data(features=[...])`` option — explicit input column list.
3. Column accesses in load_data/preprocessing/features code (regex heuristics).

The *runtime* contract is refined after training: ``train_pipeline.py`` probes
which raw columns really influence the model input and writes
``artifacts/input_schema.json``, which the generated ``schemas.py`` prefers.
"""
from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from mlplant.parser import ParseResult

# df["col"]  / train_df['col'] / X["col"]
_COL_ACCESS_RE = re.compile(r"""(?:df|train_df|test_df|X)\[['"]([^'"]+)['"]\]""")

# df['col'] = ...  or  X['col'] = ...
_COL_ASSIGN_RE = re.compile(r"""^\s*(?:df|train_df|test_df|X)\[['"]([^'"]+)['"]\]\s*=""")

# pd.get_dummies(..., columns=['a', 'b'])
_DUMMIES_RE = re.compile(r"""pd\.get_dummies\([^)]*columns\s*=\s*\[([^\]]+)\]""")

# target_col = "target"
_TARGET_COL_ASSIGN_RE = re.compile(r"""\btarget_col\s*=\s*['\"]([^'\"]+)['\"]""")

# y = df['target']
_Y_FROM_DF_RE = re.compile(r"""\by\s*=\s*(?:df|train_df|test_df|X)\[['\"]([^'\"]+)['\"]\]""")

# train_df.pop('target')
_POP_TARGET_RE = re.compile(r"""(?:df|train_df|test_df|X)\.pop\(['\"]([^'\"]+)['\"]\)""")

_TYPE_PRIORITY = {
    "Any": 0,
    "bool": 1,
    "int": 2,
    "float": 3,
    "str": 4,
}


@dataclass
class FieldSpec:
    name: str
    python_name: str
    python_type: str = "float"
    required: bool = True
    default: Any = None


_ANNOTATION_TO_TYPE = {
    "float": "float", "int": "int", "bool": "bool", "str": "str",
    "np.float64": "float", "numpy.float64": "float", "np.int64": "int", "numpy.int64": "int",
}

# Parameter names meaning "the whole payload as a dict" rather than one field.
_PAYLOAD_PARAMS = {"data", "payload", "record", "row", "sample", "features", "inputs", "input_data", "x", "X"}


def fields_from_predict_signature(predict_code: str, name: str = "predict") -> Tuple[List[FieldSpec], str]:
    """Inspect ``def predict(...)`` and return ``(fields, call_style)``.

    ``call_style`` is ``"kwargs"`` when the function takes one typed parameter per
    input field (the fields become the API contract), ``"dict"`` when it takes a
    single payload parameter, and ``"none"`` when no predict function exists.
    """
    if not predict_code.strip():
        return [], "none"
    try:
        tree = ast.parse(predict_code)
    except SyntaxError:
        return [], "none"

    fn = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name),
        None,
    )
    if fn is None:
        return [], "none"

    params = [a for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs if a.arg not in {"self", "cls"}]
    if not params:
        return [], "dict"
    if len(params) == 1:
        ann = ast.unparse(params[0].annotation) if params[0].annotation is not None else ""
        if params[0].arg in _PAYLOAD_PARAMS or ann.lower().startswith(("dict", "typing.dict", "mapping", "pd.", "pandas.")) or not ann:
            return [], "dict"

    positional = fn.args.posonlyargs + fn.args.args
    defaults: Dict[str, Any] = {}
    for arg, default in zip(positional[len(positional) - len(fn.args.defaults):], fn.args.defaults):
        defaults[arg.arg] = default
    for arg, default in zip(fn.args.kwonlyargs, fn.args.kw_defaults):
        if default is not None:
            defaults[arg.arg] = default

    fields: List[FieldSpec] = []
    for arg in params:
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else "float"
        optional = ann.startswith(("Optional[", "typing.Optional[")) or ann.endswith("| None")
        base = re.sub(r"^(typing\.)?Optional\[(.*)\]$", r"\2", ann).replace("| None", "").strip()
        py_type = _ANNOTATION_TO_TYPE.get(base, "float" if base in {"", "Any"} else "str" if "str" in base else "float")
        spec = FieldSpec(name=arg.arg, python_name=arg.arg, python_type=py_type)
        if arg.arg in defaults:
            try:
                spec.default = ast.literal_eval(defaults[arg.arg])
            except (ValueError, SyntaxError):
                spec.default = None
            spec.required = False
        elif optional:
            spec.required = False
        fields.append(spec)
    return fields, "kwargs"


def _safe_python_name(raw: str) -> str:
    """Convert raw feature name into a valid Python identifier for Pydantic fields."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]", "_", raw)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "feature"
    if cleaned[0].isdigit():
        cleaned = f"f_{cleaned}"
    if keyword.iskeyword(cleaned) or cleaned in _RESERVED or cleaned.startswith("model_"):
        cleaned = f"{cleaned}_field"
    return cleaned


_RESERVED = {"copy", "dict", "json", "schema", "construct", "validate", "fields", "parse_obj", "parse_raw"}


def _merge_type(current: str, candidate: str) -> str:
    if _TYPE_PRIORITY[candidate] > _TYPE_PRIORITY[current]:
        return candidate
    return current


def _infer_type_from_line(line: str) -> str:
    line_lower = line.lower()

    if "astype(str" in line_lower or ".str." in line_lower:
        return "str"
    if "astype(bool" in line_lower:
        return "bool"
    if "astype(int" in line_lower:
        return "int"
    if "astype(float" in line_lower:
        return "float"

    if re.search(r"==\s*['\"]|!=\s*['\"]|in\s*\[[^\]]*['\"]", line):
        return "str"
    if re.search(r"\b(is_|has_|flag|ativo|enabled|bool)\b", line_lower):
        return "bool"

    if re.search(r"\+|\-|\*|/|\.clip\(|\.abs\(|\.log|\.sqrt|np\.", line):
        return "float"
    if re.search(r"[<>]=?\s*\d+|fillna\(\s*\d+", line_lower):
        return "float"

    return "Any"


def infer_fields(parse_result: ParseResult, predict_name: str = "predict") -> List[FieldSpec]:
    """Return the best available input contract for the generated API."""
    signature_fields, _style = fields_from_predict_signature(parse_result.blocks.get("predict", ""), predict_name)
    if signature_fields:
        return signature_fields

    explicit = (getattr(parse_result, "options", {}) or {}).get("features")
    if isinstance(explicit, (list, tuple)) and explicit:
        return _specs_from_names([str(c) for c in explicit], {}, set())

    return _infer_fields_from_code(parse_result)


def _specs_from_names(columns: List[str], field_types: Dict[str, str], categoricals: Set[str]) -> List[FieldSpec]:
    used_python_names: Set[str] = set()
    fields: List[FieldSpec] = []
    for col in columns:
        inferred = field_types.get(col, "float")
        if col in categoricals:
            inferred = "str"
        if inferred == "Any":
            inferred = "float"
        python_name = _safe_python_name(col)
        original = python_name
        suffix = 2
        while python_name in used_python_names:
            python_name = f"{original}_{suffix}"
            suffix += 1
        used_python_names.add(python_name)
        fields.append(FieldSpec(name=col, python_name=python_name, python_type=inferred))
    return fields


def _infer_fields_from_code(parse_result: ParseResult) -> List[FieldSpec]:
    field_types: Dict[str, str] = {}
    categoricals: Set[str] = set()
    required_columns: Set[str] = set()
    excluded_columns: Set[str] = set()

    for step in ("load_data", "features", "preprocessing"):
        code = parse_result.blocks.get(step, "")
        if not code.strip():
            continue

        for target in _TARGET_COL_ASSIGN_RE.findall(code):
            excluded_columns.add(target)

        for target in _Y_FROM_DF_RE.findall(code):
            excluded_columns.add(target)

        for target in _POP_TARGET_RE.findall(code):
            excluded_columns.add(target)

        for m in _DUMMIES_RE.finditer(code):
            for raw in re.split(r",\s*", m.group(1)):
                col = raw.strip().strip("'\"")
                if col:
                    categoricals.add(col)
                    required_columns.add(col)

        for line in code.splitlines():
            accesses = [m.group(1) for m in _COL_ACCESS_RE.finditer(line)]
            if not accesses:
                continue

            is_assignment = _COL_ASSIGN_RE.match(line)
            if is_assignment and len(accesses) > 1:
                # lhs is generated feature, rhs accesses are required request inputs.
                read_candidates = accesses[1:]
            elif is_assignment:
                read_candidates = []
            else:
                read_candidates = accesses

            line_type = _infer_type_from_line(line)
            for col in read_candidates:
                required_columns.add(col)
                current = field_types.get(col, "Any")
                field_types[col] = _merge_type(current, line_type)

    options = getattr(parse_result, "options", {}) or {}
    if isinstance(options.get("target"), str):
        excluded_columns.add(options["target"])
    for col in options.get("exclude") or []:
        excluded_columns.add(str(col))

    final_columns = sorted(col for col in required_columns if col not in excluded_columns)
    return _specs_from_names(final_columns, field_types, categoricals)
