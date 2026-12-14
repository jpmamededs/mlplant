"""handoff.py — Turn file hand-offs between notebooks into in-memory data flow.

Stage notebooks usually talk through files::

    01_load_data.ipynb    df.to_parquet("data/interim/clean.parquet")
    03_features.ipynb     df = pd.read_parquet("data/interim/clean.parquet")
    04_train.ipynb        df = pd.read_parquet("data/interim/features.parquet")
                          X, y = df.drop(columns="price"), df["price"]

In the generated project these steps are functions chained in memory by
``pipeline.prepare()``, so such I/O must disappear: kept as-is, the features
step would read the training file on every API request.

Rules (top-level statements of each step):

* writes (``.to_parquet/.to_csv/...``, ``joblib.dump``, ``pickle.dump``,
  ``np.save``) are removed from every pipeline step;
* a read of a path written by another source becomes ``<var> = df`` in
  preprocessing/features, an alias of the writer's variable inside the same
  step, and is removed in train/evaluate together with the statements that
  re-derive ``X``/``y`` from it (mlplant provides the split);
* a preprocessing/features step whose only input is a file read is treated as
  a hand-off even when the writer is not among the sources.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Dict, List, Optional, Set, Tuple

READ_FUNCS = {
    "read_csv", "read_parquet", "read_pickle", "read_feather", "read_json", "read_excel",
    "read_table", "read_orc", "read_hdf", "load",
}
WRITE_METHODS = {"to_csv", "to_parquet", "to_pickle", "to_feather", "to_json", "to_excel", "to_hdf", "to_orc"}
DUMP_OWNERS = {"joblib", "pickle", "np", "numpy"}
DUMP_FUNCS = {"dump", "save", "savetxt", "savez"}
PATH_KEYWORDS = ("path", "path_or_buf", "filepath_or_buffer", "fname", "filename", "excel_writer", "file")

TRANSFORM_STEPS = {"preprocessing", "features"}
MODEL_STEPS = {"train", "evaluate"}
CLEANED_STEPS = {"load_data", "preprocessing", "features", "train", "evaluate", "predict"}
SPLIT_NAMES = {
    "X", "y", "X_train", "X_test", "X_val", "X_valid", "y_train", "y_test", "y_val", "y_valid",
    "features", "target", "labels",
}


@dataclass
class Handoff:
    path: str
    writer_step: Optional[str]
    reader_step: str
    action: str  # "frame" | "alias" | "removed"


def _norm(path: str) -> str:
    text = path.replace("\\", "/").strip()
    return str(PurePosixPath(text)).lstrip("./") if text else text


def _path_arg(call: ast.Call) -> Optional[str]:
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return _norm(call.args[0].value)
    for kw in call.keywords:
        if kw.arg in PATH_KEYWORDS and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            return _norm(kw.value.value)
    return None


def _write_info(node: ast.stmt) -> Optional[Tuple[Optional[str], Optional[str]]]:
    """(path, written variable) if *node* is a file write statement."""
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return None
    call = node.value
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in WRITE_METHODS:
        var = func.value.id if isinstance(func.value, ast.Name) else None
        return _path_arg(call), var
    if (
        isinstance(func, ast.Attribute) and func.attr in DUMP_FUNCS
        and isinstance(func.value, ast.Name) and func.value.id in DUMP_OWNERS
    ):
        path = None
        for arg in call.args[1:]:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                path = _norm(arg.value)
        obj = call.args[0].id if call.args and isinstance(call.args[0], ast.Name) else None
        return path, obj
    return None


def _read_info(node: ast.stmt) -> Optional[Tuple[str, Optional[str]]]:
    """(target variable, path) if *node* is ``name = <reader>(...)``."""
    if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
        return None
    call = node.value
    if not isinstance(call, ast.Call):
        return None
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
    if name not in READ_FUNCS:
        return None
    if name == "load" and not (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in {"joblib", "pickle"}):
        return None
    return node.targets[0].id, _path_arg(call)


def _names(node: ast.AST, ctx) -> Set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx)}


def collect_writes(blocks: Dict[str, str]) -> Dict[str, Tuple[str, Optional[str]]]:
    """path -> (step, variable) for every top-level write in the pipeline steps."""
    writes: Dict[str, Tuple[str, Optional[str]]] = {}
    for step, code in blocks.items():
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            info = _write_info(node)
            if info and info[0]:
                writes.setdefault(info[0], (step, info[1]))
    return writes


def _rewrite(code: str, edits: List[Tuple[int, int, Optional[str]]]) -> str:
    lines = code.splitlines()
    for start, end, replacement in sorted(edits, key=lambda e: e[0], reverse=True):
        lines[start - 1:end] = [replacement] if replacement is not None else []
    return "\n".join(lines)


def resolve_handoffs(blocks: Dict[str, str]) -> Tuple[Dict[str, str], List[Handoff], List[str]]:
    """Return ``(new_blocks, handoffs, diagnostics)``."""
    from mlplant.builder import free_frame_variables  # local import: builder imports this module

    writes = collect_writes(blocks)
    handoffs: List[Handoff] = []
    diagnostics: List[str] = []
    result = dict(blocks)

    for step, code in blocks.items():
        if step not in CLEANED_STEPS:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue

        edits: List[Tuple[int, int, Optional[str]]] = []
        handoff_vars: Set[str] = set()
        replaced_read = False
        first_unmatched_read: Optional[Tuple[ast.stmt, str]] = None

        for node in tree.body:
            end = node.end_lineno or node.lineno
            if _write_info(node):
                edits.append((node.lineno, end, None))
                continue

            read = _read_info(node)
            if read:
                target, path = read
                writer = writes.get(path) if path else None
                if writer is None:
                    if first_unmatched_read is None:
                        first_unmatched_read = (node, target)
                    continue
                writer_step, writer_var = writer
                if step in TRANSFORM_STEPS:
                    edits.append((node.lineno, end, None if target == "df" else f"{target} = df"))
                    handoffs.append(Handoff(path, writer_step, step, "frame"))
                    replaced_read = True
                elif step in MODEL_STEPS or step == "predict":
                    edits.append((node.lineno, end, None))
                    handoff_vars.add(target)
                    handoffs.append(Handoff(path, writer_step, step, "removed"))
                elif writer_step == step and writer_var and writer_var != target:
                    edits.append((node.lineno, end, f"{target} = {writer_var}"))
                    handoffs.append(Handoff(path, writer_step, step, "alias"))
                continue

            # train/evaluate: drop statements that re-derive the frame / X / y from a hand-off
            if handoff_vars and step in MODEL_STEPS and isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if _names(node, ast.Load) & handoff_vars:
                    targets = _names(node, ast.Store)
                    edits.append((node.lineno, end, None))
                    handoff_vars |= targets - SPLIT_NAMES

        # A transform step whose input is only a file read: the read is the hand-off.
        if step in TRANSFORM_STEPS and not replaced_read and first_unmatched_read is not None:
            node, target = first_unmatched_read
            lines = code.splitlines()
            rest = "\n".join(lines[: node.lineno - 1] + lines[(node.end_lineno or node.lineno):])
            imported = {
                (alias.asname or alias.name).split(".")[0]
                for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for alias in n.names
            }
            known = {"pd", "np", "pandas", "numpy", target} | imported
            if not free_frame_variables(rest, known=known):
                edits.append((node.lineno, node.end_lineno or node.lineno, None if target == "df" else f"{target} = df"))
                handoffs.append(Handoff(_read_info(node)[1] or "?", None, step, "frame"))
                diagnostics.append(
                    f"Step '{step}' starts by reading a file that no source writes; treated as the input "
                    "frame so the API never reads training files."
                )

        if edits:
            result[step] = _rewrite(code, edits)

    for h in handoffs:
        origin = f"from step '{h.writer_step}'" if h.writer_step else "(writer not among the sources)"
        diagnostics.append(f"Hand-off '{h.path}' {origin} -> '{h.reader_step}': {h.action} in memory.")
    return result, handoffs, diagnostics
