"""local_modules.py — Ship helper modules imported by the notebooks with the project.

``from utils import clean_columns`` works in Jupyter because ``utils.py`` sits
next to the notebook. The generated project needs its own copy under ``src/``
(which is on ``sys.path`` for training and serving).
"""
from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

from mlplant.deps import import_roots

# Module names owned by the generated project; a local module with one of these
# names would shadow (or be shadowed by) generated code.
GENERATED_MODULES = {
    "config", "data_loader", "preprocessing", "features", "trainer", "evaluate", "artifacts",
    "predict", "pipeline", "schemas", "settings", "mlplant_runtime", "main", "train_pipeline",
}
_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".ipynb_checkpoints")


def _roots_from_statements(statements: Iterable[str]) -> Set[str]:
    roots = set()
    for stmt in statements:
        m = re.match(r"^\s*(?:from|import)\s+([A-Za-z_]\w*)", stmt)
        if m:
            roots.add(m.group(1))
    return roots


def _locate(name: str, search_dirs: List[Path]) -> Path | None:
    for directory in search_dirs:
        module = directory / f"{name}.py"
        package = directory / name / "__init__.py"
        if module.is_file():
            return module
        if package.is_file():
            return package.parent
    return None


def _module_code(path: Path) -> str:
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="ignore")
    return "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in path.rglob("*.py"))


def find_local_modules(source_paths: Iterable[Path], import_statements: Iterable[str]) -> Tuple[Dict[str, Path], List[str]]:
    """Local modules (recursively) imported by the sources. Returns ``(modules, warnings)``."""
    source_paths = [Path(p).resolve() for p in source_paths]
    search_dirs: List[Path] = []
    for path in source_paths:
        if path.parent not in search_dirs:
            search_dirs.append(path.parent)
    source_files = {p for p in source_paths}

    modules: Dict[str, Path] = {}
    warnings: List[str] = []
    pending = sorted(_roots_from_statements(import_statements))
    seen: Set[str] = set()
    while pending:
        name = pending.pop(0)
        if name in seen:
            continue
        seen.add(name)
        location = _locate(name, search_dirs)
        if location is None or location.resolve() in source_files:
            continue
        if name in GENERATED_MODULES:
            warnings.append(
                f"Local module '{name}' ({location.name}) has the same name as a generated module and was not "
                f"copied; rename it (e.g. '{name}_utils') so the API can import it."
            )
            continue
        modules[name] = location
        pending.extend(sorted(import_roots(_module_code(location)) - seen))
    return modules, warnings


def copy_local_modules(modules: Dict[str, Path], src_dir: Path) -> List[str]:
    """Copy modules into the generated ``src/``; returns the copied names."""
    src_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name, location in modules.items():
        if location.is_file():
            shutil.copyfile(location, src_dir / location.name)
        else:
            target = src_dir / location.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(location, target, ignore=_IGNORE)
        copied.append(name)
    return copied


def module_sources(modules: Dict[str, Path]) -> List[str]:
    """Source text of the modules (used to infer their pip requirements)."""
    out = []
    for location in modules.values():
        code = _module_code(location)
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        out.append(code)
    return out
