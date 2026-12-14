"""
parser.py — Reads an annotated notebook and groups its cells into pipeline steps.

Annotation detection is AST based, so every form below is understood, with or
without keyword options::

    mlplant.load_data(target="species")   mp.train()            (import mlplant as mp)
    @mlplant.train                        @mlplant.load_data(target="y")
    mlplant.features                      # @mlplant.preprocessing
    Config() / @Config / # @Config        train()               (from mlplant import train)

A cell can also be annotated through Jupyter cell tags: ``mlplant:train``,
``mlplant-train`` or ``mlplant:skip``.

Sticky rule:
    A cell without an annotation inherits the step of the last annotated cell.
    ``mlplant.skip()`` excludes its cell *and* ends the sticky step, so
    exploratory cells after it are ignored until the next annotation.

Extraction rules:
    - ``def _():`` (anonymous wrapper) → its body is inlined and dedented.
    - ``def name(...):``                 → kept as a real function.
    - anything else                      → kept as-is (minus annotation lines).
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import nbformat

# Pipeline steps recognized by the framework, in execution order.
PIPELINE_ANNOTATIONS = [
    "config",
    "load_data",
    "preprocessing",
    "features",
    "train",
    "evaluate",
    "artifacts",
    "predict",
]

SKIP_STEP = "skip"
_ALL_STEPS = set(PIPELINE_ANNOTATIONS) | {SKIP_STEP}

# PascalCase aliases → canonical step name.
PASCAL_TO_STEP: Dict[str, str] = {
    "Config": "config",
    "LoadData": "load_data",
    "Preprocessing": "preprocessing",
    "Features": "features",
    "Train": "train",
    "Evaluate": "evaluate",
    "Artifacts": "artifacts",
    "Predict": "predict",
    "Skip": "skip",
}

# Options accepted inside annotation calls, e.g. mlplant.load_data(target="y").
KNOWN_OPTIONS = {"target", "task", "features", "exclude", "name"}


@dataclass(frozen=True)
class Annotation:
    step: str
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AnnotationContext:
    """Names that refer to mlplant in this notebook (module aliases + imported markers)."""

    module_aliases: Set[str] = field(default_factory=lambda: {"mlplant"})
    imported_markers: Dict[str, str] = field(default_factory=dict)  # local name -> step

    @classmethod
    def from_sources(cls, sources: Iterable[str]) -> "AnnotationContext":
        ctx = cls()
        for source in sources:
            for line in source.splitlines():
                m = re.match(r"^\s*import\s+mlplant\s+as\s+(\w+)\s*$", line)
                if m:
                    ctx.module_aliases.add(m.group(1))
                    continue
                m = re.match(r"^\s*from\s+mlplant\s+import\s+(.+)$", line)
                if m:
                    names = m.group(1).strip().strip("()")
                    for part in names.split(","):
                        bits = part.strip().split()
                        if not bits:
                            continue
                        original = bits[0]
                        local = bits[2] if len(bits) == 3 and bits[1] == "as" else original
                        step = PASCAL_TO_STEP.get(original, original)
                        if step in _ALL_STEPS:
                            ctx.imported_markers[local] = step
        return ctx


_DEFAULT_CTX = AnnotationContext()


def _resolve_marker(node: ast.AST, ctx: AnnotationContext) -> Optional[str]:
    """Return the step for ``mlplant.step`` / ``Step`` / imported marker names."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id in ctx.module_aliases:
            step = PASCAL_TO_STEP.get(node.attr, node.attr)
            return step if step in _ALL_STEPS else None
        return None
    if isinstance(node, ast.Name):
        if node.id in ctx.imported_markers:
            return ctx.imported_markers[node.id]
        return PASCAL_TO_STEP.get(node.id)
    return None


def parse_annotation(line: str, ctx: Optional[AnnotationContext] = None) -> Optional[Annotation]:
    """Return the :class:`Annotation` if *line* is an mlplant marker line, else None."""
    ctx = ctx or _DEFAULT_CTX
    text = line.strip()
    if not text:
        return None

    from_comment = False
    if text.startswith("#"):
        from_comment = True
        text = text.lstrip("#").strip()

    had_at = text.startswith("@")
    if had_at:
        text = text[1:].strip()

    candidates = list(ctx.module_aliases) + list(PASCAL_TO_STEP) + list(ctx.imported_markers)
    if not any(name in text for name in candidates):
        return None

    try:
        expr = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None

    call_keywords: List[ast.keyword] = []
    if isinstance(expr, ast.Call):
        if expr.args:
            return None
        call_keywords = list(expr.keywords)
        target = expr.func
    else:
        target = expr

    step = _resolve_marker(target, ctx)
    if step is None:
        return None

    # A comment such as "# Features" is prose, not an annotation: bare
    # PascalCase names inside comments need the explicit "@" prefix.
    if from_comment and isinstance(target, ast.Name) and not had_at and not call_keywords:
        if target.id in PASCAL_TO_STEP and target.id not in ctx.imported_markers:
            return None

    options: Dict[str, Any] = {}
    for kw in call_keywords:
        if kw.arg is None or kw.arg not in KNOWN_OPTIONS:
            continue
        try:
            options[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            continue
    return Annotation(step=step, options=options)


def _match_annotation_line(line: str, ctx: Optional[AnnotationContext] = None) -> Optional[str]:
    annotation = parse_annotation(line, ctx)
    return annotation.step if annotation else None


def is_annotation_line(line: str, ctx: Optional[AnnotationContext] = None) -> bool:
    return parse_annotation(line, ctx) is not None


def detect_annotation(code: str, ctx: Optional[AnnotationContext] = None) -> Optional[str]:
    """Return the step name if any line of the cell is a recognised annotation."""
    found = detect_annotation_full(code, ctx)
    return found.step if found else None


def detect_annotation_full(code: str, ctx: Optional[AnnotationContext] = None) -> Optional[Annotation]:
    for line in code.splitlines():
        annotation = parse_annotation(line, ctx)
        if annotation is not None:
            return annotation
    return None


def annotation_from_tags(tags: Iterable[str]) -> Optional[Annotation]:
    """Map Jupyter cell tags such as ``mlplant:train`` / ``mlplant-train`` to a step."""
    for tag in tags or []:
        m = re.fullmatch(r"mlplant[:\-_.](\w+)", str(tag).strip())
        if m:
            step = PASCAL_TO_STEP.get(m.group(1), m.group(1).lower())
            if step in _ALL_STEPS:
                return Annotation(step=step)
    return None


# ---------------------------------------------------------------------------
# Noise removal
# ---------------------------------------------------------------------------

# Visual-only statements stripped during extraction (matched on a statement's first line).
NOISE_PATTERNS = [
    re.compile(r"^\s*(import\s+(matplotlib|seaborn|plotly|IPython)|from\s+(matplotlib|seaborn|plotly|IPython))"),
    re.compile(r"^\s*import\s+mlplant(\s+as\s+\w+)?\s*$"),
    re.compile(r"^\s*from\s+mlplant\s+import\b"),
    re.compile(r"^\s*(plt\.|sns\.|px\.|fig\s*[,.=]|ax\s*[,.=]|axes\s*[,.=\[])"),
    re.compile(r"^\s*ax\w*\[?.*\]?\.(set|plot|bar|hist|scatter|tick|legend|axis|text|annotate)"),
    re.compile(r"^\s*\w*[Dd]isplay\.from_"),
    re.compile(r"^\s*display\s*\("),
    re.compile(r"^\s*print\s*\("),
    # Standalone EDA calls whose result is only displayed in Jupyter
    re.compile(r"^\s*[\w\[\].'\"]+\.(?:hist|head|tail|describe|info|boxplot|isnull|isna|plot|sample|nunique|unique)\s*\("),
    re.compile(r"^\s*[\w\[\].'\"]+\.value_counts\s*\("),
    re.compile(r"^\s*[\w\[\].'\"]+(?:\.[\w]+\([^)]*\))+\.(?:corr|head|tail|describe|sum|mean)\s*\(\s*\)\s*$"),
    re.compile(r"^\s*pd\.(?:Series|DataFrame)\s*\(.*\)\."),
]

# Notebook runtime directives that are valid in Jupyter but invalid in plain Python.
NOTEBOOK_RUNTIME_PATTERNS = [
    re.compile(r"^\s*%{1,2}\w+"),
    re.compile(r"^\s*!"),
]

_COMPOUND = (
    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor,
    ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try,
) + ((ast.TryStar,) if hasattr(ast, "TryStar") else ()) + ((ast.Match,) if hasattr(ast, "Match") else ())


def is_noise_line(line: str) -> bool:
    return any(p.match(line) for p in NOISE_PATTERNS)


def is_notebook_runtime_line(line: str) -> bool:
    return any(p.match(line) for p in NOTEBOOK_RUNTIME_PATTERNS)


def _is_display_only(node: ast.stmt) -> bool:
    """A bare ``df`` / ``df.shape`` / ``df['a']`` at statement level only displays output."""
    return isinstance(node, ast.Expr) and isinstance(node.value, (ast.Name, ast.Attribute, ast.Subscript, ast.Compare))


def _iter_statement_lists(tree: ast.AST):
    for node in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            value = getattr(node, attr, None)
            if isinstance(value, list) and value and isinstance(value[0], ast.stmt):
                yield value
        for handler in getattr(node, "handlers", []) or []:
            yield handler.body
        for case in getattr(node, "cases", []) or []:
            yield case.body


def clean_code(code: str) -> str:
    """Remove visual-noise statements and notebook magics from *code*.

    Works on whole statements (via the AST), so multi-line calls are removed in
    full, and a removed statement that was the only one in its block is replaced
    by ``pass`` — the result always stays valid Python when the input was.
    """
    if not code.strip():
        return code.strip()

    lines = code.splitlines()
    # Magics/shell lines are not Python: blank them before parsing.
    lines = ["" if is_notebook_runtime_line(line) else line for line in lines]
    source = "\n".join(lines)

    try:
        tree = ast.parse(source)
    except SyntaxError:
        cleaned = [line for line in lines if not is_noise_line(line)]
        return "\n".join(cleaned).strip()

    remove: Dict[int, Tuple[int, int, int]] = {}  # start line -> (end line, col, keep_pass)
    for body in _iter_statement_lists(tree):
        noisy = []
        for node in body:
            if isinstance(node, _COMPOUND):
                continue
            first = lines[node.lineno - 1] if node.lineno - 1 < len(lines) else ""
            if is_noise_line(first) or _is_display_only(node):
                noisy.append(node)
        if not noisy:
            continue
        everything_removed = len(noisy) == len(body)
        for idx, node in enumerate(noisy):
            needs_pass = everything_removed and idx == 0 and node.col_offset > 0
            remove[node.lineno] = (node.end_lineno or node.lineno, node.col_offset, int(needs_pass))

    out: List[str] = []
    skip_until = 0
    for number, line in enumerate(lines, 1):
        if number <= skip_until:
            continue
        if number in remove:
            end, col, keep_pass = remove[number]
            skip_until = end
            if keep_pass:
                out.append(" " * col + "pass")
            continue
        out.append(line)

    # Collapse runs of blank lines left behind by removals.
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_module_body(code: str) -> tuple:
    """Split *code* into (module_defs, body_statements).

    Top-level ``def`` / ``class`` / ``import`` nodes are hoisted to module scope;
    everything else can be safely indented inside a template's wrapper function.
    Falls back to ("", code) when the source cannot be parsed.
    """
    if not code.strip():
        return "", ""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "", code

    lines = code.splitlines()
    imports: List[str] = []
    definitions: List[str] = []
    body_parts: List[str] = []

    for node in tree.body:
        start = node.lineno
        decorators = getattr(node, "decorator_list", None) or []
        if decorators:
            start = min(start, min(d.lineno for d in decorators))
        chunk = "\n".join(lines[start - 1: node.end_lineno])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if chunk not in imports:
                imports.append(chunk)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            definitions.append(chunk)
        else:
            body_parts.append(chunk)

    module_parts = (["\n".join(imports)] if imports else []) + definitions
    return "\n\n\n".join(module_parts), "\n".join(body_parts)


# ---------------------------------------------------------------------------
# Cell extraction
# ---------------------------------------------------------------------------

_ANON_CALL = re.compile(r"^\s*_\s*\(\s*\)\s*$")


def _inline_anonymous_wrappers(code: str) -> str:
    """Replace every top-level ``def _():`` with its dedented body."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    lines = code.splitlines()
    wrappers = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_"
    ]
    if not wrappers:
        return code

    out: List[str] = []
    cursor = 1
    for node in wrappers:
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        out.extend(lines[cursor - 1: start - 1])
        body_start = node.body[0].lineno
        # Keep a docstring-free body; dedent relative to the def.
        body_lines = lines[body_start - 1: node.end_lineno]
        if isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                and isinstance(node.body[0].value.value, str) and len(node.body) > 1:
            body_lines = lines[node.body[1].lineno - 1: node.end_lineno]
        out.extend(textwrap.dedent("\n".join(body_lines)).splitlines())
        cursor = node.end_lineno + 1
    out.extend(lines[cursor - 1:])
    return "\n".join(line for line in out if not _ANON_CALL.match(line))


def extract_code(source: str, has_annotation: bool, ctx: Optional[AnnotationContext] = None) -> str:
    """Extract the meaningful code from a cell.

    Annotation lines are removed, anonymous ``def _():`` wrappers are inlined and
    named functions are preserved verbatim.
    """
    if not has_annotation:
        return source.strip()

    kept = [line for line in source.splitlines() if not is_annotation_line(line, ctx)]
    code = "\n".join(kept).strip("\n")
    code = textwrap.dedent(code)
    return _inline_anonymous_wrappers(code).strip()


# ---------------------------------------------------------------------------
# Notebook parsing
# ---------------------------------------------------------------------------

class ParseResult:
    """Notebook analysis output: ``{step -> consolidated code}`` plus metadata."""

    def __init__(
        self,
        blocks: Dict[str, str],
        metadata: Dict,
        diagnostics: Optional[List[str]] = None,
        options: Optional[Dict[str, Any]] = None,
        step_options: Optional[Dict[str, Dict[str, Any]]] = None,
        cell_map: Optional[Dict[str, List[int]]] = None,
        notebook_imports: Optional[Dict[str, str]] = None,
        sources: Optional[List["SourceInfo"]] = None,
        step_sources: Optional[Dict[str, List[str]]] = None,
    ):
        self.blocks = blocks
        self.metadata = metadata
        self.diagnostics = diagnostics or []
        self.options: Dict[str, Any] = options or {}
        self.step_options: Dict[str, Dict[str, Any]] = step_options or {}
        self.cell_map: Dict[str, List[int]] = cell_map or {}
        # bound name -> import statement, from every code cell (annotated or not)
        self.notebook_imports: Dict[str, str] = notebook_imports or {}
        # every source file read, in order, and how its step was decided
        self.sources: List[SourceInfo] = sources or []
        # step -> source files (by name) that contributed code to it
        self.step_sources: Dict[str, List[str]] = step_sources or {}
        self.detected_steps: List[str] = [step for step in PIPELINE_ANNOTATIONS if step in blocks]

    def __repr__(self) -> str:
        return f"ParseResult(steps={self.detected_steps}, options={self.options})"


_NOISE_IMPORT_ROOTS = {"matplotlib", "seaborn", "plotly", "IPython", "mlplant"}


def collect_imports(sources: Iterable[str]) -> Dict[str, str]:
    """Map every name bound by a top-level import in *sources* to its import statement."""
    found: Dict[str, str] = {}
    for source in sources:
        code = "\n".join("" if is_notebook_runtime_line(line) else line for line in source.splitlines())
        try:
            tree = ast.parse(code)
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in _NOISE_IMPORT_ROOTS:
                        continue
                    bound = alias.asname or alias.name.split(".")[0]
                    stmt = f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    found.setdefault(bound, stmt)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                if node.module.split(".")[0] in _NOISE_IMPORT_ROOTS:
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    stmt = f"from {node.module} import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
                    found.setdefault(bound, stmt)
    return found


# ---------------------------------------------------------------------------
# Sources: notebooks and percent-format scripts, one or many
# ---------------------------------------------------------------------------

SOURCE_SUFFIXES = {".ipynb", ".py"}
_SKIP_DIRS = {".ipynb_checkpoints", "__pycache__", "node_modules", ".venv", "venv", "env", ".git",
              "site-packages", "dist", "build", "output", "artifacts"}
_PY_CELL_MARKER = re.compile(r"^\s*#\s*(%%|In\[\s*\d*\s*\]:)")

# Filename keywords → step. "Strong" keywords decide on their own; "weak" ones
# (model, data, score…) only count when no strong keyword matches. When several
# steps match, the one named first in the file name wins: 01_load_train_data → load_data.
FILENAME_STRONG_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "skip": ("eda", "explor", "analysis", "analise", "scratch", "sandbox", "playground", "draft", "rascunho", "viz", "visual", "plot"),
    "config": ("config", "settings", "params", "constants", "constantes"),
    "load_data": ("load", "ingest", "extract", "carga", "carregamento"),
    "preprocessing": ("preprocess", "prep", "clean", "limpeza", "wrangl", "tratamento"),
    "features": ("feature", "engineer"),
    "train": ("train", "treino", "treinamento", "fit", "tuning", "hyperparam"),
    "evaluate": ("eval", "metric", "valid", "avalia"),
    "predict": ("predict", "inference", "infer", "serving", "predicao", "previsao"),
}
FILENAME_WEAK_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "train": ("model", "modelo", "modelagem"),
    "load_data": ("data", "dados", "read", "import", "source"),
    "features": ("transform", "fe"),
    "evaluate": ("score", "test"),
}


@dataclass
class SourceCell:
    file: Path
    index: int
    source: str
    tags: List[str] = field(default_factory=list)


@dataclass
class SourceInfo:
    path: str
    name: str
    mode: str          # "annotated" | "filename" | "ignored"
    step: Optional[str] = None
    cells: int = 0


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _has_marker_text(path: Path) -> bool:
    try:
        return "mlplant" in path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def discover_sources(inputs: Sequence[str | Path]) -> List[Path]:
    """Expand files, folders and glob patterns into an ordered list of source files.

    Argument order is kept; inside a folder (searched recursively, skipping
    checkpoints, virtualenvs and build output) files are naturally sorted. In
    folders, ``.py`` files count as sources only if they mention mlplant — other
    ``.py`` files are helper modules.
    """
    found: List[Path] = []
    for raw in inputs:
        raw = str(raw)
        if any(ch in raw for ch in "*?["):
            import glob as _glob
            matches = [Path(m) for m in _glob.glob(raw, recursive=True)]
            candidates = sorted((m for m in matches if m.is_file() and m.suffix in SOURCE_SUFFIXES), key=_natural_key)
        else:
            path = Path(raw)
            if not path.exists():
                raise FileNotFoundError(f"Source not found: {path}")
            if path.is_dir():
                candidates = []
                for item in path.rglob("*"):
                    if any(part in _SKIP_DIRS or part.startswith(".") for part in item.relative_to(path).parts[:-1]):
                        continue
                    if item.is_file() and item.suffix == ".ipynb" and not item.name.startswith("."):
                        candidates.append(item)
                    elif item.is_file() and item.suffix == ".py" and _has_marker_text(item):
                        candidates.append(item)
                candidates.sort(key=lambda p: [_natural_key(Path(part)) for part in p.relative_to(path).parts])
            else:
                candidates = [path]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in [f.resolve() for f in found]:
                found.append(candidate)
    if not found:
        raise FileNotFoundError("No notebooks (.ipynb) or annotated scripts (.py) were found in: " + ", ".join(map(str, inputs)))
    return found


def load_source_cells(path: Path) -> Tuple[List[SourceCell], Dict[str, Any]]:
    """Code cells of a notebook, or of a ``# %%`` percent-format script."""
    if path.suffix == ".ipynb":
        notebook = nbformat.read(str(path), as_version=4)
        cells = [
            SourceCell(path, i, cell.source or "", list(cell.get("metadata", {}).get("tags", []) or []))
            for i, cell in enumerate(notebook.cells)
            if cell.cell_type == "code"
        ]
        return cells, dict(notebook.metadata)

    text = path.read_text(encoding="utf-8")
    chunks: List[List[str]] = [[]]
    for line in text.splitlines():
        if _PY_CELL_MARKER.match(line):
            chunks.append([])
            if "[markdown]" in line:
                chunks[-1].append("#__markdown__")
            continue
        chunks[-1].append(line)
    cells = []
    for i, chunk in enumerate(chunks):
        body = "\n".join(chunk).strip("\n")
        if not body.strip() or body.startswith("#__markdown__"):
            continue
        cells.append(SourceCell(path, i, body))
    return cells, {}


def infer_step_from_filename(path: Path) -> Optional[str]:
    """Step suggested by a file name such as ``03_feature_engineering.ipynb`` (or None)."""
    tokens = [t for t in re.split(r"[^a-z]+", path.stem.lower()) if t]
    for table in (FILENAME_STRONG_KEYWORDS, FILENAME_WEAK_KEYWORDS):
        for token in tokens:  # first matching word in the name wins
            for step, keywords in table.items():
                if any(token == k or (len(k) > 3 and k in token) for k in keywords):
                    return step
    return None


def parse_notebook(notebook_path: str | Path) -> ParseResult:
    """Parse a single notebook (or script). See :func:`parse_sources`."""
    return parse_sources([notebook_path])


def parse_sources(inputs: Sequence[str | Path]) -> ParseResult:
    """Read one or many notebooks/scripts and group their code by pipeline step.

    Sticky annotations reset at every file boundary. With two or more sources, a
    file without any annotation takes its step from its file name (or is ignored
    when the name signals exploration or matches no step).
    """
    paths = discover_sources(inputs)
    multi = len(paths) > 1

    step_blocks: Dict[str, List[str]] = defaultdict(list)
    cell_map: Dict[str, List[Any]] = defaultdict(list)
    step_sources: Dict[str, List[str]] = defaultdict(list)
    step_options: Dict[str, Dict[str, Any]] = defaultdict(dict)
    options: Dict[str, Any] = {}
    diagnostics: List[str] = []
    sources: List[SourceInfo] = []
    all_cells: List[SourceCell] = []
    metadata: Dict[str, Any] = {}
    stripped_runtime_cells = 0

    for path in paths:
        cells, file_meta = load_source_cells(path)
        metadata = metadata or file_meta
        all_cells.extend(cells)
        ctx = AnnotationContext.from_sources(c.source for c in cells)

        annotated = any(
            detect_annotation_full(c.source, ctx) is not None or annotation_from_tags(c.tags) is not None for c in cells
        )
        info = SourceInfo(path=str(path), name=path.name, mode="annotated", cells=len(cells))
        current_step: Optional[str] = None  # sticky state never crosses files
        if not annotated:
            inferred = infer_step_from_filename(path) if multi else None
            if inferred is None or inferred == SKIP_STEP:
                info.mode = "ignored"
                sources.append(info)
                if multi:
                    reason = "exploration notebook" if inferred == SKIP_STEP else "no annotations and no step keyword in its name"
                    diagnostics.append(f"{path.name}: ignored ({reason}).")
                continue
            info.mode, info.step, current_step = "filename", inferred, inferred
            diagnostics.append(f"{path.name}: no annotations; using step '{inferred}' from its file name.")
        sources.append(info)

        for cell in cells:
            source = cell.source
            if not source.strip():
                continue
            if all(
                not line.strip() or re.match(r"^\s*(import\s+mlplant(\s+as\s+\w+)?|from\s+mlplant\s+import\b.*)\s*$", line)
                for line in source.splitlines()
            ):
                continue

            annotation = detect_annotation_full(source, ctx)
            has_inline_annotation = annotation is not None
            if annotation is None:
                annotation = annotation_from_tags(cell.tags)

            if annotation is not None:
                if annotation.step == SKIP_STEP:
                    current_step = None
                    continue
                current_step = annotation.step
                if annotation.options:
                    step_options[current_step].update(annotation.options)
                    options.update(annotation.options)
            elif current_step is None:
                continue

            code = extract_code(source, has_inline_annotation, ctx)
            if any(is_notebook_runtime_line(line) for line in code.splitlines()):
                stripped_runtime_cells += 1
            cleaned = clean_code(code)
            if cleaned:
                step_blocks[current_step].append(cleaned)
                cell_map[current_step].append(f"{path.name}:{cell.index}" if multi else cell.index)
                if path.name not in step_sources[current_step]:
                    step_sources[current_step].append(path.name)

    consolidated_blocks = {step: "\n\n".join(fragments) for step, fragments in step_blocks.items()}

    if stripped_runtime_cells:
        diagnostics.append(
            f"Notebook runtime directives (%/! lines) were removed from {stripped_runtime_cells} cell(s)."
        )
    for step, code in consolidated_blocks.items():
        try:
            ast.parse(code)
        except SyntaxError as exc:
            diagnostics.append(f"Step '{step}' does not parse as Python after extraction: {exc.msg} (line {exc.lineno}).")

    return ParseResult(
        blocks=consolidated_blocks,
        metadata=metadata,
        diagnostics=diagnostics,
        options=options,
        step_options=dict(step_options),
        cell_map=dict(cell_map),
        notebook_imports=collect_imports(c.source for c in all_cells),
        sources=sources,
        step_sources=dict(step_sources),
    )
