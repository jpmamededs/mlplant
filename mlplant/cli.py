"""
cli.py — mlplant command-line interface (Typer).

    mlplant init demo.ipynb                         # write an annotated example notebook
    mlplant init demo/ --multi                      # ...or a folder of stage notebooks
    mlplant inspect notebook.ipynb                  # show detected steps and options
    mlplant doctor notebook.ipynb                   # preflight diagnostics
    mlplant build notebook.ipynb -o api --docker --ui
    mlplant build notebooks/ -o api                 # several notebooks / scripts / globs
    mlplant serve api                               # run the generated API locally
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table

from mlplant import __version__
from mlplant.builder import BuildOptions, build_project
from mlplant.config_file import find_and_load
from mlplant.doctor import analyze_notebook, apply_fixes, export_fix_plan, merge_requirements, to_json
from mlplant.parser import discover_sources, parse_sources

app = typer.Typer(
    name="mlplant",
    help=(
        "[bold cyan]mlplant[/bold cyan] — turn annotated Jupyter notebooks into "
        "deploy-ready FastAPI projects.\n\n"
        "[dim]Annotate cells with [bold]mlplant.load_data(target=...)[/bold], "
        "[bold]mlplant.train()[/bold], etc., then run [bold]mlplant build[/bold].[/dim]"
    ),
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
)

console = Console()


def _can_encode(text: str) -> bool:
    encoding = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        text.encode(encoding)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


# Legacy Windows consoles (cp1252) cannot print these glyphs.
OK = "✓" if _can_encode("✓") else "OK"
ARROW = "→" if _can_encode("→") else "->"

_VALID_CI = {"", "github", "gitlab"}
_VALID_MODES = {"flex", "strict"}


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"mlplant [bold cyan]v{__version__}[/bold cyan]")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", "-v", help="Show version and exit.", callback=_version_callback, is_eager=True,
    ),
) -> None:
    pass


def _fail(message: str, code: int = 1) -> None:
    console.print(f"[bold red]Error:[/bold red] {message}")
    raise typer.Exit(code=code)


def _is_interactive() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:
        return False


def _run_python(args, cwd: Path, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )


SOURCES_HELP = (
    "Notebooks (.ipynb), [bold]# %%[/bold] scripts (.py), folders or glob patterns. "
    "Several sources are combined in order (e.g. one notebook per stage)."
)


def _resolve_sources(sources: Optional[List[str]]) -> List[str]:
    """CLI sources, or `notebooks:` from mlplant.yaml in the current folder."""
    sources = list(sources or [])
    if not sources:
        sources = [str(s) for s in (find_and_load(Path.cwd()).get("notebooks") or [])]
    if not sources:
        _fail("give at least one notebook, script or folder (or list `notebooks:` in mlplant.yaml).")
    try:
        discover_sources(sources)
    except FileNotFoundError as exc:
        _fail(str(exc))
    return sources


def _config_dir(sources: List[str]) -> Path:
    first = Path(sources[0])
    return first if first.is_dir() else first.parent


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------

@app.command("build")
def build(
    notebooks: Optional[List[str]] = typer.Argument(None, help=SOURCES_HELP, show_default=False),
    output: str = typer.Option("./output", "--output", "-o", help="Destination directory.", rich_help_panel="Output"),
    port: int = typer.Option(8000, "--port", help="Port the API listens on.", rich_help_panel="Output"),
    title: str = typer.Option("mlplant API", "--title", help="API title (Swagger / UI).", rich_help_panel="Output"),
    workers: int = typer.Option(1, "--workers", help="Uvicorn worker processes.", rich_help_panel="Output"),
    api_version: str = typer.Option("1.0.0", "--api-version", help="Version reported by the API.", rich_help_panel="Output"),
    docker: bool = typer.Option(False, "--docker", help="Generate Dockerfile, .dockerignore and docker-compose.yml.", rich_help_panel="Integrations"),
    mlflow: bool = typer.Option(False, "--mlflow", help="Track training runs with [bold]MLflow[/bold].", rich_help_panel="Integrations"),
    ci: str = typer.Option("", "--ci", metavar="PLATFORM", help="CI pipeline: [bold]github[/bold] | [bold]gitlab[/bold].", rich_help_panel="Integrations"),
    ui: bool = typer.Option(False, "--ui", help="Generate the React web UI (served by the API once built).", rich_help_panel="Integrations"),
    cloud: Optional[List[str]] = typer.Option(
        None, "--cloud", metavar="TARGET",
        help="Provision for [bold]azure[/bold] (Azure ML), [bold]gcp[/bold] (Vertex AI) or [bold]aws[/bold] (SageMaker): "
             "model registry, versioning, managed endpoint, MLflow/experiments. Repeatable.",
        rich_help_panel="Integrations",
    ),
    train_after_build: bool = typer.Option(True, "--train/--no-train", help="Run train_pipeline.py after generating.", rich_help_panel="Integrations"),
    mode: str = typer.Option("flex", "--mode", help="flex (best effort) or strict (fail on warnings).", rich_help_panel="Safety"),
    smoke_test: bool = typer.Option(False, "--smoke-test", help="Compile and import the generated app.", rich_help_panel="Safety"),
    emit_build_report: bool = typer.Option(True, "--build-report/--no-build-report", help="Write mlplant_build_report.json.", rich_help_panel="Safety"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Never prompt (assume yes).", rich_help_panel="Safety"),
):
    """Build a deploy-ready [bold]FastAPI[/bold] project from one or many annotated notebooks."""
    sources = _resolve_sources(notebooks)

    # mlplant.yaml values act as defaults; explicit CLI flags win.
    cfg = find_and_load(_config_dir(sources))
    output = output if output != "./output" else str(cfg.get("output", output))
    port = port if port != 8000 else int(cfg.get("port", port))
    title = title if title != "mlplant API" else str(cfg.get("title", title))
    workers = workers if workers != 1 else int(cfg.get("workers", workers))
    api_version = api_version if api_version != "1.0.0" else str(cfg.get("api_version", api_version))
    docker = docker or bool(cfg.get("docker", False))
    mlflow = mlflow or bool(cfg.get("mlflow", False))
    ui = ui or bool(cfg.get("ui", False))
    ci = (ci or str(cfg.get("ci", "") or "")).strip().lower()
    mode = (mode if mode != "flex" else str(cfg.get("mode", mode))).strip().lower()
    smoke_test = smoke_test or bool(cfg.get("smoke_test", False))
    if emit_build_report:
        emit_build_report = bool(cfg.get("build_report", True))

    cfg_cloud = cfg.get("cloud") or []
    clouds = [c.strip().lower() for c in (list(cloud or []) or ([cfg_cloud] if isinstance(cfg_cloud, str) else list(cfg_cloud)))]
    clouds = [part for c in clouds for part in c.split(",") if part]
    invalid = sorted(set(clouds) - {"azure", "gcp", "aws"})
    if invalid:
        _fail(f"--cloud must be azure, gcp or aws (got: {', '.join(invalid)}).")
    if clouds:
        docker = True

    if mode not in _VALID_MODES:
        _fail("--mode must be 'flex' or 'strict'.")
    if ci not in _VALID_CI:
        _fail("--ci must be 'github' or 'gitlab'.")
    if not 1 <= port <= 65535:
        _fail("--port must be between 1 and 65535.")
    if workers < 1:
        _fail("--workers must be >= 1.")

    label = Path(sources[0]).name if len(sources) == 1 else f"{len(sources)} inputs"
    console.print(Panel(f"[bold cyan]mlplant build[/bold cyan]  {label} {ARROW} {output}"))

    try:
        parse_result = parse_sources(sources)
    except Exception as exc:
        _fail(f"Could not parse the sources: {exc}")

    if not parse_result.detected_steps:
        if mode == "strict":
            _fail("strict mode: no mlplant annotations were found.")
        console.print("[yellow]Warning:[/yellow] no [bold]mlplant.*[/bold] annotations found in the notebook.")
        if not yes:
            if not _is_interactive():
                _fail("no annotations found (pass --yes to build anyway).")
            if Prompt.ask("Proceed with build anyway?", choices=["yes", "no"], default="no") == "no":
                console.print("[dim]Build cancelled.[/dim]")
                raise typer.Exit(code=0)

    options = BuildOptions(
        notebooks=sources,
        clouds=clouds,
        cloud_settings={c: dict(cfg.get(c) or {}) for c in ("azure", "gcp", "aws")},
        output=output,
        port=port,
        title=title,
        workers=workers,
        docker=docker,
        mlflow=mlflow,
        mlflow_tracking_uri=str(cfg.get("mlflow_tracking_uri", "http://localhost:5000")),
        ci=ci or None,
        ui=ui,
        mode=mode,
        emit_build_report=emit_build_report,
        api_version=api_version,
        project=str(cfg.get("project", "mlplant-api")),
        plugins=list(cfg.get("plugins", []) or []),
    )

    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console, transient=True) as progress:
        progress.add_task("Generating project...", total=None)
        try:
            destination = build_project(options)
        except Exception as exc:
            progress.stop()
            _fail(f"Build failed: {exc}")

    destination = Path(destination).resolve()
    console.print(f"[bold green]{OK}[/bold green] Project generated at [bold]{destination}[/bold]")
    report = options.extra.get("build_report") or {}
    console.print(f"  steps: {', '.join(report.get('detected_steps', [])) or 'none'}")
    if len(report.get("sources") or []) > 1:
        for step, files in (report.get("step_sources") or {}).items():
            console.print(f"  {step:<14} {ARROW} {', '.join(files)}")
    if report.get("local_modules"):
        console.print(f"  local modules copied: {', '.join(report['local_modules'])}")
    if report.get("options"):
        console.print(f"  options: {report['options']}")
    for warning in report.get("warnings") or []:
        console.print(f"  [yellow]![/yellow] {warning}")

    if smoke_test:
        check = _run_python(["-m", "compileall", "-q", "main.py", "train_pipeline.py", "src", "tests"], destination)
        if check.returncode != 0:
            console.print(check.stdout + check.stderr)
            _fail("smoke test failed: generated code does not compile.")
        check = _run_python(["-c", "import main; print(main.app.title)"], destination)
        if check.returncode != 0:
            console.print(check.stdout + check.stderr)
            _fail("smoke test failed: the FastAPI app cannot be imported.")
        console.print(f"[bold green]{OK}[/bold green] Smoke test passed (compiles and imports).")

    if not train_after_build:
        console.print("[yellow]Training skipped (--no-train).[/yellow] Run [bold]python train_pipeline.py[/bold] before serving.")
        _print_next_steps(destination, ui, docker, port)
        return

    env = os.environ.copy()
    env.setdefault("MLPLANT_ARTIFACTS_DIR", str(destination / "artifacts"))
    env.setdefault("PYTHONIOENCODING", "utf-8")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console, transient=True) as progress:
        progress.add_task("Training generated pipeline...", total=None)
        completed = _run_python(
            [str(destination / "train_pipeline.py"), "--data-root", str(options.extra.get("data_root") or Path.cwd())],
            cwd=destination,
            env=env,
        )

    if completed.stdout.strip():
        console.print(completed.stdout.strip(), markup=False, highlight=False)
    if completed.returncode != 0:
        stderr = completed.stderr or ""
        console.print(stderr.strip()[-4000:], markup=False, highlight=False)
        lowered = stderr.lower()
        if "filenotfounderror" in lowered or "no such file or directory" in lowered:
            console.print(
                "\n[bold yellow]Training skipped:[/bold yellow] dataset files were not found. The project was "
                "generated; fix the load_data paths (relative to the notebook folder) and run "
                "[bold]python train_pipeline.py[/bold]."
            )
            _print_next_steps(destination, ui, docker, port)
            return
        _fail("the generated training pipeline failed (see output above).")

    console.print(f"[bold green]{OK}[/bold green] Artifacts generated - the API is ready to serve predictions.")
    _print_next_steps(destination, ui, docker, port)


def _print_next_steps(destination: Path, ui: bool, docker: bool, port: int) -> None:
    lines = [f"cd {destination}", f"uvicorn main:app --port {port}      # or: mlplant serve {destination}"]
    for target in ("azure", "gcp", "aws"):
        if (destination / "deploy" / target).is_dir():
            lines.append(f"python deploy/{target}/deploy_{target}.py plan    # then: all")
    if ui:
        lines.append("cd ui && npm install && npm run dev     # UI with hot reload")
    if docker:
        lines.append("docker compose up --build")
    console.print(Panel("\n".join(lines), title="next steps", title_align="left", border_style="dim"))


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

@app.command("serve")
def serve(
    project: str = typer.Argument("./output", help="Generated project directory."),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="Port."),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes."),
):
    """Run a generated project locally with uvicorn."""
    directory = Path(project).resolve()
    if not (directory / "main.py").is_file():
        _fail(f"{directory} is not an mlplant project (main.py not found).")
    command = [sys.executable, "-m", "uvicorn", "main:app", "--host", host, "--port", str(port)]
    if reload:
        command.append("--reload")
    console.print(f"[bold cyan]Serving[/bold cyan] {directory} on http://{host}:{port}  (docs: /docs)")
    raise typer.Exit(code=subprocess.call(command, cwd=str(directory)))


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

@app.command("init")
def init(
    notebook: str = typer.Argument("mlplant_demo.ipynb", help="Where to write the example notebook (a folder with --multi)."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
    multi: bool = typer.Option(False, "--multi", help="Write a folder of stage notebooks + a helper module instead."),
):
    """Write an annotated example notebook (Iris, no download needed)."""
    from mlplant.examples import write_iris_notebook, write_iris_stage_notebooks

    if multi:
        folder = Path(notebook if notebook != "mlplant_demo.ipynb" else "mlplant_demo")
        if folder.exists() and any(folder.iterdir()) and not force:
            _fail(f"{folder} is not empty (use --force to overwrite).")
        written = write_iris_stage_notebooks(folder)
        console.print(f"[bold green]{OK}[/bold green] Stage notebooks written to [bold]{folder}[/bold]:")
        for name in written:
            console.print(f"  - {name}")
        console.print(f"  next: [bold]mlplant build {folder} --output ./api --ui[/bold]")
        return

    path = Path(notebook)
    if path.exists() and not force:
        _fail(f"{path} already exists (use --force to overwrite).")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_iris_notebook(str(path))
    console.print(f"[bold green]{OK}[/bold green] Example notebook written to [bold]{path}[/bold]")
    console.print(f"  next: [bold]mlplant build {path} --output ./api --ui --docker[/bold]")


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------

@app.command("inspect")
def inspect(notebooks: Optional[List[str]] = typer.Argument(None, help=SOURCES_HELP, show_default=False)):
    """Show the steps, options and contract mlplant detects, without generating files."""
    from mlplant.builder import split_module_body, step_entrypoint
    from mlplant.handoff import resolve_handoffs
    from mlplant.schema_gen import infer_fields

    sources = _resolve_sources(notebooks)
    result = parse_sources(sources)
    result.blocks, _handoffs, notes = resolve_handoffs(result.blocks)
    result.diagnostics.extend(notes)

    if len(result.sources) > 1:
        files = Table(title="Sources", title_justify="left")
        files.add_column("#", justify="right")
        files.add_column("file")
        files.add_column("step decided by")
        files.add_column("step")
        for i, src in enumerate(result.sources, 1):
            how = {"annotated": "annotations", "filename": "file name", "ignored": "ignored"}[src.mode]
            files.add_row(str(i), src.name, how, src.step or ("-" if src.mode == "ignored" else "per cell"))
        console.print(files)

    if not result.detected_steps:
        console.print("[yellow]No mlplant annotations found.[/yellow]")
        return

    table = Table(title="Detected steps", title_justify="left")
    table.add_column("step", style="green")
    table.add_column("sources" if len(result.sources) > 1 else "cells", overflow="fold")
    table.add_column("lines", justify="right")
    table.add_column("style")
    table.add_column("options")
    for step in result.detected_steps:
        module_code, body = split_module_body(result.blocks[step])
        entry = step_entrypoint(step, module_code, body)
        table.add_row(
            step,
            ", ".join(result.step_sources.get(step, [])) if len(result.sources) > 1
            else ", ".join(str(i) for i in result.cell_map.get(step, [])),
            str(len(result.blocks[step].splitlines())),
            f"function {entry}()" if entry else "inline code",
            ", ".join(f"{k}={v!r}" for k, v in result.step_options.get(step, {}).items()),
        )
    console.print(table)

    module_code, body = split_module_body(result.blocks.get("predict", ""))
    fields = infer_fields(result, step_entrypoint("predict", module_code, body) or "predict")
    if fields:
        console.print("[bold]Build-time input contract[/bold] (refined from data after training): "
                      + ", ".join(f"{f.name}:{f.python_type}" for f in fields))
    for message in result.diagnostics:
        console.print(f"[yellow]![/yellow] {message}")


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------

@app.command("doctor")
def doctor(
    notebooks: Optional[List[str]] = typer.Argument(None, help=SOURCES_HELP, show_default=False),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero when warnings or errors are found."),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
    export_fixes: str = typer.Option("", "--export-fixes", help="Write a JSON fix plan to this path."),
    write_requirements: str = typer.Option("", "--write-requirements", help="Merge inferred dependencies into this requirements file."),
    apply: bool = typer.Option(False, "--apply", help="Apply safe automatic fixes (dry-run by default)."),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Preview fixes without writing files."),
):
    """Run preflight diagnostics on one or many notebooks before building."""
    sources = _resolve_sources(notebooks)
    paths = discover_sources(sources)
    path = paths[0]
    if apply and len(paths) > 1:
        _fail("--apply edits a single notebook; run it on one file at a time.")

    try:
        report = analyze_notebook(paths if len(paths) > 1 else path)
    except Exception as exc:
        _fail(f"doctor failed: {exc}")

    if as_json:
        print(to_json(report))
    else:
        summary = report.get("summary", {})
        console.print(Panel("[bold cyan]mlplant doctor[/bold cyan]"))
        console.print(f"Notebook: {report.get('notebook')}")
        console.print("Detected steps: " + (", ".join(report.get("detected_steps", [])) or "none"))
        console.print(
            f"Summary: errors={summary.get('errors', 0)} warnings={summary.get('warnings', 0)} info={summary.get('info', 0)}"
        )
        optional_deps = report.get("inferred_optional_dependencies", [])
        if optional_deps:
            console.print("\n[bold]Inferred optional dependencies:[/bold]")
            for dep in optional_deps:
                console.print(f"  - {dep}")
        issues = report.get("issues", [])
        if issues:
            console.print("\n[bold]Issues:[/bold]")
            colors = {"error": "red", "warning": "yellow", "info": "cyan"}
            for issue in issues:
                severity = issue.get("severity") or "info"
                console.print(
                    f"  [{colors.get(severity, 'white')}]{severity.upper()}[/] {issue.get('code')}: {issue.get('message')}"
                )
                if issue.get("hint"):
                    console.print(f"    [dim]hint: {issue['hint']}[/dim]")
        else:
            console.print("\n[bold green]No issues detected.[/bold green]")

    if export_fixes:
        try:
            exported = export_fix_plan(report, export_fixes)
        except Exception as exc:
            _fail(f"could not export fix plan: {exc}")
        console.print(f"[bold green]{OK}[/bold green] Fix plan exported: {exported}")

    if write_requirements:
        try:
            merged = merge_requirements(write_requirements, report.get("inferred_optional_dependencies", []) or [])
        except Exception as exc:
            _fail(f"could not merge requirements: {exc}")
        console.print(f"[bold green]{OK}[/bold green] Requirements updated: {merged.get('path')}")
        for dep in merged.get("added", []):
            console.print(f"  + {dep}")

    if apply:
        requirements_target = write_requirements
        if not requirements_target:
            default_requirements = path.resolve().parent / "requirements.txt"
            if default_requirements.exists():
                requirements_target = str(default_requirements)
        try:
            result = apply_fixes(path, report, dry_run=dry_run, requirements_path=requirements_target or None)
        except Exception as exc:
            _fail(f"could not apply fixes: {exc}")
        changes = result.get("changes", {})
        console.print(f"\n[bold cyan]Doctor apply ({'DRY-RUN' if dry_run else 'APPLIED'})[/bold cyan]")
        console.print(
            f"Notebook changes: normalized_install_lines={changes.get('normalized_plain_install_lines', 0)} "
            f"stub_cells={changes.get('added_stub_cells', 0)}"
        )
        if changes.get("missing_core_step_stubs"):
            console.print("Core step stubs: " + ", ".join(changes["missing_core_step_stubs"]))
        req = result.get("requirements")
        if isinstance(req, dict):
            console.print(f"Requirements target: {req.get('path')}")
            for dep in req.get("added", []) or []:
                console.print(f"  + {dep}")
        if dry_run:
            console.print("[yellow]Dry-run only:[/yellow] rerun with [bold]--no-dry-run[/bold] to persist changes.")

    summary = report.get("summary", {})
    if strict and (int(summary.get("errors", 0)) > 0 or int(summary.get("warnings", 0)) > 0):
        raise typer.Exit(code=1)
