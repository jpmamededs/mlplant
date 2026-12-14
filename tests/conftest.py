"""Shared helpers for the mlplant test-suite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Iterable, List, Optional

import nbformat
import pytest

from mlplant.builder import BuildOptions, build_project


def make_notebook(path: Path, cells: Iterable[object]) -> Path:
    """Write a notebook. Each cell is source text or ``(source, tags)``."""
    nb = nbformat.v4.new_notebook()
    for cell in cells:
        tags: List[str] = []
        if isinstance(cell, tuple):
            cell, tags = cell
        node = nbformat.v4.new_code_cell(textwrap.dedent(cell).strip())
        if tags:
            node.metadata["tags"] = list(tags)
        nb.cells.append(node)
    nbformat.write(nb, str(path))
    return path


def run_python(args: List[str], cwd: Path, env: Optional[dict] = None) -> subprocess.CompletedProcess:
    merged = {**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})}
    return subprocess.run(
        [sys.executable, *args], cwd=str(cwd), capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=merged,
    )


def build_and_train(notebook: Path, output: Path, **options) -> Path:
    """Generate a project and run its train_pipeline.py (in a subprocess: modules are flat)."""
    build_project(BuildOptions(notebook=str(notebook), output=str(output), **options))
    result = run_python(["train_pipeline.py", "--data-root", str(notebook.parent)], cwd=output)
    assert result.returncode == 0, f"training failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    return output


def call_api(project: Path, requests: List[dict], env: Optional[dict] = None) -> List[dict]:
    """Run requests against the generated app with TestClient in a subprocess.

    Each request: {"method": "post", "path": "/predict", "json": {...}}.
    Returns [{"status": int, "body": ...}, ...].
    """
    script = textwrap.dedent(
        """
        import json, sys, warnings
        warnings.filterwarnings("ignore")
        from fastapi.testclient import TestClient
        from main import app
        requests = json.loads(sys.stdin.read())
        out = []
        with TestClient(app) as client:
            for req in requests:
                response = getattr(client, req.get("method", "get"))(req["path"], **({"json": req["json"]} if "json" in req else {}))
                try:
                    body = response.json()
                except Exception:
                    body = response.text
                out.append({"status": response.status_code, "body": body})
        print("@@RESULT@@" + json.dumps(out))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=str(project), input=json.dumps(requests),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})},
    )
    assert "@@RESULT@@" in proc.stdout, f"API call failed:\n{proc.stdout}\n{proc.stderr}"
    return json.loads(proc.stdout.split("@@RESULT@@", 1)[1])


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    return tmp_path
