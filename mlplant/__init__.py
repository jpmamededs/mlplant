"""
mlplant — turns annotated Jupyter notebooks into deploy-ready FastAPI projects.

Usage in notebooks::

    import mlplant

    mlplant.load_data(target="species")   # marker call (recommended), with options
    mlplant.train()

    @mlplant.features                     # decorator on an anonymous wrapper:
    def _():                              # the body still runs in the notebook
        df["area"] = df["w"] * df["h"]

    @mlplant.predict                      # decorator on a typed function:
    def predict(w: float, h: float):      # the signature becomes the API contract
        ...

    # @mlplant.preprocessing              # comment form (zero runtime footprint)
    mlplant.skip()                        # exclude a cell and end the sticky step

See docs/annotations.md for the full reference.
"""

from mlplant.decorators import KNOWN_OPTIONS, _MLPlantDecorators as _deco, registry
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version as pkg_version
from typing import Optional
import re


def _read_version_from_pyproject() -> Optional[str]:
    """Fallback for source-tree execution when package metadata is unavailable."""
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if not pyproject.exists():
        return None

    content = pyproject.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', content, re.MULTILINE)
    return match.group(1) if match else None


def _detect_version() -> str:
    try:
        return pkg_version("mlplant-cli")
    except PackageNotFoundError:
        fallback = _read_version_from_pyproject()
        return fallback or "0.0.0"


__version__ = _detect_version()

# snake_case step markers (e.g. mlplant.config, @mlplant.train)
config = _deco.config
load_data = _deco.load_data
preprocessing = _deco.preprocessing
features = _deco.features
train = _deco.train
evaluate = _deco.evaluate
artifacts = _deco.artifacts
predict = _deco.predict
skip = _deco.skip

# PascalCase aliases (e.g. mlplant.Config, @mlplant.LoadData)
Config = config
LoadData = load_data
Preprocessing = preprocessing
Features = features
Train = train
Evaluate = evaluate
Artifacts = artifacts
Predict = predict
Skip = skip

__all__ = [
    "__version__", "registry", "KNOWN_OPTIONS",
    "config", "load_data", "preprocessing", "features", "train", "evaluate", "artifacts", "predict", "skip",
    "Config", "LoadData", "Preprocessing", "Features", "Train", "Evaluate", "Artifacts", "Predict", "Skip",
]
