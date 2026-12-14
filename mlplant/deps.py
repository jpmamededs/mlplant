"""deps.py — Dependency knowledge shared by the builder and the doctor."""
from __future__ import annotations

import ast
import re
from typing import Dict, Iterable, List, Set

# Import root -> pip requirement for optional ML libraries.
MODULE_REQUIREMENTS: Dict[str, str] = {
    "xgboost": "xgboost>=2.0",
    "catboost": "catboost>=1.2",
    "lightgbm": "lightgbm>=4.3",
    "imblearn": "imbalanced-learn>=0.12",
    "imbalanced_learn": "imbalanced-learn>=0.12",
    "category_encoders": "category-encoders>=2.6",
    "feature_engine": "feature-engine>=1.8",
    "optuna": "optuna>=3.6",
    "shap": "shap>=0.45",
    "scipy": "scipy>=1.11",
    "statsmodels": "statsmodels>=0.14",
    "tensorflow": "tensorflow>=2.16",
    "torch": "torch>=2.2",
    "polars": "polars>=1.0",
    "pyarrow": "pyarrow>=16.0",
    "openpyxl": "openpyxl>=3.1",
}

# Class names that betray a dependency even when the import is not in an annotated cell.
SYMBOL_REQUIREMENTS: Dict[str, str] = {
    "XGBClassifier": "xgboost>=2.0",
    "XGBRegressor": "xgboost>=2.0",
    "CatBoostClassifier": "catboost>=1.2",
    "CatBoostRegressor": "catboost>=1.2",
    "LGBMClassifier": "lightgbm>=4.3",
    "LGBMRegressor": "lightgbm>=4.3",
    "SMOTE": "imbalanced-learn>=0.12",
}

# Import roots that are always present in a generated project.
BASE_IMPORT_ROOTS: Set[str] = {
    "mlplant", "fastapi", "uvicorn", "pydantic", "joblib", "pandas", "sklearn", "numpy", "mlflow",
    "starlette", "IPython", "matplotlib", "seaborn", "plotly",
}


def import_roots(code: str) -> Set[str]:
    """Top-level module names imported by *code* (AST first, regex fallback)."""
    roots: Set[str] = set()
    if not code.strip():
        return roots
    try:
        tree = ast.parse(code)
    except SyntaxError:
        for line in code.splitlines():
            m = re.match(r"^\s*(?:import|from)\s+([A-Za-z_][\w.]*)", line)
            if m:
                roots.add(m.group(1).split(".", 1)[0])
        return roots
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            roots.add(node.module.split(".", 1)[0])
    return roots


def infer_requirements(codes: Iterable[str]) -> List[str]:
    """Optional pip requirements implied by the given code blocks."""
    requirements: Set[str] = set()
    combined = "\n\n".join(codes)
    for root in import_roots(combined):
        req = MODULE_REQUIREMENTS.get(root)
        if req:
            requirements.add(req)
    for symbol, req in SYMBOL_REQUIREMENTS.items():
        if re.search(rf"\b{symbol}\b", combined):
            requirements.add(req)
    return sorted(requirements)
