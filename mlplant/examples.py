"""examples.py — Demo notebooks used by ``mlplant init`` and the test-suite."""
from __future__ import annotations

from typing import List

import nbformat


def _md(text: str):
    return nbformat.v4.new_markdown_cell(text.strip())


def _code(text: str, tags: List[str] | None = None):
    cell = nbformat.v4.new_code_cell(text.strip())
    if tags:
        cell.metadata["tags"] = tags
    return cell


def iris_notebook() -> nbformat.NotebookNode:
    """An annotated notebook that trains on scikit-learn's bundled Iris data (no download)."""
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [
        _md("""
# Iris classifier — mlplant demo

Each code cell is tagged with an **mlplant annotation**. Run `mlplant build iris.ipynb --ui --docker`
to turn this notebook into a deploy-ready FastAPI project.
"""),
        _code("""
import mlplant
import pandas as pd
"""),
        _code("""
mlplant.config()
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 200
"""),
        _code("""
mlplant.load_data(target="species")
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={"target": "species"})
df["species"] = df["species"].map(dict(enumerate(iris.target_names)))
df.head()
"""),
        _code("""
# Exploratory cell: skipped by mlplant thanks to the marker below
mlplant.skip()
df.describe()
"""),
        _code("""
# @mlplant.preprocessing
df = df.dropna()
"""),
        _code("""
@mlplant.features
def _():
    df["petal_area"] = df["petal length (cm)"] * df["petal width (cm)"]
    df["sepal_ratio"] = df["sepal length (cm)"] / df["sepal width (cm)"]
"""),
        _code("""
mlplant.skip()  # notebook-only split: the generated train_pipeline.py does its own
from sklearn.model_selection import train_test_split

X = df.drop(columns="species")
y = df["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
"""),
        _code("""
mlplant.train()
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

forest = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
forest.fit(X_train, y_train)

logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
logreg.fit(X_train, y_train)
"""),
        _code("""
from sklearn.metrics import accuracy_score, f1_score


@mlplant.evaluate
def evaluate(model, X_test, y_test):
    predictions = model.predict(X_test)
    return {"accuracy": accuracy_score(y_test, predictions), "f1_macro": f1_score(y_test, predictions, average="macro")}


evaluate(forest, X_test, y_test)
"""),
    ]
    return nb


def write_iris_notebook(path: str) -> None:
    nbformat.write(iris_notebook(), path)


_UTILS_MODULE = '''"""Helpers shared by the stage notebooks."""
import pandas as pd


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["petal_area"] = frame["petal length (cm)"] * frame["petal width (cm)"]
    frame["sepal_ratio"] = frame["sepal length (cm)"] / frame["sepal width (cm)"]
    return frame
'''


def iris_stage_notebooks() -> dict:
    """A realistic dispersed project: one notebook per stage, files as hand-offs, a helper module."""
    def notebook(*cells):
        nb = nbformat.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.cells = list(cells)
        return nb

    return {
        "01_load_data.ipynb": notebook(
            _md("# 1. Load data"),
            _code("""
import mlplant
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_iris
"""),
            _code("""
mlplant.load_data(target="species")
iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={"target": "species"})
df["species"] = df["species"].map(dict(enumerate(iris.target_names)))

Path("data/interim").mkdir(parents=True, exist_ok=True)
df.to_csv("data/interim/iris.csv", index=False)
"""),
        ),
        "02_eda.ipynb": notebook(
            _md("# 2. Exploration (ignored by mlplant: its name says EDA)"),
            _code("""
import pandas as pd
df = pd.read_csv("data/interim/iris.csv")
df.describe()
"""),
            _code("df.groupby('species').mean()"),
        ),
        "03_feature_engineering.ipynb": notebook(
            _md("# 3. Features (no annotations: mlplant uses the file name)"),
            _code("""
import pandas as pd
from utils import add_ratios
"""),
            _code("""
df = pd.read_csv("data/interim/iris.csv")
df = add_ratios(df)
df.head()
"""),
            _code('df.to_csv("data/interim/features.csv", index=False)'),
        ),
        "04_train.ipynb": notebook(
            _md("# 4. Train"),
            _code("""
import mlplant
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
"""),
            _code("""
mlplant.train()
df = pd.read_csv("data/interim/features.csv")
X = df.drop(columns="species")
y = df["species"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
model.score(X_test, y_test)
"""),
        ),
    }


def write_iris_stage_notebooks(folder) -> list:
    """Write the stage notebooks and ``utils.py`` into *folder*; returns the file names."""
    from pathlib import Path as _Path

    folder = _Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for name, nb in iris_stage_notebooks().items():
        nbformat.write(nb, str(folder / name))
        names.append(name)
    (folder / "utils.py").write_text(_UTILS_MODULE, encoding="utf-8")
    names.append("utils.py")
    return names
