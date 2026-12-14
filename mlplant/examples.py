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
