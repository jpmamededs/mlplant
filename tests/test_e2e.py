"""End-to-end: notebook → generated project → training → HTTP API."""
import json

import numpy as np
import pandas as pd
import pytest

from mlplant.examples import write_iris_notebook
from tests.conftest import build_and_train, call_api, make_notebook, run_python

pytestmark = pytest.mark.e2e


def test_iris_demo_end_to_end(workspace):
    notebook = workspace / "iris.ipynb"
    write_iris_notebook(str(notebook))
    project = build_and_train(notebook, workspace / "api", docker=True, ui=True, ci="github", title="Iris API")

    for expected in ("main.py", "Dockerfile", ".dockerignore", "docker-compose.yml", "ui/package.json",
                     ".github/workflows/mlplant-ci.yaml", "artifacts/input_schema.json", "tests/test_api.py"):
        assert (project / expected).exists(), expected

    ui_deps = json.loads((project / "ui" / "package.json").read_text())
    all_deps = {**ui_deps["dependencies"], **ui_deps["devDependencies"]}
    assert {"radix-ui", "@radix-ui/react-icons", "@radix-ui/colors"} <= set(all_deps)
    assert not any(name.startswith(("tailwindcss", "@tailwindcss", "lucide")) for name in all_deps)
    assert (project / "ui" / "src" / "styles" / "tokens.css").exists()

    example = json.loads((project / "predict_request_example.json").read_text())
    assert set(example) == {"sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"}

    health, ready, info, single, batch, bad = call_api(project, [
        {"path": "/health"},
        {"path": "/ready"},
        {"path": "/info"},
        {"method": "post", "path": "/predict", "json": example},
        {"method": "post", "path": "/predict/batch", "json": {"records": [example, example]}},
        {"method": "post", "path": "/predict", "json": {"sepal length (cm)": "abc"}},
    ])
    assert health == {"status": 200, "body": {"status": "ok"}}
    assert ready["status"] == 200
    assert info["body"]["model"]["task"] == "classification"
    assert info["body"]["contract_source"] == "training-data"
    assert single["status"] == 200, single
    assert single["body"]["prediction"] == "setosa"
    assert set(single["body"]["probabilities"]) == {"setosa", "versicolor", "virginica"}
    assert batch["body"]["count"] == 2
    assert bad["status"] == 422

    # The generated project's own test-suite passes.
    tests = run_python(["-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=project)
    assert tests.returncode == 0, tests.stdout + tests.stderr


def test_legacy_notebook_style_with_leakage_and_target_in_features(workspace):
    """target_col variable, train_df naming, target selected inside features, leaked column."""
    notebook = make_notebook(workspace / "legacy.ipynb", [
        "import mlplant",
        "# @mlplant.config\nRANDOM_STATE = 7",
        """
        mlplant.load_data()
        from sklearn.datasets import load_iris
        iris = load_iris(as_frame=True)
        train_df = iris.frame.copy()
        train_df['target_name'] = train_df['target'].map(dict(enumerate(iris.target_names)))
        target_col = 'target'
        """,
        "mlplant.preprocessing()\ntrain_df = train_df.dropna().copy()",
        "mlplant.features()\ntrain_df = train_df[['petal length (cm)', 'petal width (cm)', 'target']]\ntrain_df['petal_area'] = train_df['petal length (cm)'] * train_df['petal width (cm)']",
        "mlplant.train()\nfrom sklearn.linear_model import LogisticRegression\nmodel = LogisticRegression(max_iter=500)\nmodel.fit(X_train, y_train)",
    ])
    project = build_and_train(notebook, workspace / "api")
    schema = json.loads((project / "artifacts" / "input_schema.json").read_text())
    assert [f["name"] for f in schema["fields"]] == ["petal length (cm)", "petal width (cm)"]

    (response,) = call_api(project, [
        {"method": "post", "path": "/predict", "json": {"petal length (cm)": 5.5, "petal width (cm)": 2.1}},
    ])
    assert response["status"] == 200, response
    assert response["body"]["prediction"] == 2  # numeric labels round-trip through the label encoder


def test_regression_from_csv_with_categoricals_and_default_model(workspace):
    rng = np.random.default_rng(0)
    n = 300
    frame = pd.DataFrame({
        "id": np.arange(n),
        "area": rng.uniform(30, 200, n).round(1),
        "rooms": rng.integers(1, 6, n),
        "city": rng.choice(["sp", "rj", "bh"], n),
        "unused_note": rng.choice(["a", "b"], n),
    })
    frame["price"] = frame["area"] * 1000 + frame["rooms"] * 5000 + frame["city"].map({"sp": 50000, "rj": 30000, "bh": 0})
    frame.loc[::50, "area"] = np.nan
    (workspace / "data").mkdir()
    frame.to_csv(workspace / "data" / "houses.csv", index=False)
    frame.drop(columns="price").to_csv(workspace / "data" / "holdout.csv", index=False)  # same size, no target

    notebook = make_notebook(workspace / "houses.ipynb", [
        "import mlplant as mp",
        'mp.load_data(target="price", exclude=["id"])\nimport pandas as pd\nhouses_raw = pd.read_csv("data/houses.csv")\n'
        'holdout_raw = pd.read_csv("data/holdout.csv")',
        "mp.preprocessing()\ndata = houses_raw.copy()",
        "mp.preprocessing()\ndata['area'] = data['area'].fillna(100.0)",
        "mp.features()\ndata = pd.get_dummies(data, columns=['city'])\ndata = data.drop(columns=['unused_note'])",
    ])
    project = build_and_train(notebook, workspace / "api")

    metadata = json.loads((project / "artifacts" / "metadata.json").read_text())
    assert metadata["task"] == "regression"
    assert metadata["metrics"]["r2"] > 0.9
    fields = {f["name"]: f for f in json.loads((project / "artifacts" / "input_schema.json").read_text())["fields"]}
    assert set(fields) == {"area", "rooms", "city"}  # id excluded, unused_note probed away
    assert fields["city"]["choices"] == ["bh", "rj", "sp"]
    assert fields["rooms"]["type"] == "int"

    ok, missing = call_api(project, [
        {"method": "post", "path": "/predict", "json": {"area": 120.0, "rooms": 3, "city": "rj"}},
        {"method": "post", "path": "/predict", "json": {"area": 120.0}},
    ])
    assert ok["status"] == 200, ok
    assert abs(ok["body"]["prediction"] - 165000) < 25000
    assert ok["body"]["probabilities"] is None
    assert missing["status"] == 422


def test_custom_typed_predict_function_defines_contract(workspace):
    notebook = make_notebook(workspace / "custom.ipynb", [
        "import mlplant",
        "mlplant.load_data(target='y')\nimport pandas as pd\ndf = pd.DataFrame({'a': range(40), 'y': [i % 2 for i in range(40)]})",
        "mlplant.train()\nfrom sklearn.tree import DecisionTreeClassifier\nclf = DecisionTreeClassifier().fit(X_train, y_train)",
        """
        @mlplant.predict
        def predict(a: float, scale: float = 1.0):
            label = int(model.predict(pd.DataFrame({"a": [a * scale]}))[0])
            return {"prediction": "odd" if label else "even"}
        """,
    ])
    project = build_and_train(notebook, workspace / "api")
    info, response = call_api(project, [
        {"path": "/info"},
        {"method": "post", "path": "/predict", "json": {"a": 3}},
    ])
    assert info["body"]["contract_source"] == "predict-signature"
    assert [f["name"] for f in info["body"]["input_fields"]] == ["a", "scale"]
    assert response["status"] == 200, response
    assert response["body"]["prediction"] in {"odd", "even"}


def test_load_data_returning_x_y_and_named_function_steps(workspace):
    notebook = make_notebook(workspace / "xy.ipynb", [
        "import mlplant",
        """
        @mlplant.load_data
        def load_data():
            from sklearn.datasets import load_wine
            return load_wine(return_X_y=True, as_frame=True)
        """,
        """
        @mlplant.features
        def add_ratio(frame):
            frame["ratio"] = frame["alcohol"] / frame["malic_acid"]
            return frame
        """,
        "mlplant.train()\nfrom sklearn.ensemble import RandomForestClassifier\nbest_model = RandomForestClassifier(random_state=0).fit(X_train, y_train)",
    ])
    project = build_and_train(notebook, workspace / "api")
    metadata = json.loads((project / "artifacts" / "metadata.json").read_text())
    assert metadata["target"] == "target"
    assert metadata["selected_model"] == "best_model"
    assert "ratio" in metadata["feature_columns"]
    example = json.loads((project / "predict_request_example.json").read_text())
    (response,) = call_api(project, [{"method": "post", "path": "/predict", "json": example}])
    assert response["status"] == 200, response
