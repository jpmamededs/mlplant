import textwrap

from mlplant.builder import (
    resolve_missing_imports,
    _adapt_for_api,
    _has_absolute_path_reference,
    frame_return_variable,
    free_frame_variables,
    rename_identifier,
    step_entrypoint,
)
from mlplant.deps import infer_requirements
from mlplant.parser import ParseResult
from mlplant.schema_gen import fields_from_predict_signature, infer_fields


def test_rename_identifier_ignores_strings_and_attributes():
    code = 'train_df["train_df"] = obj.train_df + train_df.a  # train_df'
    renamed = rename_identifier(code, "train_df", "df")
    assert renamed == 'df["train_df"] = obj.train_df + df.a  # train_df'


def test_free_frame_variables_detects_notebook_frame():
    body = "data = data.dropna()\ndata['x'] = data['a'] * THRESHOLD\nfor c in cols:\n    pass"
    assert free_frame_variables(body, known={"pd", "np"}) == ["data"]


def test_frame_return_variable_follows_lineage():
    body = textwrap.dedent(
        """
        mean_age = df["age"].mean()
        X = df[["a", "b"]]
        X["c"] = X["a"] * 2
        y = df["target"]
        """
    )
    assert frame_return_variable(body) == "X"
    assert frame_return_variable("df = df.dropna()\nm = df.median()") == "df"
    assert frame_return_variable("clean = sanitize(df.drop('Id', axis=1))\nclean = clean.fillna(0)\nn = len(clean)") == "clean"


def test_adapt_preprocessing_renames_frame_and_drops_split():
    module, body, ret = _adapt_for_api(
        "preprocessing",
        "from sklearn.model_selection import train_test_split",
        "train_df = train_df.dropna()\nX_train, X_val, y_train, y_val = train_test_split(X, y)\ny = train_df['t']",
        known=set(),
    )
    assert module == ""
    assert body == "df = df.dropna()"
    assert ret == "df"


def test_adapt_features_unwraps_frame_loop():
    _, body, _ = _adapt_for_api(
        "features",
        "",
        "for d in [train_df, test_df]:\n    d['x'] = d['a'] + 1",
        known=set(),
    )
    assert body.strip() == "df['x'] = df['a'] + 1"


def test_adapt_train_injects_imports():
    module, body, _ = _adapt_for_api("train", "", "model = XGBClassifier()\nmodel.fit(X_train, y_train, eval_set=[(X_val, y_val)])")
    assert "from xgboost import XGBClassifier" in module
    assert "if X_val is not None" in body


def test_step_entrypoint():
    assert step_entrypoint("preprocessing", "def preprocess(df):\n    return df", "") == "preprocess"
    assert step_entrypoint("preprocessing", "def clean(df):\n    return df", "") == "clean"
    assert step_entrypoint("preprocessing", "def clean(df):\n    return df", "df = clean(df)") == ""
    assert step_entrypoint("config", "def f(): pass", "") == ""


def test_predict_signature_contract():
    fields, style = fields_from_predict_signature(
        "def predict(age: int, city: str = 'sp', score: Optional[float] = None):\n    return 1"
    )
    assert style == "kwargs"
    assert [(f.name, f.python_type, f.required, f.default) for f in fields] == [
        ("age", "int", True, None), ("city", "str", False, "sp"), ("score", "float", False, None),
    ]
    assert fields_from_predict_signature("def predict(data: dict):\n    return 1") == ([], "dict")


def test_infer_fields_prefers_explicit_features_option():
    result = ParseResult({"features": "df['a'] = df['b'] * 2"}, {}, options={"features": ["b", "c"]})
    assert [f.name for f in infer_fields(result)] == ["b", "c"]


def test_infer_fields_excludes_declared_target():
    result = ParseResult({"features": "df['ratio'] = df['a'] / df['label']"}, {}, options={"target": "label"})
    assert [f.name for f in infer_fields(result)] == ["a"]


def test_requirements_inference_and_absolute_paths():
    assert infer_requirements(["from xgboost import XGBClassifier", "m = LGBMClassifier()"]) == [
        "lightgbm>=4.3", "xgboost>=2.0",
    ]
    assert _has_absolute_path_reference("pd.read_csv('C:/data/x.csv')")
    assert _has_absolute_path_reference('open("/home/me/x.csv")')
    assert not _has_absolute_path_reference("ratio = a / b")


def test_imports_from_any_cell_are_resolved():
    imports = {"RidgeCV": "from sklearn.linear_model import RidgeCV", "np": "import numpy as np", "pd": "import pandas as pd"}
    module = resolve_missing_imports("", "model = RidgeCV()\nmodel.fit(X_train, np.log(y_train))", imports)
    assert module.splitlines() == ["from sklearn.linear_model import RidgeCV", "import numpy as np"]
    assert resolve_missing_imports("import numpy as np", "x = np.ones(1)", imports) == "import numpy as np"
