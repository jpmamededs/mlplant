import ast
import textwrap

import pytest

from mlplant.parser import (
    AnnotationContext,
    annotation_from_tags,
    collect_imports,
    clean_code,
    extract_code,
    parse_annotation,
    parse_notebook,
    split_module_body,
)
from tests.conftest import make_notebook


@pytest.mark.parametrize(
    "line, step",
    [
        ("mlplant.train()", "train"),
        ("mlplant.train", "train"),
        ("@mlplant.train", "train"),
        ("# @mlplant.train", "train"),
        ("# mlplant.train", "train"),
        ("mlplant.LoadData()", "load_data"),
        ("Config()", "config"),
        ("@Features", "features"),
        ("# @Preprocessing", "preprocessing"),
        ("mlplant.skip()", "skip"),
        ("   mlplant.evaluate()   ", "evaluate"),
    ],
)
def test_annotation_forms(line, step):
    annotation = parse_annotation(line)
    assert annotation is not None and annotation.step == step


@pytest.mark.parametrize(
    "line",
    ["# Features", "# Train the model", "model.train()", "mlplant.unknown()", "x = mlplant.train", "print('mlplant.train')"],
)
def test_non_annotations(line):
    assert parse_annotation(line) is None


def test_annotation_options_are_literal_evaluated():
    annotation = parse_annotation('mlplant.load_data(target="species", task="classification", exclude=["id"])')
    assert annotation.step == "load_data"
    assert annotation.options == {"target": "species", "task": "classification", "exclude": ["id"]}


def test_decorator_with_options():
    annotation = parse_annotation('@mlplant.load_data(target="y")')
    assert annotation.step == "load_data" and annotation.options == {"target": "y"}


def test_module_alias_and_imported_markers():
    ctx = AnnotationContext.from_sources(["import mlplant as mp", "from mlplant import train as fit, Features"])
    assert parse_annotation("mp.train()", ctx).step == "train"
    assert parse_annotation("fit()", ctx).step == "train"
    assert parse_annotation("Features()", ctx).step == "features"


def test_cell_tags():
    assert annotation_from_tags(["foo", "mlplant:train"]).step == "train"
    assert annotation_from_tags(["mlplant-load_data"]).step == "load_data"
    assert annotation_from_tags(["other"]) is None


def test_clean_code_keeps_blocks_valid():
    code = textwrap.dedent(
        """
        import matplotlib.pyplot as plt
        for col in cols:
            print(col)
        if flag:
            df.head()
            x = 1
        plt.figure(
            figsize=(4, 4),
        )
        df
        """
    )
    cleaned = clean_code(code)
    ast.parse(cleaned)  # must stay valid Python
    assert "print" not in cleaned and "plt" not in cleaned and "head" not in cleaned
    assert "for col in cols:\n    pass" in cleaned
    assert "x = 1" in cleaned


def test_clean_code_strips_magics():
    assert clean_code("%matplotlib inline\n!pip install x\ny = 2") == "y = 2"


def test_extract_inlines_anonymous_wrapper_and_keeps_prefix():
    source = textwrap.dedent(
        """
        from sklearn.svm import SVC
        @mlplant.train
        def _():
            model = SVC()
            model.fit(X, y)
        _()
        """
    )
    code = extract_code(source, has_annotation=True)
    assert code.splitlines()[0] == "from sklearn.svm import SVC"
    assert "model = SVC()" in code and "def _" not in code and "_()" not in code


def test_extract_keeps_named_function():
    source = "@mlplant.predict\ndef predict(a: float):\n    return a * 2"
    assert extract_code(source, True).startswith("def predict(a: float):")


def test_split_module_body_groups_imports():
    module, body = split_module_body("import a\nimport b\nx = 1\ndef f():\n    return 1\n")
    assert module.startswith("import a\nimport b")
    assert "def f" in module and body == "x = 1"


def test_parse_notebook_sticky_skip_and_options(tmp_path):
    nb = make_notebook(
        tmp_path / "n.ipynb",
        [
            "import mlplant",
            'mlplant.load_data(target="y")\nimport pandas as pd\ndf = pd.read_csv("d.csv")',
            "df = df[df.a > 0]",              # sticky -> load_data
            "mlplant.skip()\ndf.describe()",  # skipped, ends sticky step
            "df.plot()",                     # ignored (no active step)
            ("model.fit(X, y)", ["mlplant:train"]),
        ],
    )
    result = parse_notebook(nb)
    assert result.detected_steps == ["load_data", "train"]
    assert "df = df[df.a > 0]" in result.blocks["load_data"]
    assert "describe" not in result.blocks["load_data"] and "plot" not in str(result.blocks)
    assert result.options == {"target": "y"}
    assert result.cell_map["train"] == [5]


def test_collect_imports_skips_noise_and_magics():
    found = collect_imports(["%matplotlib inline\nimport numpy as np\nimport matplotlib.pyplot as plt\nfrom sklearn.linear_model import RidgeCV as R"])
    assert found == {"np": "import numpy as np", "R": "from sklearn.linear_model import RidgeCV as R"}
