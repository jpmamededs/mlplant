from mlplant.doctor import analyze_notebook, apply_fixes
from tests.conftest import make_notebook


def _codes(report):
    return {issue["code"] for issue in report["issues"]}


def test_doctor_flags_new_risks(tmp_path):
    nb = make_notebook(tmp_path / "n.ipynb", [
        "import mlplant",
        "mlplant.config()\nimport pandas as pd\nRAW = pd.read_csv('/home/me/data.csv')",
        "mlplant.load_data()\ndf = RAW.copy()",
        "mlplant.preprocessing()\ndf['a'] = df['a'].fillna(df['a'].mean())\nfrom sklearn.model_selection import train_test_split",
    ])
    codes = _codes(analyze_notebook(nb))
    assert {"config_has_side_effects", "stateful_transform", "target_not_declared",
            "absolute_paths_detected", "missing_train_step", "split_in_transform_step"} <= codes
    assert "missing_predict_step" not in codes


def test_doctor_clean_notebook(tmp_path):
    nb = make_notebook(tmp_path / "n.ipynb", [
        "import mlplant as mp",
        "mp.load_data(target='y')\nimport pandas as pd\ndf = pd.read_csv('data.csv')",
        "mp.train()\nfrom sklearn.linear_model import LogisticRegression\nm = LogisticRegression().fit(X_train, y_train)",
    ])
    report = analyze_notebook(nb)
    assert report["summary"]["errors"] == 0 and report["summary"]["warnings"] == 0
    assert report["detected_steps"] == ["load_data", "train"]


def test_apply_fixes_only_stubs_load_data(tmp_path):
    nb = make_notebook(tmp_path / "n.ipynb", ["import mlplant", "mlplant.train()\nx = 1"])
    report = analyze_notebook(nb)
    result = apply_fixes(nb, report, dry_run=True)
    assert result["changes"]["missing_core_step_stubs"] == ["load_data"]
