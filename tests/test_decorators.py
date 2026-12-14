import textwrap

import pytest

import mlplant
from mlplant.decorators import _StepDecorator


def test_marker_call_returns_bound_marker_with_options():
    marker = mlplant.load_data(target="species")
    assert isinstance(marker, _StepDecorator)
    assert marker.options == {"target": "species"}
    assert repr(marker) == "mlplant.load_data(target='species')"


def test_unknown_option_is_rejected():
    with pytest.raises(TypeError, match="unknown option"):
        mlplant.train(targett="x")


def test_named_function_is_returned_untouched_and_registered():
    @mlplant.predict
    def predict(a: float) -> float:
        return a * 2

    assert predict(2) == 4
    assert predict.__mlplant_step__ == "predict"
    assert predict in mlplant.registry()["predict"]


def test_anonymous_wrapper_runs_in_caller_namespace(tmp_path):
    # Source must be retrievable by inspect, as it is for notebook cells.
    module_file = tmp_path / "cellmod.py"
    module_file.write_text(textwrap.dedent(
        """
        import mlplant

        @mlplant.features
        def _():
            area = width * height
        """
    ).replace("import mlplant", "import mlplant\nwidth, height = 3, 4"))
    namespace = {"__name__": "cellmod", "__file__": str(module_file)}
    code = compile(module_file.read_text(), str(module_file), "exec")
    exec(code, namespace)
    assert namespace["area"] == 12


def test_wrapper_execution_can_be_disabled(monkeypatch):
    monkeypatch.setenv("MLPLANT_EXECUTE_WRAPPED", "0")
    calls = []

    @mlplant.train
    def _():
        calls.append(1)

    assert calls == []


def test_decorator_factory_with_options():
    @mlplant.load_data(target="y")
    def load():
        return 1

    assert load.__mlplant_options__ == {"target": "y"}
    assert load() == 1


def test_pascal_aliases_and_skip_exported():
    assert mlplant.LoadData is mlplant.load_data
    assert mlplant.Skip is mlplant.skip
