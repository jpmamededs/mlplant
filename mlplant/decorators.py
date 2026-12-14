"""
decorators.py — Runtime side of the ``mlplant.<step>`` annotation API.

The annotations have two jobs:

1. **At build time** they are *read* by :mod:`mlplant.parser` (statically, from
   the notebook source) to split the notebook into pipeline steps.
2. **At notebook run time** they must stay out of the way, so the notebook keeps
   working exactly as before. That is what this module implements.

Supported forms (all equivalent for the parser)::

    mlplant.load_data(target="species")     # marker call, with options
    mlplant.train()                         # marker call
    mlplant.features                        # bare expression

    @mlplant.train                          # decorator on an anonymous wrapper
    def _():
        model.fit(X_train, y_train)

    @mlplant.predict                        # decorator on a real function
    def predict(sepal_length: float, sepal_width: float):
        ...

    # @mlplant.preprocessing                # comment (zero runtime footprint)

Anonymous wrappers (``def _():``) are *executed immediately in the notebook's
global namespace*, so variables they create (``model``, ``X_train`` …) remain
visible to later cells — the wrapper only exists to make the annotation a valid
decorator. Set ``MLPLANT_EXECUTE_WRAPPED=0`` to disable this behaviour.
"""

from __future__ import annotations

import inspect
import os
import sys
import textwrap
from typing import Any, Callable, Dict, List, Optional

# step -> functions decorated in the current interpreter session
_REGISTRY: Dict[str, List[Callable]] = {}

# Options understood by the build (documented in docs/annotations.md).
KNOWN_OPTIONS = {"target", "task", "features", "exclude", "name"}


def registry() -> Dict[str, List[Callable]]:
    """Return a copy of the functions registered per step in this session."""
    return {step: list(fns) for step, fns in _REGISTRY.items()}


def _execute_wrapped_enabled() -> bool:
    return os.getenv("MLPLANT_EXECUTE_WRAPPED", "1").strip().lower() not in {"0", "false", "no", "off"}


def _is_anonymous_wrapper(fn: Callable) -> bool:
    if getattr(fn, "__name__", None) != "_":
        return False
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return all(
        p.default is not inspect.Parameter.empty
        or p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        for p in params
    )


def _wrapper_body(fn: Callable) -> Optional[str]:
    """Return the dedented body source of ``def _(): ...`` or None if unavailable."""
    try:
        source = inspect.getsource(fn)
    except (OSError, TypeError):
        return None

    lines = textwrap.dedent(source).splitlines()
    for index, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("def ") or stripped.startswith("async def "):
            body = "\n".join(lines[index + 1:])
            body = textwrap.dedent(body)
            return body if body.strip() else None
    return None


def _run_in_namespace(fn: Callable, namespace: Dict[str, Any]) -> None:
    """Run an anonymous wrapper's body as if it were top-level notebook code."""
    body = _wrapper_body(fn)
    if body is None:
        fn()  # best effort: variables stay local, but side effects still happen
        return
    code = compile(body, getattr(fn.__code__, "co_filename", "<mlplant>"), "exec")
    exec(code, namespace)  # noqa: S102 - executing the user's own notebook cell


class _StepDecorator:
    """No-op marker usable as ``mlplant.step``, ``mlplant.step(...)`` or ``@mlplant.step``."""

    def __init__(self, step: str, options: Optional[Dict[str, Any]] = None) -> None:
        self.step = step
        self.options: Dict[str, Any] = dict(options or {})

    def __call__(self, fn: Optional[Callable] = None, /, **options: Any) -> Any:
        if fn is None:
            # Marker call ``mlplant.load_data(target="y")`` or decorator factory
            # ``@mlplant.load_data(target="y")`` — both return a bound marker.
            unknown = set(options) - KNOWN_OPTIONS
            if unknown:
                raise TypeError(
                    f"mlplant.{self.step}() got unknown option(s): {', '.join(sorted(unknown))}. "
                    f"Valid options: {', '.join(sorted(KNOWN_OPTIONS))}."
                )
            return _StepDecorator(self.step, {**self.options, **options})

        if not callable(fn):
            raise TypeError(
                f"mlplant.{self.step} must decorate a function, got {type(fn).__name__}. "
                "Use keyword options instead, e.g. mlplant.load_data(target='label')."
            )

        _REGISTRY.setdefault(self.step, []).append(fn)
        try:
            fn.__mlplant_step__ = self.step  # type: ignore[attr-defined]
            fn.__mlplant_options__ = dict(self.options)  # type: ignore[attr-defined]
        except (AttributeError, TypeError):
            pass

        if self.step != "skip" and _is_anonymous_wrapper(fn) and _execute_wrapped_enabled():
            caller = sys._getframe(1)
            _run_in_namespace(fn, caller.f_globals)

        return fn

    def __repr__(self) -> str:
        if self.options:
            opts = ", ".join(f"{k}={v!r}" for k, v in self.options.items())
            return f"mlplant.{self.step}({opts})"
        return f"mlplant.{self.step}"

    def _repr_html_(self) -> str:  # keep Jupyter output tidy when used as last expression
        return f"<code style='opacity:.6'>{self!r}</code>"


class _MLPlantDecorators:
    """Namespace exposing every pipeline step marker."""

    config = _StepDecorator("config")
    load_data = _StepDecorator("load_data")
    preprocessing = _StepDecorator("preprocessing")
    features = _StepDecorator("features")
    train = _StepDecorator("train")
    evaluate = _StepDecorator("evaluate")
    artifacts = _StepDecorator("artifacts")
    predict = _StepDecorator("predict")
    skip = _StepDecorator("skip")
