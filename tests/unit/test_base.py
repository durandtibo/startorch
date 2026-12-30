from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any

import pytest
import torch
from coola.factory import OBJECT_TARGET

import startorch
from startorch import example, tensor, timeseries, transformer
from startorch.base import Configurable, _format_value, _has_configurable, is_config
from startorch.transformer import example as example_transformer


class Point(Configurable):
    def __init__(self, x: Any, y: float = 0.0) -> None:
        self._x = x
        self._y = y


class Point3(Point):
    pass


class NoArgument(Configurable):
    pass


class Variadic(Configurable):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


##################################
#     Tests for Configurable     #
##################################


def test_configurable_repr_inline() -> None:
    assert repr(Point(1, 2.5)) == "Point(x=1, y=2.5)"


def test_configurable_repr_string() -> None:
    assert repr(Point("abc")) == "Point(x='abc', y=0.0)"


def test_configurable_repr_no_argument() -> None:
    assert repr(NoArgument()) == "NoArgument()"


def test_configurable_repr_variadic() -> None:
    assert repr(Variadic(1, a=2)) == "Variadic()"


def test_configurable_repr_nested() -> None:
    assert repr(Point(Point(1), 2.0)) == "Point(\n  (x): Point(x=1, y=0.0)\n  (y): 2.0\n)"


def test_configurable_repr_nested_sequence() -> None:
    assert repr(Point([Point(1)])) == (
        "Point(\n  (x): (\n      (0): Point(x=1, y=0.0)\n    )\n  (y): 0.0\n)"
    )


def test_configurable_resolve_object() -> None:
    point = Point(1)
    assert Point.resolve(point) is point


def test_configurable_resolve_child_object() -> None:
    point = Point3(1)
    assert Point.resolve(point) is point


def test_configurable_resolve_config() -> None:
    assert repr(Point.resolve({OBJECT_TARGET: f"{__name__}.Point", "x": 3})) == "Point(x=3, y=0.0)"


def test_configurable_resolve_config_wrong_kind() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a Point instance"):
        Point.resolve({OBJECT_TARGET: "collections.Counter"})


@pytest.mark.parametrize("value", [1, "abc", None, NoArgument()])
def test_configurable_resolve_wrong_type(value: Any) -> None:
    with pytest.raises(TypeError, match=r"expected a Point, got"):
        Point.resolve(value)


###############################
#     Tests for is_config     #
###############################


def test_is_config_true() -> None:
    assert is_config({OBJECT_TARGET: f"{__name__}.Point3"}, Point)


def test_is_config_false() -> None:
    assert not is_config({OBJECT_TARGET: f"{__name__}.NoArgument"}, Point)


#######################################
#     Tests for _has_configurable     #
#######################################


@pytest.mark.parametrize(
    "value", [Point(1), [Point(1)], (1, Point(1)), {"a": Point(1)}, [{"a": (Point(1),)}]]
)
def test_has_configurable_true(value: Any) -> None:
    assert _has_configurable(value)


@pytest.mark.parametrize("value", [1, "abc", None, [], {}, [1, 2], {"a": 1}])
def test_has_configurable_false(value: Any) -> None:
    assert not _has_configurable(value)


###################################
#     Tests for _format_value     #
###################################


def test_format_value_scalar() -> None:
    assert _format_value("abc") == "'abc'"


def test_format_value_configurable() -> None:
    assert _format_value(Point(1)) == "Point(x=1, y=0.0)"


def test_format_value_dict() -> None:
    assert _format_value({"a": Point(1)}) == "{\n    (a): Point(x=1, y=0.0)\n  }"


##############################################
#     Tests for the repr of every class      #
##############################################


def _find_classes() -> list[type[Configurable]]:
    r"""Find the concrete ``Configurable`` classes of ``startorch``."""
    for module in pkgutil.walk_packages(startorch.__path__, "startorch."):
        importlib.import_module(module.name)
    classes = set()
    stack = [Configurable]
    while stack:
        for child in stack.pop().__subclasses__():
            stack.append(child)
            if child.__module__.startswith("startorch.") and not inspect.isabstract(child):
                classes.add(child)
    return sorted(classes, key=lambda cls: f"{cls.__module__}.{cls.__qualname__}")


def _make_child(annotation: str) -> Configurable:
    r"""Make a minimal object of the first base class of an
    annotation."""
    factories = {
        "TensorGenerator": tensor.Uniform,
        "BaseExampleGenerator": example.SwissRoll,
        "BaseTimeSeriesGenerator": lambda: timeseries.SequenceTimeSeries(
            {"value": tensor.Uniform(), "time": tensor.Uniform()}
        ),
        "ExampleTransformer": example_transformer.Identity,
        "TensorTransformer": transformer.Identity,
    }
    name = next(part.strip() for part in annotation.split("|") if part.strip() in factories)
    return factories[name]()


def _make_argument(parameter: inspect.Parameter) -> Any:
    r"""Make a valid value for a required constructor argument."""
    annotation = str(parameter.annotation)
    values = {
        "centers": torch.ones(2, 3),
        "data": {"value": torch.ones(2, 3)},
        "divisor": 2.0,
        "exponent": 2.0,
        "high": 2,
        "inputs": ["a", "b"],
        "keys": ["a"],
        "low": 1,
        "max": 1.0,
        "max_abs_value": 1.0,
        "max_value": 1.0,
        "min": 0.0,
        "min_value": 0.0,
        "num_categories": 3,
        "op": "abs",
        "dtype": "long",
        "num_mask": 1,
        "transition": torch.ones(3, 3),
        "value": 2.0,
        "weights": torch.ones(3),
    }
    if parameter.name == "data" and annotation == "torch.Tensor":
        return torch.ones(2, 3)
    if not any(name in annotation for name in ("Base", "Generator", "Transformer")):
        return values.get(parameter.name, "key")
    return _make_children(annotation)


def _make_children(annotation: str) -> Any:
    r"""Make the object, or the container of objects, of an
    annotation."""
    if annotation.startswith("Sequence[dict"):
        return [{"weight": 1.0, "generator": _make_child(annotation.split("dict[str,")[1][:-2])}]
    if annotation.startswith("Sequence["):
        return [_make_child(annotation[len("Sequence[") : -1])]
    if annotation.startswith("Mapping[str,"):
        return {"value": _make_child(annotation[len("Mapping[str,") : -1])}
    return _make_child(annotation)


def _make_object(cls: type[Configurable]) -> Configurable:
    r"""Make an object with the required constructor arguments."""
    parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
    kwargs = {
        parameter.name: _make_argument(parameter)
        for parameter in parameters
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    if cls.__name__ == "BlobsClassificationExampleGenerator":
        kwargs["cluster_std"] = 1.0
    if cls.__name__ == "Clamp":
        kwargs["min"] = 0.0
    if cls.__name__ == "Binary":
        kwargs["op"] = "add"
    if cls.__name__ == "Cat":
        kwargs["generators"] = [tensor.Uniform(), tensor.Uniform()]
        kwargs["changepoints"] = [1]
    if cls.__name__ == "Markov":
        kwargs["transition"] = torch.ones(3, 3)
    return cls(**kwargs)


@pytest.mark.parametrize("cls", _find_classes(), ids=lambda cls: cls.__name__)
def test_repr_mentions_every_argument(cls: type[Configurable]) -> None:
    text = repr(_make_object(cls))
    names = [
        parameter.name
        for parameter in list(inspect.signature(cls.__init__).parameters.values())[1:]
        if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    assert [name for name in names if f"{name}=" not in text and f"({name}):" not in text] == []
