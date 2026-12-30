from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Any

import pytest
import torch
from coola.factory import OBJECT_TARGET

import startorch
from startorch import example, tensor, transformer
from startorch.base import Configurable, _format_value, _has_configurable, _is_classmethod_factory
from startorch.transformer import example as example_transformer

CALLS: list[str] = []


class Point(Configurable):
    def __init__(self, x: Any, y: float = 0.0) -> None:
        self._x = x
        self._y = y

    @classmethod
    def origin(cls) -> Point:
        return cls(0)

    @classmethod
    def record(cls):  # noqa: ANN206
        CALLS.append("record")


class Point3(Point):
    pass


class Outer:
    class Inner(Configurable):
        pass


def make_point() -> Point:
    return Point(1)


def record_call():  # noqa: ANN201
    CALLS.append("record_call")


class NoArgument(Configurable):
    pass


class Variadic(Configurable):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


##################################
#     Tests for Configurable     #
##################################


def test_configurable_repr() -> None:
    assert repr(Point(1, 2.5)) == "Point(x=1, y=2.5)"


def test_configurable_str() -> None:
    assert str(Point("abc")) == "Point(x='abc', y=0.0)"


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


def test_configurable_str_nested() -> None:
    assert str(Point(Point(1), 2.0)) == "Point(\n  (x): Point(x=1, y=0.0)\n  (y): 2.0\n)"


def test_configurable_repr_multiline_value() -> None:
    assert repr(Point(torch.eye(2))) == (
        "Point(\n  (x): tensor([[1., 0.],\n            [0., 1.]])\n  (y): 0.0\n)"
    )


def test_configurable_get_repr_args() -> None:
    assert Point(1, 2.5)._get_repr_args() == {"x": 1, "y": 2.5}


def test_configurable_resolve_object() -> None:
    point = Point(1)
    assert Point.resolve(point) is point


def test_configurable_resolve_child_object() -> None:
    point = Point3(1)
    assert Point.resolve(point) is point


def test_configurable_resolve_config() -> None:
    point = Point.resolve({OBJECT_TARGET: f"{__name__}.Point", "x": 3})
    assert point._get_repr_args() == {"x": 3, "y": 0.0}


def test_configurable_resolve_function_with_return_annotation() -> None:
    point = Point.resolve({OBJECT_TARGET: f"{__name__}.make_point"})
    assert isinstance(point, Point)


def test_configurable_resolve_classmethod_factory() -> None:
    point = Point.resolve({OBJECT_TARGET: f"{__name__}.Point.origin"})
    assert isinstance(point, Point)


def test_configurable_resolve_function_without_annotation_is_not_called() -> None:
    CALLS.clear()
    with pytest.raises(TypeError, match=r"it was not called"):
        Point.resolve({OBJECT_TARGET: f"{__name__}.record_call"})
    assert CALLS == []


def test_configurable_resolve_classmethod_without_annotation_is_not_called() -> None:
    CALLS.clear()
    with pytest.raises(TypeError, match=r"it was not called"):
        Point.resolve({OBJECT_TARGET: f"{__name__}.Point.record"})
    assert CALLS == []


def test_configurable_resolve_config_wrong_kind() -> None:
    with pytest.raises(TypeError, match=r"Received object is not a Point instance"):
        Point.resolve({OBJECT_TARGET: "collections.Counter"})


def test_configurable_resolve_qualified_name() -> None:
    with pytest.raises(TypeError, match=r"is not a Outer\.Inner instance"):
        Outer.Inner.resolve(1)


@pytest.mark.parametrize("value", [1, "abc", None, {"x": 1}, NoArgument()])
def test_configurable_resolve_wrong_type(value: Any) -> None:
    with pytest.raises(TypeError, match=r"Received object is not a Point instance"):
        Point.resolve(value)


#############################################
#     Tests for _is_classmethod_factory     #
#############################################


@pytest.mark.parametrize("target", [f"{__name__}.Point.origin", f"{__name__}.Point3.origin"])
def test_is_classmethod_factory_true(target: str) -> None:
    assert _is_classmethod_factory({OBJECT_TARGET: target}, Point)


@pytest.mark.parametrize(
    "target", [f"{__name__}.Point", f"{__name__}.make_point", f"{__name__}.Point.record"]
)
def test_is_classmethod_factory_false(target: str) -> None:
    assert not _is_classmethod_factory({OBJECT_TARGET: target}, Point)


def test_is_classmethod_factory_other_class() -> None:
    assert not _is_classmethod_factory({OBJECT_TARGET: f"{__name__}.Point.origin"}, NoArgument)


@pytest.mark.parametrize("value", [1, None, {}, {"x": 1}, NoArgument()])
def test_is_classmethod_factory_not_a_config(value: Any) -> None:
    assert not _is_classmethod_factory(value, Point)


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
        "ExampleGenerator": example.SwissRoll,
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
    if not any(name in annotation for name in ("Generator", "Transformer")):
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
    if cls.__name__ == "Clamp":
        kwargs["min"] = 0.0
    if cls.__name__ == "Combine":
        kwargs["op"] = "add"
        kwargs["inputs"] = ["a", "b"]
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
