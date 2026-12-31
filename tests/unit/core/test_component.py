from __future__ import annotations

import importlib
import inspect
import json
import math
import pkgutil
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory import OBJECT_TARGET

import startorch
from startorch import compose, example, laws, op, sequence, temporal, tensor
from startorch.core import Component, Full, Generator
from startorch.core.component import (
    _decode_arguments,
    _decode_tensors,
    _encode_tensor_data,
    _find_target,
    _format_value,
    _has_configurable,
    _scalar_to_config,
    _to_config_value,
)
from startorch.tensor import Uniform

if TYPE_CHECKING:
    from collections.abc import Callable

CALLS: list[str] = []


class Point(Component):
    def __init__(self, x: Any, y: float = 0.0) -> None:
        self._x = x
        self._y = y

    @classmethod
    def record(cls):  # noqa: ANN206
        CALLS.append("record")


class Point3(Point):
    pass


class Outer:
    class Inner(Component):
        pass


def make_point() -> Point:
    return Point(1)


def record_call():  # noqa: ANN201
    CALLS.append("record_call")


class NoArgument(Component):
    pass


class Variadic(Component):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


##################################
#     Tests for Component     #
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


def test_configurable_resolve_classmethod_without_annotation_is_not_called() -> None:
    CALLS.clear()
    with pytest.raises(TypeError, match=r"it was not called"):
        Point.resolve({OBJECT_TARGET: f"{__name__}.Point.record"})
    assert CALLS == []


def test_configurable_resolve_function_without_annotation_is_not_called() -> None:
    CALLS.clear()
    with pytest.raises(TypeError, match=r"it was not called"):
        Point.resolve({OBJECT_TARGET: f"{__name__}.record_call"})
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


###############################
#     Tests for to_config     #
###############################


class Holder(Component):
    def __init__(self, value: Any) -> None:
        self._value = value


def test_configurable_to_config() -> None:
    assert Holder([1, Holder((2.0,))]).to_config() == {
        "_target_": f"{__name__}.Holder",
        "value": [1, {"_target_": f"{__name__}.Holder", "value": [2.0]}],
    }


def test_configurable_to_config_resolve() -> None:
    config = Uniform(low=1.0, high=3.0).to_config()
    assert repr(Generator.resolve_tensor(config)) == repr(Uniform(low=1.0, high=3.0))


def test_configurable_resolve_tensor_in_config() -> None:
    value = torch.tensor([[1.0]], dtype=torch.float64)
    holder = Holder.resolve(Holder({"a": value}).to_config())
    assert objects_are_equal(holder._value, {"a": value})


def test_configurable_resolve_does_not_modify_config() -> None:
    config = Holder(torch.ones(1)).to_config()
    Holder.resolve(config)
    assert config == Holder(torch.ones(1)).to_config()


##################################
#     Tests for _find_target     #
##################################


def test_find_target_shortest_package() -> None:
    assert _find_target(Uniform) == "startorch.tensor.Uniform"


def test_find_target_module() -> None:
    assert _find_target(Holder) == f"{__name__}.Holder"


def test_find_target_local_class() -> None:
    class Local(Component):
        pass

    with pytest.raises(ValueError, match=r"cannot be imported"):
        _find_target(Local)


######################################
#     Tests for _to_config_value     #
######################################


@pytest.mark.parametrize("value", [None, True, 1, 1.5, "a"])
def test_to_config_value_scalar(value: Any) -> None:
    assert _to_config_value(value) is value


def test_to_config_value_containers() -> None:
    assert _to_config_value({"a": (1, [2])}) == {"a": [1, [2]]}


def test_to_config_value_dtype() -> None:
    assert _to_config_value(torch.int64) == "int64"


def test_to_config_value_tensor() -> None:
    assert _to_config_value(torch.zeros(0, 2, dtype=torch.long)) == {
        "_target_": "startorch.utils.tensor.make_tensor",
        "data": [],
        "dtype": "int64",
        "shape": [0, 2],
    }


def test_to_config_value_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"type object cannot be written"):
        _to_config_value(object())


#######################################
#     Tests for _decode_arguments     #
#######################################


def test_decode_arguments_configuration() -> None:
    config = {"_target_": "a.B", "value": _to_config_value(torch.ones(2))}
    assert objects_are_equal(_decode_arguments(config), {"_target_": "a.B", "value": torch.ones(2)})


@pytest.mark.parametrize("value", [1, {"a": 1}])
def test_decode_arguments_not_a_configuration(value: Any) -> None:
    assert _decode_arguments(value) is value


#####################################
#     Tests for _decode_tensors     #
#####################################


def test_decode_tensors_nested() -> None:
    value = {"a": [_to_config_value(torch.ones(2))], "b": 1}
    assert objects_are_equal(_decode_tensors(value), {"a": [torch.ones(2)], "b": 1})


def test_decode_tensors_keeps_other_configurations() -> None:
    value = {"_target_": "startorch.core.Full", "value": _to_config_value(torch.ones(2))}
    assert _decode_tensors(value) is value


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


def _find_classes() -> list[type[Component]]:
    r"""Find the concrete ``Component`` classes of ``startorch``."""
    for module in pkgutil.walk_packages(startorch.__path__, "startorch."):
        importlib.import_module(module.name)
    classes = set()
    stack = [Component]
    while stack:
        for child in stack.pop().__subclasses__():
            stack.append(child)
            if child.__module__.startswith("startorch.") and not inspect.isabstract(child):
                classes.add(child)
    return sorted(classes, key=lambda cls: f"{cls.__module__}.{cls.__qualname__}")


def _make_child(annotation: str) -> Component:
    r"""Make a minimal object of the first base class of an
    annotation."""
    factories = {
        "Op": op.Round,
        "Generator": tensor.Uniform,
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
        "input_keys": ["a", "b"],
        "keys": ["a"],
        "low": 1,
        "max_abs_value": 1.0,
        "max_value": 1.0,
        "min_value": 0.0,
        "num_categories": 3,
        "dtype": "long",
        "num_mask": 1,
        "transition": torch.ones(3, 3),
        "value": 2.0,
        "weights": torch.ones(3),
    }
    if parameter.name == "data" and annotation == "torch.Tensor":
        return torch.ones(2, 3)
    if not any(name in annotation for name in ("Generator", "Op |")):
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


# The arguments that cannot be guessed from the annotations.
SPECIAL_ARGUMENTS: dict[str, dict[str, Any]] = {
    "Choice": {"generators": [example.tabular.SwissRoll()]},
    "Merge": {"generators": [compose.Graph({"time": tensor.Uniform()})]},
    "Periodic": {"generator": example.task.Copy(), "period": 2},
    "VariableLength": {"generator": example.task.Copy(), "seq_len": 2},
    "BlockMissing": {"num_blocks": 1, "length": 2},
    "Cat": {"generators": [tensor.Uniform(), tensor.Uniform()], "changepoints": [1]},
    "Clamp": {"min_value": 0.0},
    "Graph": {"nodes": {"a": tensor.Uniform()}},
    "Node": {"parents": ["a"], "op": op.Affine(1, 1, seed=1)},
    "op.sequential.Sequential": {"ops": [op.Round()]},
    "Affine": {"in_size": 2, "out_size": 2, "seed": 1},
    "LabelNoise": {"num_classes": 3, "rate": 0.5},
    "LowRank": {"factor": torch.ones(3, 2)},
    "MLP": {"in_size": 2, "hidden_size": 2, "out_size": 2, "seed": 1},
    "Lookup": {"table": [[1.0]]},
    "VectorAutoRegressive": {"coefficients": [[0.5]]},
    "BlockDataset": {"generator": example.tabular.SwissRoll(), "num_examples": 1, "seed": 1},
    **{
        name: {"seed": 1}
        for name in [
            "Anomaly",
            "Classification",
            "Interactions",
            "MultiLabel",
            "NGram",
            "Ranking",
            "Survival",
        ]
    },
    "Markov": {"transition": torch.ones(3, 3)},
    "Model": {"variables": {"a": 1.0}},
    "Lags": {"name": "x", "num": 2},
    "temporal.combine.Periodic": {"value": temporal.Arange(), "period": 2},
    "temporal.signals.Constant": {"value": 1.0},
    "temporal.markov.Markov": {"transition": torch.ones(3, 3)},
    "temporal.autoregressive.AutoRegressive": {"coefficient": [0.5]},
    "Interleave": {
        "models": [{"_target_": "startorch.core.Model", "variables": {"time": temporal.Arange()}}]
    },
    "SegmentIndex": {"changepoints": [1]},
    "datasets.tabular.regression.LinearRegression": {"weights": [1.0]},
    "datasets.tabular.regression.Friedman1Regression": {},
    "datasets.tabular.regression.SparseUncorrelated": {},
    "datasets.tabular.classification.BlobsClassification": {"centers": [[1.0]]},
    "datasets.tabular.classification.Classification": {"seed": 1},
    "datasets.tabular.classification.MultiLabel": {"seed": 1},
    "datasets.tabular.classification.HypercubeClassification": {},
    "datasets.tabular.other.Anomaly": {"seed": 1},
    "datasets.tabular.other.Interactions": {"seed": 1},
    "datasets.tabular.other.Ranking": {"seed": 1},
    "datasets.tabular.other.Survival": {"seed": 1},
    "CopyTokens": {"num_symbols": 2, "min_length": None, "answer": "copy"},
    "NGramTokens": {"cdf": torch.ones(2, 2)},
    "ParenthesesTokens": {"num_types": 1, "min_pairs": None},
    "RecallTokens": {"num_pairs": 1, "num_keys": 2, "num_values": 2},
    "Select": {"index": 0},
    "Segments": {"components": [1.0, 2.0], "changepoints": [1]},
    "Scan": {"init": {}, "step": {"x": 1.0}, "output": "x"},
    "Apply": {"op": op.Abs(), "inputs": [1.0]},
    "Mixture": {"components": [1.0]},
    "Truncated": {"law": laws.Normal()},
    "laws.categorical.Permutation": {"size": 2},
    "MissingValues": {"rate": 0.5},
    "Outliers": {"rate": 0.5, "scale": 2.0},
    "Quantize": {"step": 0.5},
    "Shaped": {"feature_size": 2},
}


def _make_arguments(cls: type[Component]) -> dict[str, Any]:
    r"""Make the required constructor arguments of a class."""
    parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
    kwargs = {
        parameter.name: _make_argument(parameter)
        for parameter in parameters
        if parameter.default is inspect.Parameter.empty
        and parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    qualified_name = f"{cls.__module__.removeprefix('startorch.')}.{cls.__name__}"
    kwargs.update(SPECIAL_ARGUMENTS.get(qualified_name, SPECIAL_ARGUMENTS.get(cls.__name__, {})))
    return kwargs


def _make_object(cls: type[Component]) -> Component:
    r"""Make an object with the required constructor arguments."""
    return cls(**_make_arguments(cls))


@pytest.mark.parametrize("cls", _find_classes(), ids=lambda cls: cls.__name__)
def test_repr_mentions_every_argument(cls: type[Component]) -> None:
    text = repr(_make_object(cls))
    names = [
        parameter.name
        for parameter in list(inspect.signature(cls.__init__).parameters.values())[1:]
        if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    assert [name for name in names if f"{name}=" not in text and f"({name}):" not in text] == []


@pytest.mark.parametrize("cls", _find_classes(), ids=lambda cls: cls.__name__)
def test_build_under_meta_default_device(cls: type[Component]) -> None:
    kwargs = _make_arguments(cls)
    expected = repr(cls(**kwargs))
    with torch.device("meta"):
        obj = cls(**kwargs)
    assert repr(obj) == expected


@pytest.mark.parametrize(
    "factory",
    [
        partial(compose.Vanilla, [[1.0, 2.0]]),
        partial(tensor.Multinomial, [1.0, 2.0]),
        partial(compose.Choice, [1.0], weights=[1.0]),
        partial(tensor.Pareto, max_value=3.0),
        partial(tensor.Cauchy, min_value=0.0, max_value=3.0),
        partial(tensor.MultivariateNormal, mean=[0.0], covariance=[[1.0]]),
        partial(compose.Vanilla, {"value": [1.0]}),
        partial(example.tabular.LinearRegression, weights=[1.0]),
        partial(example.tabular.BlobsClassification, [[0.0, 1.0]], cluster_std=[[1.0, 1.0]]),
        partial(example.tabular.Classification, weights=[1.0, 1.0], seed=1),
        partial(example.timeseries.VectorAutoRegressive, [[0.5]]),
        partial(sequence.Arma, ar=[0.5]),
        partial(sequence.Markov, [[1.0, 1.0], [1.0, 1.0]], init=[1.0, 1.0]),
        partial(op.Lut, [1.0, 2.0]),
        partial(op.Lookup, [[1.0]]),
    ],
)
def test_build_from_data_under_meta_default_device(
    factory: Callable[[], Component],
) -> None:
    expected = repr(factory())
    with torch.device("meta"):
        obj = factory()
    assert repr(obj) == expected


@pytest.mark.parametrize(
    "obj",
    [
        compose.Vanilla(torch.tensor([math.nan, math.inf, -math.inf, 1.0])),
        tensor.Normal(min_value=-math.inf, max_value=math.inf),
        Full(math.nan),
        op.Clamp(min_value=-math.inf),
    ],
    ids=lambda obj: type(obj).__name__,
)
def test_to_config_non_finite_values_standard_json(obj: Component) -> None:
    config = json.loads(json.dumps(obj.to_config(), allow_nan=False))
    assert repr(type(obj).resolve(config)) == repr(obj)


#######################################
#     Tests for _scalar_to_config     #
#######################################


@pytest.mark.parametrize("value", [None, True, 1, 1.5, "a"])
def test_scalar_to_config_unchanged(value: float | str | None) -> None:
    assert _scalar_to_config(value) is value


@pytest.mark.parametrize(
    ("value", "name"), [(math.nan, "nan"), (math.inf, "inf"), (-math.inf, "-inf")]
)
def test_scalar_to_config_non_finite(value: float, name: str) -> None:
    assert _scalar_to_config(value) == {
        "_target_": "startorch.utils.number.make_float",
        "value": name,
    }


#########################################
#     Tests for _encode_tensor_data     #
#########################################


def test_encode_tensor_data() -> None:
    data = [[math.nan, math.inf], [-math.inf, 1.0]]
    assert _encode_tensor_data(data) == [["nan", "inf"], ["-inf", 1.0]]


@pytest.mark.parametrize("value", [1, 1.5, True, []])
def test_encode_tensor_data_unchanged(value: Any) -> None:
    assert _encode_tensor_data(value) == value


def test_decode_tensors_float() -> None:
    value = {"a": [{"_target_": "startorch.utils.number.make_float", "value": "inf"}]}
    assert _decode_tensors(value) == {"a": [math.inf]}
