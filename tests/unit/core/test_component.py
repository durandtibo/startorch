from __future__ import annotations

import copy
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
from startorch import datasets, laws, ops, processes
from startorch.core import Component, Constant, Expr, Ref
from startorch.core.component import (
    _build_shared,
    _decode_arguments,
    _decode_tensors,
    _encode_tensor_data,
    _find_definitions,
    _find_target,
    _has_configurable,
    _leaf_to_config,
    _name_shared,
    _new_line,
    _scalar_to_config,
    _to_config_value,
    _write_component,
    _write_component_config,
    _write_config,
    _write_value,
)
from startorch.laws import Uniform
from startorch.laws.kernels import RBF
from startorch.ops import Add
from startorch.utils.recursion import run_recursion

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
    assert repr(Expr.resolve(config)) == repr(Uniform(low=1.0, high=3.0))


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
    assert _find_target(Uniform) == "startorch.laws.Uniform"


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
    value = {"_target_": "startorch.core.Constant", "value": _to_config_value(torch.ones(2))}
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
#     Tests for _write_value      #
###################################


def test_write_value_scalar() -> None:
    parts: list[str] = []
    run_recursion(_write_value("abc", 0, parts))
    assert "".join(parts) == "'abc'"


def test_write_value_configurable() -> None:
    parts: list[str] = []
    run_recursion(_write_value(Point(1), 0, parts))
    assert "".join(parts) == "Point(x=1, y=0.0)"


def test_write_value_dict() -> None:
    parts: list[str] = []
    run_recursion(_write_value({"a": Point(1)}, 0, parts))
    assert "".join(parts) == "{\n    (a): Point(x=1, y=0.0)\n  }"


def test_write_value_indents_a_value_of_several_lines() -> None:
    parts: list[str] = []
    run_recursion(_write_value(torch.zeros(2, 2), 2, parts))
    assert "".join(parts) == "tensor([[0., 0.],\n            [0., 0.]])"


#####################################
#     Tests for _write_component    #
#####################################


def test_write_component_inline() -> None:
    parts: list[str] = []
    run_recursion(_write_component(Point(1), 4, parts))
    assert "".join(parts) == "Point(x=1, y=0.0)"


def test_write_component_indented() -> None:
    parts: list[str] = []
    run_recursion(_write_component(Point(Point(1)), 2, parts))
    assert "".join(parts) == "Point(\n    (x): Point(x=1, y=0.0)\n    (y): 0.0\n  )"


###############################
#     Tests for _new_line     #
###############################


def test_new_line() -> None:
    assert _new_line(3) == "\n   "


def test_new_line_maximum() -> None:
    assert _new_line(10_000) == "\n" + " " * 200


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
        "Op": ops.Round,
        "Expr": laws.Uniform,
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
    if not any(name in annotation for name in ("Op |",)):
        return values.get(parameter.name, "key")
    return _make_children(annotation)


def _make_children(annotation: str) -> Any:
    r"""Make the object, or the container of objects, of an
    annotation."""
    if annotation.startswith("Sequence["):
        return [_make_child(annotation[len("Sequence[") : -1])]
    if annotation.startswith("Mapping[str,"):
        return {"value": _make_child(annotation[len("Mapping[str,") : -1])}
    return _make_child(annotation)


# The arguments that cannot be guessed from the annotations.
SPECIAL_ARGUMENTS: dict[str, dict[str, Any]] = {
    "FunctionComposition": {"seed": 1},
    "Rollout": {"epsilon": 0.5},
    "SumKernel": {"left": RBF(), "right": RBF()},
    "ProductKernel": {"left": RBF(), "right": RBF()},
    "Mediation": {"seed": 1},
    "UserItemEvents": {"seed": 1},
    "RecommenderLogs": {"seed": 1},
    "SparseParity": {"seed": 1},
    "FractionalIntegration": {"d": 0.4},
    "AlphaStable": {"alpha": 1.5},
    "LKJCorrelation": {"size": 2},
    "AddOutliers": {"scale": 2.0},
    "BlockMask": {"num_blocks": 1, "length": 2},
    "CleanLabels": {"num_classes": 3},
    "FullLike": {"fill_value": 0.5},
    "Clamp": {"min_value": 0.0},
    "ops.sequential.Sequential": {"ops": [ops.Round()]},
    "Affine": {"in_size": 2, "out_size": 2, "seed": 1},
    "MLP": {"in_size": 2, "hidden_size": 2, "out_size": 2, "seed": 1},
    "Lookup": {"table": [[1.0]]},
    "VectorAutoRegressive": {"coefficients": [[0.5]]},
    **{
        name: {"seed": 1}
        for name in [
            "MultiLabel",
            "NGram",
        ]
    },
    "Model": {"variables": {"a": 1.0}},
    "IterableDataset": {
        "model": {"_target_": "startorch.core.Model", "variables": {"a": 1.0}},
        "batch_size": 1,
        "seed": 1,
    },
    "Dataset": {
        "model": {"_target_": "startorch.core.Model", "variables": {"a": 1.0}},
        "num_examples": 1,
        "seed": 1,
    },
    "Lags": {"name": "x", "num": 2},
    "processes.combine.Periodic": {"value": processes.Arange(), "period": 2},
    "processes.signals.Constant": {"value": 1.0},
    "processes.markov.Markov": {"transition": torch.ones(3, 3)},
    "processes.autoregressive.AutoRegressive": {"coefficient": [0.5]},
    "Interleave": {
        "models": [{"_target_": "startorch.core.Model", "variables": {"time": processes.Arange()}}]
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
    "TrackingTokens": {"num_objects": 2, "num_swaps": 1},
    "CompositionTokens": {
        "functions": torch.tensor([[0, 1]]),
        "pairs": torch.tensor([[0, 0]]),
    },
    "Select": {"index": 0},
    "Segments": {"components": [1.0, 2.0], "changepoints": [1]},
    "Scan": {"init": {}, "step": {"x": 1.0}, "output": "x"},
    "Apply": {"op": ops.Abs(), "inputs": [1.0]},
    "Mixture": {"components": [1.0]},
    "Truncated": {"law": laws.Normal()},
    "ZeroInflated": {"law": laws.Normal()},
    "laws.permutation.Permutation": {"size": 2},
    "ShiftLabels": {"num_classes": 3},
    "Quantize": {"step": 0.5},
    "AttachmentEdges": {"num_edges": 1},
    "BlockEdges": {"p_in": 0.5, "p_out": 0.5},
    "StochasticBlockModel": {"seed": 1},
    "HopTokens": {"num_pairs": 2, "num_keys": 3, "num_hops": 1},
    "StackTokens": {"num_symbols": 2, "push_prob": 0.5},
    "GrammarTokens": {
        "rules": torch.tensor([[1]]),
        "probabilities": torch.ones(1, 1),
        "num_terminals": 1,
    },
    "AutomatonTokens": {
        "transitions": torch.zeros(1, 2, dtype=torch.long),
        "accepting": torch.zeros(1, dtype=torch.bool),
    },
    "RegularGrammar": {"transitions": [[0]], "accepting": [0]},
    "PalindromeTokens": {"num_symbols": 3, "prob": 0.5},
    "InductionTokens": {"num_symbols": 3, "period": 2},
    "ModularTokens": {"modulus": 5, "operation": "add"},
    "BiasedClassification": {"seed": 1},
    "TreatmentEffect": {"seed": 1},
    "Hierarchical": {"seed": 1},
    "CategoryEffects": {"effects": torch.zeros(1, 2, 2)},
    "MixedTable": {"seed": 1},
    "CompetingRisks": {"seed": 1},
    "HawkesGaps": {"baseline": torch.ones(1), "decay": 1.0},
    "AsCategory": {"num_categories": 2},
    "Index": {"index": 0},
    "MarkedHawkes": {"baseline": [1.0], "branching": [[0.5]]},
    "LinearGaussianStateSpace": {"transition": [[0.5]], "observation": [[1.0]]},
    "RegimeSwitching": {"transition": [[1.0]], "means": [0.0], "stds": [1.0]},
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
        partial(laws.Categorical, [1.0, 2.0]),
        partial(laws.Pareto, 1.0, 2.0),
        partial(laws.MultivariateNormal, mean=[0.0], covariance=[[1.0]]),
        partial(datasets.tabular.LinearRegression, weights=[1.0]),
        partial(datasets.tabular.BlobsClassification, [[0.0, 1.0]], cluster_std=[[1.0, 1.0]]),
        partial(datasets.tabular.Classification, weights=[1.0, 1.0], seed=1),
        partial(datasets.timeseries.VectorAutoRegressive, [[0.5]]),
        partial(processes.Arma, ar=[0.5]),
        partial(processes.Markov, [[1.0, 1.0], [1.0, 1.0]], init=[1.0, 1.0]),
        partial(ops.Lut, [1.0, 2.0]),
        partial(ops.Lookup, [[1.0]]),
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
        Constant(torch.tensor([math.nan, math.inf, -math.inf, 1.0])),
        Constant(math.nan),
        ops.Clamp(min_value=-math.inf),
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


####################################
#     Tests for shared objects     #
####################################


def test_to_config_shared_object() -> None:
    u = Uniform()
    assert (u - u).to_config()["inputs"][1] == {"_shared_": "shared0"}


def test_resolve_shared_object() -> None:
    u = Uniform()
    expr = Expr.resolve((u - u).to_config())
    assert expr.inputs["0"] is expr.inputs["1"]


def test_resolve_shared_object_does_not_mutate_the_configuration() -> None:
    u = Uniform()
    config = (u - u).to_config()
    expected = copy.deepcopy(config)
    Expr.resolve(config)
    assert config == expected


def test_resolve_shared_object_missing() -> None:
    with pytest.raises(ValueError, match=r"shared object 'a' is missing"):
        _build_shared({"_shared_": "a"}, {}, {})


def test_name_shared() -> None:
    u = Uniform()
    assert _name_shared(u * 2 - u) == {id(u): "shared0"}


def test_name_shared_ignores_constants_and_references() -> None:
    constant, ref = Constant(1.0), Ref("x")
    assert _name_shared(Add()(constant, constant, ref, ref)) == {}


def test_find_definitions() -> None:
    definitions: dict = {}
    _find_definitions([{"a": {"_target_": "t", "_shared_": "s"}}], definitions)
    assert definitions == {"s": {"_target_": "t", "_shared_": "s"}}


###########################################################
#     Tests for the shared objects of _to_config_value     #
###########################################################


def test_to_config_value_not_shared() -> None:
    assert _to_config_value(Uniform(), {}, set()) == {
        "_target_": "startorch.laws.Uniform",
        "low": 0.0,
        "high": 1.0,
        "shape": None,
        "axes": [],
    }


def test_to_config_value_first_use_of_shared_object() -> None:
    law = Uniform()
    written: set[int] = set()
    config = _to_config_value(law, {id(law): "shared0"}, written)
    assert (config["_shared_"], written) == ("shared0", {id(law)})


def test_to_config_value_written_shared_object() -> None:
    law = Uniform()
    assert _to_config_value(law, {id(law): "shared0"}, {id(law)}) == {"_shared_": "shared0"}


###################################
#     Tests for _write_config     #
###################################


def test_write_config() -> None:
    assert run_recursion(_write_config([1, {"a": torch.float32}], {}, set())) == [
        1,
        {"a": "float32"},
    ]


def test_write_config_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"cannot be written in a configuration"):
        run_recursion(_write_config([object()], {}, set()))


#############################################
#     Tests for _write_component_config     #
#############################################


def test_write_component_config() -> None:
    assert run_recursion(_write_component_config(Point(1), {}, set())) == {
        "_target_": f"{__name__}.Point",
        "x": 1,
        "y": 0.0,
    }


def test_write_component_config_written_shared_object() -> None:
    point = Point(1)
    call = _write_component_config(point, {id(point): "shared0"}, {id(point)})
    assert run_recursion(call) == {"_shared_": "shared0"}


#####################################
#     Tests for _leaf_to_config     #
#####################################


def test_leaf_to_config_dtype() -> None:
    assert _leaf_to_config(torch.int64) == "int64"


def test_leaf_to_config_tensor() -> None:
    assert _leaf_to_config(torch.ones(1))["dtype"] == "float32"


def test_leaf_to_config_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"cannot be written in a configuration"):
        _leaf_to_config(object())
