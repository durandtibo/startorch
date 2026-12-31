r"""Test the descriptions of the data of the built-in classes."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch import compose, example, op, sequence, tensor
from startorch.core import Field
from startorch.core.field import kind_of

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core import Generator

TABULAR: dict[str, Callable[[], Generator]] = {
    name: getattr(example.tabular, name)
    for name in [
        "CheckerboardClassification",
        "CirclesClassification",
        "Friedman1Regression",
        "Friedman2Regression",
        "Friedman3Regression",
        "HypercubeClassification",
        "MoonsClassification",
        "SCurve",
        "SparseUncorrelated",
        "SpiralsClassification",
        "SwissRoll",
    ]
} | {
    "Anomaly": lambda: example.tabular.Anomaly(seed=1),
    "BlobsClassification": lambda: example.tabular.BlobsClassification([[0.0, 1.0, 2.0]]),
    "Classification": lambda: example.tabular.Classification(seed=1),
    "Interactions": lambda: example.tabular.Interactions(seed=1),
    "LinearRegression": lambda: example.tabular.LinearRegression(weights=[1.0, 2.0]),
    "MultiLabel": lambda: example.tabular.MultiLabel(seed=1),
    "Ranking": lambda: example.tabular.Ranking(seed=1),
    "Survival": lambda: example.tabular.Survival(seed=1),
}

SERIES: dict[str, Callable[[], Generator]] = {
    "Adding": example.task.Adding,
    "Arithmetic": example.task.Arithmetic,
    "Arithmetic-mask": lambda: example.task.Arithmetic(min_digits=1),
    "ChangePoints": example.timeseries.ChangePoints,
    "Copy": example.task.Copy,
    "Copy-mask": lambda: example.task.Copy(min_length=1),
    "KeyValueRecall": example.task.KeyValueRecall,
    "Lorenz": example.timeseries.Lorenz,
    "NGram": lambda: example.task.NGram(seed=1),
    "Parentheses": example.task.Parentheses,
    "Reverse": example.task.Reverse,
    "SortTask": example.task.SortTask,
    "VectorAutoRegressive": lambda: example.timeseries.VectorAutoRegressive([[0.5]]),
    "Arange": sequence.Arange,
    "Arma": lambda: sequence.Arma(ar=[0.5]),
    "AutoRegressive": lambda: sequence.AutoRegressive(
        value=0.0, coefficient=0.5, noise=1.0, order=2, max_abs_value=5.0
    ),
    "Cat": lambda: sequence.Cat([tensor.Uniform(), 1.0], changepoints=[1]),
    "ColoredNoise": sequence.ColoredNoise,
    "Constant": lambda: sequence.Constant(tensor.Integer(0, 3)),
    "Cumsum": lambda: sequence.Cumsum(tensor.Integer(0, 3)),
    "Garch": sequence.Garch,
    "HawkesProcess": sequence.HawkesProcess,
    "LogisticMap": sequence.LogisticMap,
    "Markov": lambda: sequence.Markov(torch.ones(3, 3)),
    "OrnsteinUhlenbeck": sequence.OrnsteinUhlenbeck,
    "PoissonProcess": sequence.PoissonProcess,
    "Sort": lambda: sequence.Sort(tensor.Uniform()),
    "Wiener": sequence.Wiener,
}

TENSORS: dict[str, Callable[[], Generator]] = {
    name: getattr(tensor, name)
    for name in [
        "Bernoulli",
        "Beta",
        "Cauchy",
        "Exponential",
        "Eye",
        "Gamma",
        "HalfCauchy",
        "HalfNormal",
        "Laplace",
        "LogNormal",
        "Normal",
        "Permutation",
        "Poisson",
        "StudentT",
        "Uniform",
        "Weibull",
        "Dirichlet",
        "MultivariateNormal",
        "Pareto",
    ]
} | {
    "AsinhUniform": lambda: tensor.AsinhUniform(-1.0, 1.0),
    "Binomial": lambda: tensor.Binomial(3, 0.5),
    "Integer": lambda: tensor.Integer(0, 3),
    "LogUniform": lambda: tensor.LogUniform(1.0, 2.0),
    "LowRank": lambda: tensor.LowRank(torch.ones(3, 2)),
    "Multinomial": lambda: tensor.Multinomial([1.0, 2.0]),
    "NegativeBinomial": lambda: tensor.NegativeBinomial(3.0, 0.5),
    "Shaped": lambda: tensor.Shaped(tensor.Shaped(tensor.Normal(), 2), 3),
}

COMPOSITIONS: dict[str, Callable[[], Generator]] = {
    "Choice": lambda: compose.Choice([tensor.Normal(), 1.0]),
    "Map": lambda: compose.Map(op.Exp(), [tensor.Normal()]),
    "Merge": lambda: compose.Merge([compose.Graph({"time": tensor.Shaped(tensor.Uniform(), 1)})]),
    "Periodic": lambda: compose.Periodic(example.task.Copy(), period=5),
    "Transform": lambda: compose.Transform(tensor.Normal(), op.Threshold()),
    "Union": lambda: compose.Union([example.tabular.SwissRoll()]),
    "Vanilla": lambda: compose.Vanilla(torch.ones(2, 9)),
    "VariableLength": lambda: compose.VariableLength(tensor.Shaped(tensor.Normal(), 3), seq_len=2),
    "Graph": lambda: compose.Graph(
        {
            "z": tensor.Shaped(tensor.Normal(), 3),
            "x": compose.Node(["z", "z"], op.Affine(6, 2, seed=1), noise=tensor.Normal()),
        }
    ),
}


def make_cases(
    factories: dict[str, Callable[[], Generator]], size: tuple[int, ...]
) -> list[object]:
    return [pytest.param(factory, size, id=name) for name, factory in factories.items()]


CASES = [
    *make_cases(TABULAR, (4,)),
    *make_cases(TABULAR, (0,)),
    *make_cases(SERIES, (2, 9)),
    *make_cases(TENSORS, (3, 3)),
    *make_cases(COMPOSITIONS, (2, 9)),
]


@pytest.mark.parametrize(("factory", "size"), CASES)
def test_generated_data_matches_spec(
    factory: Callable[[], Generator], size: tuple[int, ...]
) -> None:
    generator = factory()
    data = generator.generate(size, rng=1)
    spec = generator.spec
    values = data if isinstance(data, dict) else {"": data}
    fields = spec if isinstance(spec, dict) else {"": spec}
    assert {key: kind_of(value.dtype) for key, value in values.items()} == {
        key: field.kind for key, field in fields.items()
    }


@pytest.mark.parametrize(
    "module",
    [compose, tensor, sequence, example.tabular, example.task, example.timeseries],
)
def test_every_public_class_has_a_case(module: object) -> None:
    names = {name.split("-")[0] for name in TABULAR | SERIES | TENSORS | COMPOSITIONS}
    public = {name for name in module.__all__ if name[0].isupper()}
    assert public - names - {"FlatExampleGenerator", "Node"} == set()


@pytest.mark.parametrize(
    "make",
    [
        lambda: compose.Periodic(example.tabular.Friedman1Regression(), period=2),
        lambda: compose.VariableLength(example.tabular.SwissRoll(), seq_len=2),
        lambda: compose.Merge([example.tabular.Survival(seed=1)]),
    ],
)
def test_time_operation_on_data_without_time(make: Callable[[], Generator]) -> None:
    with pytest.raises(ValueError, match=r"needs a time axis"):
        make()


def test_graph_incorrect_feature_size() -> None:
    nodes = {
        "z": tensor.Shaped(tensor.Normal(), 3),
        "x": compose.Node(["z"], op.Affine(4, 1, seed=1)),
    }
    with pytest.raises(ValueError, match=r"`inputs` has to have 4 features"):
        compose.Graph(nodes)


def test_map_incorrect_kind() -> None:
    with pytest.raises(TypeError, match=r"The indices have to be integers"):
        compose.Map(op.Lut([1.0]), [tensor.Normal()])


def test_graph_noise_on_integers() -> None:
    nodes = {
        "z": tensor.Integer(0, 3),
        "x": compose.Node(["z"], op.Neg(), noise=tensor.Normal()),
    }
    with pytest.raises(TypeError, match=r"Noise cannot be added to an output of kind 'int'"):
        compose.Graph(nodes)


def test_graph_spec() -> None:
    graph = COMPOSITIONS["Graph"]()
    assert graph.spec == {"z": Field("float", (3,)), "x": Field("float", (2,))}
