r"""Test that the random streams of the composites are independent."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch import compose, example, op, sequence, tensor, transformer

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core import Op

#################################################
#     Tests for the draws of the composites     #
#################################################

FIELDS = compose.Graph({"a": tensor.Uniform()})
NODES = {"a": tensor.Shaped(tensor.Uniform(), 2), "b": compose.Node(["a"], op.Argmax())}

GENERATORS: dict[str, tuple[Callable[[], object], tuple[int, ...]]] = {
    "law": (tensor.Normal, (2, 3)),
    "law-random-parameter": (lambda: tensor.Normal(mean=tensor.Uniform()), (2, 3)),
    "integer": (lambda: tensor.Integer(0, 5), (2, 3)),
    "add": (lambda: compose.Map(op.Add(), [tensor.Uniform(), tensor.Uniform()]), (2, 3)),
    "linear": (lambda: compose.Map(op.Linear(), [tensor.Uniform(), 1.0, 0.0]), (2, 3)),
    "sine-wave": (lambda: compose.Map(op.SineWave(), [tensor.Uniform(), 1.0, 0.0, 1.0]), (2, 3)),
    "choice": (lambda: compose.Choice([tensor.Uniform()]), (2, 3)),
    "transform": (lambda: compose.Transform(tensor.Uniform(), op.Round()), (2, 3)),
    "dirichlet": (tensor.Dirichlet, (2, 3)),
    "low-rank": (lambda: tensor.LowRank(tensor.Uniform(), rank=2), (2, 3)),
    "multivariate-normal": (tensor.MultivariateNormal, (2, 3)),
    "autoregressive": (
        lambda: sequence.AutoRegressive(
            value=0.0, coefficient=0.5, noise=tensor.Normal(), order=2, max_abs_value=5.0
        ),
        (2, 3),
    ),
    "cat": (lambda: sequence.Cat([tensor.Uniform(), 1.0], changepoints=[1]), (2, 3)),
    "markov": (lambda: sequence.Markov(torch.ones(3, 3)), (2, 3)),
    "periodic": (lambda: compose.Periodic(tensor.Uniform(), period=2), (2, 3)),
    "fields": (lambda: FIELDS, (2, 3)),
    "dag": (lambda: compose.Graph(NODES), (2, 3)),
    "example-choice": (lambda: compose.Choice([FIELDS]), (2, 3)),
    "merge": (
        lambda: compose.Merge([compose.Graph({"time": tensor.Uniform()})]),
        (2, 3, 1),
    ),
    "union": (lambda: compose.Union([FIELDS]), (2, 3)),
    "example-periodic": (lambda: compose.Periodic(FIELDS, period=2), (2, 3)),
    "example-transform": (
        lambda: compose.Transform(FIELDS, transformer.Remove(["z"], missing_ok=True)),
        (2, 3),
    ),
    "variable-length": (lambda: compose.VariableLength(FIELDS, seq_len=3), (2,)),
    "adding": (example.task.Adding, (2, 4)),
    "anomaly": (lambda: example.tabular.Anomaly(seed=1), (4,)),
    "arithmetic": (example.task.Arithmetic, (2, 9)),
    "blobs": (lambda: example.tabular.BlobsClassification([[0.0, 1.0]]), (4,)),
    "change-points": (example.timeseries.ChangePoints, (2, 4)),
    "checkerboard": (example.tabular.CheckerboardClassification, (4,)),
    "circles": (example.tabular.CirclesClassification, (4,)),
    "classification": (lambda: example.tabular.Classification(seed=1), (4,)),
    "copy": (example.task.Copy, (2, 5)),
    "friedman1": (example.tabular.Friedman1Regression, (4,)),
    "hypercube": (example.tabular.HypercubeClassification, (4,)),
    "interactions": (lambda: example.tabular.Interactions(seed=1), (4,)),
    "key-value": (example.task.KeyValueRecall, (2, 9)),
    "linear-regression": (lambda: example.tabular.LinearRegression(weights=[1.0]), (4,)),
    "multilabel": (lambda: example.tabular.MultiLabel(seed=1), (4,)),
    "ngram": (lambda: example.task.NGram(seed=1), (2, 4)),
    "parentheses": (example.task.Parentheses, (2, 4)),
    "ranking": (lambda: example.tabular.Ranking(seed=1), (4,)),
    "scurve": (example.tabular.SCurve, (4,)),
    "survival": (lambda: example.tabular.Survival(seed=1), (4,)),
    "swissroll": (example.tabular.SwissRoll, (4,)),
}

TRANSFORMERS: dict[str, tuple[Callable[[], object], object]] = {
    "sequential": (
        lambda: transformer.Sequential([transformer.Outliers("x", rate=0.5, scale=1.0)]),
        {"x": torch.ones(2, 3)},
    ),
    "outliers": (
        lambda: transformer.Outliers("x", rate=0.5, scale=1.0),
        {"x": torch.ones(2, 3)},
    ),
    "label-noise": (
        lambda: transformer.LabelNoise("x", num_classes=2, rate=0.5),
        {"x": torch.ones(2, 3, dtype=torch.long)},
    ),
}


OPS: dict[str, tuple[Callable[[], Op], torch.Tensor]] = {
    "sequential": (lambda: op.Sequential([op.MaskSquare(1)]), torch.ones(2, 3, 3)),
    "mask-square": (lambda: op.MaskSquare(1), torch.ones(2, 3, 3)),
}


def draw_after_seed() -> torch.Tensor:
    rng = make_torch_generator(1)
    torch.randint(2**63 - 1, (), generator=rng)
    return torch.rand(4, generator=rng)


@pytest.mark.parametrize("name", GENERATORS)
def test_generator_consumes_one_draw(name: str) -> None:
    factory, size = GENERATORS[name]
    rng = make_torch_generator(1)
    factory().generate(size, rng=rng)
    assert objects_are_equal(torch.rand(4, generator=rng), draw_after_seed())


@pytest.mark.parametrize("name", TRANSFORMERS)
def test_transformer_consumes_one_draw(name: str) -> None:
    factory, data = TRANSFORMERS[name]
    rng = make_torch_generator(1)
    factory().transform(data, rng=rng)
    assert objects_are_equal(torch.rand(4, generator=rng), draw_after_seed())


@pytest.mark.parametrize("name", OPS)
def test_op_consumes_one_draw(name: str) -> None:
    factory, inputs = OPS[name]
    rng = make_torch_generator(1)
    factory().apply(inputs, rng=rng)
    assert objects_are_equal(torch.rand(4, generator=rng), draw_after_seed())


@pytest.mark.parametrize(
    "call",
    [
        lambda rng: tensor.Shaped(1.0, 2).generate((2, 3), rng=rng),
        lambda rng: compose.Map(op.Add(), [1.0, 2.0]).generate((2, 3), rng=rng),
        lambda rng: op.Round().apply(torch.ones(2), rng=rng),
    ],
)
def test_deterministic_call_consumes_no_draw(call: Callable[[torch.Generator], object]) -> None:
    rng = make_torch_generator(1)
    call(rng)
    assert objects_are_equal(rng.get_state(), make_torch_generator(1).get_state())


####################################################
#     Tests for the values of unchanged children   #
####################################################


def generate(generator: object, size: tuple[int, ...] = (2, 3)) -> object:
    return generator.generate(size, rng=make_torch_generator(1))


def test_fields_added_and_reordered_keys() -> None:
    first = generate(compose.Graph({"b": tensor.Normal()}))
    second = generate(compose.Graph({"a": tensor.Normal(), "b": tensor.Normal()}))
    assert objects_are_equal(first["b"], second["b"])


def test_dag_added_node() -> None:
    first = generate(compose.Graph({"b": tensor.Normal()}))
    second = generate(compose.Graph({"a": tensor.Uniform(), "b": tensor.Normal()}))
    assert objects_are_equal(first["b"], second["b"])


def test_law_noise_with_random_parameter() -> None:
    constant = generate(tensor.Normal(mean=1.0))
    random = generate(tensor.Normal(mean=tensor.Uniform(1.0, 1.0)))
    assert objects_are_equal(constant, random)


def test_add_appended_term() -> None:
    first = generate(compose.Map(op.Add(), [tensor.Normal()]))
    second = generate(compose.Map(op.Add(), [tensor.Normal(), 0.0]))
    assert objects_are_equal(first, second)


def test_union_appended_generator() -> None:
    first = generate(compose.Union([FIELDS]))
    second = generate(compose.Union([FIELDS, compose.Graph({"b": tensor.Normal()})]))
    assert objects_are_equal(first["a"], second["a"])


def test_classification_useless_features() -> None:
    first = generate(example.tabular.Classification(feature_size=6, redundant_size=0, seed=1), (4,))
    second = generate(
        example.tabular.Classification(feature_size=9, redundant_size=0, seed=1), (4,)
    )
    assert objects_are_equal(first["target"], second["target"])
