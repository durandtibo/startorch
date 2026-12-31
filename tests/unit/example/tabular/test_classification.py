from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.tabular import Classification
from startorch.example.tabular.classification import _make_cdf

###############################
#     Tests for _make_cdf     #
###############################


def test_make_cdf_default() -> None:
    assert objects_are_equal(_make_cdf(None, 4), torch.tensor([0.25, 0.5, 0.75, 1.0]))


def test_make_cdf_weights() -> None:
    assert objects_are_equal(_make_cdf([1, 0, 3], 3), torch.tensor([0.25, 0.25, 1.0]))


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        ([1.0], "has to have 2 values"),
        ([1.0, math.nan], "finite"),
        ([1.0, -1.0], "non-negative"),
        ([0.0, 0.0], "not all zero"),
    ],
)
def test_make_cdf_incorrect_weights(weights: list[float], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _make_cdf(weights, 2)


def test_make_cdf_large_weights() -> None:
    assert _make_cdf([3e38, 3e38], 2).equal(torch.tensor([0.5, 1.0]))


####################################
#     Tests for Classification     #
####################################


def test_classification_repr() -> None:
    assert str(Classification(seed=1)).startswith("Classification(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_classification_generate_shape(size: tuple[int, ...]) -> None:
    batch = Classification(feature_size=5, seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": size,
        "feature": (*size, 5),
    }


def test_classification_generate_targets() -> None:
    batch = Classification(num_classes=3, seed=1).generate((1000,), rng=make_torch_generator(1))
    assert batch["target"].unique().tolist() == [0, 1, 2]


def test_classification_generate_class_with_zero_weight() -> None:
    generator = Classification(num_classes=3, weights=[1.0, 0.0, 0.0], seed=1)
    assert objects_are_equal(generator.generate((100,))["target"], torch.zeros(100).long())


def test_classification_generate_class_weights() -> None:
    batch = Classification(weights=[9.0, 1.0], seed=1).generate(
        (10000,), rng=make_torch_generator(1)
    )
    assert 0.08 < batch["target"].float().mean().item() < 0.12


def test_classification_generate_redundant_features() -> None:
    features = Classification(
        feature_size=10, informative_size=3, redundant_size=4, seed=1
    ).generate((100,), rng=make_torch_generator(1))["feature"]
    assert torch.linalg.matrix_rank(features[:, :7], atol=1e-3).item() == 3


def test_classification_generate_informative_features_depend_on_class() -> None:
    generator = Classification(feature_size=2, redundant_size=0, class_sep=100.0, seed=1)
    batch = generator.generate((1000,), rng=make_torch_generator(1))
    first, second = (batch["feature"][batch["target"] == i].mean(dim=0) for i in (0, 1))
    assert (first - second).norm().item() > 10


def test_classification_generate_useless_features_do_not_depend_on_class() -> None:
    generator = Classification(feature_size=5, redundant_size=0, class_sep=100.0, seed=1)
    batch = generator.generate((10000,), rng=make_torch_generator(1))
    assert batch["feature"][batch["target"] == 1][:, 2:].mean(dim=0).abs().max().item() < 0.1


def test_classification_generate_same_seed() -> None:
    assert objects_are_equal(
        Classification(seed=1).generate((4,), rng=make_torch_generator(2)),
        Classification(seed=1).generate((4,), rng=make_torch_generator(2)),
    )


def test_classification_generate_different_seeds() -> None:
    first = Classification(seed=1).generate((4,), rng=make_torch_generator(2))
    second = Classification(seed=2).generate((4,), rng=make_torch_generator(2))
    assert not first["feature"].equal(second["feature"])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_classes", 1),
        ("feature_size", 0),
        ("informative_size", 0),
        ("redundant_size", -1),
        ("class_sep", -1.0),
        ("class_sep", math.inf),
    ],
)
def test_classification_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Classification(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["num_classes", "feature_size", "seed"])
def test_classification_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Classification(**{"seed": 1, name: 2.5})


def test_classification_too_many_features() -> None:
    with pytest.raises(ValueError, match=r"lower or equal to `feature_size`"):
        Classification(feature_size=3, seed=1)
