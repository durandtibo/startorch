from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Stream
from startorch.example.timeseries import VectorAutoRegressive

##########################################
#     Tests for VectorAutoRegressive     #
##########################################


def test_vector_auto_regressive_repr() -> None:
    assert str(VectorAutoRegressive([[0.5]])).startswith("VectorAutoRegressive(")


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0)])
def test_vector_auto_regressive_generate_shape(size: tuple[int, int]) -> None:
    batch = VectorAutoRegressive(torch.zeros(3, 3)).generate(size)
    assert batch["value"].shape == (*size, 3)


def test_vector_auto_regressive_generate_recursion() -> None:
    values = VectorAutoRegressive([[0.0, 1.0], [0.0, 0.0]], warmup=0).generate(
        (4, 2), rng=make_torch_generator(1)
    )["value"]
    noise = torch.randn(4, 2, 2, generator=Stream.from_rng(make_torch_generator(1)).torch("cpu"))
    assert values[:, 1].allclose(noise[:, 1] + torch.stack([noise[:, 0, 1], torch.zeros(4)], dim=1))


def test_vector_auto_regressive_generate_warmup() -> None:
    long = VectorAutoRegressive([[0.5]], warmup=0).generate((2, 5), rng=make_torch_generator(1))
    values = VectorAutoRegressive([[0.5]], warmup=3).generate((2, 2), rng=make_torch_generator(1))
    assert objects_are_equal(values["value"], long["value"][:, 3:])


def test_vector_auto_regressive_does_not_share_data() -> None:
    coefficients = torch.zeros(1, 1)
    generator = VectorAutoRegressive(coefficients, noise_std=0.0)
    coefficients.add_(1)
    assert objects_are_equal(generator.generate((1, 2))["value"], torch.zeros(1, 2, 1))


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 4, 1), "at most 2")])
def test_vector_auto_regressive_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VectorAutoRegressive([[0.5]]).generate(size)


@pytest.mark.parametrize(
    ("coefficients", "match"),
    [([0.5], "2D"), ([[0.5, 0.5]], "square"), ([[math.nan]], "finite")],
)
def test_vector_auto_regressive_incorrect_coefficients(coefficients: list, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        VectorAutoRegressive(coefficients)


@pytest.mark.parametrize(("name", "value"), [("noise_std", -1.0), ("warmup", -1)])
def test_vector_auto_regressive_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        VectorAutoRegressive([[0.5]], **{name: value})


@pytest.mark.parametrize("coefficients", [[[1.0]], [[3.0]], [[0.5, 0.5], [0.5, 0.5]]])
def test_vector_auto_regressive_non_stationary(coefficients: list[list[float]]) -> None:
    with pytest.raises(ValueError, match=r"`coefficients` have to give a stationary process"):
        VectorAutoRegressive(coefficients)
