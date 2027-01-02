from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import vector_auto_regressive

##########################################
#     Tests for vector_auto_regressive     #
##########################################


def test_vector_auto_regressive_repr() -> None:
    assert str(vector_auto_regressive([[0.5]])).startswith("vector_auto_regressive(")


@pytest.mark.parametrize("size", [(4, 1), (4, 5), (0, 3), (2, 0)])
def test_vector_auto_regressive_sample_shape(size: tuple[int, int]) -> None:
    dataset = vector_auto_regressive(torch.eye(3) * 0.5, warmup=2)
    assert dataset.sample(size[0], sizes={"time": size[1]}, rng=1)["value"].shape == (*size, 3)


def test_vector_auto_regressive_sample_recursion() -> None:
    matrix = torch.tensor([[0.0, 0.5], [0.0, 0.0]])
    values = vector_auto_regressive(matrix, noise_std=0.1, warmup=0).sample(
        1000, sizes={"time": 3}, rng=1
    )["value"]
    residual = values[:, 2] - values[:, 1] @ matrix.T
    assert residual.std().item() == pytest.approx(0.1, abs=0.01)


def test_vector_auto_regressive_sample_warmup() -> None:
    values = vector_auto_regressive([[0.5]], warmup=3).sample(2, sizes={"time": 4}, rng=1)["value"]
    long = vector_auto_regressive([[0.5]], warmup=0).sample(2, sizes={"time": 7}, rng=1)["value"]
    assert objects_are_equal(values, long[:, 3:])


def test_vector_auto_regressive_does_not_share_data() -> None:
    matrix = torch.zeros(1, 1)
    dataset = vector_auto_regressive(matrix, noise_std=0.0)
    matrix.fill_(0.5)
    assert repr(dataset).count("0.5") == 0


@pytest.mark.parametrize(
    ("coefficients", "match"),
    [([1.0], "coefficients"), ([[0.1, 0.2]], "square matrix"), ([[float("nan")]], "coefficients")],
)
def test_vector_auto_regressive_incorrect_coefficients(coefficients: list, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        vector_auto_regressive(coefficients)


@pytest.mark.parametrize(("name", "value"), [("noise_std", -1.0), ("warmup", -1)])
def test_vector_auto_regressive_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        vector_auto_regressive([[0.5]], **{name: value})


def test_vector_auto_regressive_non_stationary() -> None:
    with pytest.raises(ValueError, match=r"`coefficients` have to give a stationary process"):
        vector_auto_regressive([[1.5]])
