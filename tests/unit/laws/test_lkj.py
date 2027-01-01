from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import LKJCorrelation

####################################
#     Tests for LKJCorrelation     #
####################################


def log_prob(value: torch.Tensor, concentration: float) -> torch.Tensor:
    law = LKJCorrelation(value.shape[-1])
    return law.log_prob(value, torch.tensor(concentration, dtype=value.dtype))


def test_lkj_correlation_values_are_correlations() -> None:
    values = LKJCorrelation(4).sample(100, rng=1)
    assert torch.linalg.cholesky_ex(values).info.sum().item() == 0


def test_lkj_correlation_diagonal() -> None:
    values = LKJCorrelation(3).sample(5, rng=1)
    assert values.diagonal(dim1=1, dim2=2).tolist() == [[1.0] * 3] * 5


def test_lkj_correlation_marginal() -> None:
    # a correlation is 2 * Beta(b, b) - 1, with b = concentration + (size - 2) / 2
    values = LKJCorrelation(3, 2.0).sample(50000, rng=1)[:, 2, 1]
    assert values.double().var().item() == pytest.approx(1 / 6, abs=0.005)


def test_lkj_correlation_uniform_density_of_two() -> None:
    # the correlation is uniform in (-1, 1)
    value = torch.tensor([[[1.0, 0.3], [0.3, 1.0]]])
    assert log_prob(value, 1.0).item() == pytest.approx(-0.6931472)


def test_lkj_correlation_density_is_a_power_of_the_determinant() -> None:
    values = LKJCorrelation(4).sample(3, rng=1).double()
    difference = log_prob(values, 3.0) - 2.0 * torch.logdet(values)
    assert objects_are_allclose(difference, difference[:1].expand(3), atol=1e-6)


@pytest.mark.parametrize(
    "value",
    [
        [[1.0, 2.0], [2.0, 1.0]],
        [[2.0, 0.0], [0.0, 1.0]],
        [[1.0, 0.5], [0.0, 1.0]],
    ],
    ids=["not-positive", "diagonal", "not-symmetric"],
)
def test_lkj_correlation_density_outside(value: list) -> None:
    assert log_prob(torch.tensor([value]), 1.0).tolist() == [-torch.inf]


def test_lkj_correlation_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"size"):
        LKJCorrelation(1)


def test_lkj_correlation_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        LKJCorrelation(2, 0.0)
