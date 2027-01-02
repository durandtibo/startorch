from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.laws import EmpiricalCopula, fit

EYE = [[1.0, 0.0], [0.0, 1.0]]

#####################################
#     Tests for EmpiricalCopula     #
#####################################


def test_empirical_copula_values_of_the_columns() -> None:
    values = EmpiricalCopula([[0.0, 5.0], [1.0, 6.0]], EYE).sample(64, rng=1)
    assert torch.isin(values[:, 1], torch.tensor([5.0, 6.0])).all()


def test_empirical_copula_transform() -> None:
    table = torch.tensor([[0.0, 5.0], [1.0, 6.0]])
    value = EmpiricalCopula(table, EYE).transform(torch.tensor([[-9.0, 9.0]]), table, torch.eye(2))
    assert value.tolist() == [[0.0, 6.0]]


def test_empirical_copula_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"has to be of size"):
        EmpiricalCopula([[0.0]], EYE).sample(1, rng=1)


def test_empirical_copula_no_row() -> None:
    with pytest.raises(ValueError, match=r"at least 1 row"):
        EmpiricalCopula(torch.zeros(0, 2), EYE).sample(1, rng=1)


def test_empirical_copula_not_positive_definite() -> None:
    with pytest.raises(ValueError, match=r"positive definite"):
        EmpiricalCopula([[0.0, 5.0]], [[1.0, 2.0], [2.0, 1.0]])


#########################
#     Tests for fit     #
#########################


def table() -> torch.Tensor:
    first = torch.linspace(0.0, 1.0, 101)
    return torch.stack([first, first.exp(), torch.full((101,), 3.0)], dim=1)


def test_fit_keeps_the_margins() -> None:
    values = fit(table()).sample(20000, rng=1)
    assert values[:, 0].mean().item() == pytest.approx(0.5, abs=0.02)


def test_fit_keeps_the_dependence() -> None:
    values = fit(table()).sample(2000, rng=1)
    assert torch.corrcoef(values[:, :2].T)[0, 1].item() > 0.95


def test_fit_constant_column() -> None:
    assert objects_are_equal(fit(table()).sample(4, rng=1)[:, 2], torch.full((4,), 3.0))


def test_fit_does_not_mutate() -> None:
    data = table().flip(0)
    fit(data)
    assert objects_are_equal(data, table().flip(0))


def test_fit_not_a_tensor() -> None:
    with pytest.raises(TypeError, match=r"table"):
        fit([[1.0], [2.0]])


def test_fit_one_row() -> None:
    with pytest.raises(ValueError, match=r"at least 2 rows"):
        fit(torch.zeros(1, 2))
