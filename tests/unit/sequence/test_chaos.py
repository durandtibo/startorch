from __future__ import annotations

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import LogisticMap

#################################
#     Tests for LogisticMap     #
#################################


def test_logistic_map_repr() -> None:
    assert repr(LogisticMap()) == "LogisticMap(r=4.0, warmup=100)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_logistic_map_generate_shape(size: tuple[int, ...]) -> None:
    assert LogisticMap().generate(size).shape == size


def test_logistic_map_generate_recursion() -> None:
    values = LogisticMap(r=3.5, warmup=0).generate((4, 10), rng=make_torch_generator(1))
    assert values[:, 1:].allclose(3.5 * values[:, :-1] * (1 - values[:, :-1]))


def test_logistic_map_generate_warmup() -> None:
    long = LogisticMap(warmup=0).generate((2, 5), rng=make_torch_generator(1))
    values = LogisticMap(warmup=3).generate((2, 2), rng=make_torch_generator(1))
    assert objects_are_equal(values, long[:, 3:])


def test_logistic_map_generate_range() -> None:
    values = LogisticMap().generate((10, 100), rng=make_torch_generator(1))
    assert 0.0 <= values.min().item() <= values.max().item() <= 1.0


@pytest.mark.parametrize(("name", "value"), [("r", 4.5), ("r", -1.0), ("warmup", -1)])
def test_logistic_map_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        LogisticMap(**{name: value})
