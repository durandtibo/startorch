from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.processes import LogisticMap

#################################
#     Tests for LogisticMap     #
#################################


def test_logistic_map_recurrence() -> None:
    values = LogisticMap(r=3.0, warmup=0).sample(4, sizes={"time": 2}, rng=1)
    assert torch.allclose(values[:, 1], 3.0 * values[:, 0] * (1.0 - values[:, 0]))


def test_logistic_map_zero_parameter() -> None:
    assert LogisticMap(r=0.0).sample(1, sizes={"time": 2}, rng=1).tolist() == [[0.0, 0.0]]


def test_logistic_map_range() -> None:
    values = LogisticMap().sample(100, sizes={"time": 20}, rng=1)
    assert bool(((values >= 0) & (values <= 1)).all())


def test_logistic_map_shape_of_a_step() -> None:
    assert LogisticMap(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_logistic_map_shape() -> None:
    assert LogisticMap().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_logistic_map_same_seed() -> None:
    expr = LogisticMap()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_logistic_map_different_seeds() -> None:
    expr = LogisticMap()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_logistic_map_config_round_trip() -> None:
    expr = LogisticMap()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_logistic_map_is_causal() -> None:
    expr = LogisticMap()
    assert objects_are_allclose(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_logistic_map_negative_parameter() -> None:
    with pytest.raises(ValueError, match=r"r"):
        LogisticMap(r=-1.0)


def test_logistic_map_large_parameter() -> None:
    with pytest.raises(ValueError, match=r"r"):
        LogisticMap(r=4.5)
