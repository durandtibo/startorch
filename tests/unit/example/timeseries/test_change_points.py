from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.timeseries import ChangePoints

##################################
#     Tests for ChangePoints     #
##################################


def test_change_points_repr() -> None:
    assert repr(ChangePoints()) == "ChangePoints(rate=0.05, level_std=2.0, noise_std=0.5)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0)])
def test_change_points_generate_shape(size: tuple[int, int]) -> None:
    batch = ChangePoints().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {"value": size, "target": size}


def test_change_points_generate_every_step() -> None:
    batch = ChangePoints(rate=1.0).generate((2, 4))
    assert objects_are_equal(batch["target"], torch.tensor([[0, 1, 1, 1]] * 2))


def test_change_points_generate_level_changes_at_change_points() -> None:
    batch = ChangePoints(rate=0.3, noise_std=0.0).generate((10, 50), rng=make_torch_generator(1))
    assert objects_are_equal((batch["value"].diff(dim=1) != 0).long(), batch["target"][:, 1:])


@pytest.mark.parametrize(("size", "match"), [((4,), "at least 2"), ((2, 4, 1), "at most 2")])
def test_change_points_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ChangePoints().generate(size)


@pytest.mark.parametrize(
    ("name", "value"), [("rate", 1.5), ("level_std", -1.0), ("noise_std", -1.0)]
)
def test_change_points_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        ChangePoints(**{name: value})
