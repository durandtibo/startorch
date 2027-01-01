from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.timeseries import ChangePoints
from startorch.datasets.timeseries.change_points import ChangeFlags, SegmentValues

#################################
#     Tests for ChangeFlags     #
#################################


def test_change_flags_apply() -> None:
    flags = torch.tensor([[1, 0, 1]])
    assert objects_are_equal(ChangeFlags().apply(flags), torch.tensor([[0, 0, 1]]))


def test_change_flags_does_not_modify_the_input() -> None:
    flags = torch.tensor([[1, 0]])
    ChangeFlags().apply(flags)
    assert objects_are_equal(flags, torch.tensor([[1, 0]]))


###################################
#     Tests for SegmentValues     #
###################################


def test_segment_values_apply() -> None:
    output = SegmentValues().apply(torch.tensor([[0, 1, 0]]), torch.tensor([[1.0, 2.0, 3.0]]))
    assert objects_are_equal(output, torch.tensor([[1.0, 2.0, 2.0]]))


##################################
#     Tests for ChangePoints     #
##################################


def test_change_points_repr() -> None:
    assert repr(ChangePoints()) == "ChangePoints(rate=0.05, level_std=2.0, noise_std=0.5)"


@pytest.mark.parametrize("size", [(4, 1), (4, 7), (0, 6), (3, 0)])
def test_change_points_sample_shape(size: tuple[int, int]) -> None:
    batch = ChangePoints().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {"value": size, "target": size}


def test_change_points_sample_every_step() -> None:
    batch = ChangePoints(rate=1.0).sample(2, sizes={"time": 4}, rng=1)
    assert objects_are_equal(batch["target"], torch.tensor([[0, 1, 1, 1]] * 2))


def test_change_points_sample_level_changes_at_change_points() -> None:
    batch = ChangePoints(rate=0.3, noise_std=0.0).sample(10, sizes={"time": 20}, rng=1)
    assert objects_are_equal((batch["value"].diff(dim=1) != 0).long(), batch["target"][:, 1:])


@pytest.mark.parametrize(("name", "value"), [("rate", 1.5), ("level_std", -1.0), ("noise_std", -1)])
def test_change_points_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        ChangePoints(**{name: value})
