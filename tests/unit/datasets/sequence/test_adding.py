from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.sequence import adding
from startorch.datasets.sequence.adding import AddingInput

#################################
#     Tests for AddingInput     #
#################################


def test_adding_input_apply() -> None:
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    marked = torch.tensor([10.0, 20.0]).expand(1, 4, 2)
    fraction = torch.tensor([0.9, 0.0]).expand(1, 4, 2)
    output = AddingInput().apply(values, marked, fraction)
    assert objects_are_equal(
        output,
        torch.tensor([[[1.0, 0.0], [10.0, 1.0], [20.0, 1.0], [4.0, 0.0]]]),
    )


def test_adding_input_does_not_modify_the_values() -> None:
    values = torch.zeros(1, 2)
    AddingInput().apply(values, torch.ones(1, 2, 2), torch.zeros(1, 2, 2))
    assert objects_are_equal(values, torch.zeros(1, 2))


############################
#     Tests for adding     #
############################


def test_adding_repr() -> None:
    assert repr(adding()) == "adding()"


@pytest.mark.parametrize("size", [(4, 2), (4, 7), (0, 6)])
def test_adding_sample_shape(size: tuple[int, int]) -> None:
    batch = adding().sample(size[0], sizes={"time": size[1]}, rng=1)
    assert {key: value.shape for key, value in batch.items()} == {
        "input": (*size, 2),
        "target": size[:1],
    }


def test_adding_sample_one_marker_in_each_half() -> None:
    markers = adding().sample(100, sizes={"time": 9}, rng=1)["input"][..., 1]
    halves = torch.stack([markers[:, :4].sum(dim=1), markers[:, 4:].sum(dim=1)], dim=1)
    assert objects_are_equal(halves, torch.ones(100, 2))


def test_adding_sample_target() -> None:
    batch = adding().sample(10, sizes={"time": 9}, rng=1)
    assert batch["target"].allclose(batch["input"].prod(dim=2).sum(dim=1))


def test_adding_sample_too_short() -> None:
    with pytest.raises(ValueError, match=r"at least 2"):
        adding().sample(2, sizes={"time": 1})
