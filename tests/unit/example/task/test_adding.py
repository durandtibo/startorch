from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.task import Adding

############################
#     Tests for Adding     #
############################


def test_adding_repr() -> None:
    assert repr(Adding()) == "Adding()"


@pytest.mark.parametrize("size", [(4, 2), (4, 7), (0, 6)])
def test_adding_generate_shape(size: tuple[int, int]) -> None:
    batch = Adding().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "input": (*size, 2),
        "target": (size[0],),
    }


def test_adding_generate_one_marker_in_each_half() -> None:
    markers = Adding().generate((100, 7), rng=make_torch_generator(1))["input"][..., 1]
    halves = torch.stack([markers[:, :3].sum(dim=1), markers[:, 3:].sum(dim=1)], dim=1)
    assert objects_are_equal(halves, torch.ones(100, 2))


def test_adding_generate_target() -> None:
    batch = Adding().generate((100, 7), rng=make_torch_generator(1))
    assert batch["target"].allclose(batch["input"].prod(dim=2).sum(dim=1))


@pytest.mark.parametrize(
    ("size", "match"), [((4,), "at least 2"), ((2, 1), "seq_len"), ((2, 4, 1), "at most 2")]
)
def test_adding_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Adding().generate(size)
