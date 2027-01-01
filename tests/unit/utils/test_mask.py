from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.utils.mask import apply_masks, find_real_steps, make_mask

###############################
#     Tests for make_mask     #
###############################


def test_make_mask() -> None:
    assert objects_are_equal(
        make_mask(torch.tensor([0, 2]), 2), torch.tensor([[False, False], [True, True]])
    )


@pytest.mark.parametrize(("shape", "seq_len"), [((0,), 3), ((2,), 0), ((2, 3), 4)])
def test_make_mask_shape(shape: tuple[int, ...], seq_len: int) -> None:
    assert make_mask(torch.zeros(shape, dtype=torch.long), seq_len).shape == (*shape, seq_len)


@pytest.mark.parametrize(
    ("length", "match"),
    [(-1, "greater or equal to 0"), (4, "lower or equal to 3"), (1.5, "integers")],
)
def test_make_mask_incorrect_length(length: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_mask(torch.tensor([length]), 3)


#####################################
#     Tests for find_real_steps     #
#####################################


def test_find_real_steps() -> None:
    real = find_real_steps(torch.tensor([[True, False]]), torch.zeros(1, 2, 1), "x")
    assert objects_are_equal(real, torch.tensor([[[True], [False]]]))


def test_find_real_steps_no_time_axis() -> None:
    assert find_real_steps(torch.tensor([[True]]), torch.zeros(1), "x") is None


def test_find_real_steps_not_boolean() -> None:
    with pytest.raises(TypeError, match=r"has to be boolean"):
        find_real_steps(torch.ones(1, 2), torch.zeros(1, 2), "x")


@pytest.mark.parametrize("shape", [(2, 2), (1, 3), (2,)])
def test_find_real_steps_incorrect_shape(shape: tuple[int, ...]) -> None:
    mask = torch.ones(shape, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"has to have the shape"):
        find_real_steps(mask, torch.zeros(1, 2), "x")


#################################
#     Tests for apply_masks     #
#################################


def test_apply_masks_no_mask() -> None:
    value = torch.ones(2, 3)
    assert apply_masks(value, ("time",), {}) is value


def test_apply_masks_repeated_axis() -> None:
    masks = {"node": torch.tensor([[True, False]])}
    out = apply_masks(torch.ones(1, 2, 2), ("node", "node"), masks)
    assert out.tolist() == [[[1.0, 0.0], [0.0, 0.0]]]


def test_apply_masks_does_not_modify_the_value() -> None:
    value = torch.ones(1, 2)
    apply_masks(value, ("time",), {"time": torch.tensor([[True, False]])})
    assert value.tolist() == [[1.0, 1.0]]
