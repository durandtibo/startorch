from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core.axes import (
    _keys,
    align_axes,
    flatten_axes,
    merge_indices,
    normalize_axes,
    restore_axes,
    union_axes,
)

####################################
#     Tests for normalize_axes     #
####################################


@pytest.mark.parametrize(
    ("axes", "expected"),
    [("time", ("time",)), ([], ()), (["node", "node"], ("node", "node"))],
)
def test_normalize_axes(axes: object, expected: tuple[str, ...]) -> None:
    assert normalize_axes(axes) == expected


@pytest.mark.parametrize("axes", [1, [1], None])
def test_normalize_axes_incorrect_type(axes: object) -> None:
    with pytest.raises(TypeError, match=r"axes"):
        normalize_axes(axes)


@pytest.mark.parametrize("axes", ["", "a b", ["1x"]])
def test_normalize_axes_incorrect_name(axes: object) -> None:
    with pytest.raises(ValueError, match=r"has to be an identifier"):
        normalize_axes(axes)


################################
#     Tests for union_axes     #
################################


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        ((), ()),
        (((), ()), ()),
        ((("time",), ("time",)), ("time",)),
        ((("node",), ("time", "node")), ("node", "time")),
        ((("node",), ("node", "node")), ("node", "node")),
    ],
)
def test_union_axes(groups: tuple, expected: tuple[str, ...]) -> None:
    assert union_axes(*groups) == expected


################################
#     Tests for align_axes     #
################################


def test_align_axes_same_axes() -> None:
    value = torch.ones(2, 3)
    assert align_axes(value, ("time",), ("time",), {"time": 3}) is value


def test_align_axes_repeats_missing_axis() -> None:
    value = align_axes(torch.tensor([[1, 2]]), ("node",), ("time", "node"), {"time": 2})
    assert objects_are_equal(value, torch.tensor([[[1, 2], [1, 2]]]))


def test_align_axes_reorders_axes() -> None:
    value = torch.arange(6).reshape(1, 2, 3)
    out = align_axes(value, ("time", "node"), ("node", "time"), {})
    assert objects_are_equal(out, value.transpose(1, 2))


def test_align_axes_keeps_event_dimensions() -> None:
    value = align_axes(torch.zeros(4, 5), (), ("time",), {"time": 3})
    assert value.shape == (4, 3, 5)


def test_align_axes_repeated_name() -> None:
    value = torch.tensor([[1, 2]])
    out = align_axes(value, ("node",), ("node", "node"), {"node": 2})
    assert objects_are_equal(out, torch.tensor([[[1, 1], [2, 2]]]))


###################################
#     Tests for merge_indices     #
###################################


def test_merge_indices_no_axis() -> None:
    indices = torch.tensor([3, 4])
    assert merge_indices(indices, []) is indices


def test_merge_indices_one_axis() -> None:
    out = merge_indices(torch.tensor([3, 4]), [2])
    assert out.tolist() == [3, 4, 1099511627779, 1099511627780]


def test_merge_indices_longer_axis_keeps_the_start() -> None:
    indices = torch.tensor([0, 1])
    assert torch.equal(merge_indices(indices, [5])[:4], merge_indices(indices, [2]))


def test_merge_indices_two_axes() -> None:
    out = merge_indices(torch.tensor([7]), [2, 2])
    # 7 + (first << 40) + (second << 52), the first axis first
    assert out.tolist() == [7, 4503599627370503, 1099511627783, 4504699138998279]


def test_merge_indices_empty_axis() -> None:
    assert merge_indices(torch.tensor([7]), [0]).shape == (0,)


def test_merge_indices_too_many_axes() -> None:
    with pytest.raises(ValueError, match=r"at most 3 axes"):
        merge_indices(torch.tensor([0]), [1, 1, 1])


@pytest.mark.parametrize("sizes", [[2**23 + 1], [2**12 + 1, 1], [1, 2**11 + 1]])
def test_merge_indices_axis_too_long(sizes: list[int]) -> None:
    with pytest.raises(ValueError, match=r"cannot be greater than"):
        merge_indices(torch.tensor([0]), sizes)


##################################
#     Tests for flatten_axes     #
##################################


def test_flatten_axes_no_axis() -> None:
    value = torch.ones(2, 3)
    assert flatten_axes(value, 0) is value


def test_flatten_axes() -> None:
    value = torch.tensor([[1, 2], [3, 4]])
    assert flatten_axes(value, 1).tolist() == [1, 3, 2, 4]


##################################
#     Tests for restore_axes     #
##################################


def test_restore_axes_no_axis() -> None:
    value = torch.ones(2, 3)
    assert restore_axes(value, [], 2) is value


def test_restore_axes_inverts_flatten_axes() -> None:
    value = torch.arange(24).reshape(2, 3, 4)
    assert torch.equal(restore_axes(flatten_axes(value, 2), [3, 4], 2), value)


###########################
#     Tests for _keys     #
###########################


@pytest.mark.parametrize(
    ("axes", "keys"),
    [
        ((), []),
        (("time",), [("time", 0)]),
        (("node", "node"), [("node", 0), ("node", 1)]),
        (("node", "time", "node"), [("node", 0), ("time", 0), ("node", 1)]),
    ],
)
def test_keys(axes: tuple[str, ...], keys: list) -> None:
    assert _keys(axes) == keys
