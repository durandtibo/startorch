from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import constants as ct
from startorch.compose import Merge, Vanilla
from startorch.compose.merge import _merge_by_time
from startorch.example import Graph
from startorch.example.tabular import Survival
from startorch.tensor import Shaped, Uniform

###########################
#     Tests for Merge     #
###########################


def test_merge_generate() -> None:
    first = Vanilla({"time": torch.tensor([[1, 4, 5]]), "value": torch.tensor([[1, 4, 5]])})
    second = Vanilla({"time": torch.tensor([[2, 3, 6]]), "value": torch.tensor([[2, 3, 6]])})
    batch = Merge([first, second]).generate((1, 3))
    assert objects_are_equal(
        batch, {"time": torch.tensor([[1, 2, 3]]), "value": torch.tensor([[1, 2, 3]])}
    )


def test_merge_generate_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"at least 2 dimension"):
        Merge([Vanilla({"time": torch.tensor([[1]])})]).generate((2,))


#############################################
#    Tests for _merge_by_time     #
#############################################


def test_merge_by_time_batch_size_1() -> None:
    assert objects_are_equal(
        _merge_by_time(
            [
                {
                    ct.TIME: torch.tensor([[[5], [10], [15], [20], [25]]], dtype=torch.float),
                    ct.VALUE: torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long),
                },
                {
                    ct.TIME: torch.tensor([[[6], [12], [16], [24]]], dtype=torch.float),
                    ct.VALUE: torch.tensor([[21, 22, 23, 24]], dtype=torch.long),
                },
            ]
        ),
        {
            ct.TIME: torch.tensor(
                [[[5], [6], [10], [12], [15], [16], [20], [24], [25]]], dtype=torch.float
            ),
            ct.VALUE: torch.tensor([[11, 21, 12, 22, 13, 23, 14, 24, 15]], dtype=torch.long),
        },
    )


def test_merge_by_time_batch_size_2() -> None:
    assert objects_are_equal(
        _merge_by_time(
            [
                {
                    ct.TIME: torch.tensor(
                        [[[5], [10], [15], [20], [25]], [[-5], [-10], [-15], [-20], [-25]]],
                        dtype=torch.float,
                    ),
                    ct.VALUE: torch.tensor(
                        [[11, 12, 13, 14, 15], [-11, -12, -13, -14, -15]], dtype=torch.long
                    ),
                },
                {
                    ct.TIME: torch.tensor(
                        [[[6], [12], [16], [24]], [[-6], [-12], [-16], [-24]]],
                        dtype=torch.float,
                    ),
                    ct.VALUE: torch.tensor(
                        [[21, 22, 23, 24], [-21, -22, -23, -24]], dtype=torch.long
                    ),
                },
            ]
        ),
        {
            ct.TIME: torch.tensor(
                [
                    [[5], [6], [10], [12], [15], [16], [20], [24], [25]],
                    [[-25], [-24], [-20], [-16], [-15], [-12], [-10], [-6], [-5]],
                ],
                dtype=torch.float,
            ),
            ct.VALUE: torch.tensor(
                [
                    [11, 21, 12, 22, 13, 23, 14, 24, 15],
                    [-15, -24, -14, -23, -13, -22, -12, -21, -11],
                ],
                dtype=torch.long,
            ),
        },
    )


def test_merge_by_time_time_feature_0d() -> None:
    assert objects_are_equal(
        _merge_by_time(
            [
                {
                    ct.TIME: torch.tensor(
                        [[5, 10, 15, 20, 25], [4, 8, 12, 16, 20]], dtype=torch.float
                    ),
                    ct.VALUE: torch.tensor(
                        [[111, 112, 113, 114, 115], [121, 122, 123, 124, 125]],
                        dtype=torch.long,
                    ),
                },
                {
                    ct.TIME: torch.tensor([[6, 12, 16, 24], [3, 6, 9, 12]], dtype=torch.float),
                    ct.VALUE: torch.tensor(
                        [[211, 212, 213, 214], [221, 222, 223, 224]], dtype=torch.long
                    ),
                },
            ]
        ),
        {
            ct.TIME: torch.tensor(
                [[5, 6, 10, 12, 15, 16, 20, 24, 25], [3, 4, 6, 8, 9, 12, 12, 16, 20]],
                dtype=torch.float,
            ),
            ct.VALUE: torch.tensor(
                [
                    [111, 211, 112, 212, 113, 213, 114, 214, 115],
                    [221, 121, 222, 122, 223, 123, 224, 124, 125],
                ],
                dtype=torch.long,
            ),
        },
    )


def test_merge_by_time_only_time_feature() -> None:
    assert objects_are_equal(
        _merge_by_time(
            [
                {
                    ct.TIME: torch.tensor([[[5], [10], [15], [20], [25]]], dtype=torch.float),
                },
                {
                    ct.TIME: torch.tensor([[[6], [12], [16], [24]]], dtype=torch.float),
                },
            ]
        ),
        {
            ct.TIME: torch.tensor(
                [[[5], [6], [10], [12], [15], [16], [20], [24], [25]]], dtype=torch.float
            ),
        },
    )


def test_merge_by_time_missing_time_key() -> None:
    with pytest.raises(KeyError, match=r"The key time is not in batch. Available keys are:"):
        _merge_by_time(
            [
                {
                    "key": torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
                    "value": torch.tensor([[100, 101, 102, 103, 104], [105, 106, 107, 108, 109]]),
                },
                {
                    "key": torch.tensor([[10, 11, 12], [13, 14, 15]]),
                    "value": torch.tensor([[110, 111, 112], [113, 114, 115]]),
                },
            ]
        )


def test_merge_no_generator() -> None:
    with pytest.raises(ValueError, match=r"generators must not be empty"):
        Merge([])


@pytest.mark.parametrize("time", [torch.zeros(2, 3, 2), torch.zeros(2, 3, 1, 1)])
def test_merge_by_time_incorrect_time_shape(time: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"The time has to have shape"):
        _merge_by_time([{ct.TIME: time}])


def test_merge_by_time_different_keys() -> None:
    with pytest.raises(KeyError, match=r"The generators have different keys"):
        _merge_by_time(
            [{ct.TIME: torch.zeros(1, 2)}, {ct.TIME: torch.zeros(1, 2), "a": torch.zeros(1, 2)}]
        )


@pytest.mark.parametrize("feature_size", [(2,), (3, 1), ()])
def test_merge_different_feature_shapes(feature_size: tuple[int, ...]) -> None:
    generator = Merge(
        [
            Graph({"time": Shaped(Uniform(), 1), "value": Shaped(Uniform(), 3)}),
            Graph({"time": Shaped(Uniform(), 1), "value": Shaped(Uniform(), feature_size)}),
        ]
    )
    with pytest.raises(ValueError, match=r"different feature shapes for 'value'"):
        generator.generate((2, 4))


def test_merge_by_time_sorts_padding_last() -> None:
    first = {"time": torch.tensor([[2, 0]]), "mask": torch.tensor([[True, False]])}
    second = {"time": torch.tensor([[3, 1]]), "mask": torch.tensor([[True, True]])}
    assert objects_are_equal(
        _merge_by_time([first, second]),
        {
            "time": torch.tensor([[1, 2, 3, 0]]),
            "mask": torch.tensor([[True, True, True, False]]),
        },
    )


def test_merge_by_time_incorrect_mask() -> None:
    series = {"time": torch.tensor([[2, 0]]), "mask": torch.tensor([[1, 0]])}
    with pytest.raises(ValueError, match=r"padding mask has to be boolean"):
        _merge_by_time([series])


def test_merge_different_keys() -> None:
    generators = [Graph({"time": Uniform()}), Graph({"time": Uniform(), "a": Uniform()})]
    with pytest.raises(KeyError, match=r"different keys"):
        Merge(generators)


def test_merge_missing_time_key() -> None:
    with pytest.raises(KeyError, match=r"time"):
        Merge([Graph({"a": Uniform()})])


def test_merge_data_without_time() -> None:
    with pytest.raises(ValueError, match=r"Merge needs a time axis"):
        Merge([Survival(seed=1)])
