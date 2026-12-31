from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.tensor import Vanilla

#############################
#     Tests for Vanilla     #
#############################


def test_vanilla_generate() -> None:
    values = Vanilla(torch.arange(12).view(3, 4)).generate((2, 3))
    assert torch.equal(values, torch.tensor([[0, 1, 2], [4, 5, 6]]))


def test_vanilla_generate_returns_a_copy() -> None:
    data = torch.zeros(2, 3)
    Vanilla(data).generate((2, 3)).add_(1)
    assert torch.equal(data, torch.zeros(2, 3))


@pytest.mark.parametrize(
    ("size", "match"),
    [
        ((4, 4), "Incorrect size"),
        ((3, 5), "Incorrect size"),
        ((3,), "at least 2"),
        ((3, 4, 1), "at most 2"),
    ],
)
def test_vanilla_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Vanilla(torch.zeros(3, 4)).generate(size)


def test_vanilla_does_not_share_data() -> None:
    data = torch.ones(2, 3)
    generator = Vanilla(data)
    expected = generator.generate((2, 3))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((2, 3)), expected)


def test_vanilla_list() -> None:
    assert objects_are_equal(Vanilla([[1.0, 2.0]]).generate((1, 2)), torch.tensor([[1.0, 2.0]]))


def test_vanilla_generate_device() -> None:
    with patch("startorch.tensor.vanilla.get_device", return_value=torch.device("meta")):
        values = Vanilla(torch.zeros(2, 3)).generate((2, 3))
    assert values.device.type == "meta"
