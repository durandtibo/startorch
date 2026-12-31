from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.example import Vanilla

#############################
#     Tests for Vanilla     #
#############################


def test_vanilla_generate() -> None:
    data = {"a": torch.arange(6).view(3, 2)}
    assert objects_are_equal(Vanilla(data).generate((2,)), {"a": torch.tensor([[0, 1], [2, 3]])})


def test_vanilla_generate_returns_a_copy() -> None:
    data = {"a": torch.zeros(2)}
    Vanilla(data).generate((2,))["a"].add_(1)
    assert objects_are_equal(data, {"a": torch.zeros(2)})


def test_vanilla_empty_data() -> None:
    with pytest.raises(ValueError, match=r"data cannot be empty"):
        Vanilla({})


@pytest.mark.parametrize(("size", "match"), [((4,), "Incorrect size"), ((2, 2), "at most 1")])
def test_vanilla_generate_incorrect_size(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Vanilla({"a": torch.zeros(3)}).generate(size)


def test_vanilla_does_not_share_data() -> None:
    data = torch.ones(2)
    generator = Vanilla({"a": data})
    expected = generator.generate((2,))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((2,)), expected)


def test_vanilla_list() -> None:
    assert objects_are_equal(Vanilla({"a": [1, 2]}).generate((2,)), {"a": torch.tensor([1, 2])})


def test_vanilla_generate_device() -> None:
    with patch("startorch.example.vanilla.get_device", return_value=torch.device("meta")):
        values = Vanilla({"a": torch.zeros(2, 3)}).generate((2, 3))["a"]
    assert values.device.type == "meta"


@pytest.mark.parametrize("data", [[1, 2], torch.ones(2)])
def test_vanilla_not_a_mapping(data: object) -> None:
    with pytest.raises(TypeError, match=r"data must be"):
        Vanilla(data)
