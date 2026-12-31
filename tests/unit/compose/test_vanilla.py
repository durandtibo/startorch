from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.compose import Vanilla
from startorch.core import Field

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
    values = Vanilla({"a": torch.zeros(2, 3)}).generate((2, 3), device="meta")["a"]
    assert values.device.type == "meta"


def test_vanilla_generate_tensor() -> None:
    values = Vanilla(torch.arange(12).view(3, 4)).generate((2, 3))
    assert torch.equal(values, torch.tensor([[0, 1, 2], [4, 5, 6]]))


def test_vanilla_generate_returns_a_copy_tensor() -> None:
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
def test_vanilla_generate_incorrect_size_tensor(size: tuple[int, ...], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Vanilla(torch.zeros(3, 4)).generate(size)


def test_vanilla_does_not_share_data_tensor() -> None:
    data = torch.ones(2, 3)
    generator = Vanilla(data)
    expected = generator.generate((2, 3))
    data.fill_(3.0)
    assert objects_are_equal(generator.generate((2, 3)), expected)


def test_vanilla_list_tensor() -> None:
    assert objects_are_equal(Vanilla([[1.0, 2.0]]).generate((1, 2)), torch.tensor([[1.0, 2.0]]))


def test_vanilla_generate_device_tensor() -> None:
    values = Vanilla(torch.zeros(2, 3)).generate((2, 3), device="meta")
    assert values.device.type == "meta"


def test_vanilla_keys() -> None:
    assert Vanilla({"b": [1], "a": [1]}).keys == ("b", "a")


def test_vanilla_keys_tensor() -> None:
    assert Vanilla([1.0]).keys is None


def test_vanilla_spec_of_batch() -> None:
    assert Vanilla({"a": [1], "b": [1.0]}).spec == {"a": Field("int"), "b": Field("float")}


def test_vanilla_spec_of_tensor() -> None:
    assert Vanilla([True]).spec == Field("bool")
