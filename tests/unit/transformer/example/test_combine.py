from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer.example import Combine

#############################
#     Tests for Combine     #
#############################


@pytest.mark.parametrize(
    ("op", "expected"), [("add", 9.0), ("sub", 5.0), ("mul", 14.0), ("div", 3.5), ("fmod", 1.0)]
)
def test_combine_transform_two_inputs(op: str, expected: float) -> None:
    data = {"a": torch.tensor([7.0]), "b": torch.tensor([2.0])}
    out = Combine(op, input_keys=["a", "b"], output_key="c").transform(data)
    assert objects_are_equal(out, {**data, "c": torch.tensor([expected])})


def test_combine_transform_linear() -> None:
    data = {"x": torch.tensor([2.0]), "a": torch.tensor([3.0]), "b": torch.tensor([1.0])}
    out = Combine("linear", input_keys=["x", "a", "b"], output_key="y").transform(data)
    assert objects_are_equal(out["y"], torch.tensor([7.0]))


def test_combine_transform_sine_wave() -> None:
    data = {
        "t": torch.tensor([0.0, 1.0]),
        "f": torch.tensor([0.25, 0.25]),
        "p": torch.zeros(2),
        "a": torch.tensor([2.0, 2.0]),
    }
    out = Combine("sine_wave", input_keys=["t", "f", "p", "a"], output_key="y").transform(data)
    assert torch.allclose(out["y"], torch.tensor([0.0, 2.0]))


def test_combine_transform_does_not_change_data() -> None:
    data = {"a": torch.tensor([7.0]), "b": torch.tensor([2.0])}
    Combine("add", input_keys=["a", "b"], output_key="a", exist_ok=True).transform(data)
    assert objects_are_equal(data["a"], torch.tensor([7.0]))


def test_combine_incorrect_op() -> None:
    with pytest.raises(ValueError, match=r"op must be one of .* got 'nope'"):
        Combine("nope", input_keys=["a", "b"], output_key="c")


@pytest.mark.parametrize(("op", "inputs"), [("add", ["a"]), ("linear", ["a", "b"])])
def test_combine_incorrect_number_of_inputs(op: str, inputs: list[str]) -> None:
    with pytest.raises(ValueError, match=r"inputs but received"):
        Combine(op, input_keys=inputs, output_key="c")


def test_combine_inputs_string() -> None:
    with pytest.raises(TypeError, match=r"input_keys must be"):
        Combine("add", input_keys="ab", output_key="c")


def test_combine_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        Combine("add", input_keys=["a", "b"], output_key="c").transform({"a": torch.ones(1)})


def test_combine_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        Combine("add", input_keys=["a", "b"], output_key="c", exist_ok="no")


@pytest.mark.parametrize(("left", "right"), [((3,), (3, 1)), ((3, 1), (3,)), ((2, 3), ())])
def test_combine_transform_different_number_of_dimensions(
    left: tuple[int, ...], right: tuple[int, ...]
) -> None:
    transformer = Combine("add", input_keys=["a", "b"], output_key="c")
    data = {"a": torch.ones(left), "b": torch.ones(right)}
    with pytest.raises(ValueError, match=r"same number of dimensions"):
        transformer.transform(data)


def test_combine_transform_broadcasts_dimensions_of_size_1() -> None:
    transformer = Combine("add", input_keys=["a", "b"], output_key="c")
    data = transformer.transform({"a": torch.ones(2, 4, 1), "b": torch.ones(2, 4, 3)})
    assert objects_are_equal(data["c"], torch.full((2, 4, 3), 2.0))


def test_combine_out_keys() -> None:
    transformer = Combine("add", input_keys=["a", "b"], output_key="c")
    assert transformer.out_keys(("a", "b")) == ("a", "b", "c")


def test_combine_out_keys_missing_input() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        Combine("add", input_keys=["a", "b"], output_key="c").out_keys(("a",))


def test_combine_out_keys_existing_output() -> None:
    with pytest.raises(KeyError, match=r"already exists"):
        Combine("add", input_keys=["a", "b"], output_key="a").out_keys(("a", "b"))
