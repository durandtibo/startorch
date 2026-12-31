from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.op import Abs, Add
from startorch.transformer import Apply

###########################
#     Tests for Apply     #
###########################


def test_apply_transform() -> None:
    data = {"a": torch.tensor([-1.0])}
    out = Apply(Abs(), input_keys=["a"], output_key="b").transform(data)
    assert objects_are_equal(out, {"a": torch.tensor([-1.0]), "b": torch.tensor([1.0])})


def test_apply_transform_does_not_change_data() -> None:
    data = {"a": torch.tensor([-1.0])}
    Apply(Abs(), input_keys=["a"], output_key="a", exist_ok=True).transform(data)
    assert objects_are_equal(data, {"a": torch.tensor([-1.0])})


def test_apply_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        Apply(Abs(), input_keys=["a"], output_key="b").transform({})


def test_apply_transform_existing_output() -> None:
    with pytest.raises(KeyError, match=r"Key a already exists"):
        Apply(Abs(), input_keys=["a"], output_key="a").transform({"a": torch.ones(1)})


def test_apply_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        Apply(op=Abs(), input_keys=["a"], output_key="b", exist_ok="no")


def test_apply_out_keys() -> None:
    assert Apply(Abs(), input_keys=["a"], output_key="b").out_keys(("a",)) == ("a", "b")


def test_apply_out_keys_missing_input() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        Apply(Abs(), input_keys=["a"], output_key="b").out_keys(("c",))


def test_apply_out_keys_existing_output() -> None:
    with pytest.raises(KeyError, match=r"already exists"):
        Apply(Abs(), input_keys=["a"], output_key="a").out_keys(("a",))


def test_apply_out_keys_existing_output_exist_ok() -> None:
    transformer = Apply(Abs(), input_keys=["a"], output_key="a", exist_ok=True)
    assert transformer.out_keys(("a",)) == ("a",)


def test_apply_transform_several_inputs() -> None:
    data = {"a": torch.tensor([7.0]), "b": torch.tensor([2.0])}
    out = Apply(Add(), ["a", "b"], "c").transform(data)
    assert objects_are_equal(out, {**data, "c": torch.tensor([9.0])})


def test_apply_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        Apply(Abs(), ["a", "b"], "c")


def test_apply_inputs_string() -> None:
    with pytest.raises(TypeError, match=r"input_keys must be"):
        Apply(Add(), "ab", "c")


@pytest.mark.parametrize(("left", "right"), [((3,), (3, 1)), ((3, 1), (3,)), ((2, 3), ())])
def test_apply_transform_different_number_of_dimensions(
    left: tuple[int, ...], right: tuple[int, ...]
) -> None:
    transformer = Apply(Add(), ["a", "b"], "c")
    data = {"a": torch.ones(left), "b": torch.ones(right)}
    with pytest.raises(ValueError, match=r"same number of dimensions"):
        transformer.transform(data)


def test_apply_transform_broadcasts_dimensions_of_size_1() -> None:
    data = Apply(Add(), ["a", "b"], "c").transform(
        {"a": torch.ones(2, 4, 1), "b": torch.ones(2, 4, 3)}
    )
    assert objects_are_equal(data["c"], torch.full((2, 4, 3), 2.0))


def test_apply_out_keys_several_inputs() -> None:
    assert Apply(Add(), ["a", "b"], "c").out_keys(("a", "b")) == ("a", "b", "c")
