from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer import Unary
from startorch.transformer.example import Apply

###########################
#     Tests for Apply     #
###########################


def test_apply_transform() -> None:
    data = {"a": torch.tensor([-1.0])}
    out = Apply(Unary("abs"), input_key="a", output_key="b").transform(data)
    assert objects_are_equal(out, {"a": torch.tensor([-1.0]), "b": torch.tensor([1.0])})


def test_apply_transform_does_not_change_data() -> None:
    data = {"a": torch.tensor([-1.0])}
    Apply(Unary("abs"), input_key="a", output_key="a", exist_ok=True).transform(data)
    assert objects_are_equal(data, {"a": torch.tensor([-1.0])})


def test_apply_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        Apply(Unary("abs"), input_key="a", output_key="b").transform({})


def test_apply_transform_existing_output() -> None:
    with pytest.raises(KeyError, match=r"Key a already exists"):
        Apply(Unary("abs"), input_key="a", output_key="a").transform({"a": torch.ones(1)})


def test_apply_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        Apply(transformer=Unary("abs"), input_key="a", output_key="b", exist_ok="no")


def test_apply_out_keys() -> None:
    assert Apply(Unary("abs"), input_key="a", output_key="b").out_keys(("a",)) == ("a", "b")


def test_apply_out_keys_missing_input() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        Apply(Unary("abs"), input_key="a", output_key="b").out_keys(("c",))


def test_apply_out_keys_existing_output() -> None:
    with pytest.raises(KeyError, match=r"already exists"):
        Apply(Unary("abs"), input_key="a", output_key="a").out_keys(("a",))


def test_apply_out_keys_existing_output_exist_ok() -> None:
    transformer = Apply(Unary("abs"), input_key="a", output_key="a", exist_ok=True)
    assert transformer.out_keys(("a",)) == ("a",)
