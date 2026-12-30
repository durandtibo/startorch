from __future__ import annotations

import pytest
import torch

from startorch.transformer.example import Binary

############################
#     Tests for Binary     #
############################


@pytest.mark.parametrize(
    ("op", "expected"), [("add", 9.0), ("sub", 5.0), ("mul", 14.0), ("div", 3.5), ("fmod", 1.0)]
)
def test_binary_transform(op: str, expected: float) -> None:
    data = {"a": torch.tensor([7.0]), "b": torch.tensor([2.0])}
    out = Binary(op, left="a", right="b", output="c").transform(data)
    assert torch.equal(out["c"], torch.tensor([expected]))


def test_binary_transform_does_not_change_data() -> None:
    data = {"a": torch.tensor([7.0]), "b": torch.tensor([2.0])}
    Binary("add", left="a", right="b", output="a", exist_ok=True).transform(data)
    assert torch.equal(data["a"], torch.tensor([7.0]))


def test_binary_incorrect_op() -> None:
    with pytest.raises(ValueError, match=r"op must be one of .* got 'nope'"):
        Binary("nope", left="a", right="b", output="c")


def test_binary_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        Binary("add", left="a", right="b", output="c").transform({"a": torch.ones(1)})


def test_binary_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        Binary(op="add", left="a", right="b", output="c", exist_ok="no")
