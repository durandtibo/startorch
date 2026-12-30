from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.transformer.example import Remove, Select

############################
#     Tests for Select     #
############################


def test_select_transform() -> None:
    data = {"a": torch.ones(1), "b": torch.zeros(1)}
    assert objects_are_equal(Select(["b"]).transform(data), {"b": torch.zeros(1)})


def test_select_transform_missing_ok() -> None:
    data = {"a": torch.ones(1)}
    assert objects_are_equal(Select(["a", "c"], missing_ok=True).transform(data), data)


def test_select_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: c"):
        Select(["c"]).transform({"a": torch.ones(1)})


############################
#     Tests for Remove     #
############################


def test_remove_transform() -> None:
    data = {"a": torch.ones(1), "b": torch.zeros(1)}
    assert objects_are_equal(Remove(["b"]).transform(data), {"a": torch.ones(1)})


def test_remove_transform_does_not_change_data() -> None:
    data = {"a": torch.ones(1)}
    Remove(["a"]).transform(data)
    assert objects_are_equal(data, {"a": torch.ones(1)})


def test_remove_transform_missing_ok() -> None:
    data = {"a": torch.ones(1)}
    assert objects_are_equal(Remove(["c"], missing_ok=True).transform(data), data)


def test_remove_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: c"):
        Remove(["c"]).transform({"a": torch.ones(1)})


@pytest.mark.parametrize("cls", [Select, Remove])
def test_selection_incorrect_missing_ok(cls: type) -> None:
    with pytest.raises(TypeError, match=r"missing_ok must be"):
        cls(keys=["a"], missing_ok="no")


@pytest.mark.parametrize("cls", [Select, Remove])
def test_selection_string_keys(cls: type) -> None:
    with pytest.raises(TypeError, match=r"`keys` has to be a collection of keys"):
        cls("abc")


def test__key_transformer_check_keys_missing() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        Select(["a"])._check_keys({})


def test__key_transformer_check_keys_missing_ok() -> None:
    data = {}
    Select(["a"], missing_ok=True)._check_keys(data)
    assert data == {}
