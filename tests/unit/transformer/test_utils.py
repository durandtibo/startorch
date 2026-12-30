from __future__ import annotations

import pytest

from startorch.transformer.utils import add_item, check_input_keys

##############################
#     Tests for add_item     #
##############################


def test_add_item() -> None:
    data = {}
    add_item(data=data, key="a", value=1)
    assert data == {"a": 1}


def test_add_item_exist_ok() -> None:
    data = {"a": 1}
    add_item(data=data, key="a", value=2, exist_ok=True)
    assert data == {"a": 2}


def test_add_item_existing_key() -> None:
    data = {"a": 1}
    with pytest.raises(KeyError, match=r"Key a already exists"):
        add_item(data=data, key="a", value=2)
    assert data == {"a": 1}


######################################
#     Tests for check_input_keys     #
######################################


def test_check_input_keys_valid() -> None:
    check_input_keys(data={"a": 1}, keys=["a"])


def test_check_input_keys_missing() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        check_input_keys(data={"a": 1}, keys=["a", "b"])
