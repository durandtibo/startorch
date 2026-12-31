from __future__ import annotations

import pytest

from startorch.utils.keys import add_item, add_key, find_common_keys, validate_keys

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


###################################
#     Tests for validate_keys     #
###################################


def test_validate_keys_valid() -> None:
    validate_keys(data={"a": 1}, keys=["a"])


def test_validate_keys_missing() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        validate_keys(data={"a": 1}, keys=["a", "b"])


def test_validate_keys_mixed_types() -> None:
    with pytest.raises(KeyError, match=r"Missing key: b"):
        validate_keys(data={1: 2, "a": 3}, keys=["b"])


#############################
#     Tests for add_key     #
#############################


def test_add_key() -> None:
    assert add_key(("a",), "b") == ("a", "b")


def test_add_key_existing() -> None:
    with pytest.raises(KeyError, match=r"already exists"):
        add_key(("a",), "a")


def test_add_key_existing_exist_ok() -> None:
    assert add_key(("a", "b"), "a", exist_ok=True) == ("a", "b")


######################################
#     Tests for find_common_keys     #
######################################


def test_find_common_keys() -> None:
    assert find_common_keys([("a", "b"), ("b", "a")]) == ("a", "b")


@pytest.mark.parametrize("other", [("a",), ("a", "b", "c"), ("a", "c")])
def test_find_common_keys_different(other: tuple[str, ...]) -> None:
    with pytest.raises(KeyError, match=r"different keys"):
        find_common_keys([("a", "b"), other])
