from __future__ import annotations

import pytest

from startorch.utils.keys import find_common_keys, validate_keys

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


######################################
#     Tests for find_common_keys     #
######################################


def test_find_common_keys() -> None:
    assert find_common_keys([("a", "b"), ("b", "a")]) == ("a", "b")


@pytest.mark.parametrize("other", [("a",), ("a", "b", "c"), ("a", "c")])
def test_find_common_keys_different(other: tuple[str, ...]) -> None:
    with pytest.raises(KeyError, match=r"different keys"):
        find_common_keys([("a", "b"), other])
