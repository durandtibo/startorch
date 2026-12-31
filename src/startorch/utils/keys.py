r"""Contain utility functions."""

from __future__ import annotations

from coola.utils.selection import sort_items

__all__ = ["find_common_keys", "validate_keys"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence


def validate_keys(*, data: dict, keys: Sequence[Hashable]) -> None:
    r"""Check if the keys exist.

    Args:
        data: The dictionary of data.
        keys: The keys to check.

    Raises:
        KeyError: if a key is missing.

    Example usage:

    ```pycon

    >>> from startorch.utils.keys import validate_keys
    >>> validate_keys(data={"a": 1, "b": 2}, keys=["a"])
    >>> validate_keys(data={"a": 1, "b": 2}, keys=["c"])
    Traceback (most recent call last):
    ...
    KeyError: "Missing key: c. The available keys are: ['a', 'b']"

    ```
    """
    for key in keys:
        if key not in data:
            msg = f"Missing key: {key}. The available keys are: {sort_items(data.keys())}"
            raise KeyError(msg)


def find_common_keys(keys: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    r"""Get the keys that several batches have, which have to be the
    same.

    Args:
        keys: The keys of each batch. It cannot be empty.

    Returns:
        The keys of the first batch.

    Raises:
        KeyError: if the batches do not have the same keys, in any
            order.

    Example usage:

    ```pycon

    >>> from startorch.utils.keys import find_common_keys
    >>> find_common_keys([("a", "b"), ("b", "a")])
    ('a', 'b')

    ```
    """
    if any(set(other) != set(keys[0]) for other in keys):
        msg = f"The generators have different keys: {[list(other) for other in keys]}"
        raise KeyError(msg)
    return keys[0]
