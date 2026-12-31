r"""Contain utility functions."""

from __future__ import annotations

from coola.utils.selection import sort_items

__all__ = ["add_item", "add_key", "find_common_keys", "validate_keys"]

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence


def add_item(*, data: dict, key: Hashable, value: Any, exist_ok: bool = False) -> None:
    r"""Add an item to a dictionary.

    Args:
        data: The dictionary where to add the item.
        key: The key to add to the dictionary.
        value: The value to add to the dictionary.
        exist_ok: If ``False``, an exception is raised if the key
            already exists. Otherwise, the value associated to the
            key is updated.

    Raises:
        KeyError: If the key already exists and ``exist_ok=False``.

    Example usage:

    ```pycon

    >>> from startorch.utils.keys import add_item
    >>> data = {"a": 1}
    >>> add_item(data=data, key="b", value=2)
    >>> data
    {'a': 1, 'b': 2}

    ```
    """
    if key in data and not exist_ok:
        msg = f"Key {key} already exists. Please use exist_ok=True to overwrite this key"
        raise KeyError(msg)
    data[key] = value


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


def add_key(keys: tuple[str, ...], key: str, *, exist_ok: bool = False) -> tuple[str, ...]:
    r"""Add a key to the keys of a batch, as ``add_item`` does for its
    items.

    Args:
        keys: The keys of the batch.
        key: The key to add.
        exist_ok: If ``False``, an exception is raised if the key
            already exists.

    Returns:
        The keys with ``key``. The input is not modified.

    Raises:
        KeyError: If the key already exists and ``exist_ok=False``.

    Example usage:

    ```pycon

    >>> from startorch.utils.keys import add_key
    >>> add_key(("a",), "b")
    ('a', 'b')

    ```
    """
    data = dict.fromkeys(keys)
    add_item(data=data, key=key, value=None, exist_ok=exist_ok)
    return tuple(data)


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
