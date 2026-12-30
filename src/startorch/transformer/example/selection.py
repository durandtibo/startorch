r"""Contain the transformers that select keys."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Remove", "Select"]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.transformer.base import ExampleTransformer
from startorch.utils.keys import validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Select(ExampleTransformer):
    r"""Implement a transformer that keeps only some keys.

    Args:
        keys: The keys to keep, in the output order.
        missing_ok: If ``False``, an exception is raised if a key is
            missing.

    Raises:
        KeyError: if a key is missing and ``missing_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Select
    >>> transformer = Select(["a"])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def __init__(self, keys: Sequence[str], *, missing_ok: bool = False) -> None:
        super().__init__()
        if isinstance(keys, str):
            msg = f"`keys` has to be a collection of keys, not a string (received {keys!r})"
            raise TypeError(msg)
        self._keys = tuple(keys)
        validate_isinstance(missing_ok, bool, name="missing_ok")
        self._missing_ok = missing_ok

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self._missing_ok:
            validate_keys(data=data, keys=self._keys)
        return {key: data[key] for key in self._keys if key in data}


class Remove(ExampleTransformer):
    r"""Implement a transformer that removes some keys.

    Args:
        keys: The keys to remove.
        missing_ok: If ``False``, an exception is raised if a key is
            missing.

    Raises:
        KeyError: if a key is missing and ``missing_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Remove
    >>> transformer = Remove(["b"])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    def __init__(self, keys: Sequence[str], *, missing_ok: bool = False) -> None:
        super().__init__()
        if isinstance(keys, str):
            msg = f"`keys` has to be a collection of keys, not a string (received {keys!r})"
            raise TypeError(msg)
        self._keys = tuple(keys)
        validate_isinstance(missing_ok, bool, name="missing_ok")
        self._missing_ok = missing_ok

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self._missing_ok:
            validate_keys(data=data, keys=self._keys)
        return {key: value for key, value in data.items() if key not in self._keys}
