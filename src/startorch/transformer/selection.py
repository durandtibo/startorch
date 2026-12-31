r"""Contain the transformers that select keys."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Remove", "Select"]

from abc import ABC
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from startorch.core.transformer import Transformer
from startorch.utils.keys import validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.stream import Stream


class _KeyTransformer(Transformer, ABC):
    r"""Define the base class of the transformers that work on a set of
    keys.

    Args:
        keys: The keys.
        missing_ok: If ``False``, an exception is raised if a key is
            missing.

    Raises:
        TypeError: if ``keys`` is a string or ``missing_ok`` is not a
            ``bool``.
    """

    def __init__(self, keys: Sequence[str], *, missing_ok: bool = False) -> None:
        super().__init__()
        if isinstance(keys, str):
            msg = f"`keys` has to be a collection of keys, not a string (received {keys!r})"
            raise TypeError(msg)
        self._keys = tuple(keys)
        validate_isinstance(missing_ok, bool, name="missing_ok")
        self._missing_ok = missing_ok

    def _check_keys(self, data: dict[str, Any]) -> None:
        r"""Check that the keys exist, unless they can be missing.

        Args:
            data: The batch of examples.

        Raises:
            KeyError: if a key is missing and ``missing_ok`` is
                ``False``.
        """
        if not self._missing_ok:
            validate_keys(data=data, keys=self._keys)


class Select(_KeyTransformer):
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
    >>> from startorch.transformer import Select
    >>> transformer = Select(["a"])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> dict[str, torch.Tensor]:
        self._check_keys(data)
        return {key: data[key] for key in self._keys if key in data}

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        r"""Get the keys of the output for the keys of the input.

        Args:
            keys: The keys of the input batch.

        Returns:
            The keys of the output batch.

        Raises:
            KeyError: if ``keys`` are not valid for the transformer.
        """
        self._check_keys(dict.fromkeys(keys))
        return tuple(dict.fromkeys(key for key in self._keys if key in keys))


class Remove(_KeyTransformer):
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
    >>> from startorch.transformer import Remove
    >>> transformer = Remove(["b"])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}

    ```
    """

    @override
    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> dict[str, torch.Tensor]:
        self._check_keys(data)
        return {key: value for key, value in data.items() if key not in self._keys}

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        r"""Get the keys of the output for the keys of the input.

        Args:
            keys: The keys of the input batch.

        Returns:
            The keys of the output batch.

        Raises:
            KeyError: if ``keys`` are not valid for the transformer.
        """
        self._check_keys(dict.fromkeys(keys))
        return tuple(key for key in keys if key not in self._keys)
