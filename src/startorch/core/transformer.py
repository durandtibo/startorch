r"""Contain the base class of the transformers of batches."""

from __future__ import annotations

__all__ = ["Transformer"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from startorch.core.component import Component

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream


class Transformer(Component, ABC):
    r"""Define the base class of the transformers of a batch into another
    batch.

    A child class implements ``transform``. The input is never modified.
    A child class that adds or removes keys also implements
    ``out_keys``, so a composition with a missing or a duplicated key
    raises at construction.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Select
    >>> transformer = Select(["a"])
    >>> transformer.transform({"a": torch.ones(2), "b": torch.zeros(2)})
    {'a': tensor([1., 1.])}
    >>> transformer.out_keys(("a", "b"))
    ('a',)

    ```
    """

    @abstractmethod
    def transform(
        self, data: dict[str, torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> dict[str, torch.Tensor]:
        r"""Transform a batch.

        Args:
            data: The data to transform.
            rng: The source of randomness, see ``Stream.from_rng``.

        Returns:
            The transformed data.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.transformer import Remove
        >>> Remove(["b"]).transform({"a": torch.ones(2), "b": torch.zeros(2)})
        {'a': tensor([1., 1.])}

        ```
        """

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        r"""Get the keys of the transformed batch from the keys of the
        input.

        Args:
            keys: The keys of the input.

        Returns:
            The keys of the output. By default they are the keys of the
                input.

        Raises:
            KeyError: if the keys of the input cannot be transformed.

        Example usage:

        ```pycon

        >>> from startorch.transformer import Remove
        >>> Remove(["b"]).out_keys(("a", "b"))
        ('a',)

        ```
        """
        return keys
