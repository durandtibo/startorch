r"""Contain the base class of the mechanisms."""

from __future__ import annotations

__all__ = ["Mechanism"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from startorch.core.component import Component

if TYPE_CHECKING:
    import torch


class Mechanism(Component, ABC):
    r"""Define the base class of the mechanisms.

    A mechanism computes a value of shape ``(*size, out_size)`` from
    inputs of shape ``(*size, in_size)``. A child class implements
    ``_apply``. ``apply`` checks that the inputs have a last dimension
    first. Its weights, if any, are drawn at construction, so they
    describe a dataset and do not change between calls.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import Linear
    >>> mechanism = Linear(in_size=4, out_size=8, seed=1)
    >>> mechanism
    Linear(in_size=4, out_size=8, bias=True, seed=1)
    >>> mechanism.apply(torch.ones(2, 4)).shape
    torch.Size([2, 8])

    ```
    """

    def apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None = None) -> torch.Tensor:
        r"""Compute the value of the inputs.

        Args:
            inputs: The inputs, of shape ``(*size, in_size)``. They are
                not modified.
            rng: An optional random number generator.

        Returns:
            A new tensor of shape ``(*size, out_size)`` on the device of
                ``inputs``.

        Raises:
            ValueError: if ``inputs`` has no dimension, or its last
                dimension is not the one the mechanism expects.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.mechanism import Linear
        >>> Linear(in_size=4, out_size=2).apply(torch.ones(3, 4)).shape
        torch.Size([3, 2])

        ```
        """
        if inputs.ndim == 0:
            msg = "`inputs` has to have at least 1 dimension (received a scalar)"
            raise ValueError(msg)
        return self._apply(inputs, rng=rng)

    @abstractmethod
    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        r"""Compute the value of checked inputs.

        Args:
            inputs: The inputs, with at least 1 dimension.
            rng: An optional random number generator.

        Returns:
            A new tensor of shape ``(*size, out_size)``.
        """
