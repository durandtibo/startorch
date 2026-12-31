r"""Contain the base class of the operations on tensors."""

from __future__ import annotations

__all__ = ["Op"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

from startorch.core.component import Component
from startorch.core.stream import Stream

if TYPE_CHECKING:
    import torch


class Op(Component, ABC):
    r"""Define the base class of the operations on tensors.

    An operation computes a new tensor from one or several tensors. It
    is used on the tensors of a generator, on the values of a batch and
    in a graph of variables. A child class implements ``_apply``, and
    ``apply`` checks the number of inputs first. ``num_inputs`` is the
    number of inputs, or ``None`` for any positive number.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Abs
    >>> op = Abs()
    >>> op
    Abs()
    >>> op.apply(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    num_inputs: ClassVar[int | None] = 1

    def apply(
        self, *inputs: torch.Tensor, rng: torch.Generator | Stream | int | None = None
    ) -> torch.Tensor:
        r"""Compute the value of the inputs.

        Args:
            *inputs: The inputs. They are not modified.
            rng: The source of randomness of a stochastic operation,
                see ``Stream.from_rng``. A deterministic operation
                draws nothing.

        Returns:
            A new tensor, on the device of the inputs.

        Raises:
            ValueError: if the number of inputs is not the one of the
                operation.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.op import Sub
        >>> Sub().apply(torch.tensor([3.0]), torch.tensor([1.0]))
        tensor([2.])

        ```
        """
        self.check_num_inputs(len(inputs))
        return self._apply(*inputs, stream=Stream.from_rng(rng))

    def check_num_inputs(self, num_inputs: int) -> None:
        r"""Check that the operation accepts a number of inputs.

        Args:
            num_inputs: The number of inputs.

        Raises:
            ValueError: if the operation does not accept this number of
                inputs.

        Example usage:

        ```pycon

        >>> from startorch.op import Sub
        >>> Sub().check_num_inputs(2)

        ```
        """
        expected = self.num_inputs
        if num_inputs < 1 or (expected is not None and num_inputs != expected):
            msg = (
                f"{type(self).__qualname__} takes "
                f"{'at least 1' if expected is None else expected} input(s) "
                f"(received {num_inputs})"
            )
            raise ValueError(msg)

    @abstractmethod
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        r"""Compute the value of a checked number of inputs.

        Args:
            *inputs: The inputs.
            stream: The random stream of the operation.

        Returns:
            A new tensor.
        """
