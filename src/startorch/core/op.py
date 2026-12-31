r"""Contain the base class of the operations on tensors."""

from __future__ import annotations

__all__ = ["Op"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from startorch.core.component import Component
from startorch.core.field import Field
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
    ``num_outputs`` is the number of outputs: an operation with more
    than one returns a tuple.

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
    num_outputs: ClassVar[int] = 1

    def apply(
        self, *inputs: torch.Tensor, rng: torch.Generator | Stream | int | None = None
    ) -> Any:
        r"""Compute the value of the inputs.

        Args:
            *inputs: The inputs. They are not modified.
            rng: The source of randomness of a stochastic operation,
                see ``Stream.from_rng``. A deterministic operation
                draws nothing.

        Returns:
            A new tensor, on the device of the inputs, or a tuple of
                ``num_outputs`` tensors if the operation has several
                outputs.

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

    def infer(self, *fields: Field) -> Any:
        r"""Describe the output from the description of the inputs.

        Args:
            *fields: The description of each input.

        Returns:
            The description of the output, or a tuple of one
                description for each output.

        Raises:
            ValueError: if the number of inputs is not the one of the
                operation, or a shape is not supported.
            TypeError: if a kind is not supported.

        Example usage:

        ```pycon

        >>> from startorch.core import Field
        >>> from startorch.op import Affine
        >>> Affine(4, 2, seed=1).infer(Field("float", (4,)))
        Field(kind='float', shape=(2,), time=None)

        ```
        """
        self.check_num_inputs(len(fields))
        return self._infer(*fields)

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
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> Any:
        r"""Compute the value of a checked number of inputs.

        Args:
            *inputs: The inputs.
            stream: The random stream of the operation.

        Returns:
            A new tensor.
        """

    def _infer(self, *fields: Field) -> Any:
        r"""Describe the output of a checked number of inputs.

        A child class describes its output, and raises on inputs that it
        does not support. By default, nothing is known.

        Args:
            *fields: The description of each input.

        Returns:
            The description of the output.
        """
        del fields  # nothing is known by default
        return Field()
