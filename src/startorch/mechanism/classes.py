r"""Contain the mechanisms that create class labels."""

from __future__ import annotations

__all__ = ["Argmax", "Threshold"]

from typing import TYPE_CHECKING

from coola.validation import validate_finite

from startorch.mechanism.base import Mechanism

if TYPE_CHECKING:
    import torch


class Argmax(Mechanism):
    r"""Implement the mechanism that gives the class of the largest
    score.

    The inputs of shape ``(*size, num_classes)`` are scores, and the
    values of shape ``(*size, 1)`` are the indices, with the data type
    ``int64``, of the largest ones. The first index is taken in case of
    a tie.

    Raises:
        ValueError: at application, if there is no class.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import Argmax
    >>> Argmax().apply(torch.tensor([[0.1, 0.7, 0.2], [2.0, 0.0, 1.0]]))
    tensor([[1],
            [0]])

    ```
    """

    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        if inputs.shape[-1] == 0:
            msg = f"`inputs` has to have at least 1 class (received shape: {tuple(inputs.shape)})"
            raise ValueError(msg)
        return inputs.argmax(dim=-1, keepdim=True)


class Threshold(Mechanism):
    r"""Implement the mechanism that compares values to a threshold.

    A value of the output is 1 if the input is greater than the
    threshold, and 0 otherwise, with the data type ``int64``. The output
    has the shape of the inputs.

    Args:
        threshold: The threshold.

    Raises:
        TypeError: if ``threshold`` is not a number.
        ValueError: if ``threshold`` is not finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import Threshold
    >>> Threshold(0.5).apply(torch.tensor([[0.2], [0.5], [0.9]]))
    tensor([[0],
            [0],
            [1]])

    ```
    """

    def __init__(self, threshold: float = 0.0) -> None:
        super().__init__()
        validate_finite(threshold, name="threshold")
        self._threshold = float(threshold)

    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return (inputs > self._threshold).long()
