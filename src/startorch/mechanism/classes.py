r"""Contain the mechanisms that create class labels."""

from __future__ import annotations

__all__ = ["Argmax"]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.mechanism.base import Mechanism

if TYPE_CHECKING:
    import torch


class Argmax(Mechanism):
    r"""Implement the mechanism that gives the class of the largest score.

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

    @override
    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        if inputs.shape[-1] == 0:
            msg = f"`inputs` has to have at least 1 class (received shape: {tuple(inputs.shape)})"
            raise ValueError(msg)
        return inputs.argmax(dim=-1, keepdim=True)
