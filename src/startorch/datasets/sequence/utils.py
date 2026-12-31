r"""Contain the functions shared by the datasets of sequence tasks."""

from __future__ import annotations

__all__ = ["TokenOp", "check_length", "draw_lengths"]

from abc import ABC
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from startorch.core.field import Field
from startorch.core.op import Op

if TYPE_CHECKING:
    import torch

    from startorch.core.var import Var


class TokenOp(Op, ABC):
    r"""Define the base class of the operations that make the tokens of a
    task over time.

    The values of a step are integers of shape ``(num_columns,)``, one
    column for each part of the task.

    Args:
        num_columns: The number of columns.
        num_tokens: The number of different tokens.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence.copy import CopyTokens
    >>> op = CopyTokens(num_symbols=8, min_length=None, answer="copy")
    >>> op.over_time
    True

    ```
    """

    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, num_columns: int, num_tokens: int) -> None:
        super().__init__()
        self._num_columns = num_columns
        self._num_tokens = num_tokens

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def infer_categories(self, *variables: Var) -> int:
        return self._num_tokens

    @override
    def _infer(self, *fields: Field) -> Field:
        return Field("int", (self._num_columns,))


def check_length(length: int, required: int) -> None:
    r"""Check the number of time steps of a task.

    Args:
        length: The number of time steps.
        required: The smallest number of time steps.

    Raises:
        ValueError: if ``length`` is lower than ``required``.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence.utils import check_length
    >>> check_length(5, 3)

    ```
    """
    if length < required:
        msg = f"`length` has to be at least {required} (received {length})"
        raise ValueError(msg)


def draw_lengths(fraction: torch.Tensor, low: int, high: int) -> torch.Tensor:
    r"""Make integers uniform in ``[low, high]`` from values uniform in
    ``[0, 1)``.

    Args:
        fraction: The uniform values.
        low: The smallest integer.
        high: The largest integer, at least ``low``.

    Returns:
        The integers, of the shape of ``fraction``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.utils import draw_lengths
    >>> draw_lengths(torch.tensor([0.0, 0.5, 0.99]), 2, 3)
    tensor([2, 3, 3])

    ```
    """
    # the clamp guards against a value rounded up to 1
    return (low + (fraction * (high - low + 1)).long()).clamp(max=high)
