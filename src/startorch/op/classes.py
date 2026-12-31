r"""Contain the operations that create class labels."""

from __future__ import annotations

__all__ = ["Argmax", "Threshold"]

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_finite
from typing_extensions import override

from startorch.core.field import Field
from startorch.core.op import Op
from startorch.op.utils import keep_time, validate_has_dimension

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.core.var import Var


class Argmax(Op):
    r"""Implement the operation that gives the class of the largest
    score.

    The inputs of shape ``(*size, num_classes)`` are scores, and the
    values of shape ``(*size, 1)`` are the indices, with the data type
    ``int64``, of the largest ones. The first index is taken in case of
    a tie.

    Raises:
        ValueError: at application, if there is no dimension or no class.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Argmax
    >>> Argmax().apply(torch.tensor([[0.1, 0.7, 0.2], [2.0, 0.0, 1.0]]))
    tensor([[1],
            [0]])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    @override
    def infer_categories(self, *variables: Var) -> int | None:
        return variables[0].shape[-1]

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (scores,) = inputs
        validate_has_dimension(scores)
        if scores.shape[-1] == 0:
            msg = f"`inputs` has to have at least 1 class (received shape: {tuple(scores.shape)})"
            raise ValueError(msg)
        return scores.argmax(dim=-1, keepdim=True)

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        shape = (*field.shape[:-1], 1) if field.shape else (1,)
        return Field("int", shape, keep_time(field))


class Threshold(Op):
    r"""Implement the operation that compares values to a threshold.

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
    >>> from startorch.op import Threshold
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

    @override
    def infer_categories(self, *variables: Var) -> int | None:
        return 2

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (values,) = inputs
        return (values > self._threshold).long()

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        return replace(field, kind="int")
