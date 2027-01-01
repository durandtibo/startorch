r"""Contain the operations along the time axis, the second dimension of
``(batch, seq, *feature)``."""

from __future__ import annotations

__all__ = ["Cumsum", "IrregularSampling", "Sort"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance, validate_number, validate_range
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.op.utils import check_value_and_mask
from startorch.utils.mask import find_real_steps

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Cumsum(Op):
    r"""Implement the operation that computes the cumulative sum over time.

    The input has the shape ``(batch, seq, *feature)``.

    Raises:
        ValueError: at application, if the input has less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Cumsum
    >>> Cumsum().apply(torch.ones(2, 4))
    tensor([[1., 2., 3., 4.],
            [1., 2., 3., 4.]])

    ```
    """

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (value,) = inputs
        _validate_time_axis(value)
        return value.cumsum(dim=1)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        # the sum of booleans counts them
        return Var("int" if var.kind == "bool" else var.kind, var.shape)


class IrregularSampling(Op):
    r"""Implement the irregular sampling of a series: each step is observed
    with a given probability.

    The inputs are the values, of shape ``(batch, seq, *feature)``, and
    optionally the padding mask of shape ``(batch, seq)``. There are three
    outputs: the observed values, moved to the start of the series and
    followed by zeros, the index of the step of each of them, of shape
    ``(batch, seq)``, and the mask of the observations, ``True`` for the
    first observations of each series.

    Args:
        prob: The probability that a step is observed, in ``[0, 1]``.

    Raises:
        TypeError: if ``prob`` is not a number.
        ValueError: if ``prob`` is not in ``[0, 1]``, or at application if
            the values have less than 2 dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import IrregularSampling
    >>> values, steps, mask = IrregularSampling(prob=1.0).apply(torch.tensor([[5, 6, 7]]))
    >>> values, steps
    (tensor([[5, 6, 7]]), tensor([[0, 1, 2]]))

    ```
    """

    takes_mask: ClassVar[bool] = True

    num_inputs: ClassVar[int | None] = None
    num_outputs: ClassVar[int] = 3

    def __init__(self, *, prob: float = 0.5) -> None:
        super().__init__()
        validate_number(prob, name="prob")
        validate_range(prob, 0.0, 1.0, name="prob")
        self._prob = float(prob)

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def forward(
        self, *inputs: torch.Tensor, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        value = inputs[0]
        _validate_time_axis(value)
        batch_size, seq_len = value.shape[:2]
        uniform = torch.rand(
            (batch_size, seq_len), generator=stream.torch(value.device), device=value.device
        )
        observed = uniform < self._prob
        if len(inputs) > 1:
            real = find_real_steps(inputs[1], value, "value")
            # ``None`` means that all the steps are real
            if real is not None:
                observed &= real.reshape(batch_size, seq_len)
        # a stable sort moves the observed steps to the start and keeps their order
        order = (~observed).long().argsort(dim=1, stable=True)
        mask = observed.gather(1, order)
        index = order.reshape(batch_size, seq_len, *[1] * (value.ndim - 2)).expand_as(value)
        flags = mask.reshape(batch_size, seq_len, *[1] * (value.ndim - 2))
        values = value.gather(1, index).masked_fill(~flags, 0)
        return values, order.masked_fill(~mask, 0), mask

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var, Var]:
        var = variables[0]
        return (
            Var(var.kind, var.shape, categories=var.categories),
            Var("int", ()),
            Var("bool", ()),
        )


class Sort(Op):
    r"""Implement the operation that sorts the values over time.

    The inputs are the values, of shape ``(batch, seq, *feature)``, and
    optionally the padding mask of shape ``(batch, seq)``: only the real
    steps are then sorted, and the padded steps keep their values. Each
    feature is sorted on its own.

    Args:
        descending: If ``True``, the values are sorted in descending
            order.

    Raises:
        TypeError: if ``descending`` is not a ``bool``.
        ValueError: at application, if the values have less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sort
    >>> Sort().apply(torch.tensor([[3, 1, 2]]))
    tensor([[1, 2, 3]])

    ```
    """

    takes_mask: ClassVar[bool] = True

    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, descending: bool = False) -> None:
        super().__init__()
        validate_isinstance(descending, bool, name="descending")
        self._descending = descending

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        value = inputs[0]
        _validate_time_axis(value)
        real = find_real_steps(inputs[1], value, "value") if len(inputs) > 1 else None
        values, order = value.sort(dim=1, descending=self._descending)
        if real is None:
            return values
        real = real.expand_as(value)
        # a stable sort moves the padded values after the real ones and keeps their order
        padded = (~real.gather(1, order)).long()
        order = order.gather(1, padded.argsort(dim=1, stable=True))
        return torch.where(real, value.gather(1, order), value)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        return Var(var.kind, var.shape, categories=var.categories)


def _validate_time_axis(value: torch.Tensor) -> None:
    r"""Check that values have a time axis.

    Args:
        value: The values.

    Raises:
        ValueError: if the values have less than 2 dimensions.
    """
    if value.ndim < 2:
        msg = (
            f"The values have to have the shape (batch, seq, *feature) "
            f"(received {tuple(value.shape)})"
        )
        raise ValueError(msg)
