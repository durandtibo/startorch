r"""Contain the operations that apply random draws to values, to corrupt
them, see ``startorch.corruptions``.

An operation that works on time series receives the padding mask of a
model, so it changes the real steps of padded sequences only.
"""

from __future__ import annotations

__all__ = ["AddOutliers", "BlockMask", "CleanLabels", "Quantize", "SetMissing", "ShiftLabels"]

from typing import ClassVar

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
)
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.ops.utils import check_categories
from startorch.utils.mask import find_real_steps


class SetMissing(Op):
    r"""Implement the operation that sets the flagged values to ``nan``.

    The inputs are the values and the flags, of the same shape.

    Raises:
        TypeError: if the values are not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import SetMissing
    >>> SetMissing().apply(torch.tensor([1.0, 2.0]), torch.tensor([True, False]))
    tensor([nan, 2.])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        value, flags = inputs
        _validate_floating(value)
        return value.masked_fill(flags.bool(), float("nan"))

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        _validate_floating_var(var)
        return Var("float", var.shape)


class AddOutliers(Op):
    r"""Implement the operation that adds large errors to the flagged
    values.

    The inputs are the values, the flags, uniform values in ``[0, 1)``
    that give the magnitude of each error, uniform in
    ``[scale, 2 * scale)``, and flags of the negative errors, all of the
    same shape.

    Args:
        scale: The minimum magnitude of an error, in the units of the
            values.

    Raises:
        TypeError: if ``scale`` is not a number, or at application if the
            values are not floating.
        ValueError: if ``scale`` is negative or not finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import AddOutliers
    >>> AddOutliers(scale=10.0).apply(
    ...     torch.zeros(2), torch.tensor([True, False]), torch.zeros(2), torch.zeros(2)
    ... )
    tensor([10.,  0.])

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    def __init__(self, scale: float) -> None:
        super().__init__()
        validate_finite(scale, name="scale")
        validate_ge(scale, 0, name="scale")
        self._scale = float(scale)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        value, flags, magnitude, negative = inputs
        _validate_floating(value)
        magnitude = self._scale * (1.0 + magnitude)
        error = torch.where(negative.bool(), -magnitude, magnitude).to(value.dtype)
        return torch.where(flags.bool(), value + error, value)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        _validate_floating_var(var)
        return Var("float", var.shape)


class BlockMask(Op):
    r"""Implement the flags of intervals of time series.

    For each sequence, ``num_blocks`` intervals of ``length`` time
    steps are flagged, all the features of these steps. The start of
    each interval is uniform over the positions where it fits, so
    intervals can overlap. The inputs are the values, of shape
    ``(batch, seq, *feature)``, uniform values in ``[0, 1)`` of shape
    ``(batch, num_blocks)``, and optionally the padding mask of shape
    ``(batch, seq)``: the intervals are then placed in the real steps,
    and a sequence shorter than ``length`` loses all of them.

    Args:
        num_blocks: The number of intervals of each sequence.
        length: The number of time steps of an interval, at least 1.

    Raises:
        TypeError: if ``num_blocks`` or ``length`` is not an integer.
        ValueError: if ``num_blocks`` is negative or ``length`` is
            lower than 1, or at application, if the values have less
            than 2 dimensions or an interval does not fit in a non-empty
            sequence.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import BlockMask
    >>> BlockMask(num_blocks=1, length=3).apply(torch.ones(2, 3), torch.zeros(2, 1))
    tensor([[True, True, True],
            [True, True, True]])

    ```
    """

    takes_mask: ClassVar[bool] = True
    num_data_inputs: ClassVar[int] = 2
    static_inputs: ClassVar[tuple[int, ...]] = (1,)
    num_inputs: ClassVar[int | None] = None

    def __init__(self, num_blocks: int, length: int) -> None:
        super().__init__()
        validate_int(num_blocks, name="num_blocks")
        validate_ge(num_blocks, 0, name="num_blocks")
        validate_int(length, name="length")
        validate_ge(length, 1, name="length")
        self._num_blocks = int(num_blocks)
        self._length = int(length)

    @property
    @override
    def axis(self) -> str | None:
        return "time"

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        if num_inputs not in (2, 3):
            msg = f"{type(self).__qualname__} takes 2 or 3 inputs (received {num_inputs})"
            raise ValueError(msg)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        value, uniform = inputs[:2]
        if value.ndim < 2:
            msg = (
                f"The values have to have the shape (batch, seq, *feature) "
                f"(received {tuple(value.shape)})"
            )
            raise ValueError(msg)
        batch_size, seq_len = value.shape[:2]
        if 0 < seq_len < self._length:
            msg = f"`length`={self._length} does not fit in sequences of length {seq_len}"
            raise ValueError(msg)
        real = find_real_steps(inputs[2], value, "value") if len(inputs) > 2 else None
        if real is None:
            lengths = torch.full((batch_size,), seq_len, device=value.device)
        else:
            lengths = real.reshape(batch_size, seq_len).sum(dim=1)
        # a sequence shorter than an interval loses all its real steps
        positions = (lengths - self._length).clamp(min=0) + 1
        starts = (uniform * positions.unsqueeze(-1)).long().unsqueeze(-1)
        steps = torch.arange(seq_len, device=value.device)
        removed = ((steps >= starts) & (steps < starts + self._length)).any(dim=1)
        return removed.view(batch_size, seq_len, *[1] * (value.ndim - 2)).expand_as(value).clone()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("bool", variables[0].shape)


class ShiftLabels(Op):
    r"""Implement the operation that changes the flagged labels.

    A changed label is uniform over the other classes, so it always
    differs from the clean one. The inputs are the labels, integers in
    ``[0, num_classes)``, the flags, uniform values in ``[0, 1)``, and
    optionally the padding mask of shape ``(batch, seq)``, whose padded
    steps can hold any value.

    Args:
        num_classes: The number of classes, at least 2.

    Raises:
        TypeError: if ``num_classes`` is not an integer, or at
            application, if the labels are not integers.
        ValueError: if ``num_classes`` is lower than 2, the labels of a
            model have more categories than ``num_classes``, or at
            application, if a label is not in ``[0, num_classes)`` or the
            data type of the labels cannot hold ``num_classes`` classes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import ShiftLabels
    >>> ShiftLabels(num_classes=2).apply(
    ...     torch.tensor([0, 1]), torch.tensor([True, False]), torch.zeros(2)
    ... )
    tensor([1, 1])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        self._num_classes = int(num_classes)

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        if num_inputs not in (3, 4):
            msg = f"{type(self).__qualname__} takes 3 or 4 inputs (received {num_inputs})"
            raise ValueError(msg)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        value, flags, uniform = inputs[:3]
        if value.is_floating_point() or value.is_complex() or value.dtype == torch.bool:
            msg = f"The labels have to be integers (received {value.dtype})"
            raise TypeError(msg)
        if self._num_classes - 1 > torch.iinfo(value.dtype).max:
            msg = f"The data type {value.dtype} cannot hold {self._num_classes} classes"
            raise ValueError(msg)
        labels = value.long()
        real = find_real_steps(inputs[3], value, "value") if len(inputs) > 3 else None
        # the labels of the padded steps can be any value
        checked = labels if real is None else labels[real.expand_as(labels)]
        if torch.any((checked < 0) | (checked >= self._num_classes)):
            msg = f"The labels have to be in [0, {self._num_classes})"
            raise ValueError(msg)
        # a shift in [1, num_classes) never gives back the clean label
        shift = (uniform * (self._num_classes - 1)).long() + 1
        noisy = torch.where(flags.bool(), (labels + shift) % self._num_classes, labels)
        if real is not None:
            noisy = torch.where(real, noisy, labels)
        return noisy.to(value.dtype)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        if var.kind != "int":
            msg = f"The labels have to be integers (received the kind {var.kind!r})"
            raise TypeError(msg)
        check_categories(var, self._num_classes)
        return Var("int", var.shape, categories=self._num_classes)


class CleanLabels(Op):
    r"""Implement the copy of labels, described with their number of
    classes.

    Args:
        num_classes: The number of classes, at least 2.

    Raises:
        TypeError: if ``num_classes`` is not an integer, or when a model
            is built, if the labels are not integers.
        ValueError: if ``num_classes`` is lower than 2, or when a model
            is built, if the labels have more categories.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import CleanLabels
    >>> CleanLabels(num_classes=2).apply(torch.tensor([0, 1]))
    tensor([0, 1])

    ```
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        self._num_classes = int(num_classes)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].clone()

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        if var.kind != "int":
            msg = f"The labels have to be integers (received the kind {var.kind!r})"
            raise TypeError(msg)
        check_categories(var, self._num_classes)
        return Var("int", var.shape, categories=self._num_classes)


class Quantize(Op):
    r"""Implement the operation that rounds values to a grid, like a
    sensor of finite resolution.

    A value is replaced by the closest multiple of ``step``. Halves are
    rounded to the even multiple, as ``torch.round`` does.

    Args:
        step: The resolution of the grid, greater than 0.

    Raises:
        TypeError: if ``step`` is not a number, or at application, if
            the values are not floating.
        ValueError: if ``step`` is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Quantize
    >>> Quantize(step=0.5).apply(torch.tensor([0.1, 0.4, 1.3]))
    tensor([0.0000, 0.5000, 1.5000])

    ```
    """

    def __init__(self, step: float) -> None:
        super().__init__()
        validate_finite(step, name="step")
        validate_gt(step, 0, name="step")
        self._step = float(step)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        _validate_floating(value)
        return value.div(self._step).round().mul(self._step)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        _validate_floating_var(var)
        return Var("float", var.shape)


def _validate_floating(value: torch.Tensor) -> None:
    r"""Check that values have a floating data type.

    Args:
        value: The values.

    Raises:
        TypeError: if the data type is not floating.
    """
    if not value.is_floating_point():
        msg = f"The values have to have a floating data type (received {value.dtype})"
        raise TypeError(msg)


def _validate_floating_var(var: Var) -> None:
    r"""Check that described values are floating.

    Args:
        var: The description of the values.

    Raises:
        TypeError: if the values are not floating.
    """
    if var.kind != "float":
        msg = f"The values have to be floating (received the kind {var.kind!r})"
        raise TypeError(msg)
