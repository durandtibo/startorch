r"""Contain the operations that corrupt values, such as missing values or
outliers.

An operation that works on time series receives the padding mask of a
model, so it changes the real steps of padded sequences only.
"""

from __future__ import annotations

__all__ = ["BlockMissing", "LabelNoise", "MissingValues", "Outliers", "Quantize"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.ops.utils import check_categories, check_value_and_mask
from startorch.utils.mask import find_real_steps

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class MissingValues(Op):
    r"""Implement the operation that sets random values to ``nan``.

    Each element is missing with the probability ``rate``,
    independently of the others. There are two outputs: the values, and
    a boolean tensor that is ``True`` for the missing values.

    Args:
        rate: The probability that an element is missing, in
            ``[0, 1]``.

    Raises:
        TypeError: if ``rate`` is not a number, or at application, if
            the values are not floating.
        ValueError: if ``rate`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import MissingValues
    >>> MissingValues(rate=1.0).apply(torch.tensor([1.0, 2.0]))
    (tensor([nan, nan]), tensor([True, True]))

    ```
    """

    num_outputs: ClassVar[int] = 2

    def __init__(self, rate: float) -> None:
        super().__init__()
        self._rate = _validate_rate(rate)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, torch.Tensor]:
        (value,) = inputs
        _validate_floating(value)
        mask = _sample_uniform(value.shape, value.device, stream) < self._rate
        return value.masked_fill(mask, float("nan")), mask

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var]:
        (var,) = variables
        return _infer_flags(var)


class BlockMissing(Op):
    r"""Implement the operation that removes intervals of time series.

    For each sequence, ``num_blocks`` intervals of ``length`` time
    steps are removed: all the features of these steps are set to
    ``nan``. The start of each interval is uniform over the positions
    where it fits, so intervals can overlap. The inputs are the values,
    of shape ``(batch, seq, *feature)``, and optionally the padding mask
    of shape ``(batch, seq)``: the intervals are then placed in the real
    steps, and a sequence shorter than ``length`` loses all of them.
    There are two outputs: the values, and a boolean tensor of the same
    shape that is ``True`` for the missing values.

    Args:
        num_blocks: The number of intervals of each sequence.
        length: The number of time steps of an interval, at least 1.

    Raises:
        TypeError: if ``num_blocks`` or ``length`` is not an integer,
            or at application, if the values are not floating.
        ValueError: if ``num_blocks`` is negative or ``length`` is
            lower than 1, or at application, if the values have less
            than 2 dimensions or an interval does not fit in a non-empty
            sequence.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import BlockMissing
    >>> values, missing = BlockMissing(num_blocks=1, length=3).apply(torch.ones(2, 3))
    >>> missing
    tensor([[True, True, True],
            [True, True, True]])

    ```
    """

    takes_mask: ClassVar[bool] = True

    num_inputs: ClassVar[int | None] = None
    num_outputs: ClassVar[int] = 2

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
    def over_time(self) -> bool:
        return True

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, torch.Tensor]:
        value = inputs[0]
        _validate_floating(value)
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
        real = find_real_steps(inputs[1], value, "value") if len(inputs) > 1 else None
        if real is None:
            lengths = torch.full((batch_size,), seq_len, device=value.device)
        else:
            lengths = real.reshape(batch_size, seq_len).sum(dim=1)
        uniform = _sample_uniform((batch_size, self._num_blocks), value.device, stream)
        # a sequence shorter than an interval loses all its real steps
        positions = (lengths - self._length).clamp(min=0) + 1
        starts = (uniform * positions.unsqueeze(-1)).long().unsqueeze(-1)
        steps = torch.arange(seq_len, device=value.device)
        removed = ((steps >= starts) & (steps < starts + self._length)).any(dim=1)
        mask = removed.view(batch_size, seq_len, *[1] * (value.ndim - 2)).expand_as(value).clone()
        return value.masked_fill(mask, float("nan")), mask

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var]:
        return _infer_flags(variables[0])


class Outliers(Op):
    r"""Implement the operation that adds large errors to random values.

    Each element is an outlier with the probability ``rate``. The error
    added to an outlier has a random sign and a magnitude uniform in
    ``[scale, 2 * scale)``. There are two outputs: the values, and a
    boolean tensor that is ``True`` for the outliers.

    Args:
        rate: The probability that an element is an outlier, in
            ``[0, 1]``.
        scale: The minimum magnitude of an error, in the units of the
            values.

    Raises:
        TypeError: if ``rate`` or ``scale`` is not a number, or at
            application, if the values are not floating.
        ValueError: if ``rate`` is not in ``[0, 1]`` or ``scale`` is
            negative or not finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Outliers
    >>> values, outliers = Outliers(rate=0.5, scale=10.0).apply(torch.zeros(4))
    >>> values.shape
    torch.Size([4])

    ```
    """

    num_outputs: ClassVar[int] = 2

    def __init__(self, rate: float, scale: float) -> None:
        super().__init__()
        self._rate = _validate_rate(rate)
        validate_finite(scale, name="scale")
        validate_ge(scale, 0, name="scale")
        self._scale = float(scale)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, torch.Tensor]:
        (value,) = inputs
        _validate_floating(value)
        mask = _sample_uniform(value.shape, value.device, stream.child("mask")) < self._rate
        magnitude = self._scale * (
            1.0 + _sample_uniform(value.shape, value.device, stream.child("magnitude"))
        )
        negative = _sample_uniform(value.shape, value.device, stream.child("sign")) < 0.5
        error = torch.where(negative, -magnitude, magnitude).to(value.dtype)
        return torch.where(mask, value + error, value), mask

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var]:
        (var,) = variables
        return _infer_flags(var)


class LabelNoise(Op):
    r"""Implement the operation that changes some labels.

    Each label is changed with the probability ``rate``. A changed label
    is uniform over the other classes, so it always differs from the
    clean one. The inputs are the labels, integers in
    ``[0, num_classes)``, and optionally the padding mask of shape
    ``(batch, seq)``, whose padded steps can hold any value. There are
    two outputs: the noisy labels, and a copy of the clean ones.

    Args:
        num_classes: The number of classes, at least 2.
        rate: The probability that a label is changed, in ``[0, 1]``.

    Raises:
        TypeError: if ``num_classes`` is not an integer or ``rate`` is
            not a number, or at application, if the labels are not
            integers.
        ValueError: if ``num_classes`` is lower than 2 or ``rate`` is
            not in ``[0, 1]``, the labels of a model have more categories
            than ``num_classes``, or at application, if a label is not in
            ``[0, num_classes)`` or the data type of the labels cannot
            hold ``num_classes`` classes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import LabelNoise
    >>> LabelNoise(num_classes=2, rate=1.0).apply(torch.tensor([0, 1, 1]))
    (tensor([1, 0, 0]), tensor([0, 1, 1]))

    ```
    """

    num_inputs: ClassVar[int | None] = None
    num_outputs: ClassVar[int] = 2

    def __init__(self, num_classes: int, rate: float) -> None:
        super().__init__()
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        self._num_classes = int(num_classes)
        self._rate = _validate_rate(rate)

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, torch.Tensor]:
        value = inputs[0]
        if value.is_floating_point() or value.is_complex() or value.dtype == torch.bool:
            msg = f"The labels have to be integers (received {value.dtype})"
            raise TypeError(msg)
        if self._num_classes - 1 > torch.iinfo(value.dtype).max:
            msg = f"The data type {value.dtype} cannot hold {self._num_classes} classes"
            raise ValueError(msg)
        labels = value.long()
        real = find_real_steps(inputs[1], value, "value") if len(inputs) > 1 else None
        # the labels of the padded steps can be any value
        checked = labels if real is None else labels[real.expand_as(labels)]
        if torch.any((checked < 0) | (checked >= self._num_classes)):
            msg = f"The labels have to be in [0, {self._num_classes})"
            raise ValueError(msg)
        mask = _sample_uniform(value.shape, value.device, stream.child("mask")) < self._rate
        uniform = _sample_uniform(value.shape, value.device, stream.child("shift"))
        # a shift in [1, num_classes) never gives back the clean label
        shift = (uniform * (self._num_classes - 1)).long() + 1
        noisy = torch.where(mask, (labels + shift) % self._num_classes, labels)
        if real is not None:
            noisy = torch.where(real, noisy, labels)
        return noisy.to(value.dtype), value.clone()

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var]:
        var = variables[0]
        if var.kind != "int":
            msg = f"The labels have to be integers (received the kind {var.kind!r})"
            raise TypeError(msg)
        check_categories(var, self._num_classes)
        output = Var("int", var.shape, categories=self._num_classes)
        return output, output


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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (value,) = inputs
        _validate_floating(value)
        return value.div(self._step).round().mul(self._step)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        _validate_floating_var(var)
        return Var("float", var.shape)


def _validate_rate(rate: float) -> float:
    r"""Check a proportion of corrupted values and convert it to a float.

    Args:
        rate: The proportion.

    Returns:
        The proportion.

    Raises:
        TypeError: if ``rate`` is not a number.
        ValueError: if ``rate`` is not in ``[0, 1]``.
    """
    validate_number(rate, name="rate")
    validate_range(rate, 0.0, 1.0, name="rate")
    return float(rate)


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


def _infer_flags(var: Var) -> tuple[Var, Var]:
    r"""Describe the outputs of a corruption that flags the changed
    values.

    Args:
        var: The description of the values.

    Returns:
        The descriptions of the values and of the flags.

    Raises:
        TypeError: if the values are not floating.
    """
    _validate_floating_var(var)
    return Var("float", var.shape), Var("bool", var.shape)


def _sample_uniform(
    shape: torch.Size | tuple[int, ...], device: torch.device, stream: Stream
) -> torch.Tensor:
    r"""Sample uniform values in ``[0, 1)``.

    Args:
        shape: The shape of the samples.
        device: The device of the samples.
        stream: The random stream of the samples.

    Returns:
        The samples.
    """
    return torch.rand(shape, generator=stream.torch(device), device=device)
