r"""Contain the operations that combine several tensors."""

from __future__ import annotations

__all__ = ["Add", "Div", "Fmod", "Linear", "Mul", "SineWave", "Sub"]

import functools
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_in
from typing_extensions import override

from startorch.core.op import Op
from startorch.op.utils import combine_fields
from startorch.utils.tensor import linear, sine_wave

if TYPE_CHECKING:
    from startorch.core.field import Field
    from startorch.core.stream import Stream


class Add(Op):
    r"""Implement the operation that computes the sum of its inputs.

    It accepts any positive number of inputs.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Add
    >>> Add().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([10.])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return functools.reduce(torch.add, inputs[1:], inputs[0].clone())

    @override
    def _infer(self, *fields: Field) -> Field:
        return combine_fields(fields)


class Mul(Op):
    r"""Implement the operation that computes the product of its inputs.

    It accepts any positive number of inputs.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Mul
    >>> Mul().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([24.])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return functools.reduce(torch.mul, inputs[1:], inputs[0].clone())

    @override
    def _infer(self, *fields: Field) -> Field:
        return combine_fields(fields)


class Sub(Op):
    r"""Implement the operation that computes ``left - right``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sub
    >>> Sub().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([2.])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.sub(*inputs)

    @override
    def _infer(self, *fields: Field) -> Field:
        return combine_fields(fields)


class Div(Op):
    r"""Implement the operation that computes ``left / right``.

    Args:
        rounding_mode: ``None``, ``"trunc"`` or ``"floor"``, as in
            ``torch.div``.

    Raises:
        ValueError: if ``rounding_mode`` is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Div
    >>> Div().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([1.5000])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, rounding_mode: str | None = None) -> None:
        super().__init__()
        validate_in(rounding_mode, (None, "trunc", "floor"), name="rounding_mode")
        self._rounding_mode = rounding_mode

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.div(*inputs, rounding_mode=self._rounding_mode)

    @override
    def _infer(self, *fields: Field) -> Field:
        output = combine_fields(fields)
        return replace(output, kind="float") if self._rounding_mode is None else output


class Fmod(Op):
    r"""Implement the operation that computes the remainder of ``left /
    right``, with the sign of ``left``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Fmod
    >>> Fmod().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([2.])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.fmod(*inputs)

    @override
    def _infer(self, *fields: Field) -> Field:
        return combine_fields(fields)


class Linear(Op):
    r"""Implement the operation that computes ``slope * value +
    intercept``.

    The inputs are, in order, the value, the slope and the intercept.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Linear
    >>> Linear().apply(torch.tensor([2.0]), torch.tensor([3.0]), torch.tensor([1.0]))
    tensor([7.])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return linear(*inputs)

    @override
    def _infer(self, *fields: Field) -> Field:
        return combine_fields(fields)


class SineWave(Op):
    r"""Implement the operation that computes ``amplitude * sin(2 * pi *
    frequency * value + phase)``.

    The inputs are, in order, the value, the frequency, the phase and
    the amplitude.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import SineWave
    >>> SineWave().apply(*(torch.tensor([v]) for v in (0.0, 1.0, 0.0, 2.0)))
    tensor([0.])

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return sine_wave(*inputs)

    @override
    def _infer(self, *fields: Field) -> Field:
        return replace(combine_fields(fields), kind="float")
