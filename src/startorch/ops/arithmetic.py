r"""Contain the operations that combine several tensors."""

from __future__ import annotations

__all__ = ["Fmod", "Linear", "SineWave"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.arithmetic import BroadcastOp
from startorch.core.var import Var, combine_kinds
from startorch.ops.utils import check_kind
from startorch.utils.tensor import linear, sine_wave

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Fmod(BroadcastOp):
    r"""Implement the operation that computes the remainder of ``left /
    right``, with the sign of ``left``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Fmod
    >>> Fmod().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([2.])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.fmod(*inputs)

    @override
    def infer(self, *variables: Var) -> Var:
        for var in variables:
            check_kind(self, var, ("float", "int"))
        return Var(combine_kinds(variables), variables[0].shape)


class Linear(BroadcastOp):
    r"""Implement the operation that computes ``slope * value +
    intercept``.

    The inputs are, in order, the value, the slope and the intercept.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Linear
    >>> Linear().apply(torch.tensor([2.0]), torch.tensor([3.0]), torch.tensor([1.0]))
    tensor([7.])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return linear(*inputs)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(combine_kinds(variables), variables[0].shape)


class SineWave(BroadcastOp):
    r"""Implement the operation that computes ``amplitude * sin(2 * pi *
    frequency * value + phase)``.

    The inputs are, in order, the value, the frequency, the phase and
    the amplitude.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import SineWave
    >>> SineWave().apply(*(torch.tensor([v]) for v in (0.0, 1.0, 0.0, 2.0)))
    tensor([0.])

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return sine_wave(*inputs)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)
