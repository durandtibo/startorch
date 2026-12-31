r"""Contain the adding task."""

from __future__ import annotations

__all__ = ["Adding", "AddingInput"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.op import Op
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import check_length
from startorch.laws import Uniform
from startorch.op import Sum

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class AddingInput(Op):
    r"""Implement the operation that writes two marked values in
    sequences of values.

    The inputs are the values, of shape ``(num_examples, length)``, and
    the two marked values and two values uniform in ``[0, 1)`` that give
    their positions, one in each half of the sequence, both of shape
    ``(num_examples, length, 2)``, whose first step is used. The output
    has the shape ``(num_examples, length, 2)``: the values and the
    markers.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.adding import AddingInput
    >>> output = AddingInput().apply(
    ...     torch.zeros(1, 2), torch.full((1, 2, 2), 0.5), torch.zeros(1, 2, 2)
    ... )
    >>> output
    tensor([[[0.5000, 1.0000],
             [0.5000, 1.0000]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        values, marked, fraction = inputs
        length = values.shape[1]
        check_length(length, 2)
        half = length // 2
        lengths = fraction.new_tensor([half, length - half])
        offsets = torch.tensor([0, half], device=values.device)
        positions = (fraction[:, 0] * lengths).long() + offsets
        values = values.scatter(1, positions, marked[:, 0])
        markers = torch.zeros_like(values).scatter_(1, positions, 1.0)
        return torch.stack([values, markers], dim=-1)

    @override
    def _infer(self, *fields: Field) -> Field:
        return Field("float", (2,))


class Adding(DatasetModel):
    r"""Implement the adding task, which tests long-range dependencies.

    ``input``, of shape ``(num_examples, length, 2)``, has a value
    uniform in ``[0, 1)`` and a marker at each step. The marker is 1 at
    two steps, one uniform in each half of the sequence, and 0
    elsewhere. ``target``, of shape ``(num_examples,)``, is the sum of
    the two marked values. A batch needs ``length >= 2``.

    Raises:
        ValueError: at sampling, if ``length`` is lower than 2.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import Adding
    >>> Adding().sample(2, length=6, rng=1)
    {'input': tensor([[[...]]]), 'target': tensor([...])}

    ```
    """

    def __init__(self) -> None:
        super().__init__()

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables = {
            "values": Uniform(time=True),
            "marked": Uniform(shape=(2,)),
            "positions": Uniform(shape=(2,)),
            ct.INPUT: AddingInput()("values", "marked", "positions"),
            ct.TARGET: Sum()("marked"),
        }
        return variables, [ct.INPUT, ct.TARGET]
