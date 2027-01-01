r"""Contain the operations shared by the datasets of events."""

from __future__ import annotations

__all__ = ["AsCategory", "FirstEvent"]

from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream


class AsCategory(Op):
    r"""Implement the conversion of values to categories.

    Args:
        num_categories: The number of categories.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.events.utils import AsCategory
    >>> AsCategory(3).apply(torch.tensor([2.0, 0.0]))
    tensor([2, 0])

    ```
    """

    def __init__(self, num_categories: int) -> None:
        super().__init__()
        self._num_categories = num_categories

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].long().clone()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", variables[0].shape, categories=self._num_categories)


class FirstEvent(Op):
    r"""Implement the first of competing events.

    The input contains the time of each event, along the last dimension.
    There are two outputs: the time of the first event, and its index.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.events.utils import FirstEvent
    >>> FirstEvent().apply(torch.tensor([[3.0, 1.0, 2.0]]))
    (tensor([1.]), tensor([1]))

    ```
    """

    num_outputs: ClassVar[int] = 2
    min_event_ndim: ClassVar[int] = 1

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, torch.Tensor]:
        time, index = inputs[0].min(dim=-1)
        return time, index

    @override
    def infer(self, *variables: Var) -> tuple[Var, Var]:
        shape = variables[0].shape
        return (
            Var("float", shape[:-1]),
            Var("int", shape[:-1], categories=shape[-1]),
        )
