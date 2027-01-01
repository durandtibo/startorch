r"""Contain the operations shared by the datasets of events."""

from __future__ import annotations

__all__ = ["AsCategory", "FirstIndex", "FirstTime"]

from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var

if TYPE_CHECKING:
    import torch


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
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].long().clone()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", variables[0].shape, categories=self._num_categories)


class FirstTime(Op):
    r"""Implement the time of the first of competing events.

    The input contains the time of each event, along the last dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.events.utils import FirstTime
    >>> FirstTime().apply(torch.tensor([[3.0, 1.0, 2.0]]))
    tensor([1.])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].amin(dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape[:-1])


class FirstIndex(Op):
    r"""Implement the index of the first of competing events, see
    ``FirstTime``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.events.utils import FirstIndex
    >>> FirstIndex().apply(torch.tensor([[3.0, 1.0, 2.0]]))
    tensor([1])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0].argmin(dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        shape = variables[0].shape
        return Var("int", shape[:-1], categories=shape[-1])
