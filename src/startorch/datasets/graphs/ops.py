r"""Contain the operations that make the random graphs."""

from __future__ import annotations

__all__ = ["AttachmentEdges", "BlockEdges", "NodeMask", "PadNodes"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.utils.mask import make_mask

if TYPE_CHECKING:
    from startorch.core.stream import Stream


def _symmetrize(edges: torch.Tensor) -> torch.Tensor:
    r"""Make undirected graphs without self-loops from the entries above
    the diagonal.

    Args:
        edges: The boolean matrices, of shape
            ``(num_examples, num_nodes, num_nodes)``.

    Returns:
        The symmetric matrices with a zero diagonal.
    """
    upper = edges.triu(diagonal=1)
    return upper | upper.transpose(1, 2)


class BlockEdges(Op):
    r"""Implement the operation that draws the edges of a stochastic
    block model.

    The inputs are values uniform in ``[0, 1)`` of shape
    ``(num_examples, num_nodes, num_nodes)`` and, optionally, the
    community of each node, of shape ``(num_examples, num_nodes)``.
    Without communities all the nodes are in the same one. The output is
    the adjacency matrices.

    Args:
        p_in: The probability of an edge between two nodes of the same
            community.
        p_out: The probability of the other edges.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import BlockEdges
    >>> BlockEdges(p_in=0.5, p_out=0.5).apply(torch.zeros(1, 3, 3))
    tensor([[[False,  True,  True],
             [ True, False,  True],
             [ True,  True, False]]])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, p_in: float, p_out: float) -> None:
        super().__init__()
        self._p_in = p_in
        self._p_out = p_out

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        uniform = inputs[0]
        if len(inputs) == 1:
            return _symmetrize(uniform < self._p_in)
        community = inputs[1]
        same = community.unsqueeze(2) == community.unsqueeze(1)
        return _symmetrize(torch.where(same, uniform < self._p_in, uniform < self._p_out))

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("bool", variables[0].shape)


class AttachmentEdges(Op):
    r"""Implement the operation that draws the edges of a preferential
    attachment graph.

    The input contains values uniform in ``[0, 1)`` of shape
    ``(num_examples, num_nodes, num_nodes)``. The graph starts as a star
    of ``num_edges + 1`` nodes. Each following node is linked to
    ``num_edges`` distinct earlier nodes, drawn with a probability
    proportional to their degree.

    Args:
        num_edges: The number of edges of each new node.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import AttachmentEdges
    >>> AttachmentEdges(num_edges=1).apply(torch.full((1, 3, 3), 0.5)).sum(dim=2)
    tensor([[2, 1, 1]])

    ```
    """

    def __init__(self, *, num_edges: int) -> None:
        super().__init__()
        self._num_edges = num_edges

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (uniform,) = inputs
        batch_size, num_nodes = uniform.shape[:2]
        num_edges = self._num_edges
        edges = uniform.new_zeros(uniform.shape, dtype=torch.bool)
        edges[:, 0, 1 : num_edges + 1] = True
        degree = uniform.new_zeros(batch_size, num_nodes)
        degree[:, 0] = num_edges
        degree[:, 1 : num_edges + 1] = 1
        log_uniform = uniform.clamp(min=torch.finfo(uniform.dtype).tiny).log()
        for node in range(num_edges + 1, num_nodes):
            # the largest keys are a weighted sample without replacement
            keys = log_uniform[:, node, :node] / degree[:, :node]
            chosen = keys.topk(num_edges, dim=1).indices
            edges[:, :, node].scatter_(1, chosen, value=True)
            degree.scatter_add_(1, chosen, degree.new_ones(chosen.shape))
            degree[:, node] = num_edges
        return _symmetrize(edges)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("bool", variables[0].shape)


class NodeMask(Op):
    r"""Implement the operation that makes the mask of the nodes from the
    number of nodes of each graph.

    Args:
        num_nodes: The largest number of nodes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import NodeMask
    >>> NodeMask(num_nodes=3).apply(torch.tensor([2]))
    tensor([[ True,  True, False]])

    ```
    """

    def __init__(self, *, num_nodes: int) -> None:
        super().__init__()
        self._num_nodes = num_nodes

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (sizes,) = inputs
        return make_mask(sizes, self._num_nodes)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("bool", (self._num_nodes,))


class PadNodes(Op):
    r"""Implement the operation that sets the values of the padded nodes
    to zero.

    The inputs are the values and the mask of the nodes, of shape
    ``(num_examples, num_nodes)``.

    Args:
        edges: ``True`` if the values are adjacency matrices, whose two
            dimensions are nodes. Otherwise only the second dimension of
            the values is the nodes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import PadNodes
    >>> PadNodes().apply(torch.tensor([[3, 4]]), torch.tensor([[True, False]]))
    tensor([[3, 0]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, edges: bool = False) -> None:
        super().__init__()
        self._edges = edges

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        values, mask = inputs
        if self._edges:
            mask = mask.unsqueeze(2) & mask.unsqueeze(1)
        mask = mask.view(*mask.shape, *[1] * (values.ndim - mask.ndim))
        return values.masked_fill(~mask, 0)

    @override
    def infer(self, *variables: Var) -> Var:
        return variables[0]
