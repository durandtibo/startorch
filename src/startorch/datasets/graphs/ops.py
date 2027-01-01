r"""Contain the operations that make the random graphs."""

from __future__ import annotations

__all__ = ["AttachmentEdges", "BlockEdges", "MessagePassing", "UndirectedEdges"]

from typing import ClassVar

import torch
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var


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

    @property
    @override
    def axis(self) -> tuple[str, str]:
        return ("node", "node")

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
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

    @property
    @override
    def axis(self) -> tuple[str, str]:
        return ("node", "node")

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (uniform,) = inputs
        batch_size, num_nodes = uniform.shape[:2]
        num_edges = self._num_edges
        edges = uniform.new_zeros(uniform.shape, dtype=torch.bool)
        if num_nodes == 0:
            return edges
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


class UndirectedEdges(Op):
    r"""Implement the operation that makes undirected graphs without
    self-loops from the entries above the diagonal.

    The input contains the boolean matrices, of shape
    ``(num_examples, num_nodes, num_nodes)``, and the output the
    symmetric matrices with a zero diagonal.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import UndirectedEdges
    >>> UndirectedEdges().apply(torch.ones(1, 2, 2, dtype=torch.bool))
    tensor([[[False,  True],
             [ True, False]]])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (edges,) = inputs
        return _symmetrize(edges)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        return Var("bool", var.shape)


class MessagePassing(Op):
    r"""Implement the mechanisms of a structural causal model on a
    directed acyclic graph.

    The inputs are the weights of the edges, of shape
    ``(num_examples, num_nodes, num_nodes)``, whose entry ``(i, j)`` is
    the one of the edge from ``i`` to ``j``, the noise of each node, a
    boolean that says which nodes are intervened on, and the value that
    an intervention sets, all three of shape
    ``(num_examples, num_nodes)``. Only the weights above the diagonal
    are read, so the order of the nodes is a topological order. The
    value of a node is the one of its intervention, or
    ``tanh(sum_i weights[i, j] * x_i) + noise[j]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.graphs.ops import MessagePassing
    >>> weights = torch.tensor([[[0.0, 1.0], [0.0, 0.0]]])
    >>> MessagePassing().apply(
    ...     weights, torch.zeros(1, 2), torch.tensor([[True, False]]), torch.ones(1, 2)
    ... )
    tensor([[1.0000, 0.7616]])

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        weights, noise, intervened, setting = inputs
        values = torch.where(intervened, setting, noise)
        # the parents of a node have a lower index, so they are final
        for node in range(1, noise.shape[1]):
            message = (weights[:, :node, node] * values[:, :node]).sum(dim=1)
            values[:, node] = torch.where(
                intervened[:, node], setting[:, node], message.tanh() + noise[:, node]
            )
        return values

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(variables[1].kind, variables[1].shape)
