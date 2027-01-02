r"""Contain the reasoning tasks on random graphs."""

from __future__ import annotations

__all__ = [
    "graph_connectivity",
    "node_distances",
    "random_edges",
    "shortest_path",
    "topological_order",
    "topological_ranks",
]

import torch
from coola.validation import validate_ge, validate_int, validate_number, validate_range

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Integer, Uniform


def _infer_random_edges(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``random_edges``.

    Returns:
        The description.
    """
    return Var("bool", variables[0].shape)


@op(infer=_infer_random_edges)
def random_edges(
    uniform: torch.Tensor, order: torch.Tensor | None = None, *, prob: float
) -> torch.Tensor:
    r"""Draw the edges of random graphs without self-loops.

    Args:
        uniform: Values uniform in ``[0, 1)``, of shape
            ``(num_examples, num_nodes, num_nodes)``.
        order: ``None`` gives an undirected graph, made of the values
            above the diagonal. Otherwise values of shape
            ``(num_examples, num_nodes)`` that give a random order of
            the nodes: each edge goes from a node to a later one, so the
            graph has no cycle.
        prob: The probability of each edge.

    Returns:
        The boolean adjacency matrices.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.graphs import random_edges
    >>> random_edges.apply(torch.zeros(1, 2, 2), prob=0.5)
    tensor([[[False,  True],
             [ True, False]]])

    ```
    """
    edges = uniform < prob
    if order is None:
        upper = edges.triu(1)
        return upper | upper.mT
    position = order.argsort(dim=1).argsort(dim=1)
    return edges & (position.unsqueeze(2) < position.unsqueeze(1))


def _infer_node_distances(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``node_distances``.

    Returns:
        The description.
    """
    return Var("int", variables[0].shape[-1:])


@op(infer=_infer_node_distances)
def node_distances(adjacency: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    r"""Compute the number of edges of a shortest path from a node to
    each node.

    Args:
        adjacency: The boolean adjacency matrices, of shape
            ``(num_examples, num_nodes, num_nodes)``.
        source: The source of each graph, of shape ``(num_examples,)``.

    Returns:
        The distances, of shape ``(num_examples, num_nodes)``, ``-1``
            for the nodes that cannot be reached.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.graphs import node_distances
    >>> adjacency = torch.tensor([[[0, 1, 0], [0, 0, 0], [0, 0, 0]]]).bool()
    >>> node_distances.apply(adjacency, torch.tensor([0]))
    tensor([[ 0,  1, -1]])

    ```
    """
    num_nodes = adjacency.shape[-1]
    frontier = torch.nn.functional.one_hot(source, num_nodes).bool()
    distances = torch.where(frontier, 0, -1)
    edges = adjacency.float()
    for distance in range(1, num_nodes):
        reached = (frontier.float().unsqueeze(1) @ edges).squeeze(1) > 0
        frontier = reached & (distances < 0)
        distances = torch.where(frontier, distance, distances)
    return distances


def _infer_topological_ranks(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``topological_ranks``.

    Returns:
        The description.
    """
    return Var("int", variables[0].shape[-1:], categories=variables[0].shape[-1])


@op(infer=_infer_topological_ranks)
def topological_ranks(adjacency: torch.Tensor) -> torch.Tensor:
    r"""Compute the rank of each node in the first topological order, the
    one that always takes the available node of lowest index.

    Args:
        adjacency: The boolean adjacency matrices of graphs without
            cycle, of shape ``(num_examples, num_nodes, num_nodes)``.

    Returns:
        The ranks, of shape ``(num_examples, num_nodes)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.reasoning.graphs import topological_ranks
    >>> adjacency = torch.tensor([[[0, 0, 0], [0, 0, 0], [1, 0, 0]]]).bool()
    >>> topological_ranks.apply(adjacency)
    tensor([[2, 0, 1]])

    ```
    """
    num_examples, num_nodes = adjacency.shape[:2]
    rows = torch.arange(num_examples, device=adjacency.device)
    # the number of parents that are not ordered yet
    parents = adjacency.long().sum(dim=1)
    done = torch.zeros(num_examples, num_nodes, dtype=torch.bool, device=adjacency.device)
    ranks = torch.zeros_like(parents)
    for rank in range(num_nodes):
        node = (~done & (parents == 0)).long().argmax(dim=1)
        ranks[rows, node] = rank
        done[rows, node] = True
        parents = parents - adjacency[rows, node].long()
    return ranks


def _validate_graph(num_nodes: int, edge_prob: float) -> None:
    r"""Check the arguments of a random graph.

    Args:
        num_nodes: The number of nodes, at least 2.
        edge_prob: The probability of an edge, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.
    """
    validate_int(num_nodes, name="num_nodes")
    validate_ge(num_nodes, 2, name="num_nodes")
    validate_number(edge_prob, name="edge_prob")
    validate_range(edge_prob, 0.0, 1.0, name="edge_prob")


def _source_problem(num_nodes: int, edge_prob: float) -> dict[str, object]:
    r"""Make the variables of a problem on the paths from a node.

    Args:
        num_nodes: The number of nodes.
        edge_prob: The probability of an edge.

    Returns:
        The variables, up to the distances from the source.
    """
    return {
        "uniform": Uniform(shape=(num_nodes, num_nodes)),
        "start": Integer(0, num_nodes),
        "adjacency": random_edges("uniform", prob=float(edge_prob)),
        "source": _one_hot("start", num_nodes=num_nodes),
        "distance": node_distances("adjacency", "start"),
    }


def _infer_one_hot(*_variables: Var, num_nodes: int, **_: object) -> Var:
    r"""Describe the output of ``_one_hot``.

    Returns:
        The description.
    """
    return Var("bool", (num_nodes,))


@op(infer=_infer_one_hot)
def _one_hot(index: torch.Tensor, *, num_nodes: int) -> torch.Tensor:
    r"""Mark one node of each graph.

    Args:
        index: The node of each graph.
        num_nodes: The number of nodes.

    Returns:
        The flags, of shape ``(num_examples, num_nodes)``.
    """
    return torch.nn.functional.one_hot(index, num_nodes).bool()


def _infer_reached(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``_reached``.

    Returns:
        The description.
    """
    return Var("int", variables[0].shape, categories=2)


@op(infer=_infer_reached)
def _reached(distance: torch.Tensor) -> torch.Tensor:
    r"""Say which nodes can be reached.

    Args:
        distance: The distances, ``-1`` for the nodes that cannot be
            reached.

    Returns:
        1 for the nodes that can be reached, 0 otherwise.
    """
    return (distance >= 0).long()


@recipe(difficulty=("num_nodes",), budget_ms=5.0)
def graph_connectivity(*, num_nodes: int = 10, edge_prob: float = 0.15) -> Model:
    r"""Implement the connectivity problem: which nodes of an undirected
    graph are connected to a source node.

    The batch has the keys ``'adjacency'``, the boolean matrices,
    ``'source'``, ``True`` for the source, and ``'target'``, 1 for the
    nodes connected to the source, of shape
    ``(num_examples, num_nodes)``.

    Difficulty: ``num_nodes``.

    Args:
        num_nodes: The number of nodes, at least 2.
        edge_prob: The probability of each edge, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.reasoning import graph_connectivity
    >>> batch = graph_connectivity(num_nodes=5).sample(2, rng=1)
    >>> batch["adjacency"].shape, batch["target"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5]))

    ```
    """
    _validate_graph(num_nodes, edge_prob)
    num_nodes = int(num_nodes)
    variables = _source_problem(num_nodes, edge_prob)
    variables[ct.TARGET] = _reached("distance")
    return Model(
        variables,
        outputs=["adjacency", "source", ct.TARGET],
        roles={"adjacency": "input", "source": "input", "target": "target"},
    )


@recipe(difficulty=("num_nodes",), budget_ms=5.0)
def shortest_path(*, num_nodes: int = 10, edge_prob: float = 0.2) -> Model:
    r"""Implement the shortest path problem: the number of edges of a
    shortest path from a source node to each node of an undirected
    graph.

    The batch has the keys of ``graph_connectivity``, where
    ``'target'`` is the distance, ``-1`` for the nodes that cannot be
    reached.

    Difficulty: ``num_nodes``.

    Args:
        num_nodes: The number of nodes, at least 2.
        edge_prob: The probability of each edge, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.reasoning import shortest_path
    >>> batch = shortest_path(num_nodes=5).sample(2, rng=1)
    >>> batch["adjacency"].shape, batch["target"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5]))

    ```
    """
    _validate_graph(num_nodes, edge_prob)
    num_nodes = int(num_nodes)
    variables = _source_problem(num_nodes, edge_prob)
    variables[ct.TARGET] = variables.pop("distance")
    return Model(
        variables,
        outputs=["adjacency", "source", ct.TARGET],
        roles={"adjacency": "input", "source": "input", "target": "target"},
    )


@recipe(difficulty=("num_nodes",), budget_ms=5.0)
def topological_order(*, num_nodes: int = 10, edge_prob: float = 0.3) -> Model:
    r"""Implement the topological order problem: the rank of each node of
    a directed graph without cycle in an order where each edge goes
    forward.

    The batch has the keys ``'adjacency'``, where
    ``adjacency[i, j]`` is ``True`` for an edge from ``i`` to ``j``, and
    ``'target'``, the rank of each node in the order that always takes
    the available node of lowest index.

    Difficulty: ``num_nodes``.

    Args:
        num_nodes: The number of nodes, at least 2.
        edge_prob: The probability of each edge, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.reasoning import topological_order
    >>> batch = topological_order(num_nodes=5).sample(2, rng=1)
    >>> batch["adjacency"].shape, batch["target"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5]))

    ```
    """
    _validate_graph(num_nodes, edge_prob)
    num_nodes = int(num_nodes)
    variables = {
        "uniform": Uniform(shape=(num_nodes, num_nodes)),
        "order": Uniform(shape=(num_nodes,)),
        "adjacency": random_edges("uniform", "order", prob=float(edge_prob)),
        ct.TARGET: topological_ranks("adjacency"),
    }
    return Model(
        variables,
        outputs=["adjacency", ct.TARGET],
        roles={"adjacency": "input", "target": "target"},
    )
