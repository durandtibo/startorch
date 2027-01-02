r"""Contain the random graph models with node features."""

from __future__ import annotations

__all__ = ["erdos_renyi", "preferential_attachment", "stochastic_block_model"]


from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.graphs.ops import AttachmentEdges, BlockEdges
from startorch.laws import Integer, Normal, Uniform
from startorch.ops import ReadRow


def _check_feature_size(feature_size: int) -> None:
    r"""Check the number of features of a node.

    Args:
        feature_size: The number of features, at least 1.

    Raises:
        TypeError: if it is not an integer.
        ValueError: if it is lower than 1.
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")


@recipe(difficulty=("edge_prob",), budget_ms=25.0, defaults={"node": 100})
def erdos_renyi(*, edge_prob: float = 0.1, feature_size: int = 8) -> Model:
    r"""Implement the Erdős-Rényi graphs: each pair of nodes is linked
    with the same probability.

    The batch has the keys ``'adjacency'``, the symmetric boolean
    matrices of shape ``(num_examples, num_nodes, num_nodes)`` without
    self-loops, and ``'feature'``, standard Normal node features of shape
    ``(num_examples, num_nodes, feature_size)``. The number of nodes is
    the size of the axis ``'node'``, see ``Model.sample``: with
    ``sizes={"node": (min, max)}``, each graph has its own number of
    nodes, the other rows and columns are zeros, and ``'node_mask'`` says
    which nodes exist.

    The nodes are the axis ``'node'``, whose size is given to
    ``sample``. With a size ``(min, max)``, each graph has its own
    number of nodes: the other rows and columns are zeros, and
    ``'node_mask'`` says which nodes exist.

    Args:
        edge_prob: The probability of an edge, in ``[0, 1]``.
        feature_size: The number of features of a node.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import erdos_renyi
    >>> batch = erdos_renyi(feature_size=3).sample(2, sizes={"node": 5}, rng=1)
    >>> batch["adjacency"].shape, batch["feature"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5, 3]))

    ```
    """
    _check_feature_size(feature_size)
    validate_number(edge_prob, name="edge_prob")
    validate_range(edge_prob, 0.0, 1.0, name="edge_prob")
    edge_prob = float(edge_prob)
    feature_size = int(feature_size)
    variables = {
        "uniform": Uniform(axes=("node", "node")),
        "adjacency": BlockEdges(p_in=edge_prob, p_out=edge_prob)("uniform"),
        ct.FEATURE: Normal(shape=(feature_size,), axes="node"),
    }
    return Model(
        variables,
        outputs=["adjacency", ct.FEATURE],
        roles={"feature": "input", "adjacency": "input"},
    )


@recipe(
    difficulty=("num_communities", "p_in", "p_out", "class_sep"),
    budget_ms=50.0,
    defaults={"node": 100},
)
def stochastic_block_model(
    *,
    num_communities: int = 4,
    p_in: float = 0.3,
    p_out: float = 0.02,
    feature_size: int = 8,
    class_sep: float = 1.0,
) -> Model:
    r"""Implement the stochastic block model: the probability of an edge
    depends on whether the two nodes are in the same community.

    The community of each node is uniform. The batch has the keys of
    ``erdos_renyi``, and ``'target'``, the community of each node, of
    shape ``(num_examples, num_nodes)``, which is 0 for the padded nodes.
    The features of a node are Normal around the center of its community.

    Args:
        num_communities: The number of communities, at least 1.
        p_in: The probability of an edge inside a community.
        p_out: The probability of an edge between two communities.
        feature_size: The number of features of a node.
        class_sep: The scale of the centers of the communities. With 0,
            only the edges tell the communities.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import stochastic_block_model
    >>> batch = stochastic_block_model().sample(2, sizes={"node": 6}, rng=1)
    >>> batch["target"].shape
    torch.Size([2, 6])

    ```
    """
    _check_feature_size(feature_size)
    validate_int(num_communities, name="num_communities")
    validate_ge(num_communities, 1, name="num_communities")
    for name, value in (("p_in", p_in), ("p_out", p_out)):
        validate_number(value, name=name)
        validate_range(value, 0.0, 1.0, name=name)
    validate_finite(class_sep, name="class_sep")
    validate_ge(class_sep, 0, name="class_sep")
    num_communities = int(num_communities)
    p_in = float(p_in)
    p_out = float(p_out)
    feature_size = int(feature_size)
    class_sep = float(class_sep)
    variables = {
        "centers": shared(class_sep * Normal(shape=(num_communities, feature_size))),
        "uniform": Uniform(axes=("node", "node")),
        ct.TARGET: Integer(0, num_communities, axes="node"),
        "adjacency": BlockEdges(p_in=p_in, p_out=p_out)("uniform", ct.TARGET),
        ct.FEATURE: ReadRow()(ct.TARGET, "centers") + Normal(shape=(feature_size,), axes="node"),
    }
    return Model(
        variables,
        outputs=["adjacency", ct.FEATURE, ct.TARGET],
        roles={"feature": "input", "target": "target", "adjacency": "input"},
    )


@recipe(difficulty=("num_edges",), budget_ms=50.0, defaults={"node": 100})
def preferential_attachment(*, num_edges: int = 2, feature_size: int = 8) -> Model:
    r"""Implement the preferential attachment graphs of Barabási and
    Albert, whose degrees follow a power law.

    The graph starts as a star of ``num_edges + 1`` nodes, and each
    following node is linked to ``num_edges`` earlier nodes, drawn with
    a probability proportional to their degree. The nodes are in the
    order of their arrival. The batch has the keys of ``erdos_renyi``, and
    the number of nodes is the size of the axis ``'node'``. A graph with
    at most ``num_edges`` nodes is a part of the initial star.

    Args:
        num_edges: The number of edges of each new node, at least 1.
        feature_size: The number of features of a node.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import preferential_attachment
    >>> batch = preferential_attachment(num_edges=2).sample(2, sizes={"node": 6}, rng=1)
    >>> batch["adjacency"].sum(dim=(1, 2)) // 2
    tensor([8, 8])

    ```
    """
    _check_feature_size(feature_size)
    validate_int(num_edges, name="num_edges")
    validate_ge(num_edges, 1, name="num_edges")
    num_edges = int(num_edges)
    feature_size = int(feature_size)
    variables = {
        "uniform": Uniform(axes=("node", "node")),
        "adjacency": AttachmentEdges(num_edges=num_edges)("uniform"),
        ct.FEATURE: Normal(shape=(feature_size,), axes="node"),
    }
    return Model(
        variables,
        outputs=["adjacency", ct.FEATURE],
        roles={"feature": "input", "adjacency": "input"},
    )
