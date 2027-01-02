r"""Contain the random graph models with node features."""

from __future__ import annotations

__all__ = ["ErdosRenyi", "PreferentialAttachment", "StochasticBlockModel"]

from abc import ABC
from typing import TYPE_CHECKING, ClassVar

from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.datasets.base import DatasetModel
from startorch.datasets.graphs.ops import AttachmentEdges, BlockEdges
from startorch.laws import Integer, Normal, Uniform
from startorch.ops import ReadRow

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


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


class _GraphModel(DatasetModel, ABC):
    r"""Define the base class of the random graph models.

    The nodes are the axis ``'node'``, whose size is given to
    ``sample``. With a size ``(min, max)``, each graph has its own
    number of nodes: the other rows and columns are zeros, and
    ``'node_mask'`` says which nodes exist.
    """


class ErdosRenyi(_GraphModel):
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

    Args:
        edge_prob: The probability of an edge, in ``[0, 1]``.
        feature_size: The number of features of a node.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import ErdosRenyi
    >>> batch = ErdosRenyi(feature_size=3).sample(2, sizes={"node": 5}, rng=1)
    >>> batch["adjacency"].shape, batch["feature"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5, 3]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {"adjacency": "input"}

    def __init__(self, *, edge_prob: float = 0.1, feature_size: int = 8) -> None:
        _check_feature_size(feature_size)
        validate_number(edge_prob, name="edge_prob")
        validate_range(edge_prob, 0.0, 1.0, name="edge_prob")
        super().__init__(edge_prob=float(edge_prob), feature_size=int(feature_size))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        edge_prob = self._args["edge_prob"]
        variables = {
            "uniform": Uniform(axes=("node", "node")),
            "adjacency": BlockEdges(p_in=edge_prob, p_out=edge_prob)("uniform"),
            ct.FEATURE: Normal(shape=(self._args["feature_size"],), axes="node"),
        }
        return variables, ["adjacency", ct.FEATURE]


class StochasticBlockModel(_GraphModel):
    r"""Implement the stochastic block model: the probability of an edge
    depends on whether the two nodes are in the same community.

    The community of each node is uniform. The batch has the keys of
    ``ErdosRenyi``, and ``'target'``, the community of each node, of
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

    >>> from startorch.datasets.graphs import StochasticBlockModel
    >>> batch = StochasticBlockModel().sample(2, sizes={"node": 6}, rng=1)
    >>> batch["target"].shape
    torch.Size([2, 6])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {"adjacency": "input"}

    def __init__(
        self,
        *,
        num_communities: int = 4,
        p_in: float = 0.3,
        p_out: float = 0.02,
        feature_size: int = 8,
        class_sep: float = 1.0,
    ) -> None:
        _check_feature_size(feature_size)
        validate_int(num_communities, name="num_communities")
        validate_ge(num_communities, 1, name="num_communities")
        for name, value in (("p_in", p_in), ("p_out", p_out)):
            validate_number(value, name=name)
            validate_range(value, 0.0, 1.0, name=name)
        validate_finite(class_sep, name="class_sep")
        validate_ge(class_sep, 0, name="class_sep")
        super().__init__(
            num_communities=int(num_communities),
            p_in=float(p_in),
            p_out=float(p_out),
            feature_size=int(feature_size),
            class_sep=float(class_sep),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        args = self._args
        feature_size = args["feature_size"]
        variables = {
            "centers": shared(
                args["class_sep"] * Normal(shape=(args["num_communities"], feature_size))
            ),
            "uniform": Uniform(axes=("node", "node")),
            ct.TARGET: Integer(0, args["num_communities"], axes="node"),
            "adjacency": BlockEdges(p_in=args["p_in"], p_out=args["p_out"])("uniform", ct.TARGET),
            ct.FEATURE: ReadRow()(ct.TARGET, "centers")
            + Normal(shape=(feature_size,), axes="node"),
        }
        return variables, ["adjacency", ct.FEATURE, ct.TARGET]


class PreferentialAttachment(_GraphModel):
    r"""Implement the preferential attachment graphs of Barabási and
    Albert, whose degrees follow a power law.

    The graph starts as a star of ``num_edges + 1`` nodes, and each
    following node is linked to ``num_edges`` earlier nodes, drawn with
    a probability proportional to their degree. The nodes are in the
    order of their arrival. The batch has the keys of ``ErdosRenyi``, and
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

    >>> from startorch.datasets.graphs import PreferentialAttachment
    >>> batch = PreferentialAttachment(num_edges=2).sample(2, sizes={"node": 6}, rng=1)
    >>> batch["adjacency"].sum(dim=(1, 2)) // 2
    tensor([8, 8])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {"adjacency": "input"}

    def __init__(self, *, num_edges: int = 2, feature_size: int = 8) -> None:
        _check_feature_size(feature_size)
        validate_int(num_edges, name="num_edges")
        validate_ge(num_edges, 1, name="num_edges")
        super().__init__(num_edges=int(num_edges), feature_size=int(feature_size))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables = {
            "uniform": Uniform(axes=("node", "node")),
            "adjacency": AttachmentEdges(num_edges=self._args["num_edges"])("uniform"),
            ct.FEATURE: Normal(shape=(self._args["feature_size"],), axes="node"),
        }
        return variables, ["adjacency", ct.FEATURE]
