r"""Contain the random graph models with node features."""

from __future__ import annotations

__all__ = ["ErdosRenyi", "PreferentialAttachment", "StochasticBlockModel"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel
from startorch.datasets.graphs.ops import AttachmentEdges, BlockEdges, NodeMask, PadNodes
from startorch.laws import Integer, Normal, Uniform
from startorch.ops import Lut

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


def _check_sizes(num_nodes: int, feature_size: int, min_nodes: int | None) -> None:
    r"""Check the sizes of the graphs.

    Args:
        num_nodes: The largest number of nodes, at least 1.
        feature_size: The number of features of a node, at least 1.
        min_nodes: ``None`` or the smallest number of nodes, in
            ``[1, num_nodes]``.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if a size is not in its range.
    """
    for name, value in (("num_nodes", num_nodes), ("feature_size", feature_size)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    if min_nodes is not None:
        validate_int(min_nodes, name="min_nodes")
        validate_range(min_nodes, 1, num_nodes, name="min_nodes")


class _GraphModel(DatasetModel, ABC):
    r"""Define the base class of the random graph models.

    A child class gives the variables of its graphs with ``_graph``, and
    this class pads them.
    """

    @abstractmethod
    def _graph(self) -> tuple[dict[str, object], list[str]]:
        r"""Define the graphs with the largest number of nodes.

        Returns:
            The variables, which include ``'edges'`` and
                ``'node_feature'``, and the names of the values of the
                nodes in the batch.
        """

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables, node_names = self._graph()
        sources = {"adjacency": "edges", ct.FEATURE: "node_feature"}
        outputs = ["adjacency", ct.FEATURE, *node_names]
        min_nodes, num_nodes = self._args["min_nodes"], self._args["num_nodes"]
        if min_nodes is not None:
            variables["size"] = Integer(min_nodes, num_nodes + 1)
            variables[ct.NODE_MASK] = NodeMask(num_nodes=num_nodes)("size")
        for name in outputs[:]:
            source = sources.get(name, f"node_{name}")
            if min_nodes is None:
                variables[name] = Ref(source)
            else:
                variables[name] = PadNodes(edges=name == "adjacency")(source, ct.NODE_MASK)
        if min_nodes is not None:
            outputs.append(ct.NODE_MASK)
        return variables, outputs


class ErdosRenyi(_GraphModel):
    r"""Implement the Erdős-Rényi graphs: each pair of nodes is linked
    with the same probability.

    The batch has the keys ``'adjacency'``, the symmetric boolean
    matrices of shape ``(num_examples, num_nodes, num_nodes)`` without
    self-loops, and ``'feature'``, standard Normal node features of shape
    ``(num_examples, num_nodes, feature_size)``.

    Args:
        num_nodes: The number of nodes, the largest one if ``min_nodes``
            is given.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        feature_size: The number of features of a node.
        min_nodes: ``None`` means that all the graphs have
            ``num_nodes`` nodes. Otherwise the number of nodes is uniform
            between ``min_nodes`` and ``num_nodes``, the other rows and
            columns are zeros, and ``'node_mask'`` says which nodes exist.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import ErdosRenyi
    >>> batch = ErdosRenyi(num_nodes=5, feature_size=3).sample(2, rng=1)
    >>> batch["adjacency"].shape, batch["feature"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5, 3]))

    ```
    """

    def __init__(
        self,
        *,
        num_nodes: int = 32,
        edge_prob: float = 0.1,
        feature_size: int = 8,
        min_nodes: int | None = None,
    ) -> None:
        _check_sizes(num_nodes, feature_size, min_nodes)
        validate_number(edge_prob, name="edge_prob")
        validate_range(edge_prob, 0.0, 1.0, name="edge_prob")
        super().__init__(
            num_nodes=int(num_nodes),
            edge_prob=float(edge_prob),
            feature_size=int(feature_size),
            min_nodes=None if min_nodes is None else int(min_nodes),
        )

    @override
    def _graph(self) -> tuple[dict[str, object], list[str]]:
        num_nodes, edge_prob = self._args["num_nodes"], self._args["edge_prob"]
        variables = {
            "uniform": Uniform(shape=(num_nodes, num_nodes)),
            "edges": BlockEdges(p_in=edge_prob, p_out=edge_prob)("uniform"),
            "node_feature": Normal(shape=(num_nodes, self._args["feature_size"])),
        }
        return variables, []


class StochasticBlockModel(_GraphModel):
    r"""Implement the stochastic block model: the probability of an edge
    depends on whether the two nodes are in the same community.

    The community of each node is uniform. The batch has the keys of
    ``ErdosRenyi``, and ``'target'``, the community of each node, of
    shape ``(num_examples, num_nodes)``, which is 0 for the padded nodes.
    The features of a node are Normal around the center of its community.

    Args:
        num_nodes: The number of nodes, the largest one if ``min_nodes``
            is given.
        num_communities: The number of communities, at least 1.
        p_in: The probability of an edge inside a community.
        p_out: The probability of an edge between two communities.
        feature_size: The number of features of a node.
        class_sep: The scale of the centers of the communities. With 0,
            only the edges tell the communities.
        min_nodes: See ``ErdosRenyi``.
        seed: The seed of the centers.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import StochasticBlockModel
    >>> batch = StochasticBlockModel(num_nodes=6, seed=1).sample(2, rng=1)
    >>> batch["target"].shape
    torch.Size([2, 6])

    ```
    """

    def __init__(
        self,
        *,
        num_nodes: int = 32,
        num_communities: int = 4,
        p_in: float = 0.3,
        p_out: float = 0.02,
        feature_size: int = 8,
        class_sep: float = 1.0,
        min_nodes: int | None = None,
        seed: int,
    ) -> None:
        _check_sizes(num_nodes, feature_size, min_nodes)
        validate_int(num_communities, name="num_communities")
        validate_ge(num_communities, 1, name="num_communities")
        for name, value in (("p_in", p_in), ("p_out", p_out)):
            validate_number(value, name=name)
            validate_range(value, 0.0, 1.0, name=name)
        validate_finite(class_sep, name="class_sep")
        validate_ge(class_sep, 0, name="class_sep")
        validate_int(seed, name="seed")
        super().__init__(
            num_nodes=int(num_nodes),
            num_communities=int(num_communities),
            p_in=float(p_in),
            p_out=float(p_out),
            feature_size=int(feature_size),
            class_sep=float(class_sep),
            min_nodes=None if min_nodes is None else int(min_nodes),
            seed=int(seed),
        )

    @override
    def _graph(self) -> tuple[dict[str, object], list[str]]:
        args = self._args
        num_nodes, feature_size = args["num_nodes"], args["feature_size"]
        centers = args["class_sep"] * torch.randn(
            args["num_communities"],
            feature_size,
            generator=make_torch_generator(args["seed"]),
            device="cpu",
        )
        variables = {
            "uniform": Uniform(shape=(num_nodes, num_nodes)),
            "node_target": Integer(0, args["num_communities"], shape=(num_nodes,)),
            "edges": BlockEdges(p_in=args["p_in"], p_out=args["p_out"])("uniform", "node_target"),
            "node_feature": Lut(centers)("node_target") + Normal(shape=(num_nodes, feature_size)),
        }
        return variables, [ct.TARGET]


class PreferentialAttachment(_GraphModel):
    r"""Implement the preferential attachment graphs of Barabási and
    Albert, whose degrees follow a power law.

    The graph starts as a star of ``num_edges + 1`` nodes, and each
    following node is linked to ``num_edges`` earlier nodes, drawn with
    a probability proportional to their degree. The nodes are in the
    order of their arrival. The batch has the keys of ``ErdosRenyi``.

    Args:
        num_nodes: The number of nodes, the largest one if ``min_nodes``
            is given, greater than ``num_edges``.
        num_edges: The number of edges of each new node, at least 1.
        feature_size: The number of features of a node.
        min_nodes: See ``ErdosRenyi``. A graph with at most
            ``num_edges`` nodes is a part of the initial star.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import PreferentialAttachment
    >>> batch = PreferentialAttachment(num_nodes=6, num_edges=2).sample(2, rng=1)
    >>> batch["adjacency"].sum(dim=(1, 2)) // 2
    tensor([8, 8])

    ```
    """

    def __init__(
        self,
        *,
        num_nodes: int = 32,
        num_edges: int = 2,
        feature_size: int = 8,
        min_nodes: int | None = None,
    ) -> None:
        _check_sizes(num_nodes, feature_size, min_nodes)
        validate_int(num_edges, name="num_edges")
        validate_range(num_edges, 1, num_nodes - 1, name="num_edges")
        super().__init__(
            num_nodes=int(num_nodes),
            num_edges=int(num_edges),
            feature_size=int(feature_size),
            min_nodes=None if min_nodes is None else int(min_nodes),
        )

    @override
    def _graph(self) -> tuple[dict[str, object], list[str]]:
        num_nodes = self._args["num_nodes"]
        variables = {
            "uniform": Uniform(shape=(num_nodes, num_nodes)),
            "edges": AttachmentEdges(num_edges=self._args["num_edges"])("uniform"),
            "node_feature": Normal(shape=(num_nodes, self._args["feature_size"])),
        }
        return variables, []
