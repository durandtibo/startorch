r"""Contain the epidemics, the diffusion and the causal models on random
graphs."""

from __future__ import annotations

__all__ = ["NetworkDiffusion", "NetworkSCM", "NetworkSIR"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int, validate_number, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.datasets.base import DatasetModel
from startorch.datasets.graphs.ops import MessagePassing, UndirectedEdges
from startorch.laws import Bernoulli, Normal, Uniform
from startorch.ops import Cast, Clamp, Lut, Sum
from startorch.processes import Scan, prev
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core import Expr


def _check_num_nodes(num_nodes: int) -> None:
    r"""Check the number of nodes of a graph.

    Args:
        num_nodes: The number of nodes, at least 1.

    Raises:
        TypeError: if it is not an integer.
        ValueError: if it is lower than 1.
    """
    validate_int(num_nodes, name="num_nodes")
    validate_ge(num_nodes, 1, name="num_nodes")


def _check_probabilities(**probabilities: float) -> None:
    r"""Check probabilities.

    Args:
        **probabilities: The values, by name.

    Raises:
        TypeError: if a value is not a number.
        ValueError: if a value is not in ``[0, 1]``.
    """
    for name, value in probabilities.items():
        validate_number(value, name=name)
        validate_range(value, 0.0, 1.0, name=name)


def _random_graph(num_nodes: int, edge_prob: float) -> dict[str, Expr]:
    r"""Make the variables of an Erdős-Rényi graph for each example.

    Args:
        num_nodes: The number of nodes.
        edge_prob: The probability of an edge.

    Returns:
        ``'edges'``, independent draws for all the ordered pairs, and
            ``'adjacency'``, the undirected graph made of the ones above
            the diagonal.
    """
    return {
        "edges": Bernoulli(edge_prob, shape=(num_nodes, num_nodes)),
        "adjacency": UndirectedEdges()(Cast("bool")("edges")),
    }


class NetworkSIR(DatasetModel):
    r"""Implement SIR epidemics on random graphs.

    Each example has its own Erdős-Rényi graph. A node is susceptible
    (0), infected (1) or recovered (2). Before the first step each node is
    infected with the probability ``initial_prob``. Then, at each step, a
    susceptible node with ``k`` infected neighbors becomes infected with
    the probability ``1 - (1 - infection_prob) ** k``, and an infected
    node recovers with the probability ``recovery_prob``.

    The batch has the keys ``'adjacency'``, of shape
    ``(num_examples, num_nodes, num_nodes)``, and ``'state'``, of shape
    ``(num_examples, time, num_nodes)``, whose first step is one step
    after the initial infections.

    Args:
        num_nodes: The number of nodes, at least 1.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        infection_prob: The probability that an infected neighbor infects
            a node in one step, in ``[0, 1]``.
        recovery_prob: The probability of a recovery in one step, in
            ``[0, 1]``.
        initial_prob: The probability of an initial infection, in
            ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import NetworkSIR
    >>> batch = NetworkSIR(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)
    >>> batch["state"].shape
    torch.Size([2, 8, 5])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        "adjacency": "input",
        ct.STATE: "target",
        ct.VALUE: "target",
        "intervened": "input",
    }

    def __init__(
        self,
        *,
        num_nodes: int = 20,
        edge_prob: float = 0.2,
        infection_prob: float = 0.3,
        recovery_prob: float = 0.2,
        initial_prob: float = 0.1,
    ) -> None:
        _check_num_nodes(num_nodes)
        probabilities = {
            "edge_prob": edge_prob,
            "infection_prob": infection_prob,
            "recovery_prob": recovery_prob,
            "initial_prob": initial_prob,
        }
        _check_probabilities(**probabilities)
        super().__init__(
            num_nodes=int(num_nodes),
            **{name: float(value) for name, value in probabilities.items()},
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_nodes = self._args["num_nodes"]
        infected = (prev("state") > 0) * (prev("state") < 2)
        pressure = Cast("float")(Ref("adjacency")) @ Cast("float")(infected)
        # the probability of an infection for each number of infected neighbors
        table = [1.0 - (1.0 - self._args["infection_prob"]) ** k for k in range(num_nodes + 1)]
        infection = Lut(table)(Cast("long", num_categories=num_nodes + 1)(pressure))
        uniform = Uniform(shape=(num_nodes,))
        infects = (prev("state") < 1) * (uniform < infection)
        recovers = infected * (uniform < self._args["recovery_prob"])
        variables = {
            **_random_graph(num_nodes, self._args["edge_prob"]),
            "seeds": Bernoulli(self._args["initial_prob"], shape=(num_nodes,)),
            ct.STATE: Scan(
                init={"state": Ref("seeds")},
                step={"state": Cast("long", num_categories=3)(prev("state") + infects + recovers)},
                output="state",
            ),
        }
        return variables, ["adjacency", ct.STATE]


class NetworkDiffusion(DatasetModel):
    r"""Implement the diffusion of a signal on random graphs.

    Each example has its own Erdős-Rényi graph and a standard Normal
    signal on its nodes. At each step, each node moves its value toward
    the mean of the values of its neighbors:
    ``x[t] = (1 - rate) * x[t-1] + rate * mean(x[t-1] of the neighbors)``
    plus a Gaussian noise. A node without a neighbor keeps its value.

    The batch has the keys ``'adjacency'``, of shape
    ``(num_examples, num_nodes, num_nodes)``, and ``'value'``, of shape
    ``(num_examples, time, num_nodes)``, whose first step is one step
    after the initial signal.

    Args:
        num_nodes: The number of nodes, at least 1.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        rate: The share of the mean of the neighbors in one step, in
            ``[0, 1]``.
        noise_std: The standard deviation of the noise of a step.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import NetworkDiffusion
    >>> batch = NetworkDiffusion(num_nodes=5).sample(2, sizes={"time": 8}, rng=1)
    >>> batch["value"].shape
    torch.Size([2, 8, 5])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        "adjacency": "input",
        ct.STATE: "target",
        ct.VALUE: "target",
        "intervened": "input",
    }

    def __init__(
        self,
        *,
        num_nodes: int = 20,
        edge_prob: float = 0.2,
        rate: float = 0.5,
        noise_std: float = 0.0,
    ) -> None:
        _check_num_nodes(num_nodes)
        _check_probabilities(edge_prob=edge_prob, rate=rate)
        super().__init__(
            num_nodes=int(num_nodes),
            edge_prob=float(edge_prob),
            rate=float(rate),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_nodes, rate = self._args["num_nodes"], self._args["rate"]
        adjacency = Cast("float")(Ref("adjacency"))
        degree = Sum()(adjacency)
        neighbors = (adjacency @ prev("x")) / Clamp(min_value=1.0)(degree)
        # a node without a neighbor has a share of 0, so it keeps its value
        share = rate * Clamp(max_value=1.0)(degree)
        value = prev("x") + share * (neighbors - prev("x"))
        if self._args["noise_std"]:
            value = value + Normal(std=self._args["noise_std"], shape=(num_nodes,))
        variables = {
            **_random_graph(num_nodes, self._args["edge_prob"]),
            "initial": Normal(shape=(num_nodes,)),
            ct.VALUE: Scan(init={"x": Ref("initial")}, step={"x": value}, output="x"),
        }
        return variables, ["adjacency", ct.VALUE]


class NetworkSCM(DatasetModel):
    r"""Implement the structural causal models on random graphs, computed
    by message passing.

    Each example has its own directed acyclic graph: each pair
    ``i < j`` of nodes has an edge from ``i`` to ``j`` with the
    probability ``edge_prob``, whose weight is standard Normal. The value
    of a node is ``tanh(sum_i weight[i, j] * x_i)`` of its parents plus a
    Gaussian noise. A node is intervened on with the probability
    ``intervention_prob``: its value is then a standard Normal value that
    does not depend on its parents.

    The batch has the keys ``'adjacency'``, the boolean matrices of shape
    ``(num_examples, num_nodes, num_nodes)`` whose entry ``(i, j)`` is
    the edge from ``i`` to ``j``, and ``'value'`` and ``'intervened'``,
    of shape ``(num_examples, num_nodes)``. To choose the intervened
    nodes and their values, use ``do(intervened=..., setting=...)``.

    Args:
        num_nodes: The number of nodes, at least 1.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        noise_std: The standard deviation of the noise of a node.
        intervention_prob: The probability of an intervention on a node,
            in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.graphs import NetworkSCM
    >>> batch = NetworkSCM(num_nodes=5).sample(2, rng=1)
    >>> batch["adjacency"].shape, batch["value"].shape
    (torch.Size([2, 5, 5]), torch.Size([2, 5]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        "adjacency": "input",
        ct.STATE: "target",
        ct.VALUE: "target",
        "intervened": "input",
    }

    def __init__(
        self,
        *,
        num_nodes: int = 10,
        edge_prob: float = 0.3,
        noise_std: float = 0.1,
        intervention_prob: float = 0.0,
    ) -> None:
        _check_num_nodes(num_nodes)
        _check_probabilities(edge_prob=edge_prob, intervention_prob=intervention_prob)
        super().__init__(
            num_nodes=int(num_nodes),
            edge_prob=float(edge_prob),
            noise_std=validate_noise_std(noise_std),
            intervention_prob=float(intervention_prob),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_nodes = self._args["num_nodes"]
        upper = torch.ones(num_nodes, num_nodes, device="cpu").triu(diagonal=1)
        variables = {
            "edges": Bernoulli(self._args["edge_prob"], shape=(num_nodes, num_nodes)),
            "adjacency": Cast("bool")(Ref("edges") * Constant(upper)),
            "weight": Normal(shape=(num_nodes, num_nodes)),
            "noise": Normal(std=1.0, shape=(num_nodes,)) * self._args["noise_std"],
            "intervened": Bernoulli(self._args["intervention_prob"], shape=(num_nodes,)),
            "setting": Normal(shape=(num_nodes,)),
            ct.VALUE: MessagePassing()(
                Cast("float")(Ref("adjacency")) * Ref("weight"),
                "noise",
                Cast("bool")("intervened"),
                "setting",
            ),
        }
        return variables, ["adjacency", ct.VALUE, "intervened"]
