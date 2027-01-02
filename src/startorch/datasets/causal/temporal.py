r"""Contain the temporal causal graphs: random lagged mechanisms between
time series, for causal discovery."""

from __future__ import annotations

__all__ = ["lagged_values", "temporal_causal_graph"]

import torch
from coola.validation import validate_ge, validate_int, validate_number, validate_range

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Bernoulli, Normal
from startorch.ops import Cast
from startorch.utils.validation import validate_noise_std


def _infer_lagged_values(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``lagged_values``.

    Returns:
        The description of the values of a step.
    """
    return Var("float", variables[0].shape)


@op(infer=_infer_lagged_values, axis="time")
def lagged_values(
    noise: torch.Tensor,
    weights: torch.Tensor,
    intervened: torch.Tensor,
    setting: torch.Tensor,
) -> torch.Tensor:
    r"""Compute time series whose values are caused by their past values.

    The value of the node ``j`` at the step ``t`` is
    ``tanh(sum_l sum_i weights[l, i, j] * x[t - 1 - l, i]) + noise[t, j]``,
    with zeros before the first step, or its setting if it is
    intervened on.

    Args:
        noise: The noise, of shape
            ``(num_examples, length, num_nodes)``.
        weights: The weights of each lag, of shape
            ``(num_examples, length, max_lag, num_nodes, num_nodes)``,
            the same at all the steps.
        intervened: ``True`` for the intervened nodes, of the shape of
            ``noise``.
        setting: The values of the intervened nodes, of the shape of
            ``noise``.

    Returns:
        The values, of the shape of ``noise``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.causal.temporal import lagged_values
    >>> weights = torch.tensor([[[[0.0, 1.0], [0.0, 0.0]]]]).expand(1, 3, 1, 2, 2)
    >>> noise = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
    >>> intervened = torch.zeros(1, 3, 2).bool()
    >>> lagged_values.apply(noise, weights, intervened, noise)
    tensor([[[1.0000, 0.0000],
             [0.0000, 0.7616],
             [0.0000, 0.0000]]])

    ```
    """
    length = noise.shape[1]
    values = torch.where(intervened, setting, noise)
    if length == 0:
        return values
    weights = weights[:, 0]
    max_lag = weights.shape[1]
    steps = []
    for t in range(length):
        total = torch.zeros_like(noise[:, 0])
        for lag in range(min(max_lag, t)):
            total = total + (steps[t - 1 - lag].unsqueeze(1) @ weights[:, lag]).squeeze(1)
        value = total.tanh() + noise[:, t]
        steps.append(torch.where(intervened[:, t], setting[:, t], value))
    return torch.stack(steps, dim=1)


def _infer_lag_weights(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``_lag_weights``.

    Returns:
        The description of the weights.
    """
    return Var("float", variables[0].shape)


@op(infer=_infer_lag_weights)
def _lag_weights(edges: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    r"""Give a weight to each edge, away from 0, so that it can be found.

    Args:
        edges: 1 for an edge and 0 otherwise.
        strength: Standard Normal values.

    Returns:
        The weights, whose absolute value is at least 0.5 on the edges.
    """
    return edges * (strength + 0.5 * torch.where(strength < 0, -1.0, 1.0))


def _infer_example_graph(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``_example_graph``.

    Returns:
        The description of the graph.
    """
    return Var("bool", variables[0].shape)


@op(infer=_infer_example_graph)
def _example_graph(edges: torch.Tensor, intervened: torch.Tensor) -> torch.Tensor:
    r"""Give the shared graph to each example, so that it is in the
    batches like the other values.

    Args:
        edges: 1 for an edge and 0 otherwise.
        intervened: A value of each example, whose number of rows is
            the number of examples.

    Returns:
        The boolean graph of each example.
    """
    del intervened  # only gives the examples
    return edges.bool().clone()


@recipe(
    difficulty=("num_nodes", "max_lag", "noise_std"),
    budget_ms=25.0,
    defaults={"time": 100},
    no_density={"intervened": "a variable is not a law"},
)
def temporal_causal_graph(
    *,
    num_nodes: int = 5,
    max_lag: int = 2,
    edge_prob: float = 0.15,
    noise_std: float = 0.5,
    intervention_prob: float = 0.0,
) -> Model:
    r"""Implement time series on a random temporal causal graph, for
    causal discovery.

    The graph and the weights are shared by the examples of a task: the
    node ``i`` causes the node ``j``, possibly itself, ``l + 1`` steps
    later with the probability ``edge_prob``. See ``lagged_values`` for
    the mechanisms.

    The batch has the keys ``'adjacency'``, the boolean matrices of shape
    ``(num_examples, max_lag, num_nodes, num_nodes)`` whose entry ``(l, i, j)`` is the
    edge from ``i`` to ``j`` of lag ``l + 1``, ``'value'``, of shape
    ``(num_examples, length, num_nodes)``, and ``'intervened'``, of shape
    ``(num_examples, num_nodes)``. An intervened node keeps the value of
    ``setting`` at all the steps. To choose the intervened nodes and
    their values, use ``do(intervened=..., setting=...)``.

    Difficulty: ``num_nodes``, ``max_lag`` and ``noise_std``.

    Args:
        num_nodes: The number of time series, at least 1.
        max_lag: The largest lag of an edge, at least 1.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        noise_std: The standard deviation of the noise, non-negative.
        intervention_prob: The probability of an intervention on a node
            in an example, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import temporal_causal_graph
    >>> batch = temporal_causal_graph(num_nodes=4).sample(2, sizes={"time": 10}, rng=1)
    >>> batch["adjacency"].shape, batch["value"].shape
    (torch.Size([2, 2, 4, 4]), torch.Size([2, 10, 4]))

    ```
    """
    for name, value in (("num_nodes", num_nodes), ("max_lag", max_lag)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    for name, value in (("edge_prob", edge_prob), ("intervention_prob", intervention_prob)):
        validate_number(value, name=name)
        validate_range(value, 0.0, 1.0, name=name)
    noise_std = validate_noise_std(noise_std)
    shape = (int(max_lag), int(num_nodes), int(num_nodes))
    nodes = (int(num_nodes),)
    variables = {
        "edges": shared(Bernoulli(float(edge_prob), shape=shape)),
        "strength": shared(Normal(shape=shape)),
        "weights": _lag_weights("edges", "strength"),
        "adjacency": _example_graph("edges", "intervened"),
        "noise": Normal(shape=nodes, axes="time") * noise_std,
        "intervened": Cast("bool")(Bernoulli(float(intervention_prob), shape=nodes)),
        "setting": Normal(shape=nodes),
        ct.VALUE: lagged_values("noise", "weights", "intervened", "setting"),
    }
    return Model(
        variables,
        outputs=["adjacency", ct.VALUE, "intervened"],
        roles={"adjacency": "target", "value": "input", "intervened": "input"},
    )
