r"""Contain the causal queries on random structural causal models."""

from __future__ import annotations

__all__ = ["causal_queries", "solve_mechanisms"]

import torch
from coola.validation import validate_ge, validate_int, validate_number, validate_range

from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Bernoulli, Integer, Normal, Uniform
from startorch.ops import Cast, Fmod
from startorch.utils.validation import validate_noise_std


def _infer_values(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``solve_mechanisms``.

    Returns:
        The description of the values of the nodes.
    """
    return Var("float", variables[0].shape)


@op(infer=_infer_values)
def solve_mechanisms(
    noise: torch.Tensor, weights: torch.Tensor, node: torch.Tensor, setting: torch.Tensor
) -> torch.Tensor:
    r"""Compute the values of a linear structural causal model, with at
    most one intervention in each example.

    The value of the node ``j`` is
    ``sum_i weights[i, j] * x_i + noise[j]``, or ``setting`` for the
    intervened node. The graph of the weights must be acyclic.

    Args:
        noise: The noise, of shape ``(num_examples, num_nodes)``.
        weights: The weights, of shape
            ``(num_examples, num_nodes, num_nodes)``, whose entry
            ``(i, j)`` is the one of the edge from ``i`` to ``j``.
        node: The intervened node of each example, or -1 for none, of
            shape ``(num_examples,)``.
        setting: The value of the intervention of each example, of shape
            ``(num_examples,)``.

    Returns:
        The values, of the shape of ``noise``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.causal.queries import solve_mechanisms
    >>> weights = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]])
    >>> noise = torch.tensor([[1.0, 1.0]])
    >>> solve_mechanisms.apply(noise, weights, torch.tensor([-1]), torch.tensor([0.0]))
    tensor([[1., 3.]])
    >>> solve_mechanisms.apply(noise, weights, torch.tensor([0]), torch.tensor([5.0]))
    tensor([[ 5., 11.]])

    ```
    """
    nodes = torch.arange(noise.shape[-1], device=noise.device)
    intervened = nodes == node.unsqueeze(-1)
    # an intervention removes the edges into the node and sets its value
    incoming = weights.mT.masked_fill(intervened.unsqueeze(-1), 0.0)
    values = torch.where(intervened, setting.unsqueeze(-1), noise)
    identity = torch.eye(noise.shape[-1], dtype=noise.dtype, device=noise.device)
    return torch.linalg.solve(identity - incoming, values.unsqueeze(-1)).squeeze(-1)


def _infer_graph(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``_random_graph``.

    Returns:
        The description of the weights.
    """
    return Var("float", variables[0].shape)


@op(infer=_infer_graph)
def _random_graph(
    edges: torch.Tensor, strength: torch.Tensor, order: torch.Tensor, examples: torch.Tensor
) -> torch.Tensor:
    r"""Give the weights of a random directed acyclic graph.

    Args:
        edges: 1 for a candidate edge and 0 otherwise, of shape
            ``(num_examples, num_nodes, num_nodes)``.
        strength: Standard Normal values, of the shape of ``edges``.
        order: A score of each node, of shape
            ``(num_examples, num_nodes)``. An edge goes from a lower to a
            higher score.
        examples: A value of each example, so that the shared graph is
            given to each of them.

    Returns:
        The weights, whose absolute value is at least 0.5 on the edges.
    """
    del examples  # only gives the examples
    forward = order.unsqueeze(-1) < order.unsqueeze(-2)
    return edges * forward * (strength + 0.5 * torch.where(strength < 0, -1.0, 1.0))


def _infer_entry(*_: Var, **__: object) -> Var:
    r"""Describe the output of ``_entry``.

    Returns:
        The description of a floating scalar.
    """
    return Var("float", ())


@op(infer=_infer_entry)
def _entry(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    r"""Read the value of a node in each example.

    Args:
        values: The values, of shape ``(num_examples, num_nodes)``.
        index: The node of each example, of shape ``(num_examples,)``.

    Returns:
        The values, of shape ``(num_examples,)``.
    """
    return values.gather(-1, index.unsqueeze(-1)).squeeze(-1)


@recipe(difficulty=("num_nodes", "edge_prob", "noise_std"), budget_ms=5.0)
def causal_queries(*, num_nodes: int = 5, edge_prob: float = 0.4, noise_std: float = 0.5) -> Model:
    r"""Implement causal queries on a random linear structural causal
    model.

    The graph and the weights are shared by the examples of a task. Each
    example has an observation of all the nodes, and a query: a
    treatment node, the value that an intervention sets and another node,
    the outcome.

    The batch has the keys ``'adjacency'``, the boolean matrices of shape
    ``(num_examples, num_nodes, num_nodes)`` whose entry ``(i, j)`` is
    the edge from ``i`` to ``j``, ``'observation'``, of shape
    ``(num_examples, num_nodes)``, and, of shape ``(num_examples,)``,
    ``'treatment'``, ``'setting'``, ``'outcome'`` and the answers:

    - ``'interventional'``: a sample of the outcome under the
      intervention, with a new noise.
    - ``'interventional_mean'``: the mean of the outcome under the
      intervention.
    - ``'counterfactual'``: the outcome that the observed example would
      have had under the intervention.

    Difficulty: ``num_nodes``, ``edge_prob`` and ``noise_std``.

    Args:
        num_nodes: The number of nodes, at least 2.
        edge_prob: The probability of an edge, in ``[0, 1]``.
        noise_std: The standard deviation of the noise of a node,
            non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import causal_queries
    >>> batch = causal_queries(num_nodes=4).sample(3, rng=1)
    >>> batch["observation"].shape, batch["counterfactual"].shape
    (torch.Size([3, 4]), torch.Size([3]))

    ```
    """
    validate_int(num_nodes, name="num_nodes")
    validate_ge(num_nodes, 2, name="num_nodes")
    validate_number(edge_prob, name="edge_prob")
    validate_range(edge_prob, 0.0, 1.0, name="edge_prob")
    noise_std = validate_noise_std(noise_std)
    num_nodes = int(num_nodes)
    matrix = (num_nodes, num_nodes)
    nodes = (num_nodes,)
    variables = {
        "edges": shared(Bernoulli(float(edge_prob), shape=matrix)),
        "strength": shared(Normal(shape=matrix)),
        "order": shared(Uniform(shape=nodes)),
        "noise": Normal(shape=nodes) * noise_std,
        "weights": _random_graph("edges", "strength", "order", "noise"),
        "adjacency": Cast("bool")("weights"),
        "new_noise": Normal(shape=nodes) * noise_std,
        "none": Integer(-1, 0),
        "observation": solve_mechanisms("noise", "weights", "none", Ref("none") * 0.0),
        "treatment": Integer(0, num_nodes),
        # a node that is not the treatment
        "shift": Integer(1, num_nodes),
        "outcome": Fmod()(Ref("treatment") + Ref("shift"), num_nodes),
        "setting": Normal() * 2.0,
        "counterfactual": _entry(
            solve_mechanisms("noise", "weights", "treatment", "setting"), "outcome"
        ),
        "interventional": _entry(
            solve_mechanisms("new_noise", "weights", "treatment", "setting"), "outcome"
        ),
        "interventional_mean": _entry(
            solve_mechanisms(Ref("noise") * 0.0, "weights", "treatment", "setting"), "outcome"
        ),
    }
    return Model(
        variables,
        outputs=[
            "adjacency",
            "observation",
            "treatment",
            "setting",
            "outcome",
            "interventional",
            "interventional_mean",
            "counterfactual",
        ],
        roles={
            "adjacency": "latent",
            "observation": "input",
            "treatment": "input",
            "setting": "input",
            "outcome": "input",
            "interventional": "latent",
            "interventional_mean": "latent",
            "counterfactual": "target",
        },
    )
