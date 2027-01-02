r"""Contain the exact inference of the states of a discrete Markov chain
by the forward-backward algorithm."""

from __future__ import annotations

__all__ = [
    "chain_probabilities",
    "filter_states",
    "find_descendants",
    "find_known",
    "step_densities",
]

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from startorch.core.expr import check_value
from startorch.queries.evaluate import compute_deterministic, needs_draw
from startorch.queries.inputs import NodeInputs, node_log_density
from startorch.queries.values import join_tasks, read_values, split_tasks, split_values
from startorch.utils.mask import apply_masks

if TYPE_CHECKING:
    from startorch.core.expr import Context
    from startorch.core.model import Model, ModelGraph


def filter_states(model: Model, target: str, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
    r"""Compute the probabilities of the state of each step given the
    values up to this step, see ``Model.filter``.

    Args:
        model: The model.
        target: The name of the states.
        values: The values of the observed variables.

    Returns:
        The probabilities, of shape
            ``(num_examples, length, num_states)``.

    Raises:
        TypeError: see ``Model.filter``.
        ValueError: see ``Model.filter``.
        NotImplementedError: see ``Model.filter``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.processes import Markov
    >>> from startorch.queries import filter_states
    >>> model = Model({"s": Markov([[0.5, 0.5], [0.5, 0.5]]), "x": "s"})
    >>> filter_states(model, "s", {"x": torch.tensor([[1, 0]])})
    tensor([[[0., 1.],
             [1., 0.]]])

    ```
    """
    return chain_probabilities(model, target, values, smooth=False)


def chain_probabilities(
    model: Model, target: str, values: Mapping[str, torch.Tensor], *, smooth: bool
) -> torch.Tensor:
    r"""Compute the probabilities of the state of each step of a chain.

    The observed variables that depend on the states are the emissions:
    the density of each step has to depend only on the state of this
    step. This is checked on two sequences of states.

    Args:
        model: The model.
        target: The name of the states.
        values: The values of the observed variables.
        smooth: If ``True``, the probabilities are given all the values,
            otherwise only the ones up to the step.

    Returns:
        The probabilities, of shape
            ``(num_examples, length, num_states)``. The padded steps
            have probabilities of 0.

    Raises:
        TypeError: if ``values`` is not a mapping or a value has not the
            kind of its variable.
        ValueError: if the target is unknown, a value is missing or the
            values are impossible.
        NotImplementedError: if the target is not a chain, or an
            observed variable does not only depend on the state of its
            step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.processes import Markov
    >>> from startorch.queries.chain import chain_probabilities
    >>> model = Model({"s": Markov([[1.0, 0.0], [0.0, 1.0]]), "x": "s"})
    >>> chain_probabilities(model, "s", {"x": torch.tensor([[1, 1]])}, smooth=True)
    tensor([[[0., 1.],
             [0., 1.]]])

    ```
    """
    graph = model.graph
    graph.check_names([target])
    var = graph.schema[target]
    index = graph.current[target]
    expr = graph.plan.nodes[index].expr
    if not graph.defined[target] or not expr.is_chain:
        msg = f"{target!r} is not the state of a Markov chain"
        raise NotImplementedError(msg)
    if var.shape:
        msg = f"The states of {target!r} have to be scalars (received the shape {var.shape})"
        raise NotImplementedError(msg)
    validate_isinstance(values, Mapping, name="values")
    observed = {name: value for name, value in values.items() if name != target}
    observed, num_tasks = join_tasks(graph, observed)
    given, context = read_values(graph, observed)
    given = split_values(graph, given)
    num_examples, length = context.num_examples, context.sizes["time"]
    known = find_known(graph, given, context)
    init, transition = expr.chain_parameters(NodeInputs(graph, target, index, known, context))
    num_states = init.shape[1]
    emissions = _find_emissions(graph, target, given, known, context, num_states=num_states)
    forward = _forward(init.log(), transition.log(), emissions)
    if length and (forward == -torch.inf).all(dim=2).any():
        msg = f"The values are impossible for every sequence of {target!r}"
        raise ValueError(msg)
    if smooth:
        forward = forward + _backward(transition.log(), emissions)
    probabilities = torch.softmax(forward, dim=2).reshape(num_examples, length, num_states)
    return split_tasks(apply_masks(probabilities, ("time",), context.masks), num_tasks)


def find_known(
    graph: ModelGraph, given: Mapping[str, torch.Tensor], context: Context
) -> dict[int, torch.Tensor]:
    r"""Check the given values and make them known by node.

    Args:
        graph: The graph of the model.
        given: The values of variables, by name.
        context: The context of the call.

    Returns:
        The values, by index of their node.

    Raises:
        TypeError: if a value has not the kind of its variable.
        ValueError: if a value does not fit in its variable.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.laws import Normal
    >>> from startorch.queries.chain import find_known
    >>> graph = Model({"x": Normal()}).graph
    >>> context = make_context(1, rng=0, device="cpu")
    >>> find_known(graph, {"x": torch.zeros(1)}, context)
    {2: tensor([0.])}

    ```
    """
    known = {}
    for name, value in given.items():
        index = graph.current[name]
        check_value(value, graph.schema[name], context, graph.plan.nodes[index].expr)
        if graph.defined[name]:
            known[index] = value
    return known


def find_descendants(graph: ModelGraph, index: int) -> frozenset[int]:
    r"""Find the nodes that read a node, directly or not.

    Args:
        graph: The graph of the model.
        index: The index of the node.

    Returns:
        The indices of the node and of the ones that read it.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries.chain import find_descendants
    >>> graph = Model({"x": Normal(), "y": Normal(mean="x")}).graph
    >>> graph.current["y"] in find_descendants(graph, graph.current["x"])
    True

    ```
    """
    found = {index}
    # the nodes of a plan are after the ones that they read
    for i, node in enumerate(graph.plan.nodes):
        if found.intersection(node.inputs.values()):
            found.add(i)
    return frozenset(found)


def _find_emissions(
    graph: ModelGraph,
    target: str,
    given: Mapping[str, torch.Tensor],
    known: Mapping[int, torch.Tensor],
    context: Context,
    *,
    num_states: int,
) -> torch.Tensor:
    r"""Compute the log density of the observed values of each step for
    each state.

    Args:
        graph: The graph of the model.
        target: The name of the states.
        given: The values of variables, by name.
        known: The values of nodes, by index.
        context: The context of the call.
        num_states: The number of states.

    Returns:
        The log densities, of shape
            ``(num_examples, length, num_states)``.

    Raises:
        NotImplementedError: if an observed variable does not only
            depend on the state of its step.
    """
    shape = (context.num_examples, context.sizes["time"])
    index = graph.current[target]
    after = find_descendants(graph, index)

    def densities(states: torch.Tensor) -> torch.Tensor:
        return step_densities(
            graph, target, states, given=given, known=known, context=context, after=after
        )

    emissions = torch.stack(
        [
            densities(torch.full(shape, k, dtype=torch.long, device=context.device))
            for k in range(num_states)
        ],
        dim=2,
    )
    steps = torch.arange(shape[1], device=context.device)
    for path in (steps % num_states, (num_states - 1 - steps) % num_states):
        states = path.expand(shape)
        expected = emissions.gather(2, states.unsqueeze(2)).squeeze(2)
        found = densities(states)
        if not torch.allclose(found, expected, rtol=1e-4, atol=1e-4):
            msg = (
                f"{target!r} cannot be inferred exactly: an observed value does not only "
                "depend on the state of its step"
            )
            raise NotImplementedError(msg)
    return emissions


def step_densities(
    graph: ModelGraph,
    target: str,
    states: torch.Tensor,
    *,
    given: Mapping[str, torch.Tensor],
    known: Mapping[int, torch.Tensor],
    context: Context,
    after: frozenset[int],
) -> torch.Tensor:
    r"""Compute the log density of the observed values that depend on the
    states, for each step.

    Args:
        graph: The graph of the model.
        target: The name of the states.
        states: The states, of shape ``(num_examples, length, *event)``.
        given: The values of variables, by name.
        known: The values of nodes, by index.
        context: The context of the call.
        after: The indices of the nodes that depend on the states.

    Returns:
        The log densities, of shape ``(num_examples, length)``.

    Raises:
        NotImplementedError: if a density is not one of each step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.laws import Normal
    >>> from startorch.queries.chain import find_descendants, step_densities
    >>> graph = Model({"s": Normal(axes="time"), "x": Normal(mean="s")}).graph
    >>> context = make_context(1, sizes={"time": 2}, rng=0, device="cpu")
    >>> step_densities(
    ...     graph,
    ...     "s",
    ...     torch.zeros(1, 2),
    ...     given={"x": torch.zeros(1, 2)},
    ...     known={},
    ...     context=context,
    ...     after=find_descendants(graph, graph.current["s"]),
    ... )
    tensor([[-0.9189, -0.9189]])

    ```
    """
    steps = states.shape[:2]
    total = torch.zeros(steps, device=context.device)
    values = dict(known)
    values[graph.current[target]] = states
    for name in graph.order:
        index = graph.current[name]
        if name == target or index not in after:
            continue
        var = graph.schema[name]
        if name not in given:
            continue
        value = given[name]
        expr = graph.plan.nodes[index].expr
        deterministic = not needs_draw(
            graph, index, {i: v for i, v in values.items() if i != index}
        )
        if var.axes[:1] != ("time",):
            msg = f"{target!r} cannot be inferred exactly: {name!r} has no time axis"
            raise NotImplementedError(msg)
        # another name of the states is observed through them
        alias = index == graph.current[target]
        if alias or not graph.defined[name] or deterministic or not expr.has_density:
            # a value that is not the computed one is impossible
            computed = (
                states
                if alias
                else compute_deterministic(
                    graph, name, index, {i: v for i, v in values.items() if i != index}, context
                )
            )
            if computed.is_floating_point():
                same = torch.isclose(computed, value, rtol=1e-5, atol=1e-5, equal_nan=True)
            else:
                same = computed == value
            same = same.reshape(*steps, math.prod(same.shape[2:])).all(dim=2)
            same = same | ~context.masks.get("time", torch.ones_like(same))
            total = total.masked_fill(~same, -torch.inf)
            continue
        density = node_log_density(graph, name, index, value=value, known=values, context=context)
        if density.shape[:2] != steps:
            msg = f"{target!r} cannot be inferred exactly: {name!r} has no density for each step"
            raise NotImplementedError(msg)
        total = total + density.reshape(*steps, math.prod(density.shape[2:])).sum(dim=2)
    return total


def _forward(
    log_init: torch.Tensor, log_transition: torch.Tensor, emissions: torch.Tensor
) -> torch.Tensor:
    r"""Compute the forward messages of a chain.

    Args:
        log_init: The log probabilities of the first state, of shape
            ``(num_examples, num_states)``.
        log_transition: The log probabilities of the transitions, of
            shape ``(num_examples, num_states, num_states)``.
        emissions: The log densities of the values of each step for each
            state, of shape ``(num_examples, length, num_states)``.

    Returns:
        The log probabilities of the state and of the values up to each
            step, of the shape of ``emissions``.
    """
    messages = torch.empty_like(emissions)
    message = log_init
    for t in range(emissions.shape[1]):
        if t:
            message = torch.logsumexp(message.unsqueeze(2) + log_transition, dim=1)
        message = message + emissions[:, t]
        messages[:, t] = message
    return messages


def _backward(log_transition: torch.Tensor, emissions: torch.Tensor) -> torch.Tensor:
    r"""Compute the backward messages of a chain.

    Args:
        log_transition: The log probabilities of the transitions, of
            shape ``(num_examples, num_states, num_states)``.
        emissions: The log densities of the values of each step for each
            state, of shape ``(num_examples, length, num_states)``.

    Returns:
        The log densities of the values after each step given its state,
            of the shape of ``emissions``.
    """
    messages = torch.zeros_like(emissions)
    for t in range(emissions.shape[1] - 2, -1, -1):
        later = emissions[:, t + 1] + messages[:, t + 1]
        messages[:, t] = torch.logsumexp(log_transition + later.unsqueeze(1), dim=2)
    return messages
