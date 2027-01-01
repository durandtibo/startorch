r"""Contain the conditioning of a model by likelihood weighting."""

from __future__ import annotations

__all__ = ["condition"]

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance, validate_not_empty

from startorch.core.density import Particles
from startorch.core.expr import check_value, make_context
from startorch.core.model import split_sizes
from startorch.core.plan import execute, task_contexts
from startorch.queries.evaluate import needs_draw
from startorch.queries.inputs import node_log_density
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from startorch.core.expr import Context
    from startorch.core.model import Model, ModelGraph
    from startorch.core.stream import Stream


def condition(
    model: Model,
    observed: Mapping[str, object],
    *,
    num_particles: int = 10000,
    sizes: Mapping[str, int] | None = None,
    rng: torch.Generator | Stream | int | None = None,
    device: torch.device | str | None = None,
) -> Particles:
    r"""Sample the variables given observed values, see
    ``Model.condition``.

    Args:
        model: The model.
        observed: The value of each observed variable.
        num_particles: The number of samples.
        sizes: The number of steps of each axis.
        rng: The source of randomness.
        device: The device of the values.

    Returns:
        The samples and their weights.

    Raises:
        TypeError: see ``Model.condition``.
        ValueError: see ``Model.condition``.
        NotImplementedError: if an observed variable has no density.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import condition
    >>> condition(Model({"x": Normal()}), {"x": 1.0}, num_particles=4, rng=1).weights
    tensor([0.2500, 0.2500, 0.2500, 0.2500])

    ```
    """
    graph = model.graph
    validate_isinstance(observed, Mapping, name="observed")
    validate_not_empty(observed, name="observed")
    graph.check_names(observed)
    validate_int(num_particles, name="num_particles")
    validate_ge(num_particles, 1, name="num_particles")
    context, given = _read_observed(
        graph,
        observed,
        num_particles=num_particles,
        sizes=sizes,
        rng=rng,
        device=device,
    )
    if any(var.shared for var in graph.schema.values()):
        # each particle is a task, so it has its own shared values
        tasks = torch.arange(num_particles, device=context.device)
        _, shared = task_contexts(context, None, context.stream)
        shared = replace(
            shared,
            num_examples=num_particles,
            indices=torch.zeros_like(tasks),
            tasks=tasks,
        )
        results = execute(graph.plan, context, shared, given=given)
    else:
        results = graph.plan.bind(context, context.stream)(given)
    values = {name: results[index].clone() for name, index in graph.current.items()}
    log_weights = torch.zeros(num_particles, device=context.device)
    for name in observed:
        index = graph.current[name]
        # the values of the other named variables are known
        known = {i: results[i] for i in graph.current.values()}
        if not needs_draw(graph, index, {i: v for i, v in known.items() if i != index}):
            msg = f"Cannot condition on {name!r}: it is deterministic"
            raise ValueError(msg)
        density = node_log_density(
            graph, name, index, value=results[index], known=known, context=context
        )
        log_weights = log_weights + density.reshape(
            num_particles, math.prod(density.shape[1:])
        ).sum(dim=1)
    if (log_weights == -torch.inf).all():
        msg = "The observed values are impossible for all the particles"
        raise ValueError(msg)
    weights = torch.softmax(log_weights, dim=0)
    return Particles(values, weights, (1 / weights.square().sum()).item())


def _read_observed(
    graph: ModelGraph,
    observed: Mapping[str, object],
    *,
    num_particles: int,
    sizes: Mapping[str, int] | None,
    rng: torch.Generator | Stream | int | None,
    device: torch.device | str | None,
) -> tuple[Context, dict[int, torch.Tensor]]:
    r"""Check the observed values of ``condition``, and repeat them
    for each particle.

    Args:
        graph: The graph of the model.
        observed: The value of each observed variable, by name.
        num_particles: The number of particles.
        sizes: The number of steps of the axes, see ``condition``.
        rng: The source of randomness.
        device: The device of the values.

    Returns:
        The context of the particles, and the observed values, by
            index of their node.

    Raises:
        TypeError: if a value has not the kind of its variable.
        ValueError: if a value does not fit in its variable or a size
            is not valid.
        NotImplementedError: if an observed variable has no density.
    """
    tensors = {name: to_data_tensor(value) for name, value in observed.items()}
    found = dict(sizes or {})
    for name, tensor in tensors.items():
        var = graph.schema[name]
        if tensor.ndim == len(var.axes) + len(var.shape):
            for axis, size in zip(var.axes, tensor.shape, strict=False):
                found.setdefault(axis, size)
    lengths, minima = split_sizes(found, graph.axes, tuple(graph.current))
    if minima:
        msg = f"`sizes` of `condition` cannot be ranges (received {sizes})"
        raise ValueError(msg)
    context = make_context(num_particles, sizes=lengths, rng=rng, device=device)
    given = {}
    for name, tensor in tensors.items():
        index, var = graph.current[name], graph.schema[name]
        expr = graph.plan.nodes[index].expr
        if not graph.defined[name] or not expr.has_density:
            msg = f"Cannot condition on {name!r}: it is not a law or a transformed law"
            raise NotImplementedError(msg)
        shape = (num_particles, *(context.sizes[axis] for axis in var.axes), *var.shape)
        try:
            repeated = tensor.to(context.device).expand(shape).clone()
        except RuntimeError as exc:
            msg = f"The value of {name!r} does not fit in the shape {shape[1:]}"
            raise ValueError(msg) from exc
        check_value(repeated, var, context, expr)
        given[index] = repeated
    return context, given
