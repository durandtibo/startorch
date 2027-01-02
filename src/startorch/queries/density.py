r"""Contain the log density of examples, and the draws of one variable."""

from __future__ import annotations

__all__ = ["log_joint", "log_prob", "resample"]

import math
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance

from startorch.core.expr import check_value, make_context
from startorch.core.law import Law
from startorch.core.plan import compute_node
from startorch.queries.evaluate import compute_deterministic, needs_draw
from startorch.queries.inputs import node_log_density
from startorch.queries.values import (
    is_shared_only,
    join_tasks,
    read_values,
    split_tasks,
    split_values,
)
from startorch.utils.mask import apply_masks

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from startorch.core.expr import Context
    from startorch.core.model import Model, ModelGraph
    from startorch.core.stream import Stream


def log_prob(
    model: Model,
    values: Mapping[str, torch.Tensor],
    *,
    names: Sequence[str] | None = None,
) -> torch.Tensor:
    r"""Compute the log density of examples, see ``Model.log_prob``.

    Args:
        model: The model.
        values: The values of the variables.
        names: If given, only the densities of these variables are
            summed.

    Returns:
        The log density of each example.

    Raises:
        TypeError: see ``Model.log_prob``.
        ValueError: see ``Model.log_prob``.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import log_prob
    >>> log_prob(Model({"x": Normal()}), {"x": torch.zeros(1)})
    tensor([-0.9189])

    ```
    """
    graph = model.graph
    if names is not None:
        validate_isinstance(names, (list, tuple), name="names")
        graph.check_names(dict.fromkeys(names))
        # in a model whose variables are all shared, there is one example per task
        if not is_shared_only(graph):
            _check_not_shared(graph, names)
    values, num_tasks = join_tasks(graph, values)
    given, context = read_values(graph, values)
    if names is None:
        return split_tasks(log_joint(graph, given, context), num_tasks)
    given = split_values(graph, given)
    missing = [name for name in names if name not in given]
    if missing:
        msg = f"The value of {missing[0]!r} is missing"
        raise ValueError(msg)
    density = log_joint(graph, given, context, names=frozenset(names))
    return split_tasks(density, num_tasks)


def log_joint(
    graph: ModelGraph,
    given: Mapping[str, torch.Tensor],
    context: Context,
    *,
    needed: frozenset[int] | None = None,
    verify: bool = False,
    names: frozenset[str] | None = None,
) -> torch.Tensor:
    r"""Compute the log density of checked values.

    Args:
        graph: The graph of the model.
        given: The values of variables, by name.
        context: The context of the call.
        needed: The indices of the nodes that cannot be ignored if their
            variable has no value. ``None`` means all of them.
        verify: If ``True``, an example whose value of a deterministic
            variable is not the computed one has a density of 0.
        names: The variables whose densities are summed. ``None`` means
            all of them.

    Returns:
        The log density of each example.

    Raises:
        TypeError: if a value has not the kind of its variable.
        ValueError: if a needed value is missing or a parameter is not
            valid.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries.density import log_joint
    >>> from startorch.queries.values import read_values
    >>> graph = Model({"x": Normal()}).graph
    >>> log_joint(graph, *read_values(graph, {"x": torch.zeros(1)}))
    tensor([-0.9189])

    ```
    """
    given = split_values(graph, given)
    total = torch.zeros(context.num_examples, device=context.device)
    # without a variable of examples, the densities are the ones of the shared values
    skip_shared = not is_shared_only(graph)
    known: dict[int, torch.Tensor] = {}
    for name in graph.order:
        index = graph.current[name]
        node, var = graph.plan.nodes[index], graph.schema[name]
        # a variable that only reads another one has no node of its own
        own = graph.defined[name]
        if name not in given:
            if needed is not None and index not in needed:
                continue
            compute_deterministic(graph, name, index, known, context)
            continue
        value = given[name]
        check_value(value, var, context, node.expr)
        deterministic = not needs_draw(graph, index, known)
        if not own or deterministic or not node.expr.has_density:
            # raises if the variable is random, so it has no density
            computed = compute_deterministic(graph, name, index, dict(known), context)
            if verify:
                total = total.masked_fill(_differs(computed, value, var.axes, context), -torch.inf)
            known[index] = value if own else known.get(index, value)
            continue
        known[index] = value
        # a shared value is not one of the examples: the densities are given it
        if (var.shared and skip_shared) or (names is not None and name not in names):
            continue
        density = node_log_density(graph, name, index, value=value, known=known, context=context)
        total = total + density.reshape(len(total), math.prod(density.shape[1:])).sum(dim=1)
    return total


def resample(
    model: Model,
    name: str,
    values: Mapping[str, torch.Tensor],
    *,
    num_samples: int,
    rng: torch.Generator | Stream | int | None = None,
) -> torch.Tensor:
    r"""Draw new values of one variable from its law, see
    ``Model.resample``.

    Args:
        model: The model.
        name: The name of the variable.
        values: The values of variables.
        num_samples: The number of draws of each example.
        rng: The source of randomness.

    Returns:
        The draws.

    Raises:
        TypeError: see ``Model.resample``.
        ValueError: see ``Model.resample``.
        NotImplementedError: if the variable is not a law.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries import resample
    >>> resample(Model({"x": Normal()}), "x", {"x": torch.zeros(2)}, num_samples=3, rng=1).shape
    torch.Size([3, 2])

    ```
    """
    graph = model.graph
    validate_isinstance(name, str, name="name")
    graph.check_names({name: None})
    _check_not_shared(graph, [name])
    validate_int(num_samples, name="num_samples")
    validate_ge(num_samples, 1, name="num_samples")
    node = graph.plan.nodes[graph.current[name]]
    if not graph.defined[name] or not isinstance(node.expr, Law):
        msg = f"{name!r} cannot be drawn alone: it is not a law"
        raise NotImplementedError(msg)
    values, num_tasks = join_tasks(graph, values)
    given, context = read_values(graph, values)
    given = split_values(graph, given)
    known = {
        graph.current[key]: value
        for key, value in given.items()
        if graph.defined[key] and key != name
    }
    inputs = {
        key: compute_deterministic(graph, name, i, known, context) for key, i in node.inputs.items()
    }
    variables = {key: graph.plan.nodes[i].var for key, i in node.inputs.items()}
    stream = make_context(1, rng=rng, device=context.device).stream
    context = replace(context, stream=stream)
    draws = torch.stack(
        [
            compute_node(node, inputs, variables, context=context, stream=stream.child(str(i)))
            for i in range(num_samples)
        ]
    )
    return split_tasks(draws, num_tasks, dim=1)


def _check_not_shared(graph: ModelGraph, names: Iterable[str]) -> None:
    r"""Check that variables are not shared: a query gives values of
    each example.

    Args:
        graph: The graph of the model.
        names: The names of variables.

    Raises:
        ValueError: if a variable is shared.
    """
    for name in names:
        if name in graph.schema and graph.schema[name].shared:
            msg = f"{name!r} is shared by the examples: a query gives values of each example"
            raise ValueError(msg)


def _differs(
    computed: torch.Tensor, value: torch.Tensor, axes: tuple[str, ...], context: Context
) -> torch.Tensor:
    r"""Indicate the examples whose value is not the computed one.

    Args:
        computed: The computed values.
        value: The given values, of the same shape.
        axes: The axes of the values.
        context: The context, with the padding masks.

    Returns:
        A boolean tensor of shape ``(num_examples,)``. The padded steps
            are ignored.
    """
    if value.is_floating_point():
        different = ~torch.isclose(computed, value, rtol=1e-5, atol=1e-5, equal_nan=True)
    else:
        different = computed != value
    count = apply_masks(different.long(), axes, context.masks)
    return count.reshape(len(count), math.prod(count.shape[1:])).sum(dim=1) > 0
