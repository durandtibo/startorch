r"""Contain the functions that read the values given to a query."""

from __future__ import annotations

__all__ = ["is_shared_only", "join_tasks", "read_values", "split_tasks", "split_values"]

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_not_empty

from startorch.core.expr import make_context
from startorch.core.model import mask_name
from startorch.core.op import Apply
from startorch.core.var import kind_of

if TYPE_CHECKING:
    from startorch.core.expr import Context
    from startorch.core.model import ModelGraph
    from startorch.core.var import Kind


def is_shared_only(graph: ModelGraph) -> bool:
    r"""Indicate if all the variables of a model are shared by the
    examples.

    Args:
        graph: The graph of the model.

    Returns:
        ``True`` if they are.

    Example usage:

    ```pycon

    >>> from startorch import Model, shared
    >>> from startorch.laws import Normal
    >>> from startorch.queries.values import is_shared_only
    >>> is_shared_only(Model({"w": shared(Normal())}).graph)
    True
    >>> is_shared_only(Model({"w": shared(Normal()), "y": Normal(mean="w")}).graph)
    False

    ```
    """
    return all(var.shared for var in graph.schema.values())


def join_tasks(
    graph: ModelGraph, values: Mapping[str, torch.Tensor]
) -> tuple[Mapping[str, torch.Tensor], int | None]:
    r"""Make the values of a batch of a model with shared variables look
    like examples: the shared values are repeated for each example, and
    the examples of all the tasks are put together.

    A model whose variables are all shared has one example per task, and
    its padding masks are ignored: they are the ones of examples that
    have no value.

    Args:
        graph: The graph of the model.
        values: The values and the padding masks, by name, as given by
            ``sample``.

    Returns:
        The values of examples, and the number of tasks, or ``None`` if
            the values have no dimension for the tasks, and ``values``
            is then returned as it is, if there is no shared value.
            Without a shared value, the values have a dimension for the
            tasks if all of them have one dimension more than their
            variable.

    Raises:
        ValueError: if the values do not have the same numbers of tasks
            and of examples, or there is no value of examples in a model
            that has variables of examples.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model, shared
    >>> from startorch.laws import Normal
    >>> from startorch.queries.values import join_tasks
    >>> graph = Model({"w": shared(Normal()), "y": Normal(mean="w")}).graph
    >>> values, num_tasks = join_tasks(graph, {"w": torch.zeros(2), "y": torch.zeros(2, 3)})
    >>> values["w"].shape, values["y"].shape, num_tasks
    (torch.Size([6]), torch.Size([6]), 2)

    ```
    """
    if not isinstance(values, Mapping):
        return values, None
    found = {
        name: value
        for name, value in values.items()
        if name in graph.schema and graph.schema[name].shared and isinstance(value, torch.Tensor)
    }
    if not found:
        return _join_unshared_tasks(graph, values)
    numbers = set()
    for name, value in found.items():
        var = graph.schema[name]
        extra = value.ndim - len(var.axes) - len(var.shape)
        if extra not in (0, 1):
            msg = f"The shared value of {name!r} has the shape {tuple(value.shape)} of another one"
            raise ValueError(msg)
        numbers.add(value.shape[0] if extra else None)
    others = {name: value for name, value in values.items() if name not in found}
    num_leading = 1 if None in numbers else 2
    leading = {
        value.shape[:num_leading] for value in others.values() if isinstance(value, torch.Tensor)
    }
    if is_shared_only(graph):
        masks = {mask_name(axis) for axis in graph.axes}
        others = {name: value for name, value in others.items() if name not in masks}
        # one example per task
        leading = {(1,) if None in numbers else (number, 1) for number in numbers}
    if len(numbers) != 1 or len(leading) != 1:
        msg = (
            "The values of a model with shared variables need the same numbers of tasks and "
            f"of examples (received the tasks {numbers} and the shapes {leading})"
        )
        raise ValueError(msg)
    num_tasks = next(iter(numbers))
    shape = next(iter(leading))
    if len(shape) != num_leading or (num_tasks is not None and shape[0] != num_tasks):
        msg = f"The values do not start with the numbers of tasks and examples (received {shape})"
        raise ValueError(msg)
    num_examples = shape[-1]
    output = {
        name: value.flatten(0, 1) if num_tasks is not None else value
        for name, value in others.items()
    }
    for name, value in found.items():
        tasks = value.unsqueeze(0) if num_tasks is None else value
        output[name] = tasks.repeat_interleave(num_examples, dim=0)
    return output, num_tasks


def _join_unshared_tasks(
    graph: ModelGraph, values: Mapping[str, torch.Tensor]
) -> tuple[Mapping[str, torch.Tensor], int | None]:
    r"""Put together the examples of all the tasks of values that have no
    shared value.

    Args:
        graph: The graph of the model.
        values: The values and the padding masks, by name.

    Returns:
        The values of examples, and the number of tasks, or ``values``
            and ``None`` if a value has no dimension for the tasks.

    Raises:
        ValueError: if the values do not have the same numbers of tasks
            and of examples.
    """
    # a value that is not a tensor or has an unknown name is rejected by the caller
    extra = {
        value.ndim - 1 - len(graph.schema[name].axes) - len(graph.schema[name].shape)
        for name, value in values.items()
        if name in graph.schema and isinstance(value, torch.Tensor)
    }
    if extra != {1}:
        return values, None
    leading = {
        value.shape[:2]
        for value in values.values()
        if isinstance(value, torch.Tensor) and value.ndim >= 2
    }
    if len(leading) != 1:
        msg = f"The values need the same numbers of tasks and of examples (received {leading})"
        raise ValueError(msg)
    output = {
        name: value.flatten(0, 1) if isinstance(value, torch.Tensor) and value.ndim >= 2 else value
        for name, value in values.items()
    }
    return output, next(iter(leading))[0]


def split_tasks(value: torch.Tensor, num_tasks: int | None, *, dim: int = 0) -> torch.Tensor:
    r"""Separate the tasks of the result of a query.

    Args:
        value: The result, whose dimension ``dim`` has the examples of
            all the tasks.
        num_tasks: The number of tasks, or ``None``, see
            ``join_tasks``.
        dim: The dimension of the examples.

    Returns:
        The result, with a dimension of tasks before the one of the
            examples if ``num_tasks`` is given.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.queries.values import split_tasks
    >>> split_tasks(torch.zeros(6), 2).shape
    torch.Size([2, 3])

    ```
    """
    if num_tasks is None:
        return value
    size = value.shape[dim] // max(num_tasks, 1)
    return value.reshape(*value.shape[:dim], num_tasks, size, *value.shape[dim + 1 :])


def read_values(
    graph: ModelGraph, values: Mapping[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], Context]:
    r"""Check the values of variables, as given to ``log_prob``.

    Args:
        graph: The graph of the model.
        values: The values and the padding masks, by name.

    Returns:
        The values without the masks, and the context to compute their
            densities.

    Raises:
        TypeError: if ``values`` is not a mapping, a value is not a
            tensor or a mask is not boolean.
        ValueError: if there is no value, a name is unknown, or a value
            or a mask has not the right shape.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries.values import read_values
    >>> values, context = read_values(Model({"x": Normal()}).graph, {"x": torch.zeros(3)})
    >>> context.num_examples
    3

    ```
    """
    validate_isinstance(values, Mapping, name="values")
    given = dict(values)
    # a model can have a variable of this name, which is then not a padding mask
    masks = {
        axis: given.pop(mask_name(axis))
        for axis in graph.axes
        if mask_name(axis) in given and mask_name(axis) not in graph.current
    }
    validate_not_empty(given, name="values")
    graph.check_names(given)
    sizes: dict[str, int] = {}
    for name, value in given.items():
        validate_isinstance(value, torch.Tensor, name=name)
        var = graph.schema[name]
        ndim = 1 + len(var.axes) + len(var.shape)
        if value.ndim != ndim:
            msg = (
                f"The value of {name!r} has to have {ndim} dimension(s) "
                f"(received the shape {tuple(value.shape)})"
            )
            raise ValueError(msg)
        for i, axis in enumerate(var.axes):
            sizes.setdefault(axis, value.shape[1 + i])
    missing = [axis for axis in graph.axes if axis not in sizes]
    if missing:
        msg = f"The value of a variable with the axis {missing[0]!r} is missing"
        raise ValueError(msg)
    first = next(iter(given.values()))
    context = make_context(first.shape[0], sizes=sizes, rng=0, device=first.device)
    for axis, mask in masks.items():
        _check_mask(mask, axis, context)
    return given, replace(context, masks=masks)


def split_values(graph: ModelGraph, given: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    r"""Add the values of the variables that are a part of a given value,
    such as the inputs of a concatenation.

    Args:
        graph: The graph of the model.
        given: The values of variables, by name.

    Returns:
        The given values and the ones found from them.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.ops import Concat
    >>> from startorch.queries.values import split_values
    >>> model = Model(
    ...     {"a": Normal(shape=(1,)), "b": Normal(shape=(1,)), "c": Concat()("a", "b")}
    ... )
    >>> list(split_values(model.graph, {"c": torch.zeros(1, 2)}))
    ['c', 'a', 'b']

    ```
    """
    values = dict(given)
    names = {index: name for name, index in graph.current.items() if graph.defined[name]}
    # backwards, so a value that was found can be split too
    for name in reversed(graph.order):
        node = graph.plan.nodes[graph.current[name]]
        if name not in values or not isinstance(node.expr, Apply):
            continue
        inputs = list(node.inputs.values())
        if not all(i in names for i in inputs):
            continue
        shapes = [graph.plan.nodes[i].var.shape for i in inputs]
        parts = node.expr.op.split(values[name], shapes)
        if parts is None:
            continue
        for i, part in zip(inputs, parts, strict=True):
            values.setdefault(names[i], _as_kind(part, graph.plan.nodes[i].var.kind))
    return values


def _as_kind(value: torch.Tensor, kind: Kind) -> torch.Tensor:
    r"""Convert a value to the data type of a kind, if it has another
    one.

    Args:
        value: The value.
        kind: The kind.

    Returns:
        The value, as ``float``, ``long`` or ``bool`` values.
    """
    if kind_of(value.dtype) == kind:
        return value
    dtypes = {"float": torch.get_default_dtype(), "int": torch.long, "bool": torch.bool}
    return value.to(dtypes[kind])


def _check_mask(mask: torch.Tensor, axis: str, context: Context) -> None:
    r"""Check the padding mask of an axis of a batch.

    Args:
        mask: The mask.
        axis: The name of the axis.
        context: The context of the call.

    Raises:
        TypeError: if the mask is not boolean.
        ValueError: if the mask has not the shape
            ``(num_examples, size)``.
    """
    name = mask_name(axis)
    if mask.dtype != torch.bool:
        msg = f"The {name!r} has to be boolean (received {mask.dtype})"
        raise TypeError(msg)
    shape = (context.num_examples, context.sizes[axis])
    if mask.shape != shape:
        msg = f"The {name!r} has to have the shape {shape} (received {tuple(mask.shape)})"
        raise ValueError(msg)
