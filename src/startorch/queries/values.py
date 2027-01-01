r"""Contain the functions that read the values given to a query."""

from __future__ import annotations

__all__ = ["read_values", "split_values"]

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
