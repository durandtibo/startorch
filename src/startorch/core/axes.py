r"""Contain the functions of the named axes of values.

A value has the shape ``(num_examples, *axes, *event)``. An axis has a
name, and two axes of the same name have the same size, such as the two
dimensions of an adjacency matrix.
"""

from __future__ import annotations

__all__ = [
    "align_axes",
    "flatten_axes",
    "merge_indices",
    "normalize_axes",
    "restore_axes",
    "union_axes",
]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# the bit of the index of an example where the step of each extra axis starts
_SHIFTS = (40, 52)
# the largest number of steps of each extra axis, with one and with two of them
_LIMITS = ((2**23,), (2**12, 2**11))


def normalize_axes(axes: str | Sequence[str], *, name: str = "axes") -> tuple[str, ...]:
    r"""Check the names of axes.

    Args:
        axes: The name of one axis, or a tuple or a list of names.
        name: The name of the argument, for the error messages.

    Returns:
        The names, as a tuple.

    Raises:
        TypeError: if ``axes`` is not a string, a tuple or a list, or a
            name is not a string.
        ValueError: if a name is not a valid identifier.

    Example usage:

    ```pycon

    >>> from startorch.core.axes import normalize_axes
    >>> normalize_axes("time")
    ('time',)

    ```
    """
    if isinstance(axes, str):
        axes = (axes,)
    validate_isinstance(axes, (tuple, list), name=name)
    for axis in axes:
        validate_isinstance(axis, str, name=name)
        if not axis.isidentifier():
            msg = f"The name of an axis has to be an identifier (received {axis!r})"
            raise ValueError(msg)
    return tuple(axes)


def union_axes(*groups: Sequence[str]) -> tuple[str, ...]:
    r"""Find the axes of a value computed from values with axes.

    Args:
        *groups: The axes of each value.

    Returns:
        The axes, in the order of their first appearance. An axis that a
            value has twice is twice in the result.

    Example usage:

    ```pycon

    >>> from startorch.core.axes import union_axes
    >>> union_axes(("node",), ("time", "node"), ("node", "node"))
    ('node', 'time', 'node')

    ```
    """
    output: list[str] = []
    for group in groups:
        for i, axis in enumerate(group):
            if list(group[: i + 1]).count(axis) > output.count(axis):
                output.append(axis)
    return tuple(output)


def align_axes(
    value: torch.Tensor,
    axes: Sequence[str],
    target: Sequence[str],
    sizes: Mapping[str, int],
) -> torch.Tensor:
    r"""Align a value on axes: its axes are reordered by name, and it is
    repeated along the axes that it does not have.

    Args:
        value: The value, of shape ``(num_examples, *axes, *event)``.
        axes: The names of its axes.
        target: The names of the axes of the result, which include
            ``axes``.
        sizes: The size of each axis that the value does not have.

    Returns:
        A view of shape ``(num_examples, *target, *event)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.axes import align_axes
    >>> value = torch.tensor([[1, 2]])
    >>> align_axes(value, ("node",), ("time", "node"), {"time": 3})
    tensor([[[1, 2],
             [1, 2],
             [1, 2]]])

    ```
    """
    source, output = _keys(axes), _keys(target)
    if source == output:
        return value
    present = [key for key in output if key in source]
    value = value.permute(
        0, *(1 + source.index(key) for key in present), *range(1 + len(source), value.ndim)
    )
    for i, key in enumerate(output):
        if key not in source:
            value = value.unsqueeze(1 + i)
            value = value.expand(*value.shape[: 1 + i], sizes[key[0]], *value.shape[2 + i :])
    return value


def merge_indices(indices: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
    r"""Find the indices of the examples of values whose extra axes are
    flattened into the examples.

    The index of an example and the step of each extra axis are the bits
    of one integer, so the noise of a step does not depend on the sizes:
    a longer axis extends the noise and does not change its start.

    Args:
        indices: The index of each example, lower than ``2**40``.
        sizes: The size of each extra axis, at most 2.

    Returns:
        The indices, of shape ``(prod(sizes) * len(indices),)``, the
            steps first, in row-major order.

    Raises:
        ValueError: if there are too many axes or an axis is too long.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.axes import merge_indices
    >>> merge_indices(torch.tensor([0, 1]), [2]) >> 40
    tensor([0, 0, 1, 1])

    ```
    """
    if not sizes:
        return indices
    if len(sizes) > len(_SHIFTS):
        msg = f"A value can have at most {len(_SHIFTS) + 1} axes (received {len(sizes) + 1})"
        raise ValueError(msg)
    limits = _LIMITS[len(sizes) - 1]
    if any(size > limit for size, limit in zip(sizes, limits, strict=True)):
        msg = f"The sizes of the extra axes {tuple(sizes)} cannot be greater than {limits}"
        raise ValueError(msg)
    for size, shift in zip(reversed(sizes), reversed(_SHIFTS[: len(sizes)]), strict=True):
        steps = torch.arange(size, device=indices.device) << shift
        indices = (steps.unsqueeze(1) + indices).reshape(-1)
    return indices


def flatten_axes(value: torch.Tensor, num: int) -> torch.Tensor:
    r"""Flatten axes into the examples.

    Args:
        value: The value, of shape ``(num_examples, *extra, *rest)``.
        num: The number of axes of ``extra``.

    Returns:
        The value of shape ``(prod(extra) * num_examples, *rest)``: the
            examples of the first steps first.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.axes import flatten_axes
    >>> flatten_axes(torch.tensor([[1, 2], [3, 4]]), 1)
    tensor([1, 3, 2, 4])

    ```
    """
    if num == 0:
        return value
    value = value.movedim(0, num)
    return value.reshape(math.prod(value.shape[: num + 1]), *value.shape[num + 1 :])


def restore_axes(value: torch.Tensor, sizes: Sequence[int], num_examples: int) -> torch.Tensor:
    r"""Undo ``flatten_axes``.

    Args:
        value: The value, of shape
            ``(prod(sizes) * num_examples, *rest)``.
        sizes: The size of each flattened axis.
        num_examples: The number of examples.

    Returns:
        The value of shape ``(num_examples, *sizes, *rest)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.axes import restore_axes
    >>> restore_axes(torch.tensor([1, 3, 2, 4]), [2], 2)
    tensor([[1, 2],
            [3, 4]])

    ```
    """
    if not sizes:
        return value
    value = value.reshape(*sizes, num_examples, *value.shape[1:])
    return value.movedim(len(sizes), 0)


def _keys(axes: Sequence[str]) -> list[tuple[str, int]]:
    r"""Distinguish the axes of the same name.

    Args:
        axes: The names of the axes.

    Returns:
        The name and the number of earlier axes of the same name, for
            each axis.
    """
    return [(axis, list(axes[:i]).count(axis)) for i, axis in enumerate(axes)]
