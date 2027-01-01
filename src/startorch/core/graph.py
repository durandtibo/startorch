r"""Contain the functions on the graph that expressions and their
variables form."""

from __future__ import annotations

__all__ = ["find_reads", "find_references", "sort_variables"]

import heapq
from typing import TYPE_CHECKING

from startorch.core.expr import Ref

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr


def find_references(expr: Expr) -> list[Ref]:
    r"""Find the references of a tree of expressions.

    Args:
        expr: The root of the tree.

    Returns:
        The references, instances of the child classes of ``Ref``
            included, from left to right. A name can be repeated.

    Example usage:

    ```pycon

    >>> from startorch.core import Ref
    >>> from startorch.core.graph import find_references
    >>> find_references(Ref("x") + Ref("y"))
    [Ref(name='x'), Ref(name='y')]

    ```
    """
    if isinstance(expr, Ref):
        return [expr]
    return [ref for child in expr.inputs.values() for ref in find_references(child)]


def find_reads(expr: Expr, aliases: Mapping[int, str], *, name: str) -> list[str]:
    r"""Find the variables that the expression of a variable reads: by a
    ``Ref``, or by using the expression object of another variable.

    Args:
        expr: The expression of the variable.
        aliases: The name of the variable of each expression object, by
            ``id``.
        name: The name of the variable.

    Returns:
        The names, which can be repeated.

    Example usage:

    ```pycon

    >>> from startorch.core.graph import find_reads
    >>> from startorch.laws import Uniform
    >>> u = Uniform()
    >>> find_reads(u - u, {id(u): "x"}, name="y")
    ['x', 'x']

    ```
    """
    owner = aliases.get(id(expr))
    if owner is not None and owner != name:
        return [owner]
    if isinstance(expr, Ref):
        return [expr.name] if type(expr) is Ref else []
    return [
        read for child in expr.inputs.values() for read in find_reads(child, aliases, name=name)
    ]


def sort_variables(references: Mapping[str, Sequence[str]]) -> list[str]:
    r"""Sort the variables so that a variable comes after the ones that
    it reads.

    Among the variables that can be sampled, the one that comes first in
    ``references`` comes first.

    Args:
        references: For each variable, the variables that it reads. Each
            of them has to be a variable.

    Returns:
        The sorted names.

    Raises:
        ValueError: if the variables have a cycle.

    Example usage:

    ```pycon

    >>> from startorch.core.graph import sort_variables
    >>> sort_variables({"y": ["x"], "x": []})
    ['x', 'y']

    ```
    """
    names = list(references)
    positions = {name: i for i, name in enumerate(names)}
    waiting = {name: set(read) for name, read in references.items()}
    readers: dict[str, list[str]] = {name: [] for name in names}
    for name, read in waiting.items():
        for reference in read:
            readers[reference].append(name)
    ready = [positions[name] for name, read in waiting.items() if not read]
    heapq.heapify(ready)
    order = []
    while ready:
        name = names[heapq.heappop(ready)]
        order.append(name)
        for reader in readers[name]:
            waiting[reader].discard(name)
            if not waiting[reader]:
                heapq.heappush(ready, positions[reader])
    if len(order) != len(references):
        cycle = sorted(set(references) - set(order))
        msg = f"The variables have a cycle. The ones that cannot be sorted are {cycle}"
        raise ValueError(msg)
    return order
