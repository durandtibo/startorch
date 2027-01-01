r"""Contain the functions on the graph that expressions and their
variables form."""

from __future__ import annotations

__all__ = ["check_one_value", "find_reads", "find_references", "is_random", "sort_variables"]

import heapq
from typing import TYPE_CHECKING

from startorch.core.expr import Ref
from startorch.utils.recursion import run_recursion

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.utils.recursion import Call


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
    found: list[Ref] = []

    def visit(node: Expr) -> Call:
        r"""Add the references of a tree."""
        if isinstance(node, Ref):
            found.append(node)
            return
        for child in node.inputs.values():
            yield visit(child)

    run_recursion(visit(expr))
    return found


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
    found: list[str] = []

    def visit(node: Expr) -> Call:
        r"""Add the variables that a tree reads."""
        owner = aliases.get(id(node))
        if owner is not None and owner != name:
            found.append(owner)
        elif isinstance(node, Ref):
            if type(node) is Ref:
                found.append(node.name)
        else:
            for child in node.inputs.values():
                yield visit(child)

    run_recursion(visit(expr))
    return found


def is_random(expr: Expr) -> bool:
    r"""Indicate if the values of an expression are random.

    Args:
        expr: The expression.

    Returns:
        ``True`` if the expression or one of its inputs draws. A
            reference to a variable is not random by itself.

    Example usage:

    ```pycon

    >>> from startorch.core import Ref
    >>> from startorch.core.graph import is_random
    >>> from startorch.laws import Uniform
    >>> is_random(Uniform() + 1.0), is_random(Ref("x") + 1.0)
    (True, False)

    ```
    """
    found: dict[int, bool] = {}
    run_recursion(_mark_random(expr, found))
    return found[id(expr)]


def _mark_random(expr: Expr, found: dict[int, bool]) -> Call:
    r"""Find the random expressions of a tree.

    Args:
        expr: The root of the tree.
        found: For each expression already seen, by ``id``, ``True`` if
            it is random. The new ones are added.

    Returns:
        The recursive call, which gives ``True`` if the root is random.
    """
    if id(expr) not in found:
        random = expr.draws
        for child in expr.inputs.values():
            # every input is visited, so no ``any``
            random = (yield _mark_random(child, found)) or random
        found[id(expr)] = random
    return found[id(expr)]


def check_one_value(roots: Iterable[tuple[str, Expr]]) -> None:
    r"""Check that each random expression object can be one value.

    An object has one random stream in the plan of a model, and one in
    the plan of the step of each recurrence, so it cannot be used in two
    of these places: it would give two different values.

    Args:
        roots: The expressions, each one with the description of the
            place that computes it, such as ``'the model'``. The
            expressions of the same place have the same description.

    Raises:
        ValueError: if a random expression object is used in two places.

    Example usage:

    ```pycon

    >>> from startorch.core.graph import check_one_value
    >>> from startorch.laws import Uniform
    >>> u = Uniform()
    >>> check_one_value([("the model", u - u)])
    >>> check_one_value([("the model", u), ("the nested model 'a'", u)])
    Traceback (most recent call last):
    ...
    ValueError: The same random Uniform object is used in the model and in the nested ...

    ```
    """
    roots = list(roots)
    random: dict[int, bool] = {}
    places: dict[int, tuple[object, str]] = {}

    def visit(expr: Expr, place: tuple[object, str]) -> Call:
        r"""Record the place of the random expressions of a tree."""
        if not (yield _mark_random(expr, random)):
            return
        known = places.get(id(expr))
        if known is not None:
            if known[0] != place[0]:
                msg = (
                    f"The same random {type(expr).__qualname__} object is used in {known[1]} "
                    f"and in {place[1]}, so it cannot be one value. To use one value, make it "
                    "a variable of the model and read it by its name. For independent values, "
                    "create one object for each use"
                )
                raise ValueError(msg)
            return
        places[id(expr)] = place
        for child in expr.inputs.values():
            yield visit(child, place)
        inner = ((place[0], id(expr)), f"the step of a {type(expr).__qualname__}")
        for child in expr.step.values():
            yield visit(child, inner)

    for name, root in roots:
        run_recursion(visit(root, (name, name)))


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
