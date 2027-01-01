r"""Contain the functions on the graph that expressions and their
variables form."""

from __future__ import annotations

__all__ = ["check_one_value", "find_reads", "find_references", "is_random", "sort_variables"]

import heapq
from typing import TYPE_CHECKING

from startorch.core.expr import Ref, Shared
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
    _mark_random(expr, found)
    return found[id(expr)]


def _mark_random(expr: Expr, found: dict[int, bool]) -> None:
    r"""Find the random expressions of a tree.

    Args:
        expr: The root of the tree.
        found: For each expression already seen, by ``id``, ``True`` if
            it is random. The new ones are added.
    """
    # a plain loop: this runs for each node of each model that is built
    stack = [expr]
    while stack:
        node = stack[-1]
        if id(node) in found:
            stack.pop()
            continue
        children = node.inputs.values()
        missing = [child for child in children if id(child) not in found]
        if missing:
            stack.extend(missing)
            continue
        found[id(node)] = node.draws or any(found[id(child)] for child in children)
        stack.pop()


def _has_places(roots: Iterable[Expr]) -> bool:
    r"""Indicate if an expression of some trees computes values apart
    from the other ones: a recurrence, see ``Expr.step``, or a shared
    value.

    Args:
        roots: The roots of the trees.

    Returns:
        ``True`` if one does.
    """
    stack, seen = list(roots), set()
    while stack:
        expr = stack.pop()
        if id(expr) not in seen:
            seen.add(id(expr))
            if expr.step or isinstance(expr, Shared):
                return True
            stack.extend(expr.inputs.values())
    return False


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
    # with one place, there is nothing to check, which is the usual case
    if len({name for name, _ in roots}) <= 1 and not _has_places(root for _, root in roots):
        return
    random: dict[int, bool] = {}
    places: dict[int, tuple[object, str]] = {}

    for name, root in roots:
        _mark_random(root, random)
        # a place is a key, which tells two places apart, and a description
        stack: list[tuple[Expr, tuple[object, str]]] = [(root, (name, name))]
        while stack:
            expr, place = stack.pop()
            # an expression that is not random has no random object
            if not random[id(expr)]:
                continue
            known = places.get(id(expr))
            if known is not None:
                if known[0] != place[0]:
                    msg = (
                        f"The same random {type(expr).__qualname__} object is used in "
                        f"{known[1]} and in {place[1]}, so it cannot be one value. To use one "
                        "value, make it a variable of the model and read it by its name. For "
                        "independent values, create one object for each use"
                    )
                    raise ValueError(msg)
                continue
            places[id(expr)] = place
            inner = ((place[0], id(expr)), f"the step of a {type(expr).__qualname__}")
            outer = place
            if isinstance(expr, Shared) and place[1] != "a shared value":
                # the values drawn once per task are apart from the ones of each example
                outer = (("shared", place[0]), "a shared value")
            children = [(child, outer) for child in expr.inputs.values()]
            for child in expr.step.values():
                _mark_random(child, random)
                children.append((child, inner))
            # reversed, so the children are checked from left to right
            stack.extend(reversed(children))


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
