r"""Contain the passes that rewrite a plan before it is lowered. Each one
is a pure function of the nodes."""

from __future__ import annotations

__all__ = ["find_accumulation", "find_foldable", "find_invariant"]

from typing import TYPE_CHECKING, Literal

from startorch.core.arithmetic import Add, Mul
from startorch.core.expr import Ref
from startorch.core.op import Apply

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from startorch.core.plan import Node


def find_foldable(
    nodes: Sequence[Node], *, wanted: Collection[int], given: Collection[int] = ()
) -> list[int]:
    r"""Find the nodes that can be computed once, when a plan is lowered:
    the ones that draw nothing and read only such nodes.

    Args:
        nodes: The nodes of a plan, each one after the ones that it
            reads.
        wanted: The indices of the nodes that are computed.
        given: The indices of the nodes whose value is given at each run.

    Returns:
        The indices of the nodes, in the order of the plan.

    Example usage:

    ```pycon

    >>> from startorch.core.optimize import find_foldable
    >>> from startorch.core.plan import Plan, assign_paths
    >>> from startorch.laws import Normal
    >>> expr, paths, plan = (Normal() + 1.0) * 2.0, {}, Plan()
    >>> assign_paths(expr, paths)
    >>> index = plan.add(expr, inputs={}, paths=paths)
    >>> foldable = find_foldable(plan.nodes, wanted=range(len(plan.nodes)))
    >>> [type(plan.nodes[i].expr).__name__ for i in foldable]
    ['Constant', 'Constant', 'Constant', 'Constant']

    ```
    """
    found: dict[int, None] = {}
    for i, node in enumerate(nodes):
        if (
            i in wanted
            and i not in given
            # a reference is the value of another run
            and not isinstance(node.expr, Ref)
            and not node.expr.draws
            and all(j in found for j in node.inputs.values())
        ):
            found[i] = None
    return list(found)


def find_invariant(
    nodes: Sequence[Node], *, external: Collection[int], foldable: Collection[int]
) -> list[int]:
    r"""Find the nodes of the step of a recurrence that do not depend on
    the past, which can be computed before the loop.

    A node is one of them if it can compute all the steps at once, see
    ``Expr.batches_steps``. A node that reads an input with an event of
    more than one dimension is left in the loop, as repeating it over
    the steps would copy it.

    Args:
        nodes: The nodes of the plan of the step, each one after the
            ones that it reads.
        external: The indices of the inputs that do not depend on the
            past, such as the variables of the model.
        foldable: The indices of the nodes that are computed once, see
            ``find_foldable``.

    Returns:
        The indices of the nodes, without the ones of ``external`` and
            ``foldable``, in the order of the plan.

    Example usage:

    ```pycon

    >>> from startorch.core.optimize import find_foldable, find_invariant
    >>> from startorch.core.plan import Plan, assign_paths
    >>> from startorch.laws import Normal
    >>> expr, paths, plan = Normal() * 2.0, {}, Plan()
    >>> assign_paths(expr, paths)
    >>> index = plan.add(expr, inputs={}, paths=paths)
    >>> foldable = find_foldable(plan.nodes, wanted=range(len(plan.nodes)))
    >>> found = find_invariant(plan.nodes, external=(), foldable=foldable)
    >>> [type(plan.nodes[i].expr).__name__ for i in found]
    ['Normal', 'Apply']

    ```
    """
    known = {*external, *foldable}
    found = []
    for i, node in enumerate(nodes):
        if i in known or not all(j in known for j in node.inputs.values()):
            continue
        # an input with an event of several dimensions would be copied at each step
        small = all(len(nodes[j].var.shape) <= 1 for j in node.inputs.values())
        if node.expr.batches_steps and not node.var.axes and small:
            known.add(i)
            found.append(i)
    return found


def find_accumulation(
    nodes: Sequence[Node], *, output: int, previous: int, known: Collection[int]
) -> tuple[Literal["add", "mul"], list[int]] | None:
    r"""Find if a variable of a recurrence is its previous value plus, or
    times, terms that do not depend on the past. All its steps are then a
    cumulative sum or product.

    The sum can be written with several additions, such as
    ``prev + a + b``, and the product with several multiplications.

    Args:
        nodes: The nodes of the plan of the step, each one after the
            ones that it reads.
        output: The index of the node of the variable.
        previous: The index of the input of its previous value.
        known: The indices of the nodes that do not depend on the past.

    Returns:
        ``'add'`` or ``'mul'`` and the indices of the terms, or ``None``
            if the variable is not written like this.

    Example usage:

    ```pycon

    >>> from startorch.core import Ref, Var
    >>> from startorch.core.optimize import find_accumulation
    >>> from startorch.core.plan import Plan, assign_paths
    >>> plan = Plan()
    >>> x, step = plan.add_input("x", Var("float")), plan.add_input("step", Var("float"))
    >>> expr, paths = Ref("x") + Ref("step"), {}
    >>> assign_paths(expr, paths)
    >>> index = plan.add(expr, inputs={"x": x, "step": step}, paths=paths)
    >>> find_accumulation(plan.nodes, output=index, previous=x, known=[step])
    ('add', [1])

    ```
    """
    kind = None
    terms: list[int] = []
    index = output
    while index != previous:
        node = nodes[index]
        expr = node.expr
        if not isinstance(expr, Apply) or node.var.axes or node.var.kind == "bool":
            return None
        found = "add" if type(expr.op) is Add else "mul" if type(expr.op) is Mul else None
        if found is None or (kind is not None and found != kind):
            return None
        kind = found
        inputs = list(node.inputs.values())
        past = [i for i in inputs if i not in known]
        if len(past) != 1:
            return None
        terms.extend(i for i in inputs if i in known)
        index = past[0]
    return None if kind is None else (kind, terms)
