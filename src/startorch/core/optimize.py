r"""Contain the passes that rewrite a plan before it is lowered. Each one
is a pure function of the nodes."""

from __future__ import annotations

__all__ = ["find_foldable"]

from typing import TYPE_CHECKING

from startorch.core.expr import Ref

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
