r"""Contain the functions that compute the values of a model that need no
draw."""

from __future__ import annotations

__all__ = ["compute_deterministic", "evaluate", "needs_draw"]

from typing import TYPE_CHECKING

from startorch.core.plan import compute_node, node_context

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from startorch.core.expr import Context
    from startorch.core.model import ModelGraph


def needs_draw(graph: ModelGraph, index: int, known: Mapping[int, torch.Tensor]) -> bool:
    r"""Indicate if a node cannot be computed from the known values,
    because it needs a draw.

    Args:
        graph: The graph of the model.
        index: The index of the node.
        known: The values of nodes, by index.

    Returns:
        ``True`` if the node or one that it reads, and whose value is
            not known, draws.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.laws import Normal
    >>> from startorch.queries.evaluate import needs_draw
    >>> graph = Model({"x": Normal()}).graph
    >>> needs_draw(graph, graph.current["x"], {})
    True

    ```
    """
    stack, seen = [index], set()
    while stack:
        i = stack.pop()
        if i in known or i in seen:
            continue
        seen.add(i)
        node = graph.plan.nodes[i]
        # the nodes that are not random need no walk
        if not node.var.random:
            continue
        if node.expr.draws:
            return True
        stack.extend(node.inputs.values())
    return False


def evaluate(
    graph: ModelGraph, index: int, known: dict[int, torch.Tensor], context: Context
) -> torch.Tensor:
    r"""Compute the value of a node that needs no draw, and of the ones
    that it reads.

    Args:
        graph: The graph of the model.
        index: The index of the node, for which ``needs_draw`` is
            ``False``.
        known: The values of nodes, by index. The computed ones are
            added.
        context: The context of the call.

    Returns:
        The value.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.queries.evaluate import evaluate
    >>> graph = Model({"x": 1.0}).graph
    >>> context = make_context(2, rng=0, device="cpu")
    >>> evaluate(graph, graph.current["x"], {}, context)
    tensor([1., 1.])

    ```
    """
    nodes = graph.plan.nodes
    missing, stack = set(), [index]
    while stack:
        i = stack.pop()
        if i not in known and i not in missing:
            missing.add(i)
            stack.extend(nodes[i].inputs.values())
    # the order of the plan puts a node after the ones that it reads
    for i in sorted(missing):
        node = nodes[i]
        own = node_context(context, node)
        known[i] = compute_node(
            node,
            {name: known[j] for name, j in node.inputs.items()},
            {name: nodes[j].var for name, j in node.inputs.items()},
            context=own,
            stream=own.stream,
        )
    return known[index]


def compute_deterministic(
    graph: ModelGraph, name: str, index: int, known: dict[int, torch.Tensor], context: Context
) -> torch.Tensor:
    r"""Compute the value of a node that draws no random number, from the
    given values.

    Args:
        graph: The graph of the model.
        name: The name of the variable that needs the value.
        index: The index of the node.
        known: The values of nodes, by index. The computed ones are
            added.
        context: The context of the call.

    Returns:
        The value.

    Raises:
        ValueError: if the value of a law is missing.
        NotImplementedError: if a node is random and has no density.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.queries.evaluate import compute_deterministic
    >>> graph = Model({"x": 1.0}).graph
    >>> context = make_context(1, rng=0, device="cpu")
    >>> compute_deterministic(graph, "x", graph.current["x"], {}, context)
    tensor([1.])

    ```
    """
    if not needs_draw(graph, index, known):
        return evaluate(graph, index, known, context)
    if not graph.plan.nodes[index].expr.has_density:
        msg = f"{name!r} has no density: it is random and is not a law"
        raise NotImplementedError(msg)
    msg = f"`log_prob` cannot compute {name!r}: give its value, see `sample(keep='all')`"
    raise ValueError(msg)
