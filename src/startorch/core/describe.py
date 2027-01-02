r"""Contain the text card of a model."""

from __future__ import annotations

__all__ = ["describe_model", "find_dependencies"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from startorch.core.model import Model, ModelGraph


def find_dependencies(graph: ModelGraph) -> dict[str, list[str]]:
    r"""Find the variables that each variable of a model reads.

    An expression that is not a variable, such as a parameter of a law,
    is followed to the variables that it reads.

    Args:
        graph: The graph of the model.

    Returns:
        For each variable, in the order of the graph, the names of the
            variables that it reads, in the same order.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core.describe import find_dependencies
    >>> from startorch.laws import Normal
    >>> find_dependencies(Model({"x": Normal(), "y": Normal(mean="x")}).graph)
    {'x': [], 'y': ['x']}

    ```
    """
    names = {graph.current[name]: name for name in graph.order if graph.defined[name]}
    position = {name: i for i, name in enumerate(graph.order)}
    dependencies = {}
    for name in graph.order:
        index = graph.current[name]
        if not graph.defined[name]:
            dependencies[name] = [names[index]]
            continue
        found, seen = set(), set()
        pending = list(graph.plan.nodes[index].inputs.values())
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            if node in names:
                found.add(names[node])
            else:
                pending.extend(graph.plan.nodes[node].inputs.values())
        dependencies[name] = sorted(found, key=position.__getitem__)
    return dependencies


def describe_model(model: Model) -> str:
    r"""Make the text card of a model: a table of its variables and of
    what they read.

    Args:
        model: The model.

    Returns:
        The table, one line for each variable, in an order where each
            variable comes after the ones that it reads. ``output`` says
            if the variable is in the batches.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core.describe import describe_model
    >>> from startorch.laws import Normal
    >>> model = Model(
    ...     {"x": Normal(shape=(3,)), "y": Normal(mean="x")},
    ...     roles={"x": "input", "y": "target"},
    ... )
    >>> print(describe_model(model))
    name  kind   shape  axes  categories  random  shared  role    output  reads
    x     float  (3,)   -     -           yes     no      input   yes     -
    y     float  (3,)   -     -           yes     no      target  yes     x

    ```
    """
    graph = model.graph
    dependencies = find_dependencies(graph)
    outputs = set(model.schema)
    rows = [
        (
            "name",
            "kind",
            "shape",
            "axes",
            "categories",
            "random",
            "shared",
            "role",
            "output",
            "reads",
        )
    ]
    for name in graph.order:
        var = graph.schema[name]
        rows.append(
            (
                name,
                var.kind,
                str(var.shape),
                ", ".join(var.axes) or "-",
                "-" if var.categories is None else str(var.categories),
                "yes" if var.random else "no",
                "yes" if var.shared else "no",
                var.role or "-",
                "yes" if name in outputs else "no",
                ", ".join(dependencies[name]) or "-",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )
