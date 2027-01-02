r"""Contain the exact posterior of a variable with categories."""

from __future__ import annotations

__all__ = ["posterior"]

import itertools
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from startorch.queries.chain import chain_probabilities
from startorch.queries.density import log_joint
from startorch.queries.values import join_tasks, read_values, split_tasks

if TYPE_CHECKING:
    from collections.abc import Iterable

    from startorch.core.model import Model, ModelGraph

# the largest number of values of the target that ``posterior`` enumerates
_MAX_VALUES = 4096


def posterior(model: Model, target: str, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
    r"""Compute the exact probabilities of the values of a variable with
    categories, see ``Model.posterior``.

    Args:
        model: The model.
        target: The name of the variable.
        values: The values of the observed variables.

    Returns:
        The probabilities, of shape
            ``(num_examples, *event, num_categories)``.

    Raises:
        TypeError: see ``Model.posterior``.
        ValueError: see ``Model.posterior``.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.laws import Categorical
    >>> from startorch.queries import posterior
    >>> posterior(Model({"y": Categorical(torch.ones(2)), "x": "y"}), "y", {"x": torch.tensor([1])})
    tensor([[0., 1.]])

    ```
    """
    graph = model.graph
    graph.check_names([target])
    var = graph.schema[target]
    # the states of a chain are inferred by forward-backward, not by enumeration
    if var.axes and graph.plan.nodes[graph.current[target]].expr.is_chain:
        return chain_probabilities(model, target, values, smooth=True)
    if var.categories is None or var.axes:
        msg = f"The target has to have categories and no axes (received {var} for {target!r})"
        raise ValueError(msg)
    if var.shared:
        msg = f"The target cannot be shared by the examples (received {target!r})"
        raise ValueError(msg)
    size = math.prod(var.shape)
    if var.categories**size > _MAX_VALUES:
        msg = (
            f"{target!r} has too many values to enumerate: {var.categories}**{size} "
            f"(at most {_MAX_VALUES})"
        )
        raise ValueError(msg)
    validate_isinstance(values, Mapping, name="values")
    observed = {name: value for name, value in values.items() if name != target}
    observed, num_tasks = join_tasks(graph, observed)
    given, context = read_values(graph, observed)
    needed = _find_ancestors(graph, [target, *given])
    candidates = list(itertools.product(range(var.categories), repeat=size))
    scores = []
    for candidate in candidates:
        value = torch.tensor(candidate, device=context.device).reshape(var.shape)
        value = value.expand(context.num_examples, *var.shape)
        scores.append(
            log_joint(graph, {**given, target: value}, context, needed=needed, verify=True)
        )
    joint = torch.stack(scores, dim=1)
    if (joint == -torch.inf).all(dim=1).any():
        msg = f"The values are impossible for every category of {target!r}"
        raise ValueError(msg)
    probabilities = torch.softmax(joint, dim=1)
    # the marginal of each component
    choices = torch.tensor(candidates, device=context.device).reshape(len(candidates), size)
    one_hot = torch.nn.functional.one_hot(choices, var.categories).to(probabilities.dtype)
    marginals = torch.einsum("nc,cik->nik", probabilities, one_hot)
    marginals = marginals.reshape(context.num_examples, *var.shape, var.categories)
    return split_tasks(marginals, num_tasks)


def _find_ancestors(graph: ModelGraph, names: Iterable[str]) -> frozenset[int]:
    r"""Find the nodes that variables read, directly or not.

    Args:
        graph: The graph of the model.
        names: The names of the variables.

    Returns:
        The indices of their nodes and of the ones that they read.
    """
    found: set[int] = set()
    stack = [graph.current[name] for name in names]
    while stack:
        index = stack.pop()
        if index not in found:
            found.add(index)
            stack.extend(graph.plan.nodes[index].inputs.values())
    return frozenset(found)
