r"""Contain the implementation of what an expression reads to compute its
density."""

from __future__ import annotations

__all__ = ["NodeInputs", "node_log_density"]

from typing import TYPE_CHECKING

from startorch.core.model import ModelGraph
from startorch.core.plan import node_context
from startorch.queries.evaluate import evaluate, needs_draw

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from startorch.core.expr import Context
    from startorch.core.plan import Plan
    from startorch.core.var import Var


class NodeInputs:
    r"""Implement ``startorch.core.density.DensityInputs`` for one node of
    a model.

    Args:
        graph: The graph of the model.
        name: The name of the variable whose density is computed.
        index: The index of the node.
        known: The values of nodes, by index. The computed ones are
            added.
        context: The context of the call.

    Example usage:

    ```pycon

    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.laws import Normal
    >>> from startorch.queries.inputs import NodeInputs
    >>> graph = Model({"x": Normal()}).graph
    >>> context = make_context(1, rng=0, device="cpu")
    >>> inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
    >>> inputs.value("std")
    tensor([1.])

    ```
    """

    def __init__(
        self,
        graph: ModelGraph,
        name: str,
        index: int,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> None:
        self._graph = graph
        self._node = graph.plan.nodes[index]
        self._known = known
        self.name = name
        self.context = context
        self.node_context = node_context(context, self._node)
        self.var = self._node.var
        self.variables: Mapping[str, Var] = {
            key: graph.plan.nodes[i].var for key, i in self._node.inputs.items()
        }

    def is_random(self, key: str) -> bool:
        r"""Indicate if an input needs a draw, see
        ``DensityInputs.is_random``.

        Args:
            key: The argument name of the input.

        Returns:
            ``True`` if it does.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.laws import Normal
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Normal(mean=Normal())}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> NodeInputs(graph, "x", graph.current["x"], {}, context).is_random("mean")
        True

        ```
        """
        return needs_draw(self._graph, self._node.inputs[key], self._known)

    def value(self, key: str) -> torch.Tensor:
        r"""Compute the value of an input, see ``DensityInputs.value``.

        Args:
            key: The argument name of the input.

        Returns:
            The value.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.laws import Normal
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Normal(mean=2.0)}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> NodeInputs(graph, "x", graph.current["x"], {}, context).value("mean")
        tensor([2.])

        ```
        """
        return evaluate(self._graph, self._node.inputs[key], self._known, self.context)

    def log_density(
        self, key: str, value: torch.Tensor, *, recovered: bool = False
    ) -> torch.Tensor:
        r"""Compute the log density of a value of an input, see
        ``DensityInputs.log_density``.

        Args:
            key: The argument name of the input.
            value: The value.
            recovered: ``True`` if it is the value that the input had.

        Returns:
            The log density.

        Raises:
            NotImplementedError: if there is no density.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.laws import Normal
        >>> from startorch.ops import Exp
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Exp()(Normal())}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
        >>> inputs.log_density("0", torch.zeros(1))
        tensor([-0.9189])

        ```
        """
        if recovered:
            self._known[self._node.inputs[key]] = value
        return node_log_density(
            self._graph,
            self.name,
            self._node.inputs[key],
            value=value,
            known=self._known,
            context=self.context,
        )

    def plan_value(
        self,
        plan: Plan,
        index: int,
        *,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor | None:
        r"""Compute the value of a node of another plan, see
        ``DensityInputs.plan_value``.

        Args:
            plan: The plan.
            index: The index of the node.
            known: The values of nodes of this plan, by index.
            context: The context of the plan.

        Returns:
            The value, or ``None`` if the node needs a draw.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.core.plan import Plan, assign_paths
        >>> from startorch.laws import Normal
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Normal()}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
        >>> inputs.plan_value(graph.plan, graph.current["x"], known={}, context=context) is None
        True

        ```
        """
        graph = _plan_graph(plan)
        if needs_draw(graph, index, known):
            return None
        return evaluate(graph, index, known, context)

    def plan_log_density(
        self,
        plan: Plan,
        index: int,
        *,
        value: torch.Tensor,
        known: dict[int, torch.Tensor],
        context: Context,
    ) -> torch.Tensor:
        r"""Compute the log density of a node of another plan, see
        ``DensityInputs.plan_log_density``.

        Args:
            plan: The plan.
            index: The index of the node.
            value: Its value.
            known: The values of nodes of this plan, by index.
            context: The context of the plan.

        Returns:
            The log density.

        Raises:
            NotImplementedError: if there is no density.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.laws import Normal
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Normal()}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
        >>> inputs.plan_log_density(
        ...     graph.plan, graph.current["x"], value=torch.zeros(1), known={}, context=context
        ... )
        tensor([-0.9189])

        ```
        """
        known[index] = value
        return node_log_density(
            _plan_graph(plan), self.name, index, value=value, known=known, context=context
        )

    def check_summed_out(self, key: str) -> None:
        r"""Check that an input can be summed out, see
        ``DensityInputs.check_summed_out``.

        Args:
            key: The argument name of the input.

        Raises:
            NotImplementedError: if the input is a variable of the model
                or is read several times.

        Example usage:

        ```pycon

        >>> from startorch import Model
        >>> from startorch.core.expr import make_context
        >>> from startorch.laws import Normal
        >>> from startorch.queries.inputs import NodeInputs
        >>> graph = Model({"x": Normal(mean=Normal())}).graph
        >>> context = make_context(1, rng=0, device="cpu")
        >>> NodeInputs(graph, "x", graph.current["x"], {}, context).check_summed_out("mean")

        ```
        """
        index = self._node.inputs[key]
        readers = sum(i == index for node in self._graph.plan.nodes for i in node.inputs.values())
        if index in self._graph.current.values() or readers > 1:
            msg = f"{self.name!r} has no density: a part of it is used elsewhere in the model"
            raise NotImplementedError(msg)


def _plan_graph(plan: Plan) -> ModelGraph:
    r"""Describe a plan that has no variable as the graph of a model.

    Args:
        plan: The plan.

    Returns:
        The graph.
    """
    return ModelGraph(plan, {}, {}, [], {}, ())


def node_log_density(
    graph: ModelGraph,
    name: str,
    index: int,
    *,
    value: torch.Tensor,
    known: dict[int, torch.Tensor],
    context: Context,
) -> torch.Tensor:
    r"""Compute the log density of the value of a node.

    Args:
        graph: The graph of the model.
        name: The name of the variable, for the error messages.
        index: The index of the node.
        value: Its value.
        known: The values of nodes, by index.
        context: The context of the call.

    Returns:
        The log density of each example, of shape ``(num_examples,)``,
            or of each step, of shape ``(num_examples, *axes)``, if the
            steps are independent. The padded steps have a density of 0.

    Raises:
        ValueError: if a parameter is not valid.
        NotImplementedError: if there is no density.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch import Model
    >>> from startorch.core.expr import make_context
    >>> from startorch.laws import Normal
    >>> from startorch.queries.inputs import node_log_density
    >>> graph = Model({"x": Normal()}).graph
    >>> context = make_context(1, rng=0, device="cpu")
    >>> node_log_density(
    ...     graph, "x", graph.current["x"], value=torch.zeros(1), known={}, context=context
    ... )
    tensor([-0.9189])

    ```
    """
    inputs = NodeInputs(graph, name, index, known, context)
    density = graph.plan.nodes[index].expr.log_density(value, inputs)
    if density is None:
        msg = f"{name!r} has no density: a part of it is not a law"
        raise NotImplementedError(msg)
    return density
