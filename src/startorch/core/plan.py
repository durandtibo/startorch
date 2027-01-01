r"""Contain the plan, the flat list of the nodes of expressions, and its
executor.

Expressions are compiled once into a plan, and there is one way to
compute a node, so the rules about the time axis and the random streams
are written once.
"""

from __future__ import annotations

__all__ = ["Node", "Plan", "StreamPath", "assign_paths", "compute_node"]

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from startorch.core.expr import Constant, Ref, check_value, repeat_over_time

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import torch

    from startorch.core.expr import Context, Expr
    from startorch.core.stream import Stream
    from startorch.core.var import Var


class StreamPath(NamedTuple):
    r"""Describe the random stream of a node.

    Args:
        names: The names from the base stream to the stream of the node.
        absolute: If ``True``, the base stream is the one of the call,
            otherwise the one given to the executor.

    Example usage:

    ```pycon

    >>> from startorch.core.plan import StreamPath
    >>> StreamPath(("x",)).child("mean")
    StreamPath(names=('x', 'mean'), absolute=False)

    ```
    """

    names: tuple[str, ...] = ()
    absolute: bool = False

    def child(self, name: str) -> StreamPath:
        r"""Get the path of a child.

        Args:
            name: The name of the child.

        Returns:
            The path followed by ``name``.

        Example usage:

        ```pycon

        >>> from startorch.core.plan import StreamPath
        >>> StreamPath().child("x").names
        ('x',)

        ```
        """
        return StreamPath((*self.names, name), self.absolute)

    def resolve(self, stream: Stream, call: Stream) -> Stream:
        r"""Get the stream of the path.

        Args:
            stream: The stream given to the executor.
            call: The stream of the call.

        Returns:
            The stream.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> from startorch.core.plan import StreamPath
        >>> StreamPath(("x",)).resolve(Stream(1), Stream(2))
        Stream(seed=1, path=('x',))

        ```
        """
        output = call if self.absolute else stream
        for name in self.names:
            output = output.child(name)
        return output


class Node(NamedTuple):
    r"""Describe one computation of a plan.

    Args:
        expr: The expression. A ``Ref`` is an input of the plan, whose
            value is given.
        inputs: The index of the node of each input of the expression,
            by argument name.
        var: The description of the values.
        path: The random stream of the node.
        length: The number of time steps of the node if it is not the
            one of the call, otherwise ``None``.

    Example usage:

    ```pycon

    >>> from startorch.core import Ref, Var
    >>> from startorch.core.plan import Node
    >>> Node(Ref("x"), {}, Var("float")).expr
    Ref(name='x')

    ```
    """

    expr: Expr
    inputs: dict[str, int]
    var: Var
    path: StreamPath = StreamPath()
    length: int | None = None


# the path of the stream given to the executor
ROOT = StreamPath()


def assign_paths(expr: Expr, paths: dict[int, StreamPath], *, path: StreamPath = ROOT) -> None:
    r"""Find the random stream of each expression of a tree.

    An expression object that is used several times has the stream of
    its first use, so it gives one value.

    Args:
        expr: The root of the tree.
        paths: The paths already assigned, by the ``id`` of the
            expression. The new ones are added. The one of the root is
            not changed if it is already known.
        path: The path of the root, if it is not already known.

    Example usage:

    ```pycon

    >>> from startorch.core.plan import assign_paths
    >>> from startorch.laws import Normal, Uniform
    >>> mean = Uniform()
    >>> paths = {}
    >>> assign_paths(Normal(mean=mean), paths)
    >>> paths[id(mean)].names
    ('mean',)

    ```
    """
    visited: set[int] = set()

    def visit(node: Expr, default: StreamPath) -> None:
        r"""Assign the paths of a tree."""
        if isinstance(node, Ref) or id(node) in visited:
            return
        visited.add(id(node))
        if node.stream_key is not None:
            paths.setdefault(id(node), StreamPath(("outputs", node.stream_key), absolute=True))
        own = paths.setdefault(id(node), default)
        for name, child in node.inputs.items():
            visit(child, own.child(name))

    visit(expr, path)


class Plan:
    r"""Implement the flat list of the nodes of expressions. Each node
    comes after the ones that it reads.

    An expression object that is used several times with the same inputs
    is one node.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.expr import Context
    >>> from startorch.core.plan import Plan, assign_paths
    >>> from startorch.laws import Uniform
    >>> u = Uniform()
    >>> expr, paths = u - u, {}
    >>> assign_paths(expr, paths)
    >>> plan = Plan()
    >>> index = plan.add(expr, inputs={}, paths=paths)
    >>> len(plan.nodes)  # low, high, the law and the subtraction
    4
    >>> context = Context(3, torch.device("cpu"), Stream(1))
    >>> plan.bind(context, context.stream)({})[index]
    tensor([0., 0., 0.])

    ```
    """

    def __init__(self) -> None:
        self._nodes: list[Node] = []
        self._found: dict[tuple, int] = {}

    @property
    def nodes(self) -> list[Node]:
        r"""The nodes, which must not be modified."""
        return self._nodes

    def add_input(self, name: str, var: Var) -> int:
        r"""Add a node whose value is given to the executor.

        Args:
            name: The name of the value.
            var: The description of the value.

        Returns:
            The index of the node.

        Example usage:

        ```pycon

        >>> from startorch.core import Var
        >>> from startorch.core.plan import Plan
        >>> Plan().add_input("x", Var("float"))
        0

        ```
        """
        self._nodes.append(Node(Ref(name), {}, var))
        return len(self._nodes) - 1

    def add(
        self,
        expr: Expr,
        *,
        inputs: Mapping[str, int],
        paths: Mapping[int, StreamPath],
        aliases: Mapping[int, str] | None = None,
        scope: str = "",
    ) -> int:
        r"""Add the nodes of a tree of expressions.

        Args:
            expr: The root of the tree.
            inputs: The index of the node that each ``Ref.key`` reads.
            paths: The random stream of each expression, see
                ``assign_paths``.
            aliases: The expressions, by ``id``, that are read as a
                reference to a key of ``inputs``, except the root.
            scope: The name of the model of the expression. The same
                object in two scopes gives two nodes.

        Returns:
            The index of the node of the root.

        Raises:
            TypeError: if an expression does not support the kind of its
                inputs.
            ValueError: if an expression does not support its inputs, or
                refers to a name that is not in ``inputs``.

        Example usage:

        ```pycon

        >>> from startorch.core import Ref, Var
        >>> from startorch.core.plan import Plan, assign_paths
        >>> plan = Plan()
        >>> x = plan.add_input("x", Var("float"))
        >>> expr, paths = Ref("x") * 2, {}
        >>> assign_paths(expr, paths)
        >>> plan.nodes[plan.add(expr, inputs={"x": x}, paths=paths)].var
        Var(kind='float', shape=(), time=False, categories=None)

        ```
        """
        aliases = {} if aliases is None else aliases

        def visit(node: Expr, length: int | None, root: bool) -> int:
            r"""Add a tree after its inputs."""
            if not root and id(node) in aliases:
                return inputs[aliases[id(node)]]
            if isinstance(node, Ref):
                if node.key not in inputs:
                    # ``infer`` of a reference raises: it can only be read
                    node.infer({})
                return inputs[node.key]
            child_length = length if node.input_length is None else node.input_length
            children = {
                name: visit(child, child_length, root=False) for name, child in node.inputs.items()
            }
            key = (scope, id(node), tuple(children.values()), length)
            if key not in self._found:
                variables = {name: self._nodes[index].var for name, index in children.items()}
                var = node.infer(variables)
                if any(item.time for item in variables.values()):
                    var = replace(var, time=True)
                self._nodes.append(Node(node, children, var, paths[id(node)], length))
                self._found[key] = len(self._nodes) - 1
            return self._found[key]

        return visit(expr, None, root=True)

    def bind(
        self, context: Context, stream: Stream, *, check: bool = True
    ) -> Callable[[Mapping[int, torch.Tensor]], list[torch.Tensor]]:
        r"""Make the function that computes all the nodes, to call it one
        or many times, as in the loop of a recurrence.

        The streams of the nodes are made once, and a constant is
        computed once.

        Args:
            context: The context of the calls.
            stream: The random stream of the plan.
            check: If ``True``, the shape and the data type of each value
                are checked.

        Returns:
            A function that takes the value of each input, by index, and
                returns the value of each node. The values must not be
                modified.

        Raises:
            TypeError: at the call, if an expression gives values of
                another kind than the one of its description.
            ValueError: at the call, if an expression gives values of
                another shape than the one of its description.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream, Var
        >>> from startorch.core.expr import Context
        >>> from startorch.core.plan import Plan
        >>> plan = Plan()
        >>> x = plan.add_input("x", Var("float"))
        >>> context = Context(1, torch.device("cpu"), Stream(1))
        >>> plan.bind(context, context.stream)({x: torch.tensor([2.0])})
        [tensor([2.])]

        ```
        """
        streams = [node.path.resolve(stream, context.stream) for node in self._nodes]
        contexts = [
            context if node.length is None else replace(context, length=node.length, mask=None)
            for node in self._nodes
        ]
        constants = {
            i: compute_node(node, {}, {}, context=contexts[i], stream=streams[i], check=check)
            for i, node in enumerate(self._nodes)
            if isinstance(node.expr, Constant)
        }
        # what does not change from a call to the next is found once
        steps = []
        for i, node in enumerate(self._nodes):
            if isinstance(node.expr, Ref) or i in constants:
                continue
            variables = {name: self._nodes[j].var for name, j in node.inputs.items()}
            if check or (node.var.time and not node.expr.over_time):
                compute = partial(compute_node, node, check=check)
            else:
                # ``compute_node`` only calls ``compute``, which saves a call per step
                compute = node.expr.compute
            steps.append(
                (i, compute, tuple(node.inputs.items()), variables, contexts[i], streams[i])
            )

        def function(given: Mapping[int, torch.Tensor]) -> list[torch.Tensor]:
            r"""Compute the value of each node."""
            values: list = [None] * len(self._nodes)
            for i, value in constants.items():
                values[i] = value
            for i, value in given.items():
                values[i] = value
            for i, compute, inputs, variables, own_context, own_stream in steps:
                values[i] = compute(
                    {name: values[j] for name, j in inputs},
                    variables,
                    context=own_context,
                    stream=own_stream,
                )
            return values

        return function


def compute_node(
    node: Node,
    values: dict[str, torch.Tensor],
    variables: dict[str, Var],
    *,
    context: Context,
    stream: Stream,
    check: bool = True,
) -> torch.Tensor:
    r"""Compute the value of a node.

    An expression with a time axis that does not combine the time steps
    is computed with the steps as examples, its inputs without time axis
    repeated over time, so no expression has to handle time.

    Args:
        node: The node, which is not an input of the plan.
        values: The value of each input, by argument name, in the order
            of ``node.inputs``.
        variables: The description of each input.
        context: The context of the node.
        stream: The random stream of the node.
        check: If ``True``, the shape and the data type of the value are
            checked.

    Returns:
        The value.

    Raises:
        TypeError: if the value has not the kind of the description.
        ValueError: if the value has not the shape of the description, or
            a time axis needs a length.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant, Stream, Var
    >>> from startorch.core.expr import Context
    >>> from startorch.core.plan import Node, compute_node
    >>> node = Node(Constant(1.0), {}, Var("float"))
    >>> compute_node(node, {}, {}, context=Context(2, torch.device("cpu"), Stream(1)), stream=Stream(1))
    tensor([1., 1.])

    ```
    """
    expr = node.expr
    if node.var.time and not expr.over_time:
        aligned = repeat_over_time(values, variables, context)
        num_examples, length = context.num_examples, aligned.length
        num_steps = num_examples * length
        value = expr.compute(
            {
                name: item.reshape(num_steps, *item.shape[2:])
                for name, item in aligned.values.items()
            },
            variables,
            context=replace(context, num_examples=num_steps, length=None, mask=None),
            stream=stream,
        )
        value = value.reshape(num_examples, length, *value.shape[1:])
    else:
        value = expr.compute(values, variables, context=context, stream=stream)
    if check:
        check_value(value, node.var, context, expr)
    return value
