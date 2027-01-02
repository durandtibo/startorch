r"""Contain the plan, the flat list of the nodes of expressions, and its
executor.

Expressions are compiled once into a plan, and there is one way to
compute a node, so the rules about the axes and the random streams are
written once.
"""

from __future__ import annotations

__all__ = [
    "NamePath",
    "Node",
    "Plan",
    "assign_paths",
    "compute_node",
    "flatten_inputs",
    "node_context",
]

import math
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import torch

from startorch.core.axes import (
    align_axes,
    flatten_axes,
    merge_indices,
    restore_axes,
    union_axes,
)
from startorch.core.expr import Ref, Shared, check_value
from startorch.core.keys import fill_noise
from startorch.core.optimize import find_foldable
from startorch.core.program import Instruction, Program
from startorch.utils.recursion import run_recursion

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    from startorch.core.expr import Context, Expr
    from startorch.core.keys import NoiseRequest
    from startorch.core.stream import Stream
    from startorch.core.var import Var
    from startorch.utils.recursion import Call


class NamePath:
    r"""Implement the names from the stream of a plan to the one of a
    node.

    A path only stores its last name and the path before it, so the
    paths of a deep expression share their start.

    Args:
        parent: The path before the last name, or ``None``.
        name: The last name.

    Example usage:

    ```pycon

    >>> from startorch.core.plan import NamePath
    >>> NamePath(NamePath(None, "mean"), "low").names()
    ('mean', 'low')

    ```
    """

    __slots__ = ("name", "parent")

    def __init__(self, parent: NamePath | None, name: str) -> None:
        self.parent = parent
        self.name = name

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}{self.names()}"

    @classmethod
    def from_names(cls, names: Sequence[str]) -> NamePath | None:
        r"""Make the path of names.

        Args:
            names: The names.

        Returns:
            The path, or ``None`` if there is no name.

        Example usage:

        ```pycon

        >>> from startorch.core.plan import NamePath
        >>> NamePath.from_names(["a", "b"])
        NamePath('a', 'b')

        ```
        """
        path = None
        for name in names:
            path = cls(path, name)
        return path

    def names(self) -> tuple[str, ...]:
        r"""Get the names of the path, from the first one to the last
        one.

        Returns:
            The names.

        Example usage:

        ```pycon

        >>> from startorch.core.plan import NamePath
        >>> NamePath(None, "a").names()
        ('a',)

        ```
        """
        names = []
        path: NamePath | None = self
        while path is not None:
            names.append(path.name)
            path = path.parent
        return tuple(reversed(names))


class Node(NamedTuple):
    r"""Describe one computation of a plan.

    Attributes:
        expr: The expression. A ``Ref`` is an input of the plan, whose
            value is given.
        inputs: The index of the node of each input of the expression,
            by argument name.
        var: The description of the values.
        path: The names from the stream of the plan to the one of the node,
            or ``None`` for this stream.
        sizes: The number of steps of the axes of the node that are not
            the ones of the call, or ``None``.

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
    path: NamePath | None = None
    sizes: Mapping[str, int] | None = None


def assign_paths(
    expr: Expr, paths: dict[int, NamePath | None], *, path: NamePath | None = None
) -> None:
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
    >>> paths[id(mean)]
    NamePath('mean',)

    ```
    """
    visited: set[int] = set()

    def visit(node: Expr, default: NamePath | None) -> Call:
        r"""Assign the paths of a tree."""
        if isinstance(node, Ref) or id(node) in visited:
            return
        visited.add(id(node))
        own = paths.setdefault(id(node), default)
        for name, child in node.inputs.items():
            yield visit(child, NamePath(own, name))

    run_recursion(visit(expr, path))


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
    >>> plan.lower(context, context.stream)({})[index]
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
        paths: Mapping[int, NamePath | None],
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
        Var(kind='float', shape=(), axes=(), categories=None, random=False, shared=False, role=None)

        ```
        """
        aliases = {} if aliases is None else aliases

        def visit(node: Expr, sizes: Mapping[str, int], root: bool, shared: bool) -> Call:
            r"""Add a tree after its inputs."""
            if not root and id(node) in aliases:
                return self._read(inputs[aliases[id(node)]], aliases[id(node)], shared)
            if isinstance(node, Ref):
                if node.key not in inputs:
                    # ``infer`` of a reference raises: it can only be read
                    node.infer({})
                return self._read(inputs[node.key], node.key, shared)
            child_sizes = sizes
            if isinstance(node.axis, str) and node.input_length is not None:
                child_sizes = {**sizes, node.axis: node.input_length}
            shared = shared or isinstance(node, Shared)
            children = {}
            for name, child in node.inputs.items():
                children[name] = yield visit(child, child_sizes, root=False, shared=shared)
            key = (scope, id(node), tuple(children.values()), tuple(sizes.items()), shared)
            if key not in self._found:
                variables = {name: self._nodes[index].var for name, index in children.items()}
                var = node.infer(_keep_axis(variables, node.axis))
                axes = union_axes(*(item.axes for item in variables.values()), var.axes)
                random, from_shared = _find_flags(node.draws, variables.values())
                shared_value = shared or from_shared
                # a new ``Var`` checks its arguments, which takes most of the time of a node
                if (var.axes, var.random, var.shared) != (axes, random, shared_value):
                    var = replace(var, axes=axes, random=random, shared=shared_value)
                self._nodes.append(Node(node, children, var, paths[id(node)], sizes or None))
                self._found[key] = len(self._nodes) - 1
            return self._found[key]

        return run_recursion(visit(expr, {}, root=True, shared=False))

    def _read(self, index: int, name: str, shared: bool) -> int:
        r"""Check that a value can be read.

        Args:
            index: The index of the node of the value.
            name: The name that reads it.
            shared: ``True`` if it is read by a shared value.

        Returns:
            The index.

        Raises:
            ValueError: if a shared value reads a random value of each
                example.
        """
        var = self._nodes[index].var
        if shared and var.random and not var.shared:
            msg = (
                f"A shared value cannot read {name!r}, which is drawn for each example. "
                "Make it shared with `startorch.shared`"
            )
            raise ValueError(msg)
        return index

    def lower(
        self,
        context: Context,
        stream: Stream,
        *,
        check: bool = True,
        only: frozenset[int] | None = None,
        given: Collection[int] = (),
    ) -> Program:
        r"""Make the program that computes all the nodes, to run it one or
        many times, as in the loop of a recurrence.

        The slot of a node is its index. The streams of the nodes and the
        contexts are made once, and a node that draws nothing and reads
        only constants is computed once, see ``find_foldable``.

        Args:
            context: The context of the runs.
            stream: The random stream of the plan.
            check: If ``True``, the shape and the data type of each value
                are checked.
            only: If given, only these nodes are computed. They have to
                include the ones that they read.
            given: The indices of the nodes that are not computed because
                their value is given at each run.

        Returns:
            The program, which takes the value of each input and of the
                nodes of ``given``, by index, and returns the value of
                each node.

        Raises:
            TypeError: when the program runs, if an expression gives
                values of another kind than the one of its description.
            ValueError: when the program runs, if an expression gives
                values of another shape than the one of its description.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core import Stream, Var
        >>> from startorch.core.expr import Context
        >>> from startorch.core.plan import Plan
        >>> plan = Plan()
        >>> x = plan.add_input("x", Var("float"))
        >>> context = Context(1, torch.device("cpu"), Stream(1))
        >>> plan.lower(context, context.stream)({x: torch.tensor([2.0])})
        [tensor([2.])]

        ```
        """
        # a loop computes the noise of its following steps itself
        context = replace(context, noise={} if context.loop is None else None)
        found: dict[int, Stream] = {}
        streams = [_child(stream, node.path, found) for node in self._nodes]
        contexts = [node_context(context, node) for node in self._nodes]
        wanted = range(len(self._nodes)) if only is None else only
        constants: dict[int, torch.Tensor] = {}
        for i in find_foldable(self._nodes, wanted=wanted, given=given):
            node = self._nodes[i]
            constants[i] = compute_node(
                node,
                {name: constants[j] for name, j in node.inputs.items()},
                {name: self._nodes[j].var for name, j in node.inputs.items()},
                context=contexts[i],
                stream=streams[i],
                check=check,
            )
        instructions = [
            Instruction(
                self._lower_node(node, context=contexts[i], stream=streams[i], check=check),
                tuple(node.inputs.values()),
                i,
            )
            for i, node in enumerate(self._nodes)
            if not isinstance(node.expr, Ref)
            and i not in constants
            and i not in given
            and i in wanted
        ]
        fused = [
            item
            for item in _find_fused(self._nodes, streams, contexts)
            if item[0] in wanted and item[0] not in given
        ]
        prepare = None
        if context.noise is not None and len(fused) > 1:
            prepare = partial(_prefetch_noise, fused, context.noise)
        return Program(len(self._nodes), constants, instructions, prepare=prepare)

    def _lower_node(
        self, node: Node, *, context: Context, stream: Stream, check: bool
    ) -> Callable[..., torch.Tensor]:
        r"""Make the function of the instruction of a node.

        Args:
            node: The node, which is not an input of the plan.
            context: The context of the node.
            stream: The random stream of the node.
            check: If ``True``, the value is checked.

        Returns:
            The function of the values of the inputs of the node.
        """
        names = tuple(node.inputs)
        variables = {name: self._nodes[j].var for name, j in node.inputs.items()}
        if not check and not node.var.axes:
            return node.expr.lower(names, variables, context=context, stream=stream)

        def function(*values: torch.Tensor) -> torch.Tensor:
            r"""Compute the value of the node."""
            return compute_node(
                node,
                dict(zip(names, values, strict=True)),
                variables,
                context=context,
                stream=stream,
                check=check,
            )

        return function


def task_contexts(
    context: Context, tasks: torch.Tensor | None, stream: Stream
) -> tuple[Context, Context]:
    r"""Make the contexts of the values of each example and of the shared
    values.

    Args:
        context: The context of the examples of one task.
        tasks: The index of each task, or ``None`` for the task 0 only.
        stream: The random stream of the shared values.

    Returns:
        The context of the examples of all the tasks, the ones of a task
            being contiguous, and the context with one example per task.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.expr import Context
    >>> from startorch.core.plan import task_contexts
    >>> context = Context(2, torch.device("cpu"), Stream(1), indices=torch.arange(2))
    >>> examples, shared = task_contexts(context, torch.tensor([3, 4]), Stream(1))
    >>> examples.indices, examples.tasks, shared.tasks
    (tensor([0, 1, 0, 1]), tensor([3, 3, 4, 4]), tensor([3, 4]))

    ```
    """
    num_tasks = 1 if tasks is None else len(tasks)
    shared = replace(
        context,
        num_examples=num_tasks,
        indices=torch.zeros(num_tasks, dtype=torch.long, device=context.device),
        tasks=tasks,
        stream=stream,
        masks={},
    )
    if tasks is not None:
        indices = context.indices
        if indices is None:
            indices = torch.arange(context.num_examples, device=context.device)
        context = replace(
            context,
            num_examples=num_tasks * context.num_examples,
            indices=indices.repeat(num_tasks),
            tasks=tasks.repeat_interleave(context.num_examples),
        )
    return context, shared


def execute(
    plan: Plan,
    context: Context,
    shared: Context,
    *,
    given: Mapping[int, torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    r"""Compute the nodes of a plan, the shared ones once per task.

    Args:
        plan: The plan, without inputs.
        context: The context of the examples of all the tasks, see
            ``task_contexts``.
        shared: The context with one example per task.
        given: The values of some nodes, by index, which are not
            computed. The ones of shared nodes have one row per task.

    Returns:
        The value of each node: one row per task for the shared ones,
            otherwise one per example. A node whose value is only needed
            by a shared one may be computed twice.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.expr import Context, Shared
    >>> from startorch.core.plan import Plan, assign_paths, execute, task_contexts
    >>> from startorch.laws import Normal
    >>> expr, paths, plan = Shared(Normal()) + Normal(), {}, Plan()
    >>> assign_paths(expr, paths)
    >>> index = plan.add(expr, inputs={}, paths=paths)
    >>> context = Context(3, torch.device("cpu"), Stream(1), indices=torch.arange(3))
    >>> values = execute(plan, *task_contexts(context, torch.arange(2), Stream(1)))
    >>> values[index].shape
    torch.Size([6])

    ```
    """
    nodes = plan.nodes
    given = {} if given is None else given
    found = [i for i, node in enumerate(nodes) if node.var.shared]
    if not found:
        return plan.lower(context, context.stream, given=given)(given)
    wanted: set[int] = set()
    stack = list(found)
    while stack:
        index = stack.pop()
        if index not in wanted:
            wanted.add(index)
            stack.extend(nodes[index].inputs.values())
    shared = replace(shared, checks=context.checks)
    of_tasks = {i: value for i, value in given.items() if nodes[i].var.shared}
    per_task = plan.lower(shared, shared.stream, only=frozenset(wanted), given=of_tasks)(of_tasks)
    # the number of examples of each task, whose number can be 0
    repeat = context.num_examples // max(shared.num_examples, 1)
    expanded = {i: per_task[i].repeat_interleave(repeat, dim=0) for i in found}
    of_examples = {**given, **expanded}
    values = plan.lower(context, context.stream, given=of_examples)(of_examples)
    for i in found:
        values[i] = per_task[i]
    return values


def _find_flags(draws: bool, variables: Iterable[Var]) -> tuple[bool, bool]:
    r"""Find if a value is random, and if it is computed from shared
    values only.

    Args:
        draws: ``True`` if the expression draws.
        variables: The description of each input.

    Returns:
        ``Var.random``, and ``True`` if the value is the same for all the
            examples of a task because its inputs are.
    """
    random, shared, of_examples = draws, False, draws
    # one loop, because it runs for each node of each model
    for item in variables:
        if item.random:
            random = True
        if item.shared:
            shared = True
        elif item.random:
            of_examples = True
    return random, shared and not of_examples


def _find_fused(
    nodes: Sequence[Node], streams: Sequence[Stream], contexts: Sequence[Context]
) -> list[tuple[int, Stream, Context, Node]]:
    r"""Find the nodes whose noise may be computed together.

    Args:
        nodes: The nodes of a plan.
        streams: Their streams.
        contexts: Their contexts.

    Returns:
        The index, stream, context and node of the ones that draw.
    """
    return [(i, streams[i], contexts[i], node) for i, node in enumerate(nodes) if node.expr.draws]


def _prefetch_noise(
    laws: Sequence[tuple[int, Stream, Context, Node]],
    noise: dict[Stream, tuple[NoiseRequest, torch.Tensor]],
) -> None:
    r"""Compute together the noise of laws.

    Args:
        laws: The index, stream, context and node of each law.
        noise: The values are added to it, by stream.
    """
    found = [
        (stream, node.expr.noise_request(node.var, context=context, stream=stream))
        for _, stream, context, node in laws
    ]
    found = [(stream, request) for stream, request in found if request is not None]
    if len(found) > 1:
        values = fill_noise([request for _, request in found])
        noise.update(
            (stream, (request, value))
            for (stream, request), value in zip(found, values, strict=True)
        )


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

    The expression sees at most one axis, its ``axis``. The steps of the
    other axes are computed as examples, its inputs without an axis
    repeated along it, so no expression has to handle several axes.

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
            the size of an axis is missing.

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
    if node.var.axes:
        value = _compute_over_axes(node, values, variables, context=context, stream=stream)
    else:
        value = node.expr.compute(values, variables, context=context, stream=stream)
    if check:
        check_value(value, node.var, context, node.expr)
    return value


def _compute_over_axes(
    node: Node,
    values: Mapping[str, torch.Tensor],
    variables: Mapping[str, Var],
    *,
    context: Context,
    stream: Stream,
) -> torch.Tensor:
    r"""Compute the value of a node that has axes.

    Args:
        node: The node.
        values: The value of each input, by argument name.
        variables: The description of each input.
        context: The context of the node.
        stream: The random stream of the node.

    Returns:
        The value.

    Raises:
        ValueError: if the size of an axis is missing.
    """
    flat = flatten_inputs(
        values,
        variables,
        axes=node.var.axes,
        axis=node.expr.axis,
        context=context,
    )
    value = node.expr.compute(flat.values, flat.variables, context=flat.context, stream=stream)
    return flat.restore(value)


class _Flattened(NamedTuple):
    r"""Describe values whose extra axes are flattened into the examples.

    Args:
        values: The values.
        variables: Their descriptions, with at most one axis.
        context: The context of the flattened examples.
        restore: The function that gives back the axes of a result.
    """

    values: dict[str, torch.Tensor]
    variables: dict[str, Var]
    context: Context
    restore: Callable[[torch.Tensor], torch.Tensor]


def flatten_inputs(
    values: Mapping[str, torch.Tensor],
    variables: Mapping[str, Var],
    *,
    axes: Sequence[str],
    axis: str | tuple[str, ...] | None,
    context: Context,
) -> _Flattened:
    r"""Flatten the axes of values into the examples, except the ones of
    an expression.

    The position axes are the ones of ``axis``, or the first one: their
    steps are the positions of the noise of an example. The other axes
    are part of the index of the examples. Without ``axis``, the position
    axis is also flattened.

    Args:
        values: The value of each input, by argument name.
        variables: The description of each input.
        axes: The axes of the result.
        axis: The axes that the expression sees, see ``Expr.axis``.
        context: The context of the node.

    Returns:
        The flattened values and descriptions, the context, and the
            function that gives back the shape
            ``(num_examples, *axes, *event)`` of a result.

    Raises:
        ValueError: if the size of an axis is missing.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream, Var
    >>> from startorch.core.expr import Context
    >>> from startorch.core.plan import flatten_inputs
    >>> context = Context(1, torch.device("cpu"), Stream(1), sizes={"node": 2})
    >>> flat = flatten_inputs(
    ...     {"a": torch.tensor([3])}, {"a": Var("int")}, axes=("node",), axis=None, context=context
    ... )
    >>> flat.values["a"]
    tensor([3, 3])
    >>> flat.restore(flat.values["a"])
    tensor([[3, 3]])

    ```
    """
    kept = _intersect_axes(axes, axis)
    position = list(axes)
    for name in kept or axes[:1]:
        position.remove(name)
    others = tuple(position)
    leads = kept or axes[:1]
    sizes = _find_sizes(context, axes)
    extra = [sizes[name] for name in others]
    num_extra = math.prod(extra)
    num_examples, length = context.num_examples, sizes[leads[0]]

    inputs = {}
    for name, value in values.items():
        own = variables[name].axes
        # an input of another length, as the one of a periodic series, keeps its own
        target = (*others, *(_intersect_axes(kept, own) if kept else leads))
        flat = flatten_axes(align_axes(value, own, target, sizes), len(others))
        if not kept:
            flat = flat.reshape(num_examples * num_extra * length, *flat.shape[2:])
        inputs[name] = flat

    indices, tasks = context.indices, context.tasks
    if others:
        if indices is None:
            indices = torch.arange(num_examples, device=context.device)
        indices = merge_indices(indices, extra)
        tasks = None if tasks is None else tasks.repeat(num_extra)
    mask = context.masks.get(kept[0]) if kept else None
    inner = replace(
        context,
        num_examples=num_examples * num_extra * (1 if kept else length),
        indices=indices,
        tasks=tasks,
        length=length if kept else None,
        mask=None if mask is None else mask.repeat(num_extra, 1),
    )

    def restore(value: torch.Tensor) -> torch.Tensor:
        r"""Give back the axes of a result."""
        if not kept:
            value = value.reshape(num_examples * num_extra, length, *value.shape[1:])
        value = restore_axes(value, extra, num_examples)
        return align_axes(value, (*others, *leads), axes, sizes)

    return _Flattened(inputs, _keep_axis(variables, axis), inner, restore)


def _find_sizes(context: Context, axes: Sequence[str]) -> Mapping[str, int]:
    r"""Find the size of each axis of a node.

    Args:
        context: The context of the node.
        axes: The axes of the node.

    Returns:
        The sizes of the context.

    Raises:
        ValueError: if a size is missing.
    """
    missing = [axis for axis in axes if axis not in context.sizes]
    if missing:
        msg = f"The size of the axes {list(dict.fromkeys(missing))} is required, see `sizes`"
        raise ValueError(msg)
    return context.sizes


def _intersect_axes(axes: Sequence[str], axis: str | Sequence[str] | None) -> tuple[str, ...]:
    r"""Find the axes of a value that an expression sees.

    Args:
        axes: The axes of the value.
        axis: The axes of the expression, see ``Expr.axis``. A name that
            it has twice can match two axes.

    Returns:
        The axes of the value that are seen, in their order.
    """
    wanted = [axis] if isinstance(axis, str) else list(axis or ())
    output = []
    for name in axes:
        if name in wanted:
            wanted.remove(name)
            output.append(name)
    return tuple(output)


def _keep_axis(variables: Mapping[str, Var], axis: str | tuple[str, ...] | None) -> dict[str, Var]:
    r"""Remove the axes that an expression does not see.

    Args:
        variables: The descriptions.
        axis: The axes of the expression, see ``Expr.axis``.

    Returns:
        The descriptions with at most the axes of the expression.
    """
    return {
        name: replace(var, axes=_intersect_axes(var.axes, axis)) if var.axes else var
        for name, var in variables.items()
    }


def node_context(context: Context, node: Node) -> Context:
    r"""Get the context of a node.

    Args:
        context: The context of the call.
        node: The node.

    Returns:
        The context with the sizes of the node, without the masks of the
            axes whose size changes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant, Stream, Var
    >>> from startorch.core.expr import Context
    >>> from startorch.core.plan import Node, node_context
    >>> node = Node(Constant(1.0), {}, Var("float"), sizes={"time": 2})
    >>> node_context(Context(1, torch.device("cpu"), Stream(1)), node).sizes
    {'time': 2}

    ```
    """
    if node.sizes is None:
        return context
    return replace(
        context,
        sizes={**context.sizes, **node.sizes},
        masks={axis: mask for axis, mask in context.masks.items() if axis not in node.sizes},
    )


def _child(stream: Stream, path: NamePath | None, found: dict[int, Stream]) -> Stream:
    r"""Get the stream of a path.

    Args:
        stream: The stream at the start of the path.
        path: The names.
        found: The streams of the paths already found, by the ``id`` of
            the path. The new ones are added.

    Returns:
        The stream.
    """
    missing = []
    while path is not None and id(path) not in found:
        missing.append(path)
        path = path.parent
    if path is not None:
        stream = found[id(path)]
    for item in reversed(missing):
        stream = found[id(item)] = stream.child(item.name)
    return stream
