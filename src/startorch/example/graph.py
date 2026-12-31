r"""Contain the example generator of the keys of a directed acyclic
graph."""

from __future__ import annotations

__all__ = ["Graph", "Node"]

import heapq
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_not_empty

from startorch.core.component import Component
from startorch.core.field import Field, as_field, concat_fields
from startorch.core.generator import Generator, generate_tensor
from startorch.core.op import Op
from startorch.core.stream import Stream

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Node(Component):
    r"""Define a node of a ``Graph`` that is computed from other nodes.

    The values of the parents are given to the operation, in the order
    of ``parents``: an operation of one input receives their
    concatenation on the last dimension, and an operation of several
    inputs one tensor for each parent. The noise, if any, is added to
    the output.

    Args:
        parents: The names of the parents, at least one.
        op: An operation or its configuration.
        noise: An optional tensor generator, its configuration or a
            number. It is called with the shape of the output of the
            operation.

    Raises:
        TypeError: if ``parents`` is not a list or a tuple of strings,
            or ``op`` or ``noise`` has not the right type.
        ValueError: if there is no parent, or the operation does not
            accept this number of parents.

    Example usage:

    ```pycon

    >>> from startorch.example import Node
    >>> from startorch.op import Affine
    >>> node = Node(parents=["z"], op=Affine(in_size=4, out_size=2, seed=1))
    >>> node.parents
    ('z',)

    ```
    """

    def __init__(
        self,
        parents: Sequence[str],
        op: Op | dict,
        noise: Generator | dict | float | None = None,
    ) -> None:
        validate_isinstance(parents, (list, tuple), name="parents")
        validate_not_empty(parents, name="parents")
        for parent in parents:
            validate_isinstance(parent, str, name="parent")
        self._parents = tuple(parents)
        self._op = Op.resolve(op)
        if self._op.num_inputs != 1:
            self._op.check_num_inputs(len(self._parents))
        self._noise = Generator.resolve_optional(noise)

    @property
    def parents(self) -> tuple[str, ...]:
        r"""The names of the parents."""
        return self._parents

    def infer(self, *fields: Field) -> Field:
        r"""Describe the value of the node from the description of its
        parents.

        Args:
            *fields: The description of each parent.

        Returns:
            The description of the value.

        Raises:
            TypeError: if the operation does not support the kind of the
                parents, or there is noise and the output is not
                floating.
            ValueError: if the operation does not support the shape of
                the parents.

        Example usage:

        ```pycon

        >>> from startorch.core import Field
        >>> from startorch.example import Node
        >>> from startorch.op import Affine
        >>> node = Node(parents=["a", "b"], op=Affine(in_size=3, out_size=1, seed=1))
        >>> node.infer(Field("float", (1,)), Field("float", (2,)))
        Field(kind='float', shape=(1,), time=None)

        ```
        """
        if self._op.num_inputs == 1:
            fields = (concat_fields(fields),)
        output = self._op.infer(*fields)
        if self._noise is not None and output.kind not in (None, "float"):
            msg = f"Noise cannot be added to an output of kind {output.kind!r}"
            raise TypeError(msg)
        return output

    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> torch.Tensor:
        r"""Compute the value of the node from the values of its parents.

        Args:
            values: The values of the parents, by name. Each one has
                the shape ``(*size, d)``.
            rng: An optional random number generator. The operation
                and the noise have their own random streams.

        Returns:
            The value of the node, of shape ``(*size, out_size)``.

        Raises:
            KeyError: if a parent is missing.
            TypeError: if there is noise and the output of the
                operation is not floating.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.example import Node
        >>> from startorch.op import Affine
        >>> node = Node(parents=["a", "b"], op=Affine(in_size=3, out_size=1, seed=1))
        >>> node.compute({"a": torch.ones(4, 1), "b": torch.ones(4, 2)}).shape
        torch.Size([4, 1])

        ```
        """
        inputs = [values[parent] for parent in self._parents]
        if self._op.num_inputs == 1:
            inputs = [torch.cat(inputs, dim=-1)]
        # The name of the stream of the operation is kept, so the values do not change.
        stream = Stream.from_rng(rng)
        output = self._op.apply(*inputs, rng=stream.child("mechanism"))
        if self._noise is None:
            return output
        if not output.is_floating_point():
            msg = f"Noise cannot be added to an output of data type {output.dtype}"
            raise TypeError(msg)
        noise = generate_tensor(
            self._noise, output.shape, rng=stream.child("noise"), device=output.device
        )
        return output + noise.to(dtype=output.dtype)


class Graph(Generator):
    r"""Implement a generator of batches whose keys are the variables of a
    directed acyclic graph.

    A node is a tensor generator (a root), called with ``size``, or a
    ``Node``, computed from the values of its parents. The value of a
    parent has the shape ``(*size, d)``: use ``startorch.tensor.Shaped``
    to give a root a feature dimension. The nodes are generated in an
    order where the parents come first, with ties broken by their
    position in ``nodes``. Each one has its own random stream, named by
    its key, so the order of the mapping does not change the data.

    A dependency on the previous time step is not supported: it needs a
    sequence generator. A latent key is removed with
    ``startorch.transformer.Remove``.

    Args:
        nodes: The nodes by name: tensor generators, ``Node`` objects,
            their configurations or numbers.

    Raises:
        TypeError: if ``nodes`` is not a mapping or a node is neither a
            tensor generator nor a ``Node``.
        ValueError: if there is no node, a parent is unknown or the
            graph has a cycle. At generation, if the value of a parent
            does not have the shape ``(*size, d)``.

    Example usage:

    ```pycon

    >>> from startorch.example import Graph, Node
    >>> from startorch.op import Affine
    >>> from startorch.tensor import Normal, Shaped, Uniform
    >>> # independent keys
    >>> Graph({"value": Shaped(Uniform(), 3), "time": Uniform()}).keys
    ('value', 'time')
    >>> # keys computed from other keys
    >>> generator = Graph(
    ...     {
    ...         "z": Shaped(Normal(), 4),
    ...         "x": Node(["z"], Affine(4, 8, seed=1), noise=Normal(std=0.1)),
    ...         "y": Node(["x", "z"], Affine(12, 1, seed=2)),
    ...     }
    ... )
    >>> batch = generator.generate((128,))
    >>> {key: tuple(value.shape) for key, value in batch.items()}
    {'z': (128, 4), 'x': (128, 8), 'y': (128, 1)}

    ```
    """

    def __init__(self, nodes: Mapping[str, Generator | Node | dict | float]) -> None:
        super().__init__()
        validate_isinstance(nodes, Mapping, name="nodes")
        validate_not_empty(nodes, name="nodes")
        resolved = {name: _resolve_node(node) for name, node in nodes.items()}
        self._nodes = {name: resolved[name] for name in _sort_nodes(resolved)}
        self.spec = _infer_specs(self._nodes)

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        data = {}
        for name, node in self._nodes.items():
            if isinstance(node, Generator):
                data[name] = generate_tensor(node, size, rng=stream.child(name), device=device)
                continue
            for parent in node.parents:
                shape = data[parent].shape
                if len(shape) != len(size) + 1 or shape[:-1] != size:
                    msg = (
                        f"The value of the parent {parent!r} of {name!r} has to have the shape "
                        f"(*{size}, d) (received {tuple(shape)})"
                    )
                    raise ValueError(msg)
            data[name] = node.compute(data, rng=stream.child(name))
        return data


def _infer_specs(nodes: Mapping[str, Generator | Node]) -> dict[str, Field]:
    r"""Describe the values of the nodes of a graph.

    Args:
        nodes: The nodes by name, parents before children.

    Returns:
        The description of each node.

    Raises:
        TypeError: if the operation of a node does not support the kind
            of its parents, or noise is added to an output that is not
            floating.
        ValueError: if the operation of a node does not support the
            shape of its parents.
    """
    specs: dict[str, Field] = {}
    for name, node in nodes.items():
        if isinstance(node, Generator):
            specs[name] = as_field(node.spec)
            continue
        specs[name] = node.infer(*[specs[parent] for parent in node.parents])
    return specs


def _resolve_node(value: object) -> Generator | Node:
    r"""Get a node from a node, a tensor generator, a configuration or a
    number.

    Args:
        value: The value.

    Returns:
        The node or the tensor generator.

    Raises:
        TypeError: if the value does not give a node or a tensor
            generator.
    """
    if not isinstance(value, Mapping):
        return value if isinstance(value, Node) else Generator.resolve_tensor(value)
    node = Component.resolve(value)
    if not isinstance(node, (Node, Generator)):
        msg = f"A node has to be a `Node` or a `Generator` (received {type(node).__name__})"
        raise TypeError(msg)
    return node


def _sort_nodes(nodes: Mapping[str, Generator | Node]) -> list[str]:
    r"""Sort the names of the nodes so that the parents come first.

    Among the nodes whose parents are sorted, the one that comes first
    in ``nodes`` comes first.

    Args:
        nodes: The nodes by name.

    Returns:
        The sorted names.

    Raises:
        ValueError: if a parent is unknown or the graph has a cycle.
    """
    parents = {
        name: set(node.parents) if isinstance(node, Node) else set() for name, node in nodes.items()
    }
    names = list(nodes)
    positions = {name: i for i, name in enumerate(names)}
    children: dict[str, list[str]] = {name: [] for name in names}
    for name, dependencies in parents.items():
        for parent in sorted(dependencies):
            if parent not in nodes:
                msg = f"The parent {parent!r} of {name!r} is not a node"
                raise ValueError(msg)
            children[parent].append(name)
    ready = [positions[name] for name, dependencies in parents.items() if not dependencies]
    heapq.heapify(ready)
    order = []
    while ready:
        name = names[heapq.heappop(ready)]
        order.append(name)
        for child in children[name]:
            parents[child].discard(name)
            if not parents[child]:
                heapq.heappush(ready, positions[child])
    if len(order) != len(nodes):
        cycle = sorted(set(nodes) - set(order))
        msg = f"The graph has a cycle. The nodes that cannot be sorted are {cycle}"
        raise ValueError(msg)
    return order
