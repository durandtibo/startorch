r"""Contain the example generator of the keys of a directed acyclic
graph."""

from __future__ import annotations

__all__ = ["DAG", "Node"]

import heapq
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_not_empty

from startorch.base import Configurable
from startorch.core.rng import split
from startorch.example.base import ExampleGenerator
from startorch.mechanism.base import Mechanism
from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Node(Configurable):
    r"""Define a node of a ``DAG`` that is computed from other nodes.

    The values of the parents are concatenated on their last dimension,
    in the order of ``parents``, and given to the mechanism. The noise,
    if any, is added to its output.

    Args:
        parents: The names of the parents, at least one.
        mechanism: A mechanism or its configuration.
        noise: An optional tensor generator, its configuration or a
            number. It is called with the shape of the output of the
            mechanism.

    Raises:
        TypeError: if ``parents`` is not a list or a tuple of strings,
            or ``mechanism`` or ``noise`` has not the right type.
        ValueError: if there is no parent.

    Example usage:

    ```pycon

    >>> from startorch.example import Node
    >>> from startorch.mechanism import Linear
    >>> node = Node(parents=["z"], mechanism=Linear(in_size=4, out_size=2))
    >>> node.parents
    ('z',)

    ```
    """

    def __init__(
        self,
        parents: Sequence[str],
        mechanism: Mechanism | dict,
        noise: TensorGenerator | dict | float | None = None,
    ) -> None:
        validate_isinstance(parents, (list, tuple), name="parents")
        validate_not_empty(parents, name="parents")
        for parent in parents:
            validate_isinstance(parent, str, name="parent")
        self._parents = tuple(parents)
        self._mechanism = Mechanism.resolve(mechanism)
        self._noise = TensorGenerator.resolve_optional(noise)

    @property
    def parents(self) -> tuple[str, ...]:
        r"""The names of the parents."""
        return self._parents

    def compute(
        self, values: Mapping[str, torch.Tensor], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        r"""Compute the value of the node from the values of its parents.

        Args:
            values: The values of the parents, by name. Each one has
                the shape ``(*size, d)``.
            rng: An optional random number generator. The mechanism
                and the noise have their own random streams.

        Returns:
            The value of the node, of shape ``(*size, out_size)``.

        Raises:
            KeyError: if a parent is missing.
            TypeError: if there is noise and the output of the
                mechanism is not floating.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.example import Node
        >>> from startorch.mechanism import Linear
        >>> node = Node(parents=["a", "b"], mechanism=Linear(in_size=3, out_size=1))
        >>> node.compute({"a": torch.ones(4, 1), "b": torch.ones(4, 2)}).shape
        torch.Size([4, 1])

        ```
        """
        inputs = torch.cat([values[parent] for parent in self._parents], dim=-1)
        streams = split(rng, ["mechanism", "noise"])
        output = self._mechanism.apply(inputs, rng=streams["mechanism"])
        if self._noise is None:
            return output
        if not output.is_floating_point():
            msg = f"Noise cannot be added to an output of data type {output.dtype}"
            raise TypeError(msg)
        noise = self._noise.generate(output.shape, rng=streams["noise"])
        return output + noise.to(device=output.device, dtype=output.dtype)


class DAG(ExampleGenerator):
    r"""Implement an example generator that creates the keys of a
    directed acyclic graph.

    A node is a tensor generator (a root), called with ``size``, or a
    ``Node``, computed from the values of its parents. The value of a
    parent has the shape ``(*size, d)``: use ``startorch.tensor.Shaped``
    to give a root a feature dimension. The nodes are generated in an
    order where the parents come first, with ties broken by name, so
    the order of the mapping does not change the data.

    A dependency on the previous time step is not supported: it needs a
    sequence generator. A latent key is removed with
    ``startorch.transformer.example.Remove``.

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

    >>> from startorch.example import DAG, Node
    >>> from startorch.mechanism import Linear
    >>> from startorch.tensor import Normal, Shaped
    >>> generator = DAG(
    ...     {
    ...         "z": Shaped(Normal(), 4),
    ...         "x": Node(["z"], Linear(4, 8, seed=1), noise=Normal(std=0.1)),
    ...         "y": Node(["x", "z"], Linear(12, 1, seed=2)),
    ...     }
    ... )
    >>> batch = generator.generate((128,))
    >>> {key: tuple(value.shape) for key, value in batch.items()}
    {'z': (128, 4), 'x': (128, 8), 'y': (128, 1)}

    ```
    """

    def __init__(self, nodes: Mapping[str, TensorGenerator | Node | dict | float]) -> None:
        super().__init__()
        validate_isinstance(nodes, Mapping, name="nodes")
        validate_not_empty(nodes, name="nodes")
        resolved = {name: _resolve_node(node) for name, node in nodes.items()}
        self._nodes = {name: resolved[name] for name in _sort_nodes(resolved)}

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        streams = split(rng, list(self._nodes))
        data = {}
        for name, node in self._nodes.items():
            if isinstance(node, TensorGenerator):
                data[name] = node.generate(size, rng=streams[name])
                continue
            for parent in node.parents:
                shape = data[parent].shape
                if len(shape) != len(size) + 1 or shape[:-1] != size:
                    msg = (
                        f"The value of the parent {parent!r} of {name!r} has to have the shape "
                        f"(*{size}, d) (received {tuple(shape)})"
                    )
                    raise ValueError(msg)
            data[name] = node.compute(data, rng=streams[name])
        return data


def _resolve_node(value: object) -> TensorGenerator | Node:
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
        return value if isinstance(value, Node) else TensorGenerator.resolve(value)
    node = Configurable.resolve(value)
    if not isinstance(node, (Node, TensorGenerator)):
        msg = f"A node has to be a `Node` or a `TensorGenerator` (received {type(node).__name__})"
        raise TypeError(msg)
    return node


def _sort_nodes(nodes: Mapping[str, TensorGenerator | Node]) -> list[str]:
    r"""Sort the names of the nodes so that the parents come first.

    Among the nodes whose parents are sorted, the smallest name comes
    first.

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
    children = {name: [] for name in nodes}
    for name, names in parents.items():
        for parent in sorted(names):
            if parent not in nodes:
                msg = f"The parent {parent!r} of {name!r} is not a node"
                raise ValueError(msg)
            children[parent].append(name)
    ready = [name for name, names in parents.items() if not names]
    heapq.heapify(ready)
    order = []
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for child in children[name]:
            parents[child].discard(name)
            if not parents[child]:
                heapq.heappush(ready, child)
    if len(order) != len(nodes):
        cycle = sorted(set(nodes) - set(order))
        msg = f"The graph has a cycle. The nodes that cannot be sorted are {cycle}"
        raise ValueError(msg)
    return order
