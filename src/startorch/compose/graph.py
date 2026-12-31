r"""Contain the generator of the keys of a directed acyclic graph."""

from __future__ import annotations

__all__ = ["Graph", "Node"]

import heapq
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_not_empty

from startorch import constants as ct
from startorch.core.component import Component
from startorch.core.field import Field, as_field, as_fields, concat_fields
from startorch.core.generator import Generator, generate_batch, generate_tensor
from startorch.core.op import Op
from startorch.core.stream import Stream
from startorch.utils.mask import find_real_steps

if TYPE_CHECKING:
    from startorch.utils.typing import Size

# the name of the stream of the sources, which no node is expected to use
_SOURCES = "__sources__"


class Node(Component):
    r"""Define a node of a ``Graph`` that is computed from other keys.

    The values of the parents are given to the operation, in the order
    of ``parents``: an operation of one input receives their
    concatenation on the last dimension (the value itself if there is
    one parent), and an operation of several inputs one tensor for each
    parent. The noise, if any, is added to the first output.

    Args:
        parents: The names of the parents, at least one.
        op: An operation or its configuration.
        noise: An optional tensor generator, its configuration or a
            number. It is called with the shape of the first output of
            the operation.
        extra: The names of the other outputs of an operation with
            several outputs.

    Raises:
        TypeError: if ``parents`` or ``extra`` is not a list or a tuple
            of strings, or ``op`` or ``noise`` has not the right type.
        ValueError: if there is no parent, a name of ``extra`` is
            repeated, or the operation does not accept this number of
            parents or does not have one output for each name.

    Example usage:

    ```pycon

    >>> from startorch.compose import Node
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
        *,
        extra: Sequence[str] = (),
    ) -> None:
        validate_isinstance(parents, (list, tuple), name="parents")
        validate_not_empty(parents, name="parents")
        for parent in parents:
            validate_isinstance(parent, str, name="parent")
        validate_isinstance(extra, (list, tuple), name="extra")
        for name in extra:
            validate_isinstance(name, str, name="extra")
        if len(set(extra)) != len(extra):
            msg = f"The names of `extra` have to be different (received {list(extra)})"
            raise ValueError(msg)
        self._parents = tuple(parents)
        self._op = Op.resolve(op)
        if self._op.num_inputs != 1:
            self._op.check_num_inputs(len(self._parents))
        if self._op.num_outputs != 1 + len(extra):
            msg = (
                f"{type(self._op).__qualname__} has {self._op.num_outputs} output(s), so `extra` "
                f"needs {self._op.num_outputs - 1} name(s) (received {list(extra)})"
            )
            raise ValueError(msg)
        self._noise = Generator.resolve_optional(noise)
        self._extra = tuple(extra)

    @property
    def parents(self) -> tuple[str, ...]:
        r"""The names of the parents."""
        return self._parents

    @property
    def extra(self) -> tuple[str, ...]:
        r"""The names of the other outputs."""
        return self._extra

    def infer(self, *fields: Field) -> tuple[Field, ...]:
        r"""Describe the outputs of the node from the description of its
        parents.

        Args:
            *fields: The description of each parent.

        Returns:
            The description of each output.

        Raises:
            TypeError: if the operation does not support the kind of the
                parents, or there is noise and the first output is not
                floating.
            ValueError: if the operation does not support the shape of
                the parents.

        Example usage:

        ```pycon

        >>> from startorch.core import Field
        >>> from startorch.compose import Node
        >>> from startorch.op import Affine
        >>> node = Node(parents=["a", "b"], op=Affine(in_size=3, out_size=1, seed=1))
        >>> node.infer(Field("float", (1,)), Field("float", (2,)))
        (Field(kind='float', shape=(1,), time=None),)

        ```
        """
        if self._op.num_inputs == 1:
            fields = (concat_fields(fields),)
        output = self._op.infer(*fields)
        outputs = output if isinstance(output, tuple) else (output,)
        if self._noise is not None and outputs[0].kind not in (None, "float"):
            msg = f"Noise cannot be added to an output of kind {outputs[0].kind!r}"
            raise TypeError(msg)
        return outputs

    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> tuple[torch.Tensor, ...]:
        r"""Compute the outputs of the node from the values of its
        parents.

        Args:
            values: The values of the parents, by name.
            rng: The source of randomness, see ``Stream.from_rng``. The
                operation and the noise have their own random streams.

        Returns:
            The value of each output.

        Raises:
            KeyError: if a parent is missing.
            TypeError: if there is noise and the first output of the
                operation is not floating.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.compose import Node
        >>> from startorch.op import Affine
        >>> node = Node(parents=["a", "b"], op=Affine(in_size=3, out_size=1, seed=1))
        >>> (value,) = node.compute({"a": torch.ones(4, 1), "b": torch.ones(4, 2)})
        >>> value.shape
        torch.Size([4, 1])

        ```
        """
        inputs = [values[parent] for parent in self._parents]
        if self._op.num_inputs == 1 and len(inputs) > 1:
            inputs = [torch.cat(inputs, dim=-1)]
        stream = Stream.from_rng(rng)
        output = self._op.apply(*inputs, rng=stream.child("mechanism"))
        outputs = output if isinstance(output, tuple) else (output,)
        if self._noise is None:
            return outputs
        first = outputs[0]
        if not first.is_floating_point():
            msg = f"Noise cannot be added to an output of data type {first.dtype}"
            raise TypeError(msg)
        noise = generate_tensor(
            self._noise, first.shape, rng=stream.child("noise"), device=first.device
        )
        return (first + noise.to(dtype=first.dtype), *outputs[1:])


class Graph(Generator):
    r"""Implement a generator of batches whose keys are the variables of a
    directed acyclic graph.

    The ``sources``, which are generators of batches, give the first
    keys. Each item of ``nodes`` then gives a key: a tensor generator,
    called with ``size``, or a ``Node``, computed from the values of its
    parents. The nodes are generated in an order where the parents come
    first, with ties broken by their position in ``nodes``.

    A node whose name is one of its own parents **overwrites** the key
    of a source: it reads the value of the source, and the other nodes
    that have this parent read its output. If the batch has a padding
    mask and the key has a time axis, only the real steps are changed.

    A node that creates a key reads parents of shape ``(*size, d)``; a
    parent of shape ``size`` counts as one feature, ``(*size, 1)``. A
    node that overwrites a key reads the values as they are, and so
    does every node for the padding mask.

    Each source and each node has its own random stream, named by its
    position for a source and by its key for a node, so adding a node
    does not change the values of the others. A dependency on the
    previous time step is not supported: it needs a sequence generator.

    Args:
        nodes: The nodes by name: tensor generators, ``Node`` objects,
            their configurations or numbers.
        sources: The generators of batches that start the batch, or
            their configurations.
        outputs: The keys to keep, in the order of the output. ``None``
            keeps every key.

    Raises:
        TypeError: if ``nodes`` is not a mapping, a node is neither a
            tensor generator nor a ``Node``, a source is not a
            generator of batches, or the operation of a node does not
            support the kind of its parents.
        KeyError: if two sources, extra outputs or nodes give the same
            key.
        ValueError: if there is no node and no source, a parent or an
            output is unknown, the graph has a cycle, the padding mask
            is overwritten or the operation of a node does not support
            the shape of its parents. At generation, if the parents of a
            node do not have supported shapes.

    Example usage:

    ```pycon

    >>> from startorch.compose import Graph, Node
    >>> from startorch.example.tabular import Friedman1Regression
    >>> from startorch.op import Affine
    >>> from startorch.tensor import Normal, Shaped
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
    >>> # a new key computed from the keys of a dataset
    >>> generator = Graph(
    ...     {"cost": Node(["target"], Affine(1, 1, seed=2))},
    ...     sources=[Friedman1Regression()],
    ...     outputs=["feature", "cost"],
    ... )
    >>> list(generator.generate((8,)))
    ['feature', 'cost']

    ```
    """

    def __init__(
        self,
        nodes: Mapping[str, Generator | Node | dict | float] | None = None,
        *,
        sources: Sequence[Generator | dict] = (),
        outputs: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if nodes is not None:
            validate_isinstance(nodes, Mapping, name="nodes")
        validate_isinstance(sources, (list, tuple), name="sources")
        if not nodes and not sources:
            msg = "`nodes` or `sources` has to have at least one item"
            raise ValueError(msg)
        self._sources = tuple(Generator.resolve_batch(source) for source in sources)
        specs: dict[str, Field] = {}
        for source in self._sources:
            fields = as_fields(source.spec)
            duplicated = sorted(set(specs).intersection(fields))
            if duplicated:
                msg = f"Duplicated keys: {duplicated}"
                raise KeyError(msg)
            specs.update(fields)
        resolved = {name: _resolve_node(node) for name, node in (nodes or {}).items()}
        producers = _find_producers(resolved, tuple(specs))
        self._nodes = {
            name: resolved[name] for name in _sort_nodes(resolved, producers, tuple(specs))
        }
        self._source_keys = tuple(specs)
        for name, node in self._nodes.items():
            _add_specs(specs, name, node, overwrite=name in self._source_keys)
        self._outputs = None if outputs is None else _validate_outputs(outputs, tuple(specs))
        self.spec = specs if self._outputs is None else {key: specs[key] for key in self._outputs}

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        data: dict[str, torch.Tensor] = {}
        specs: dict[str, Field] = {}
        for i, source in enumerate(self._sources):
            rng = stream.child(_SOURCES).child(str(i))
            data.update(generate_batch(source, size, rng=rng, device=device))
            specs.update(as_fields(source.spec))
        mask = data.get(ct.MASK)
        for name, node in self._nodes.items():
            if isinstance(node, Generator):
                data[name] = generate_tensor(node, size, rng=stream.child(name), device=device)
                continue
            overwrite = name in self._source_keys
            values = _read_parents(data, name, node, size, overwrite=overwrite)
            outputs = node.compute(values, rng=stream.child(name))
            if overwrite and mask is not None and specs[name].time is not False:
                outputs = _keep_padding(mask, data[name], outputs, name)
            data.update(zip((name, *node.extra), outputs, strict=True))
        if self._outputs is not None:
            return {key: data[key] for key in self._outputs}
        return data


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


def _validate_outputs(outputs: Sequence[str], keys: tuple[str, ...]) -> tuple[str, ...]:
    r"""Check the keys that a graph keeps.

    Args:
        outputs: The keys to keep.
        keys: The keys of the graph.

    Returns:
        The keys to keep.

    Raises:
        TypeError: if ``outputs`` is not a list or a tuple.
        ValueError: if a key is unknown or repeated.
    """
    validate_isinstance(outputs, (list, tuple), name="outputs")
    unknown = [key for key in outputs if key not in keys]
    if unknown:
        msg = f"Unknown outputs: {unknown}. The keys of the graph are {list(keys)}"
        raise ValueError(msg)
    if len(set(outputs)) != len(outputs):
        msg = f"The `outputs` have to be different (received {list(outputs)})"
        raise ValueError(msg)
    return tuple(outputs)


def _find_producers(
    nodes: Mapping[str, Generator | Node], source_keys: tuple[str, ...]
) -> dict[str, str]:
    r"""Find the node that gives each key, and check the names.

    Args:
        nodes: The nodes by name.
        source_keys: The keys of the sources.

    Returns:
        The name of the node of each key that a node gives.

    Raises:
        KeyError: if a key is given twice, or a node has the name of a
            key of a source and does not read it.
        ValueError: if a node overwrites the padding mask.
    """
    producers = {name: name for name in nodes}
    for name, node in nodes.items():
        if name in source_keys:
            if not isinstance(node, Node) or name not in node.parents:
                msg = (
                    f"The key {name!r} is given by a source. A node that overwrites it has to "
                    "have it as parent"
                )
                raise KeyError(msg)
            if name == ct.MASK:
                msg = f"The padding mask {ct.MASK!r} cannot be overwritten"
                raise ValueError(msg)
        for key in node.extra if isinstance(node, Node) else ():
            if key in producers or key in source_keys:
                msg = f"Duplicated keys: [{key!r}]"
                raise KeyError(msg)
            producers[key] = name
    return producers


def _sort_nodes(
    nodes: Mapping[str, Generator | Node],
    producers: Mapping[str, str],
    source_keys: tuple[str, ...] = (),
) -> list[str]:
    r"""Sort the names of the nodes so that the parents come first.

    Among the nodes whose parents are sorted, the one that comes first
    in ``nodes`` comes first. A parent that only a source gives is
    already available, and so is the value of the source that a node
    overwrites.

    Args:
        nodes: The nodes by name.
        producers: The name of the node of each key that a node gives.
            The other parents have to be keys of the sources.
        source_keys: The keys of the sources.

    Returns:
        The sorted names.

    Raises:
        ValueError: if the graph has a cycle. The unknown parents are
            checked by ``_add_specs``.
    """
    parents = {
        name: {
            producers[parent]
            for parent in node.parents
            if parent in producers and not (parent == name and name in source_keys)
        }
        if isinstance(node, Node)
        else set()
        for name, node in nodes.items()
    }
    names = list(nodes)
    positions = {name: i for i, name in enumerate(names)}
    children: dict[str, list[str]] = {name: [] for name in names}
    for name, dependencies in parents.items():
        for parent in sorted(dependencies):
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


def _add_specs(
    specs: dict[str, Field], name: str, node: Generator | Node, *, overwrite: bool
) -> None:
    r"""Add the description of the keys of a node.

    Args:
        specs: The descriptions of the keys that are available. They are
            modified.
        name: The name of the node.
        node: The node.
        overwrite: ``True`` if the node overwrites the key of a source.

    Raises:
        ValueError: if a parent is unknown, or the operation does not
            support the shape of the parents.
        TypeError: if the operation does not support the kind of the
            parents, or noise is added to an output that is not
            floating.
    """
    if isinstance(node, Generator):
        specs[name] = as_field(node.spec)
        return
    fields = []
    for parent in node.parents:
        if parent not in specs:
            msg = f"The parent {parent!r} of {name!r} is not a key of the graph"
            raise ValueError(msg)
        field = specs[parent]
        if not overwrite and parent != ct.MASK and field.shape == ():
            field = Field(field.kind, (1,), field.time)
        fields.append(field)
    specs.update(zip((name, *node.extra), node.infer(*fields), strict=True))


def _read_parents(
    data: Mapping[str, torch.Tensor], name: str, node: Node, size: Size, *, overwrite: bool
) -> dict[str, torch.Tensor]:
    r"""Get the values of the parents of a node.

    Args:
        data: The values that are available.
        name: The name of the node.
        node: The node.
        size: The size of the batch.
        overwrite: ``True`` if the node overwrites the key of a source.

    Returns:
        The values of the parents, by name. A node that creates a key
            gets values of shape ``(*size, d)``.

    Raises:
        ValueError: if a parent of a new key does not have the shape
            ``size`` or ``(*size, d)``, or the parents of an overwritten
            key do not have the same number of dimensions.
    """
    values = {parent: data[parent] for parent in node.parents}
    if overwrite:
        if len({value.ndim for parent, value in values.items() if parent != ct.MASK}) > 1:
            shapes = {parent: tuple(value.shape) for parent, value in values.items()}
            msg = f"The parents of {name!r} have to have the same number of dimensions ({shapes})"
            raise ValueError(msg)
        return values
    for parent, value in values.items():
        if parent == ct.MASK:
            continue  # the padding mask is given as it is to the operation
        if value.shape == size:
            values[parent] = value.unsqueeze(-1)
        elif value.ndim != len(size) + 1 or value.shape[:-1] != size:
            msg = (
                f"The value of the parent {parent!r} of {name!r} has to have the shape "
                f"{size} or (*{size}, d) (received {tuple(value.shape)})"
            )
            raise ValueError(msg)
    return values


def _keep_padding(
    mask: torch.Tensor, original: torch.Tensor, outputs: tuple[torch.Tensor, ...], name: str
) -> tuple[torch.Tensor, ...]:
    r"""Change the real steps only of an overwritten value.

    The boolean extra outputs are flags of the changes, so they are
    ``False`` on the padding.

    Args:
        mask: The padding mask of the batch.
        original: The value before the node.
        outputs: The outputs of the node: the new value, then the extra
            outputs.
        name: The key of the value.

    Returns:
        The outputs.

    Raises:
        TypeError: if the mask is not boolean or the data type changes.
        ValueError: if the mask does not have the shape of the value or
            the shape changes.
    """
    real = find_real_steps(mask, original, name)
    if real is None:
        return outputs
    value, *extra = outputs
    if value.shape != original.shape:
        msg = (
            f"A node that overwrites {name!r} in padded sequences cannot change its shape "
            f"(from {tuple(original.shape)} to {tuple(value.shape)})"
        )
        raise ValueError(msg)
    if value.dtype != original.dtype:
        msg = (
            f"A node that overwrites {name!r} in padded sequences cannot change its data type "
            f"(from {original.dtype} to {value.dtype})"
        )
        raise TypeError(msg)
    flags = []
    for item in extra:
        steps = None
        if item.dtype == torch.bool and item.ndim >= 2:
            steps = find_real_steps(mask, item, name)
        flags.append(item if steps is None else item & steps)
    return (torch.where(real, value, original), *flags)
