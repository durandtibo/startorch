r"""Contain the generator that applies an operation to tensors."""

from __future__ import annotations

__all__ = ["Map"]

from dataclasses import replace
from typing import TYPE_CHECKING

from coola.validation import validate_not_empty

from startorch.core.field import as_field
from startorch.core.generator import Generator, generate_tensor
from startorch.core.op import Op

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Map(Generator):
    r"""Implement a generator of tensors that applies an operation to the
    tensors of other generators.

    Each generator is called with ``size`` and has its own random
    stream, named by its position. All the inputs have to have the same
    shape, which can have feature dimensions after ``size``, and the
    output keeps it.

    Args:
        op: An operation or its configuration. It has to keep the shape.
        generators: The generators of the inputs of the operation, in
            order: tensor generators, their configurations or numbers.

    Raises:
        TypeError: if ``op`` is not an operation or a generator does not
            give a tensor generator.
        ValueError: if there is no generator, the operation does not
            accept this number of inputs, or at generation if the
            inputs have different shapes or the operation changes the
            shape.

    Example usage:

    ```pycon

    >>> from startorch.compose import Map
    >>> from startorch.op import Add
    >>> Map(Add(), [1.0, 2.0]).generate((3,))
    tensor([3., 3., 3.])

    ```
    """

    def __init__(self, op: Op | dict, generators: Sequence[Generator | dict | float]) -> None:
        super().__init__()
        self._op = Op.resolve(op)
        validate_not_empty(generators, name="generators")
        self._op.check_num_inputs(len(generators))
        if self._op.num_outputs != 1:
            msg = (
                f"`op` has to have one output (received {type(self._op).__qualname__} with "
                f"{self._op.num_outputs})"
            )
            raise ValueError(msg)
        self._generators = tuple(Generator.resolve_tensor(generator) for generator in generators)
        fields = [as_field(generator.spec) for generator in self._generators]
        output = self._op.infer(*fields)
        # the values keep the feature shape of the inputs
        shapes = {field.shape for field in fields}
        self.spec = replace(output, shape=shapes.pop() if len(shapes) == 1 else ())

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        names = [str(i) for i in range(len(self._generators))]
        inputs = [
            generate_tensor(generator, size, rng=stream.child(name), device=device)
            for name, generator in zip(names, self._generators, strict=True)
        ]
        shape = inputs[0].shape
        if any(value.shape != shape for value in inputs):
            msg = (
                "The inputs have to have the same shape (received "
                f"{[tuple(value.shape) for value in inputs]})"
            )
            raise ValueError(msg)
        output = self._op.apply(*inputs, rng=stream.child("op"))
        if output.shape != shape:
            msg = (
                f"The operation changed the shape: expected {tuple(shape)} but received "
                f"{tuple(output.shape)}"
            )
            raise ValueError(msg)
        return output
