r"""Contain the generator that applies an operation to tensors."""

from __future__ import annotations

__all__ = ["Map"]

from typing import TYPE_CHECKING

from coola.validation import validate_not_empty

from startorch.core.generator import Generator, generate_tensor
from startorch.core.op import Op
from startorch.core.rng import split

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.utils.typing import Size


class Map(Generator):
    r"""Implement a generator of tensors that applies an operation to the
    tensors of other generators.

    Each generator is called with ``size`` and has its own random
    stream, named by its position.

    Args:
        op: An operation or its configuration. It has to keep the shape.
        generators: The generators of the inputs of the operation, in
            order: tensor generators, their configurations or numbers.

    Raises:
        TypeError: if ``op`` is not an operation or a generator does not
            give a tensor generator.
        ValueError: if there is no generator, the operation does not
            accept this number of inputs, or at generation if the
            operation changes the shape.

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
        self._generators = tuple(Generator.resolve_tensor(generator) for generator in generators)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        names = [str(i) for i in range(len(self._generators))]
        streams = split(rng, [*names, "op"])
        inputs = [
            generate_tensor(generator, size, rng=streams[name])
            for name, generator in zip(names, self._generators, strict=True)
        ]
        output = self._op.apply(*inputs, rng=streams["op"])
        if output.shape != size:
            msg = (
                f"The operation changed the shape: expected {size} but received "
                f"{tuple(output.shape)}"
            )
            raise ValueError(msg)
        return output
