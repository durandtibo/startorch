r"""Contain the tensor generator that transforms the output of a tensor
generator."""

from __future__ import annotations

__all__ = ["Transform"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.op import Op
from startorch.core.rng import split

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Transform(Generator):
    r"""Implement a tensor generator that applies a operation
    to the output of a tensor generator.

    Args:
        generator: A tensor generator or its configuration.
        transformer: A operation or its configuration.

    Raises:
        TypeError: if ``generator`` or ``transformer`` has not the right
            type.
        ValueError: at generation, if the transformer changes the
            shape of the tensor.

    Example usage:

    ```pycon

    >>> from startorch.core import Full
    >>> from startorch.tensor import Transform
    >>> from startorch.op import Abs
    >>> generator = Transform(generator=Full(-1.0), transformer=Abs())
    >>> generator.generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        generator: Generator | dict | float,
        transformer: Op | dict,
    ) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        self._transformer = Op.resolve(transformer)
        self._transformer.check_num_inputs(1)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["generator", "transformer"])
        output = self._transformer.apply(
            generate_tensor(self._generator, size, rng=streams["generator"]),
            rng=streams["transformer"],
        )
        if output.shape != size:
            msg = (
                f"The transformer changed the shape: expected {size} but received "
                f"{tuple(output.shape)}"
            )
            raise ValueError(msg)
        return output
