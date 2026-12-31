r"""Contain the tensor generator that transforms the output of a tensor
generator."""

from __future__ import annotations

__all__ = ["Transform"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split
from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Transform(Generator):
    r"""Implement a tensor generator that applies a tensor transformer
    to the output of a tensor generator.

    Args:
        generator: A tensor generator or its configuration.
        transformer: A tensor transformer or its configuration.

    Raises:
        TypeError: if ``generator`` or ``transformer`` has not the right
            type.
        ValueError: at generation, if the transformer changes the
            shape of the tensor.

    Example usage:

    ```pycon

    >>> from startorch.core import Full
    >>> from startorch.tensor import Transform
    >>> from startorch.transformer import Unary
    >>> generator = Transform(generator=Full(-1.0), transformer=Unary("abs"))
    >>> generator.generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        generator: Generator | dict | float,
        transformer: TensorTransformer | dict,
    ) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        self._transformer = TensorTransformer.resolve(transformer)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["generator", "transformer"])
        output = self._transformer.transform(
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
