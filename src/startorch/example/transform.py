r"""Contain the example generator that transforms examples."""

from __future__ import annotations

__all__ = ["Transform"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_batch
from startorch.core.rng import split
from startorch.core.transformer import Transformer

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Transform(Generator):
    r"""Implement an example generator that transforms the examples of a
    generator.

    Args:
        generator: An example generator or its configuration.
        transformer: An example transformer or its configuration.

    Raises:
        TypeError: if ``generator`` is not an example generator or
            ``transformer`` is not an example transformer.
        ValueError: at generation, if the shape of a value of the
            output does not start with ``size``.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, Transform
    >>> from startorch.transformer import Unary
    >>> from startorch.transformer.example import Apply
    >>> generator = Transform(
    ...     Fields({"a": -1.0}), Apply(Unary("abs"), input_key="a", output_key="b")
    ... )
    >>> generator.generate((2,))
    {'a': tensor([-1., -1.]), 'b': tensor([1., 1.])}

    ```
    """

    def __init__(self, generator: Generator | dict, transformer: Transformer | dict) -> None:
        super().__init__()
        self._generator = Generator.resolve_batch(generator)
        self._transformer = Transformer.resolve(transformer)
        self.keys = self._transformer.out_keys(self._generator.keys or ())

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, ["generator", "transformer"])
        data = generate_batch(self._generator, size, rng=streams["generator"])
        output = self._transformer.transform(data, rng=streams["transformer"])
        for key, value in output.items():
            if value.shape[: len(size)] != size:
                msg = (
                    f"The shape of the value of {key!r} has to start with {size} "
                    f"(received {tuple(value.shape)})"
                )
                raise ValueError(msg)
        return output
