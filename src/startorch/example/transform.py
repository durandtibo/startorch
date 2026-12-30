r"""Contain the example generator that transforms examples."""

from __future__ import annotations

__all__ = ["Transform"]

from typing import TYPE_CHECKING

from startorch.example.base import ExampleGenerator
from startorch.transformer.base import ExampleTransformer

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Transform(ExampleGenerator):
    r"""Implement an example generator that transforms the examples of a
    generator.

    Args:
        generator: An example generator or its configuration.
        transformer: An example transformer or its configuration.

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

    def __init__(
        self, generator: ExampleGenerator | dict, transformer: ExampleTransformer | dict
    ) -> None:
        super().__init__()
        self._generator = ExampleGenerator.resolve(generator)
        self._transformer = ExampleTransformer.resolve(transformer)

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        data = self._generator.generate(size, rng=rng)
        return self._transformer.transform(data, rng=rng)
