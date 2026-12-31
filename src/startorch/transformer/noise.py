r"""Contain the corruptions that add the values of a tensor
generator."""

from __future__ import annotations

__all__ = [
    "AdditiveNoise",
    "Drift",
]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.generator import Generator, generate_tensor
from startorch.transformer.corruption import _Corruption, _validate_floating

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream


def _generate_like(generator: Generator, like: torch.Tensor, stream: Stream) -> torch.Tensor:
    r"""Generate the values that are added to a value.

    Args:
        generator: The generator of the values.
        like: The value to corrupt.
        stream: The random stream of the values.

    Returns:
        A tensor with the shape, the data type and the device of
            ``like``.
    """
    values = generate_tensor(generator, like.shape, rng=stream, device=like.device)
    return values.to(dtype=like.dtype)


class AdditiveNoise(_Corruption):
    r"""Implement a transformer that adds the values of a tensor
    generator to a value.

    The generator is called with the shape of the value.

    Args:
        key: The key of the value to corrupt, a floating tensor.
        generator: A tensor generator, its configuration or a number.

    Raises:
        TypeError: if ``generator`` does not give a tensor generator.
        KeyError: at transformation, if ``key`` is missing.
        TypeError: at transformation, if the value is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import AdditiveNoise
    >>> from startorch.tensor import Normal
    >>> transformer = AdditiveNoise("x", Normal(std=0.1))
    >>> transformer.transform({"x": torch.ones(4)})
    {'x': tensor([...])}

    ```
    """

    def __init__(self, key: str, generator: Generator | dict | float) -> None:
        super().__init__(key, extra_key=None, exist_ok=False)
        self._generator = Generator.resolve_tensor(generator)

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, None]:
        _validate_floating(value, self._key)
        return value + _generate_like(self._generator, value, stream), None


class Drift(_Corruption):
    r"""Implement a transformer that adds a slow change over time to
    time series.

    The generator gives the increments of the drift: it is called with
    the shape of the value, and the cumulative sum of its values over
    time is added to the value. A constant gives a linear drift and a
    Normal generator a random walk.

    Args:
        key: The key of the value to corrupt, a floating tensor of
            shape ``(batch, seq, *feature)``.
        generator: The generator of the increments: a tensor generator,
            its configuration or a number.

    Raises:
        TypeError: if ``generator`` does not give a tensor generator.
        KeyError: at transformation, if ``key`` is missing.
        TypeError: at transformation, if the value is not floating.
        ValueError: at transformation, if the value has less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Drift
    >>> transformer = Drift("x", 0.5)
    >>> transformer.transform({"x": torch.zeros(2, 4)})
    {'x': tensor([[0.5000, 1.0000, 1.5000, 2.0000],
            [0.5000, 1.0000, 1.5000, 2.0000]])}

    ```
    """

    def __init__(self, key: str, generator: Generator | dict | float) -> None:
        super().__init__(key, extra_key=None, exist_ok=False)
        self._generator = Generator.resolve_tensor(generator)

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, None]:
        _validate_floating(value, self._key)
        if value.ndim < 2:
            msg = (
                f"The value of {self._key!r} has to have the shape (batch, seq, *feature) "
                f"(received {tuple(value.shape)})"
            )
            raise ValueError(msg)
        increments = _generate_like(self._generator, value, stream)
        return value + increments.cumsum(dim=1), None
