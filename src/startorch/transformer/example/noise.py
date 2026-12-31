r"""Contain the corruptions that add the values of a tensor
generator."""

from __future__ import annotations

__all__ = [
    "AdditiveNoise",
    "Drift",
]

import torch

from startorch.tensor.base import TensorGenerator
from startorch.transformer.example.corruption import _Corruption, _validate_floating


def _generate_like(
    generator: TensorGenerator, like: torch.Tensor, rng: torch.Generator | None
) -> torch.Tensor:
    r"""Generate the values that are added to a value.

    Args:
        generator: The generator of the values.
        like: The value to corrupt.
        rng: An optional random number generator. ``None`` means the
            global generator of the device of ``like``.

    Returns:
        A tensor with the shape, the data type and the device of
            ``like``.
    """
    # The generators create their values on the default device when ``rng`` is ``None``.
    with torch.device(like.device if rng is None else rng.device):
        values = generator.generate(like.shape, rng=rng)
    return values.to(device=like.device, dtype=like.dtype)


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
    >>> from startorch.transformer.example import AdditiveNoise
    >>> from startorch.tensor import Normal
    >>> transformer = AdditiveNoise("x", Normal(std=0.1))
    >>> transformer.transform({"x": torch.ones(4)})
    {'x': tensor([...])}

    ```
    """

    def __init__(self, key: str, generator: TensorGenerator | dict | float) -> None:
        super().__init__(key, extra_key=None, exist_ok=False)
        self._generator = TensorGenerator.resolve(generator)

    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, None]:
        del real  # unused: part of the signature of the base class
        _validate_floating(value, self._key)
        return value + _generate_like(self._generator, value, rng), None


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
    >>> from startorch.transformer.example import Drift
    >>> transformer = Drift("x", 0.5)
    >>> transformer.transform({"x": torch.zeros(2, 4)})
    {'x': tensor([[0.5000, 1.0000, 1.5000, 2.0000],
            [0.5000, 1.0000, 1.5000, 2.0000]])}

    ```
    """

    def __init__(self, key: str, generator: TensorGenerator | dict | float) -> None:
        super().__init__(key, extra_key=None, exist_ok=False)
        self._generator = TensorGenerator.resolve(generator)

    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, None]:
        del real  # unused: part of the signature of the base class
        _validate_floating(value, self._key)
        if value.ndim < 2:
            msg = (
                f"The value of {self._key!r} has to have the shape (batch, seq, *feature) "
                f"(received {tuple(value.shape)})"
            )
            raise ValueError(msg)
        increments = _generate_like(self._generator, value, rng)
        return value + increments.cumsum(dim=1), None
