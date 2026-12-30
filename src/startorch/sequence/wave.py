r"""Contain the generator of sine waves."""

from __future__ import annotations

__all__ = ["SineWave"]

import math

import torch

from startorch.tensor.base import TensorGenerator


class SineWave(TensorGenerator):
    r"""Implement a sequence generator that computes ``amplitude *
    sin(2 * pi * frequency * value + phase)`` elementwise.

    Args:
        value: A tensor generator, or its configuration, of the input
            values (typically the time).
        frequency: A tensor generator or its configuration.
        phase: A tensor generator or its configuration.
        amplitude: A tensor generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange, SineWave
    >>> generator = SineWave(value=Arange(), frequency=0.25, phase=0.0, amplitude=1.0)
    >>> generator.generate((2, 4))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        value: TensorGenerator | dict | float,
        frequency: TensorGenerator | dict | float,
        phase: TensorGenerator | dict | float,
        amplitude: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._value = TensorGenerator.resolve(value)
        self._frequency = TensorGenerator.resolve(frequency)
        self._phase = TensorGenerator.resolve(phase)
        self._amplitude = TensorGenerator.resolve(amplitude)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        value = self._value.generate(size, rng=rng)
        frequency = self._frequency.generate(size, rng=rng)
        phase = self._phase.generate(size, rng=rng)
        amplitude = self._amplitude.generate(size, rng=rng)
        return torch.sin(2.0 * math.pi * frequency * value + phase) * amplitude
