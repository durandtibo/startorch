r"""Contain the generator of sine waves."""

from __future__ import annotations

__all__ = ["SineWave"]

from typing import TYPE_CHECKING

from startorch.core.rng import split
from startorch.tensor.base import TensorGenerator, resolve_parameter
from startorch.utils.tensor import sine_wave

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class SineWave(TensorGenerator):
    r"""Implement a tensor generator that computes ``amplitude *
    sin(2 * pi * frequency * value + phase)`` elementwise.

    Args:
        value: A tensor generator, or its configuration, of the input
            values (typically the time).
        frequency: A tensor generator or its configuration.
        phase: A tensor generator or its configuration.
        amplitude: A tensor generator or its configuration.

    Raises:
        TypeError: if an argument does not give a tensor generator.
        ValueError: if a constant ``frequency``, ``phase`` or
            ``amplitude`` is not finite.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange
    >>> from startorch.tensor import SineWave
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
        self._frequency = resolve_parameter(frequency, "frequency")
        self._phase = resolve_parameter(phase, "phase")
        self._amplitude = resolve_parameter(amplitude, "amplitude")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["value", "frequency", "phase", "amplitude"])
        value = self._value.generate(size, rng=streams["value"])
        frequency = self._frequency.generate(size, rng=streams["frequency"])
        phase = self._phase.generate(size, rng=streams["phase"])
        amplitude = self._amplitude.generate(size, rng=streams["amplitude"])
        return sine_wave(value, frequency, phase, amplitude)
