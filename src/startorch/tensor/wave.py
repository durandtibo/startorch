r"""Contain the generator of sine waves."""

from __future__ import annotations

__all__ = ["SineWave"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split
from startorch.tensor.base import resolve_parameter
from startorch.utils.tensor import sine_wave

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class SineWave(Generator):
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
        value: Generator | dict | float,
        frequency: Generator | dict | float,
        phase: Generator | dict | float,
        amplitude: Generator | dict | float,
    ) -> None:
        super().__init__()
        self._value = Generator.resolve_tensor(value)
        self._frequency = resolve_parameter(frequency, "frequency")
        self._phase = resolve_parameter(phase, "phase")
        self._amplitude = resolve_parameter(amplitude, "amplitude")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["value", "frequency", "phase", "amplitude"])
        value = generate_tensor(self._value, size, rng=streams["value"])
        frequency = generate_tensor(self._frequency, size, rng=streams["frequency"])
        phase = generate_tensor(self._phase, size, rng=streams["phase"])
        amplitude = generate_tensor(self._amplitude, size, rng=streams["amplitude"])
        return sine_wave(value, frequency, phase, amplitude)
