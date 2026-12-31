r"""Contain the tensor generator of the Gamma distribution."""

from __future__ import annotations

__all__ = ["Gamma"]

from typing import TYPE_CHECKING

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.random import kernels
from startorch.random.domains import DOMAINS
from startorch.tensor.base import sample_checked_parameters

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Gamma(Generator):
    r"""Implement a tensor generator that samples values from a Gamma
    distribution.

    The mean is ``concentration / rate``. Each parameter is a number, a
    tensor generator or the configuration of a tensor generator.

    Args:
        concentration: The concentration (shape), greater than 0.
        rate: The rate (inverse scale), greater than 0.

    Raises:
        TypeError: if ``concentration`` or ``rate`` does not give a tensor
            generator.
        ValueError: if a constant parameter is not finite or not greater
            than 0.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Gamma
    >>> generator = Gamma(concentration=2.0, rate=0.5)
    >>> generator
    Gamma(concentration=2.0, rate=0.5)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("float", ())

    def __init__(
        self,
        concentration: Generator | dict | float = 1.0,
        rate: Generator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._concentration = resolve(
            concentration, "concentration", DOMAINS["gamma"]["concentration"]
        )
        self._rate = resolve(rate, "rate", DOMAINS["gamma"]["rate"])

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        (concentration, rate), values = sample_checked_parameters(
            size,
            stream,
            device,
            "gamma",
            {"concentration": self._concentration, "rate": self._rate},
        )
        return kernels.gamma(size, concentration, rate, rng=values.torch(device))
