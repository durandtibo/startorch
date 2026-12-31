r"""Contain the tensor generator of the Pareto distribution."""

from __future__ import annotations

from typing import ClassVar

__all__ = ["Pareto"]

import torch

from startorch.core.domain import resolve
from startorch.core.generator import Full, Generator
from startorch.random import pareto
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator
from startorch.utils.validation import validate_ordered


class Pareto(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a Pareto
    distribution.

    The values are greater or equal to ``scale``. Each parameter is a
    number, a tensor generator or the configuration of a tensor
    generator. The distribution is truncated if ``min_value`` or
    ``max_value`` is given.

    Args:
        concentration: The concentration (tail index), greater than 0.
        scale: The scale (the minimum value of the law), greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value, greater or equal to
            ``scale``.

    Raises:
        TypeError: if a parameter or a bound does not give a tensor
            generator.
        ValueError: if a constant parameter is not finite or not greater
            than 0, if the bounds are not valid or if a constant
            ``max_value`` is lower than a constant ``scale``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Pareto
    >>> generator = Pareto(concentration=2.0, max_value=10.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        concentration: Generator | dict | float = 1.0,
        scale: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._concentration = resolve(
            concentration, "concentration", DOMAINS["pareto"]["concentration"]
        )
        self._scale = resolve(scale, "scale", DOMAINS["pareto"]["scale"])
        super().__init__(
            pareto,
            {"concentration": self._concentration, "scale": self._scale},
            min_value=min_value,
            max_value=max_value,
        )
        if isinstance(self._scale, Full) and isinstance(self._max_value, Full):
            validate_ordered(
                torch.as_tensor(self._scale._value, device="cpu"),
                torch.as_tensor(self._max_value._value, device="cpu"),
                "scale",
                "max_value",
            )
