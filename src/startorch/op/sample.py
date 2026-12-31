r"""Contain the operations that sample values from rates."""

from __future__ import annotations

__all__ = ["SampleExponential", "SamplePoisson"]

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from startorch import random
from startorch.core.op import Op

if TYPE_CHECKING:
    from collections.abc import Callable


class SampleExponential(Op):
    r"""Implement a operation that samples values from
    exponential distributions whose rates are the input values.

    The values have the default floating data type. They are drawn on
    the device of ``rng`` (the device of the input if ``rng`` is
    ``None``) and returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import SampleExponential
    >>> SampleExponential().apply(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    @override
    def _apply(self, *inputs: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
        (rate,) = inputs
        return _sample(random.exponential, rate, rng)


class SamplePoisson(Op):
    r"""Implement a operation that samples values from Poisson
    distributions whose rates are the input values.

    The values have the default floating data type. They are drawn on
    the device of ``rng`` (the device of the input if ``rng`` is
    ``None``) and returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import SamplePoisson
    >>> SamplePoisson().apply(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    @override
    def _apply(self, *inputs: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
        (rate,) = inputs
        return _sample(random.poisson, rate, rng)


def _sample(
    law: Callable[..., torch.Tensor], rate: torch.Tensor, rng: torch.Generator | None
) -> torch.Tensor:
    r"""Sample from a law on the device of ``rng`` and return the values
    on the device of the rates.

    Args:
        law: The function that samples the law. It takes the rates and
            the keyword argument ``rng``.
        rate: The rates.
        rng: An optional random number generator. ``None`` means the
            global generator of the device of ``rate``.

    Returns:
        The values, on the device of ``rate``.
    """
    # The laws create their values on the default device when ``rng`` is ``None``.
    with torch.device(rate.device if rng is None else rng.device):
        return law(rate, rng=rng).to(rate.device)
