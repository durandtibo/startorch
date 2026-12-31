r"""Contain the operations that sample values from rates."""

from __future__ import annotations

__all__ = ["SampleExponential", "SamplePoisson"]

from dataclasses import replace
from typing import TYPE_CHECKING

from typing_extensions import override

from startorch import random
from startorch.core.op import Op

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

    from startorch.core.field import Field
    from startorch.core.stream import Stream


class SampleExponential(Op):
    r"""Implement a operation that samples values from exponential
    distributions whose rates are the input values.

    The values have the default floating data type. They are drawn and
    returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import SampleExponential
    >>> SampleExponential().apply(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (rate,) = inputs
        return _sample(random.exponential, rate, stream)

    @override
    def _infer(self, *fields: Field) -> Field:
        return replace(fields[0], kind="float")


class SamplePoisson(Op):
    r"""Implement a operation that samples values from Poisson
    distributions whose rates are the input values.

    The values have the default floating data type. They are drawn and
    returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import SamplePoisson
    >>> SamplePoisson().apply(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (rate,) = inputs
        return _sample(random.poisson, rate, stream)

    @override
    def _infer(self, *fields: Field) -> Field:
        return replace(fields[0], kind="float")


def _sample(law: Callable[..., torch.Tensor], rate: torch.Tensor, stream: Stream) -> torch.Tensor:
    r"""Sample from a law on the device of the rates.

    Args:
        law: The function that samples the law. It takes the rates and
            the keyword argument ``rng``.
        rate: The rates.
        stream: The random stream.

    Returns:
        The values, on the device of ``rate``.
    """
    # The laws create their values on the device of their generator.
    return law(rate, rng=stream.torch(rate.device))
