r"""Contain the transformers that sample values from rates."""

from __future__ import annotations

__all__ = ["SampleExponential", "SamplePoisson"]

from typing import TYPE_CHECKING

import torch

from startorch import random
from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Callable


class SampleExponential(TensorTransformer):
    r"""Implement a tensor transformer that samples values from
    exponential distributions whose rates are the input values.

    The values have the default floating data type. They are drawn on
    the device of ``rng`` (the device of the input if ``rng`` is
    ``None``) and returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import SampleExponential
    >>> SampleExponential().transform(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return _sample(random.exponential, tensor, rng)


class SamplePoisson(TensorTransformer):
    r"""Implement a tensor transformer that samples values from Poisson
    distributions whose rates are the input values.

    The values have the default floating data type. They are drawn on
    the device of ``rng`` (the device of the input if ``rng`` is
    ``None``) and returned on the device of the input.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import SamplePoisson
    >>> SamplePoisson().transform(torch.tensor([1.0, 2.0]))
    tensor([...])

    ```
    """

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        return _sample(random.poisson, tensor, rng)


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
