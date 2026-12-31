r"""Contain the example generator of vector auto-regressive
processes."""

from __future__ import annotations

__all__ = ["VectorAutoRegressive"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import (
    validate_all_finite,
    validate_ndim,
    validate_noise_std,
    validate_stationary,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class VectorAutoRegressive(Generator):
    r"""Implement an example generator of vector auto-regressive
    processes of order 1, whose features drive each other.

    ``x[t] = coefficients @ x[t-1] + noise_std * e[t]`` with standard
    Normal values ``e``. The values before the first step are 0, and the
    first ``warmup`` steps are computed and discarded. The key ``value``
    has the shape ``(batch_size, seq_len, num_features)``. ``size`` is
    ``(batch_size, seq_len)``. The time steps are computed one by one in
    a Python loop. The coefficients have to give a stationary process:
    all their eigenvalues have a modulus lower than 1, otherwise the
    process diverges.

    Args:
        coefficients: The matrix of shape
            ``(num_features, num_features)``: the value ``(i, j)`` is the
            effect of the feature ``j`` on the next value of the feature
            ``i``. A tensor or nested lists.
        noise_std: The standard deviation of the noise.
        warmup: The number of steps computed and discarded before the
            output.

    Raises:
        TypeError: if ``noise_std`` is not a number or ``warmup`` is not
            an integer.
        ValueError: if ``coefficients`` is not a finite square matrix
            of a stationary process, ``noise_std`` or ``warmup`` is
            negative, or at generation if ``size`` does not have 2
            dimensions.

    Example usage:

    ```pycon

    >>> from startorch.example.timeseries import VectorAutoRegressive
    >>> generator = VectorAutoRegressive([[0.5, 0.4], [0.0, 0.5]])
    >>> generator.generate((2, 5))
    {'value': tensor([[[...]]])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(
        self,
        coefficients: torch.Tensor | Sequence[Sequence[float]],
        *,
        noise_std: float = 1.0,
        warmup: int = 100,
    ) -> None:
        super().__init__()
        matrix = to_data_tensor(coefficients).to(dtype=torch.float32, device="cpu", copy=True)
        validate_ndim(matrix, 2, "coefficients")
        if matrix.shape[0] != matrix.shape[1]:
            msg = f"`coefficients` has to be a square matrix (received {tuple(matrix.shape)})"
            raise ValueError(msg)
        validate_all_finite(matrix, "coefficients")
        validate_stationary(matrix, "coefficients")
        validate_finite(noise_std, name="noise_std")
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._coefficients = matrix
        self.spec = {ct.VALUE: Field("float", (self._coefficients.shape[-1],), time=True)}
        self._noise_std = validate_noise_std(noise_std)
        self._warmup = int(warmup)

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = size
        total = self._warmup + seq_len
        noise = self._noise_std * torch.randn(
            batch_size,
            total,
            self._coefficients.shape[0],
            generator=stream.torch(device),
            device=device,
        )
        coefficients = self._coefficients.to(noise)
        values = noise.clone()
        for t in range(1, total):
            values[:, t] += values[:, t - 1] @ coefficients.T
        return {ct.VALUE: values[:, self._warmup :]}
