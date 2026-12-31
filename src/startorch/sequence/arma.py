r"""Contain the generator of ARMA processes."""

from __future__ import annotations

__all__ = ["Arma"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator, generate_tensor
from startorch.utils.domain import REAL
from startorch.utils.validation import validate_stationary

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Arma(Generator):
    r"""Implement a sequence generator of auto-regressive moving-average
    (ARMA) processes.

    ``x[t] = sum(ar[i] * x[t-1-i]) + e[t] + sum(ma[j] * e[t-1-j])``
    where ``e`` is the noise: the first coefficient is the one of the
    previous step. The values and the noise before the first step are 0,
    and the first ``warmup`` steps are computed and discarded. The
    coefficients are the same for all the sequences and features.

    With auto-regressive coefficients, the time steps are computed one
    by one in a Python loop. The auto-regressive part has to be
    stationary: the spectral radius of its companion matrix has to be
    lower than 1, otherwise the process diverges.

    Args:
        ar: The auto-regressive coefficients, finite numbers. An empty
            sequence gives a moving-average process.
        ma: The moving-average coefficients, finite numbers.
        noise: A tensor generator, its configuration or a number, of the
            noise. ``None`` means a standard Normal noise. It is called
            with the size ``(batch_size, warmup + seq_len, *)``.
        warmup: The number of steps computed and discarded before the
            output.

    Raises:
        TypeError: if a coefficient is not a number or ``warmup`` is not
            an integer.
        ValueError: if a coefficient or a constant ``noise`` is not
            finite, ``ar`` does not give a stationary process, or
            ``warmup`` is negative.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arma
    >>> Arma(ma=[1.0], noise=1.0, warmup=0).generate((2, 4))
    tensor([[1., 2., 2., 2.],
            [1., 2., 2., 2.]])
    >>> Arma(ar=[0.5], noise=1.0, warmup=0).generate((1, 4))
    tensor([[1.0000, 1.5000, 1.7500, 1.8750]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(
        self,
        *,
        ar: Sequence[float] = (),
        ma: Sequence[float] = (),
        noise: Generator | dict | float | None = None,
        warmup: int = 100,
    ) -> None:
        super().__init__()
        self._ar = _validate_coefficients(ar, "ar")
        self._ma = _validate_coefficients(ma, "ma")
        if self._ar:
            validate_stationary(_make_companion_matrix(self._ar), "ar")
        self._noise = resolve(
            {"_target_": "startorch.tensor.Normal"} if noise is None else noise, "noise", REAL
        )
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._warmup = int(warmup)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        total = self._warmup + size[1]
        noise = generate_tensor(self._noise, (size[0], total, *size[2:]), rng=stream, device=device)
        values = noise.to(torch.get_default_dtype(), copy=True)
        for lag, coefficient in enumerate(self._ma[: max(total - 1, 0)], start=1):
            values[:, lag:] += coefficient * noise[:, :-lag]
        if self._ar:
            coefficients = values.new_tensor(self._ar)
            for t in range(1, total):
                order = min(len(self._ar), t)
                past = values[:, t - order : t].flip(1)
                values[:, t] += torch.tensordot(past, coefficients[:order], dims=([1], [0]))
        return values[:, self._warmup :]


def _validate_coefficients(values: Sequence[float], name: str) -> tuple[float, ...]:
    r"""Check the coefficients of a process.

    Args:
        values: The coefficients.
        name: The variable name.

    Returns:
        The coefficients as floats.

    Raises:
        TypeError: if a coefficient is not a number.
        ValueError: if a coefficient is not finite.
    """
    for value in values:
        validate_finite(value, name=name)
    return tuple(float(value) for value in values)


def _make_companion_matrix(coefficients: Sequence[float]) -> torch.Tensor:
    r"""Make the companion matrix of auto-regressive coefficients.

    Args:
        coefficients: The coefficients, at least one. The first one is
            the one of the previous step.

    Returns:
        The square matrix, on the CPU with the data type ``float64``.
            Its first row is the coefficients and the values below the
            diagonal are 1.
    """
    size = len(coefficients)
    matrix = torch.zeros(size, size, dtype=torch.float64, device="cpu")
    matrix[0] = torch.tensor(coefficients, dtype=torch.float64, device="cpu")
    matrix[1:, :-1] = torch.eye(size - 1, dtype=torch.float64, device="cpu")
    return matrix
