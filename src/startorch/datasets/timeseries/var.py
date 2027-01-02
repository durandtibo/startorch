r"""Contain the vector auto-regressive processes."""

from __future__ import annotations

__all__ = ["VectorAutoRegressive"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant
from startorch.datasets.base import DatasetModel
from startorch.laws import Normal
from startorch.processes import Scan, prev
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import (
    validate_all_finite,
    validate_ndim,
    validate_noise_std,
    validate_stationary,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class VectorAutoRegressive(DatasetModel):
    r"""Implement vector auto-regressive processes of order 1, whose
    features drive each other.

    ``x[t] = coefficients @ x[t-1] + noise_std * e[t]`` with standard
    Normal values ``e``. The values before the first step are 0, and the
    first ``warmup`` steps are computed and discarded. The key ``value``
    has the shape ``(num_examples, length, num_features)``. The time
    steps are computed one by one in a Python loop. The coefficients
    have to give a stationary process: all their eigenvalues have a
    modulus lower than 1, otherwise the process diverges.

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
            of a stationary process, or ``noise_std`` or ``warmup`` is
            negative.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import VectorAutoRegressive
    >>> dataset = VectorAutoRegressive([[0.5, 0.4], [0.0, 0.5]])
    >>> dataset.sample(2, sizes={"time": 5}, rng=1)
    {'value': tensor([[[...]]])}

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "target"}

    def __init__(
        self,
        coefficients: torch.Tensor | Sequence[Sequence[float]],
        *,
        noise_std: float = 1.0,
        warmup: int = 100,
    ) -> None:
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
        super().__init__(
            coefficients=matrix, noise_std=validate_noise_std(noise_std), warmup=int(warmup)
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        matrix = self._args["coefficients"].to(torch.get_default_dtype())
        num_features = len(matrix)
        noise = float(self._args["noise_std"]) * Normal(shape=(num_features,))
        variables = {
            ct.VALUE: Scan(
                init={"value": torch.zeros(num_features, device="cpu")},
                step={"value": prev("value") @ Constant(matrix.T) + noise},
                output="value",
                warmup=self._args["warmup"],
            )
        }
        return variables, [ct.VALUE]
