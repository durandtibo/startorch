r"""Contain the Gaussian process."""

from __future__ import annotations

__all__ = ["GaussianProcess"]

import math
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_gt
from typing_extensions import override

from startorch.core.expr import repeat_over_time
from startorch.core.law import Law
from startorch.laws.kernels import RBF, Kernel
from startorch.utils.domain import REAL, Domain
from startorch.utils.linalg import cholesky_ex

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Context, Expr
    from startorch.core.stream import Stream
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class GaussianProcess(Law):
    r"""Implement a Gaussian process observed at regular times.

    The values have a time axis, and the values of all the steps of a
    series are drawn jointly, from a Normal law whose covariance is given
    by the kernel. A shorter series is the start of a longer one. The
    covariance is factorized on the CPU in ``float64``, so the cost grows
    as the cube of the length.

    ``log_prob`` gives, for each step, the log density of the value given
    the earlier ones, so the sum over the steps is the log density of the
    series.

    Args:
        kernel: The kernel or its configuration. ``None`` means ``RBF()``.
        mean: The mean of the series, constant over time or with a time
            axis.
        noise_std: The standard deviation of the independent noise of each
            step, non-negative. A positive value keeps the covariance
            well conditioned.
        step: The time between two steps, greater than 0.
        shape: The event shape of the values of a step, one independent
            series for each element. ``None`` means the shape of
            ``mean``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if the
            covariance is not positive definite, which a larger
            ``noise_std`` solves.

    Example usage:

    ```pycon

    >>> from startorch.laws import GaussianProcess
    >>> from startorch.laws.kernels import Matern
    >>> process = GaussianProcess(Matern(length_scale=5.0))
    >>> process.sample(4, length=20, rng=1).shape
    torch.Size([4, 20])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"mean": REAL}

    def __init__(
        self,
        kernel: Kernel | dict | None = None,
        mean: Parameter = 0.0,
        *,
        noise_std: float = 1e-3,
        step: float = 1.0,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        validate_finite(step, name="step")
        validate_gt(step, 0, name="step")
        self._kernel = RBF() if kernel is None else Kernel.resolve(kernel)
        self._noise_std = float(noise_std)
        self._step = float(step)
        super().__init__(shape=shape, time=True, mean=mean)

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        aligned = repeat_over_time(values, variables, context)
        event = self.event_shape(variables)
        length = aligned.length
        mean = self.cast(aligned.values["mean"])
        missing = len(event) - (mean.ndim - 2)
        mean = mean.reshape(*mean.shape[:2], *[1] * missing, *mean.shape[2:])
        self._check_values([mean])
        noise = self.noise(
            (context.num_examples, length, *event),
            generator=context.generator(stream),
            device=context.device,
        )
        return self.transform(noise, mean)

    @override
    def log_density(
        self,
        value: torch.Tensor,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
    ) -> torch.Tensor:
        mean = self.cast(repeat_over_time(values, variables, context).values["mean"])
        missing = value.ndim - mean.ndim
        mean = mean.reshape(*mean.shape[:2], *[1] * missing, *mean.shape[2:])
        self._check_values([mean])
        return self.log_prob(value, mean.expand_as(value))

    @override
    def log_prob(self, value: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        r"""Compute the log density of each step given the earlier ones.

        Args:
            value: The series, of shape
                ``(num_examples, length, *event)``.
            mean: The mean, which broadcasts to ``value``.

        Returns:
            The log densities, of the shape of ``value``.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws import GaussianProcess
        >>> GaussianProcess().log_prob(torch.zeros(1, 2), torch.zeros(1, 2)).shape
        torch.Size([1, 2])

        ```
        """
        num_examples, length, *event = value.shape
        factor = self._factorize(length)
        residual = (value - mean).movedim(1, 0).reshape(length, num_examples * math.prod(event))
        white = torch.linalg.solve_triangular(factor, residual.cpu().double(), upper=False)
        scale = factor.diagonal().log().unsqueeze(1)
        density = -0.5 * white.square() - scale - 0.5 * math.log(2.0 * math.pi)
        density = density.reshape(length, num_examples, *event).movedim(0, 1)
        return density.to(value.dtype).to(value.device)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        num_examples, length, *event = shape
        # uniform values drawn step by step, so a shorter series is the start of a longer
        # one, which ``torch.randn`` does not guarantee
        uniform = torch.rand(
            (length, num_examples, *event),
            generator=generator,
            dtype=torch.float64,
            device=device,
        ).clamp(min=torch.finfo(torch.float64).eps / 2)
        return torch.special.ndtri(uniform).to(torch.get_default_dtype()).movedim(0, 1)

    @override
    def transform(self, noise: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
        num_examples, length, *event = noise.shape
        factor = self._factorize(length).to(noise.dtype).to(noise.device)
        white = noise.movedim(1, 0).reshape(length, num_examples * math.prod(event))
        series = (factor @ white).reshape(length, num_examples, *event).movedim(0, 1)
        return mean + series

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        args = super()._get_repr_args()
        args.pop("time", None)
        return args

    def _factorize(self, length: int) -> torch.Tensor:
        r"""Compute the Cholesky factor of the covariance of a series.

        Args:
            length: The number of steps.

        Returns:
            The lower triangular factor, on the CPU in ``float64``.

        Raises:
            ValueError: if the covariance is not positive definite.
        """
        times = torch.arange(length, dtype=torch.float64, device="cpu") * self._step
        covariance = self._kernel((times.unsqueeze(1) - times.unsqueeze(0)).abs())
        covariance.diagonal().add_(self._noise_std**2)
        factor, info = cholesky_ex(covariance)
        if info.item():
            msg = (
                "The covariance of the Gaussian process is not positive definite: "
                "increase `noise_std`"
            )
            raise ValueError(msg)
        return factor
