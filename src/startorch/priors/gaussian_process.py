r"""Contain the prior over Gaussian processes with random kernels."""

from __future__ import annotations

__all__ = ["GaussianProcessPrior"]

from typing import TYPE_CHECKING, Any

from coola.validation import validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.laws import GaussianProcess
from startorch.laws.kernels import RBF, Kernel, Matern, Periodic, ProductKernel, SumKernel
from startorch.priors.base import Prior
from startorch.priors.utils import draw_int, draw_uniform, validate_bounds

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class GaussianProcessPrior(Prior):
    r"""Implement a prior over time series: Gaussian processes whose
    kernel is drawn from a grammar of kernels.

    The kernel is a squared exponential, Matern or periodic kernel,
    combined with up to ``max_terms - 1`` other ones, each by a sum or a
    product. A task returns ``'value'``, and its kernel is in the
    representation of the model.

    Args:
        max_terms: The maximum number of kernels of a task, at least 1.
        length_scale: The bounds of the length scales, greater than 0.
        period: The bounds of the periods, greater than 0.
        variance: The bounds of the variances, greater than 0.
        noise_std: The bounds of the standard deviation of the noise of
            the observations, greater than 0.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid or ``max_terms`` is lower
            than 1.

    Example usage:

    ```pycon

    >>> from startorch.priors import GaussianProcessPrior
    >>> task = GaussianProcessPrior().sample(seed=1)
    >>> task.sample(4, sizes={"time": 32}, rng=1)["value"].shape
    torch.Size([4, 32])

    ```
    """

    def __init__(
        self,
        *,
        max_terms: int = 3,
        length_scale: Sequence[float] = (1.0, 20.0),
        period: Sequence[float] = (4.0, 32.0),
        variance: Sequence[float] = (0.1, 2.0),
        noise_std: Sequence[float] = (0.05, 0.5),
    ) -> None:
        super().__init__()
        validate_int(max_terms, name="max_terms")
        validate_ge(max_terms, 1, name="max_terms")
        self._max_terms = int(max_terms)
        self._length_scale = validate_bounds(length_scale, low=0.0, name="length_scale")
        self._period = validate_bounds(period, low=0.0, name="period")
        self._variance = validate_bounds(variance, low=0.0, name="variance")
        self._noise_std = validate_bounds(noise_std, low=0.0, name="noise_std")
        for name, bounds in (
            ("length_scale", self._length_scale),
            ("period", self._period),
            ("variance", self._variance),
            ("noise_std", self._noise_std),
        ):
            validate_gt(bounds[0], 0, name=name)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "max_terms": self._max_terms,
            "length_scale": self._length_scale,
            "period": self._period,
            "variance": self._variance,
            "noise_std": self._noise_std,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        kernel = self._draw_kernel(generator)
        for _ in range(draw_int(1, self._max_terms, generator) - 1):
            operation = SumKernel if draw_int(0, 1, generator) else ProductKernel
            kernel = operation(kernel, self._draw_kernel(generator))
        noise_std = draw_uniform(*self._noise_std, generator)
        return Model({"value": GaussianProcess(kernel, noise_std=noise_std)})

    def _draw_kernel(self, generator: torch.Generator) -> Kernel:
        r"""Draw a kernel that is not a combination.

        Args:
            generator: The random number generator, on the CPU.

        Returns:
            The kernel.
        """
        kind = draw_int(0, 2, generator)
        kwargs = {
            "length_scale": draw_uniform(*self._length_scale, generator),
            "variance": draw_uniform(*self._variance, generator),
        }
        if kind == 0:
            return RBF(**kwargs)
        if kind == 1:
            return Matern(**kwargs)
        # the length scale of a periodic kernel is relative to its period
        kwargs["length_scale"] = 1.0
        return Periodic(period=draw_uniform(*self._period, generator), **kwargs)
