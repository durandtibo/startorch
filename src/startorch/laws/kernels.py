r"""Contain the kernels of the Gaussian processes."""

from __future__ import annotations

__all__ = ["RBF", "Kernel", "Matern", "Periodic", "ProductKernel", "SumKernel"]

import math
from abc import ABC, abstractmethod
from typing import Any

import torch
from coola.validation import validate_finite, validate_gt
from typing_extensions import override

from startorch.core.component import Component


class Kernel(Component, ABC):
    r"""Define the base class of the stationary kernels: the covariance
    of two values only depends on the time between them.

    A child class implements ``correlation``.

    Args:
        length_scale: The time over which the values are dependent,
            greater than 0.
        variance: The variance of the values, greater than 0.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not finite and greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import RBF
    >>> RBF(variance=2.0)(torch.tensor([0.0]))
    tensor([2.])

    ```
    """

    def __init__(self, *, length_scale: float = 1.0, variance: float = 1.0) -> None:
        super().__init__()
        for name, value in (("length_scale", length_scale), ("variance", variance)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        self._length_scale = float(length_scale)
        self._variance = float(variance)

    def __call__(self, distance: torch.Tensor) -> torch.Tensor:
        r"""Compute the covariances.

        Args:
            distance: The non-negative times between two values.

        Returns:
            The covariances, of the shape of ``distance``.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.laws.kernels import Matern
        >>> Matern(nu=0.5)(torch.tensor([0.0]))
        tensor([1.])

        ```
        """
        return self._variance * self.correlation(distance)

    @abstractmethod
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        r"""Compute the correlations.

        Args:
            distance: The non-negative times between two values.

        Returns:
            The correlations, 1 at the distance 0.
        """


class RBF(Kernel):
    r"""Implement the squared exponential kernel:
    ``variance * exp(-d ** 2 / (2 * length_scale ** 2))``. It gives very
    smooth series.

    Args:
        length_scale: See ``Kernel``.
        variance: See ``Kernel``.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not finite and greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import RBF
    >>> RBF()(torch.tensor([0.0, 1.0]))
    tensor([1.0000, 0.6065])

    ```
    """

    @override
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * (distance / self._length_scale).square())


class Matern(Kernel):
    r"""Implement the Matern kernel of smoothness 0.5, 1.5 or 2.5.

    The smoothness 0.5 gives the exponential kernel of the Ornstein-Uhlenbeck
    process.

    Args:
        nu: The smoothness: 0.5, 1.5 or 2.5.
        length_scale: See ``Kernel``.
        variance: See ``Kernel``.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if ``nu`` is not supported or another argument is not
            finite and greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import Matern
    >>> Matern(nu=1.5)(torch.tensor([0.0, 1.0]))
    tensor([1.0000, 0.4834])

    ```
    """

    def __init__(
        self, *, nu: float = 1.5, length_scale: float = 1.0, variance: float = 1.0
    ) -> None:
        super().__init__(length_scale=length_scale, variance=variance)
        if nu not in (0.5, 1.5, 2.5):
            msg = f"`nu` has to be 0.5, 1.5 or 2.5 (received {nu})"
            raise ValueError(msg)
        self._nu = float(nu)

    @override
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        scaled = math.sqrt(2.0 * self._nu) * distance / self._length_scale
        polynomial: Any = {0.5: 1.0, 1.5: 1.0 + scaled, 2.5: 1.0 + scaled + scaled.square() / 3.0}[
            self._nu
        ]
        return polynomial * torch.exp(-scaled)


class Periodic(Kernel):
    r"""Implement the periodic kernel:
    ``variance * exp(-2 * sin(pi * d / period) ** 2 / length_scale ** 2)``.

    Args:
        period: The period, greater than 0.
        length_scale: The smoothness inside a period, greater than 0.
        variance: See ``Kernel``.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not finite and greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import Periodic
    >>> Periodic(period=2.0)(torch.tensor([0.0, 2.0]))
    tensor([1., 1.])

    ```
    """

    def __init__(
        self, *, period: float = 1.0, length_scale: float = 1.0, variance: float = 1.0
    ) -> None:
        super().__init__(length_scale=length_scale, variance=variance)
        validate_finite(period, name="period")
        validate_gt(period, 0, name="period")
        self._period = float(period)

    @override
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        sine = torch.sin(math.pi * distance / self._period) / self._length_scale
        return torch.exp(-2.0 * sine.square())


class SumKernel(Kernel):
    r"""Implement the sum of two kernels: the covariance of the sum of
    two independent processes.

    Args:
        left: The first kernel or its configuration.
        right: The second kernel or its configuration.

    Raises:
        TypeError: if an argument is not a kernel.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import RBF, Periodic, SumKernel
    >>> SumKernel(RBF(variance=2.0), Periodic())(torch.tensor([0.0]))
    tensor([3.])

    ```
    """

    def __init__(self, left: Kernel | dict, right: Kernel | dict) -> None:
        left, right = Kernel.resolve(left), Kernel.resolve(right)
        super().__init__(variance=left._variance + right._variance)
        self._left = left
        self._right = right

    @override
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        return (self._left(distance) + self._right(distance)) / self._variance


class ProductKernel(Kernel):
    r"""Implement the product of two kernels, such as a periodic series
    whose shape changes slowly.

    Args:
        left: The first kernel or its configuration.
        right: The second kernel or its configuration.

    Raises:
        TypeError: if an argument is not a kernel.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws.kernels import RBF, Periodic, ProductKernel
    >>> ProductKernel(RBF(variance=2.0), Periodic(variance=3.0))(torch.tensor([0.0]))
    tensor([6.])

    ```
    """

    def __init__(self, left: Kernel | dict, right: Kernel | dict) -> None:
        left, right = Kernel.resolve(left), Kernel.resolve(right)
        super().__init__(variance=left._variance * right._variance)
        self._left = left
        self._right = right

    @override
    def correlation(self, distance: torch.Tensor) -> torch.Tensor:
        return self._left.correlation(distance) * self._right.correlation(distance)
