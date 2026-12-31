r"""Contain the Gamma law and the laws that are sampled with it."""

from __future__ import annotations

__all__ = ["Beta", "Dirichlet", "Gamma", "InverseGamma", "StudentT"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.utils.domain import POSITIVE, REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Gamma(RejectionLaw):
    r"""Implement the Gamma law.

    Args:
        concentration: The shape parameter, greater than 0.
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Gamma
    >>> Gamma(concentration=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "rate": POSITIVE}

    def __init__(
        self,
        concentration: Parameter = 1.0,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration, rate=rate)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        concentration, rate = parameters
        return torch._standard_gamma(concentration, generator=generator) / rate

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, rate: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Gamma(concentration, rate, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)


class InverseGamma(RejectionLaw):
    r"""Implement the inverse Gamma law: the inverse of a value of the
    Gamma law, a common prior of a variance.

    Args:
        concentration: The shape parameter, greater than 0.
        rate: The rate of the Gamma law, which is the scale of this law,
            greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import InverseGamma
    >>> InverseGamma(concentration=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "rate": POSITIVE}

    def __init__(
        self,
        concentration: Parameter = 1.0,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration, rate=rate)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        concentration, rate = parameters
        return rate / torch._standard_gamma(concentration, generator=generator)

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, rate: torch.Tensor
    ) -> torch.Tensor:
        # the value that replaces the others gives a finite term, which is discarded
        inside = value.where(value > 0, 1.0)
        law = torch.distributions.InverseGamma(concentration, rate, validate_args=False)
        return law.log_prob(inside).where(value > 0, -torch.inf)


class Beta(RejectionLaw):
    r"""Implement the Beta law.

    Args:
        alpha: The first shape parameter, greater than 0.
        beta: The second shape parameter, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Beta
    >>> Beta(alpha=2.0, beta=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"alpha": POSITIVE, "beta": POSITIVE}

    def __init__(
        self,
        alpha: Parameter = 1.0,
        beta: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, alpha=alpha, beta=beta)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        concentration = torch.stack(parameters, dim=-1)
        return torch._sample_dirichlet(concentration, generator=generator)[..., 0]

    @override
    def log_prob(
        self, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Beta(alpha, beta, validate_args=False)
        return law.log_prob(value).where((value >= 0) & (value <= 1), -torch.inf)


class Dirichlet(RejectionLaw):
    r"""Implement the Dirichlet law: each value is a vector of probabilities.

    Args:
        concentration: The concentration of each category, greater than
            0, along the last dimension.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Dirichlet
    >>> Dirichlet([1.0, 1.0, 1.0]).sample(2, rng=1).shape
    torch.Size([2, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE}
    core_ndim: ClassVar[dict[str, int]] = {"concentration": 1}

    def __init__(
        self,
        concentration: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return variables["concentration"].shape[-1:]

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        del shape, device  # the parameter has the shape of the values
        return torch._sample_dirichlet(parameters[0], generator=generator)

    @override
    def log_prob(self, value: torch.Tensor, concentration: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Dirichlet(concentration, validate_args=False).log_prob(value)


class StudentT(RejectionLaw):
    r"""Implement the Student's t law.

    Args:
        df: The number of degrees of freedom, greater than 0.
        loc: The location.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import StudentT
    >>> StudentT(df=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE, "loc": REAL, "scale": POSITIVE}

    def __init__(
        self,
        df: Parameter,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, df=df, loc=loc, scale=scale)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        df, loc, scale = parameters
        normal = torch.randn(shape, generator=generator, device=device)
        chi2 = 2.0 * torch._standard_gamma(df / 2.0, generator=generator)
        return loc + scale * normal * (df / chi2).sqrt()

    @override
    def log_prob(
        self, value: torch.Tensor, df: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.StudentT(df, loc, scale, validate_args=False)
        return law.log_prob(value)
