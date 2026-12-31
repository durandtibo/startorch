r"""Contain the helpers of the tensor generators: the base class of the
truncated laws, and the functions that resolve and sample their
parameters."""

from __future__ import annotations

import math

from startorch.core.generator import Full, Generator, generate_tensor
from startorch.core.rng import split
from startorch.utils.validation import (
    validate_ordered,
)

__all__ = [
    "BoundedGenerator",
    "resolve_bounds",
    "resolve_data",
    "sample_checked_parameters",
    "sample_float",
    "sample_int",
    "sample_parameters",
]

from typing import TYPE_CHECKING, ClassVar, overload

import torch

from startorch import random
from startorch.random import DOMAINS, kernels
from startorch.utils.device import get_device
from startorch.utils.domain import POSITIVE_BOUND
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from startorch.utils.domain import Domain
    from startorch.utils.typing import Size


class BoundedGenerator(Generator):
    r"""Define the base class of the tensor generators of a law that can
    be truncated to an interval.

    At each call, the parameters, the bounds and the values of the law
    are drawn from separate random streams (``sample_parameters``), so
    how one of them is generated does not change the others. A child
    class stores its parameters in the attributes of the same names as
    the arguments of its constructor, as ``repr`` needs them. A child
    class of a law that only has positive values sets ``_positive`` to
    ``True``, so a constant ``max_value`` has to be greater than 0.

    Args:
        law: The function that samples the law. It takes the parameters
            and the keyword arguments ``min_value``, ``max_value`` and
            ``rng``.
        parameters: The generators of the parameters of the law, by
            name, in the order of the arguments of ``law``.
        min_value: The optional minimum value, a number, a tensor
            generator or its configuration.
        max_value: The optional maximum value.

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if a constant bound is ``nan``, if the constant
            minimum is higher than the constant maximum, or if the law
            is positive and the constant maximum is not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.random import exponential
    >>> from startorch.tensor.base import BoundedGenerator, Full
    >>> generator = BoundedGenerator(exponential, {"rate": Full(1.0)}, min_value=None, max_value=2.0)
    >>> generator.generate((2, 3)).shape
    torch.Size([2, 3])

    ```
    """

    _positive: ClassVar[bool] = False
    r"""``True`` if the law only has positive values."""

    def __init__(
        self,
        law: Callable[..., torch.Tensor],
        parameters: Mapping[str, Generator],
        *,
        min_value: Generator | dict | float | None,
        max_value: Generator | dict | float | None,
    ) -> None:
        super().__init__()
        self._law = law
        self._parameters = dict(parameters)
        self._min_value, self._max_value = resolve_bounds(min_value, max_value)
        if self._positive and isinstance(self._max_value, Full):
            POSITIVE_BOUND.check(torch.as_tensor(self._max_value._value, device="cpu"), "max_value")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        # a law of ``startorch.random`` has a kernel of the same name without checks
        name = getattr(self._law, "__name__", "")
        unbounded = self._min_value is None and self._max_value is None
        if unbounded and getattr(random, name, None) is self._law:
            parameters, rng = sample_checked_parameters(size, rng, name, self._parameters)
            return getattr(kernels, name)(size, *parameters, rng=rng)
        (*parameters, min_value, max_value), rng = sample_parameters(
            size, rng, **self._parameters, min_value=self._min_value, max_value=self._max_value
        )
        return self._law(*parameters, min_value=min_value, max_value=max_value, rng=rng)


def resolve_bounds(
    min_value: object,
    max_value: object,
    *,
    min_name: str = "min_value",
    max_name: str = "max_value",
) -> tuple[Generator | None, Generator | None]:
    r"""Get the generators of two ordered bounds.

    A bound that is not constant is checked when it is sampled. A
    missing bound is unbounded, and an infinite bound is valid.

    Args:
        min_value: A tensor generator, its configuration, a number or
            ``None``.
        max_value: A tensor generator, its configuration, a number or
            ``None``.
        min_name: The name of the minimum value.
        max_name: The name of the maximum value.

    Returns:
        The generators of the minimum and the maximum, or ``None``.

    Raises:
        TypeError: if a value does not give a tensor generator.
        ValueError: if a constant bound is ``nan``, or if both bounds
            are constant and the minimum is higher than the maximum.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import resolve_bounds
    >>> resolve_bounds(0.0, None)
    (Full(value=0.0, dtype=None), None)

    ```
    """
    low = Generator.resolve_optional(min_value)
    high = Generator.resolve_optional(max_value)
    validate_ordered(
        torch.as_tensor(low._value if isinstance(low, Full) else -math.inf, device="cpu"),
        torch.as_tensor(high._value if isinstance(high, Full) else math.inf, device="cpu"),
        min_name,
        max_name,
    )
    return low, high


def resolve_data(
    value: torch.Tensor | Sequence | Generator | dict | float,
) -> torch.Tensor | Generator:
    r"""Get a parameter that is stored data or a generator, such as a
    matrix.

    Args:
        value: A tensor (or nested lists), a tensor generator, its
            configuration or a number.

    Returns:
        A floating point copy of the data if ``value`` is a tensor, a
            list or a tuple, otherwise the tensor generator.

    Raises:
        TypeError: if the value is not data and does not give a tensor
            generator.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import resolve_data
    >>> resolve_data([1, 2])
    tensor([1., 2.])
    >>> resolve_data(2.0)
    Full(value=2.0, dtype=None)

    ```
    """
    if isinstance(value, (torch.Tensor, list, tuple)):
        data = to_data_tensor(value)
        if not data.is_floating_point():
            data = data.to(torch.get_default_dtype())
        return data.clone()
    return Generator.resolve_tensor(value)


@overload
def sample_float(generator: Generator, size: Size, rng: torch.Generator | None) -> torch.Tensor: ...


@overload
def sample_float(
    generator: Generator | None, size: Size, rng: torch.Generator | None
) -> torch.Tensor | None: ...


def sample_float(
    generator: Generator | None,
    size: Size,
    rng: torch.Generator | None,
) -> torch.Tensor | None:
    r"""Sample a parameter with the default floating data type.

    Args:
        generator: The generator of the parameter, or ``None``.
        size: The shape of the tensor to generate.
        rng: An optional random number generator.

    Returns:
        The parameter values, or ``None`` if ``generator`` is
            ``None``.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import Full, sample_float
    >>> sample_float(Full(1), (3,), None)
    tensor([1., 1., 1.])

    ```
    """
    if generator is None:
        return None
    return generate_tensor(generator, size, rng=rng).to(torch.get_default_dtype())


def sample_int(
    generator: Generator,
    rng: torch.Generator | None,
    *,
    name: str,
    domain: Domain,
) -> int:
    r"""Sample a structural integer, such as a period or a length.

    Args:
        generator: The generator of the value.
        rng: An optional random number generator.
        name: The name of the parameter.
        domain: The integers that the value can take.

    Returns:
        The value.

    Raises:
        ValueError: if the value is not in ``domain``. Nothing is
            truncated or clamped.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import Full, sample_int
    >>> from startorch.utils.domain import POSITIVE_INTEGER
    >>> sample_int(Full(3), None, name="period", domain=POSITIVE_INTEGER)
    3

    ```
    """
    if isinstance(generator, Full):
        # read on the CPU, which needs no synchronisation with the device
        value = torch.full((1,), generator._value, dtype=generator._dtype, device="cpu")
    else:
        value = generate_tensor(generator, (1,), rng=rng)
    domain.check(value, name)
    return int(value.item())


@overload
def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: Generator
) -> tuple[Sequence[torch.Tensor], torch.Generator]: ...


@overload
def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: Generator | None
) -> tuple[Sequence[torch.Tensor | None], torch.Generator]: ...


def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: Generator | None
) -> tuple[Sequence[torch.Tensor | None], torch.Generator]:
    r"""Sample the parameters of a law, each from its own random stream.

    The stream of a parameter is named by its keyword argument, so the
    values of a parameter, and the values of the law, do not depend on
    how the other parameters are generated.

    Args:
        size: The shape of the parameters.
        rng: An optional random number generator. One integer is drawn
            from it.
        **parameters: The generator of each parameter, or ``None``. The
            name ``values`` is reserved.

    Returns:
        The values of the parameters, in the order of the arguments
            (``None`` for a ``None`` generator), with the default
            floating data type, and the random number generator of the
            values of the law.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import Full, sample_parameters
    >>> (mean, std), rng = sample_parameters((3,), None, mean=Full(1.0), std=None)
    >>> mean
    tensor([1., 1., 1.])

    ```
    """
    streams = _split_parameters(rng, parameters)
    values = [
        sample_float(generator, size, streams.get(name, rng))
        for name, generator in parameters.items()
    ]
    return values, streams["values"]


def _split_parameters(
    rng: torch.Generator | None, parameters: Mapping[str, Generator | None]
) -> dict[str, torch.Generator]:
    r"""Make the random streams of the parameters of a law and of its
    values.

    Args:
        rng: An optional random number generator.
        parameters: The generator of each parameter, or ``None``, by
            name.

    Returns:
        The stream of ``values`` and of each parameter that draws random
            numbers: ``Full`` draws none, so it does not need a stream.
    """
    names = [
        name
        for name, generator in parameters.items()
        if generator is not None and not isinstance(generator, Full)
    ]
    return split(rng, [*names, "values"])


def sample_checked_parameters(
    size: Size,
    rng: torch.Generator | None,
    law: str,
    parameters: Mapping[str, Generator],
    *,
    relations: Callable[[dict[str, float | torch.Tensor]], None] | None = None,
    conditions: Callable[[dict[str, float | torch.Tensor]], list[torch.Tensor]] | None = None,
) -> tuple[list[float | torch.Tensor], torch.Generator]:
    r"""Sample the parameters of a law and check them, for a kernel of
    the law.

    A constant parameter (``Full``) was checked when its generator was
    built, so it is returned as a number, without a tensor. The other
    parameters are sampled as ``sample_parameters`` does, and all their
    checks are combined in one reduction, so there is at most one
    synchronisation with the device.

    Args:
        size: The shape of the parameters.
        rng: An optional random number generator. One integer is drawn
            from it.
        law: The name of the law in ``DOMAINS``.
        parameters: The generator of each parameter, by name, in the
            order of the arguments of the law.
        relations: A function that raises a ``ValueError`` if the
            values of the parameters are not consistent with each other.
            It is only called to explain a failed check.
        conditions: A function that returns the conditions of
            ``relations`` as boolean tensors with no dimension.

    Returns:
        The values of the parameters, in the order of the arguments, and
            the random number generator of the values of the law.

    Raises:
        ValueError: if a generated parameter does not have the shape
            ``size``, is not in its domain or does not satisfy the
            relations.

    Example usage:

    ```pycon

    >>> from startorch.core import Full
    >>> from startorch.tensor.base import sample_checked_parameters
    >>> values, rng = sample_checked_parameters((3,), None, "exponential", {"rate": Full(2)})
    >>> values
    [2.0]

    ```
    """
    streams = _split_parameters(rng, parameters)
    values: dict[str, float | torch.Tensor] = {}
    generated: dict[str, torch.Tensor] = {}
    for name, generator in parameters.items():
        if isinstance(generator, Full):
            values[name] = _to_number(generator)
            continue
        value = sample_float(generator, size, streams[name]).to(get_device(rng))
        if value.shape != tuple(size):
            msg = f"Incorrect shape of `{name}`: {tuple(value.shape)} instead of {tuple(size)}"
            raise ValueError(msg)
        values[name] = generated[name] = value
    if generated:
        checks = [DOMAINS[law][name].contains(value) for name, value in generated.items()]
        if conditions is not None:
            checks += conditions(values)
        if not torch.stack(checks).all():
            # find the first failed check to explain it
            for name, value in generated.items():
                DOMAINS[law][name].check(value, name)
            if relations is not None:
                relations(values)
            msg = f"The parameters of the law {law!r} are not consistent"
            raise ValueError(msg)
    return list(values.values()), streams["values"]


def _to_number(generator: Full) -> float:
    r"""Get the value of a constant parameter as a number.

    Args:
        generator: The constant generator.

    Returns:
        The value rounded to the default floating data type, as the
            generator would give it.
    """
    value = torch.full((), generator._value, dtype=generator._dtype, device="cpu")
    return value.to(torch.get_default_dtype()).item()
