r"""Contain the helpers of the tensor generators: the base class of the
truncated laws, and the functions that resolve and sample their
parameters."""

from __future__ import annotations

import math

from startorch.core.generator import Full, Generator, generate_tensor
from startorch.core.rng import split
from startorch.utils.validation import (
    validate_all_finite,
    validate_integer,
    validate_ordered,
    validate_positive,
    validate_probability,
)

__all__ = [
    "BoundedGenerator",
    "resolve_bounds",
    "resolve_data",
    "resolve_int",
    "resolve_parameter",
    "resolve_probability",
    "sample_float",
    "sample_int",
    "sample_parameters",
]

from typing import TYPE_CHECKING, ClassVar, overload

import torch

from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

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
            validate_positive(torch.as_tensor(self._max_value._value, device="cpu"), "max_value")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        (*parameters, min_value, max_value), rng = sample_parameters(
            size, rng, **self._parameters, min_value=self._min_value, max_value=self._max_value
        )
        return self._law(*parameters, min_value=min_value, max_value=max_value, rng=rng)


def resolve_parameter(value: object, name: str, *, positive: bool = False) -> Generator:
    r"""Get the generator of a value parameter, such as a mean or a
    scale.

    A constant value is checked here. The values of another generator
    are checked when they are sampled.

    Args:
        value: A tensor generator, its configuration or a number.
        name: The name of the parameter.
        positive: If ``True``, a constant value has to be greater than
            0.

    Returns:
        The tensor generator.

    Raises:
        TypeError: if the value does not give a tensor generator.
        ValueError: if the value is constant and is not finite, or not
            greater than 0 while ``positive`` is ``True``.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import resolve_parameter
    >>> resolve_parameter(2.0, "std", positive=True)
    Full(value=2.0, dtype=None)

    ```
    """
    generator = Generator.resolve_tensor(value)
    if isinstance(generator, Full):
        tensor = torch.as_tensor(generator._value, device="cpu")
        if positive:
            validate_positive(tensor, name)
        validate_all_finite(tensor, name)
    return generator


def resolve_probability(value: object, name: str, *, positive: bool = False) -> Generator:
    r"""Get the generator of a probability.

    A constant value is checked here. The values of another generator
    are checked when they are sampled.

    Args:
        value: A tensor generator, its configuration or a number.
        name: The name of the parameter.
        positive: If ``True``, a constant value has to be greater than
            0.

    Returns:
        The tensor generator.

    Raises:
        TypeError: if the value does not give a tensor generator.
        ValueError: if the value is constant and is not in ``[0, 1]``,
            or is 0 while ``positive`` is ``True``.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import resolve_probability
    >>> resolve_probability(0.5, "prob")
    Full(value=0.5, dtype=None)

    ```
    """
    generator = resolve_parameter(value, name, positive=positive)
    if isinstance(generator, Full):
        validate_probability(torch.as_tensor(generator._value, device="cpu"), name)
    return generator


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


def resolve_int(value: object, name: str, *, low: int) -> Generator:
    r"""Get the generator of a structural integer, such as a period.

    A constant value is checked here. The values of another generator
    are checked by ``sample_int``.

    Args:
        value: A tensor generator, its configuration or a number.
        name: The name of the parameter.
        low: The minimum value (inclusive).

    Returns:
        The tensor generator.

    Raises:
        TypeError: if the value does not give a tensor generator.
        ValueError: if the value is constant and is not an integer or
            is lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import resolve_int
    >>> resolve_int(3, "period", low=1)
    Full(value=3, dtype=None)

    ```
    """
    generator = Generator.resolve_tensor(value)
    if isinstance(generator, Full):
        validate_integer(torch.as_tensor(generator._value, device="cpu"), name, low=low)
    return generator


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
    low: int,
) -> int:
    r"""Sample a structural integer, such as a period or a length.

    Args:
        generator: The generator of the value.
        rng: An optional random number generator.
        name: The name of the parameter.
        low: The minimum value (inclusive).

    Returns:
        The value.

    Raises:
        ValueError: if the value is not an integer or is lower than
            ``low``. Nothing is truncated or clamped.

    Example usage:

    ```pycon

    >>> from startorch.tensor.base import Full, sample_int
    >>> sample_int(Full(3), None, name="period", low=1)
    3

    ```
    """
    value = generate_tensor(generator, (1,), rng=rng)
    validate_integer(value, name, low=low)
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
    # ``Full`` draws no random number, so it does not need a stream.
    names = [
        name
        for name, generator in parameters.items()
        if generator is not None and not isinstance(generator, Full)
    ]
    streams = split(rng, [*names, "values"])
    values = [
        sample_float(generator, size, streams.get(name, rng))
        for name, generator in parameters.items()
    ]
    return values, streams["values"]
