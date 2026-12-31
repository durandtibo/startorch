r"""Contain the base class of the tensor generators and the constant
generator."""

from __future__ import annotations

import math
import numbers

from startorch.core.rng import split
from startorch.utils.validation import (
    resolve_dtype,
    validate_all_finite,
    validate_integer,
    validate_ordered,
    validate_positive,
    validate_probability,
    validate_size,
)

__all__ = [
    "BoundedGenerator",
    "Full",
    "TensorGenerator",
    "resolve_bounds",
    "resolve_data",
    "resolve_int",
    "resolve_parameter",
    "resolve_probability",
    "sample_float",
    "sample_int",
    "sample_parameters",
]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Self, overload

import torch
from coola.validation import validate_isinstance

from startorch.base import Configurable
from startorch.utils.device import get_device
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from startorch.utils.typing import Size


class TensorGenerator(Configurable, ABC):
    r"""Define the base class of the tensor generators.

    A child class implements ``_generate``. ``generate`` checks the
    size first, so a child receives a tuple of non-negative integers
    with at least ``_min_ndim`` dimensions.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Uniform
    >>> generator = Uniform()
    >>> generator
    Uniform(low=0.0, high=1.0)
    >>> generator.generate((4, 12))
    tensor([[...]])

    ```
    """

    _min_ndim: ClassVar[int] = 0
    r"""The minimum number of dimensions of ``size``."""

    def _get_repr_args(self) -> dict[str, Any]:
        return {
            key: value._value if type(value) is Full and value._dtype is None else value
            for key, value in super()._get_repr_args().items()
        }

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        r"""Generate a tensor.

        Args:
            size: The shape of the tensor to generate.
            rng: An optional random number generator.

        Returns:
            A tensor of shape ``size`` that belongs to the caller.

        Raises:
            TypeError: if ``size`` is not a tuple or a list of
                integers.
            ValueError: if a dimension is negative or ``size`` has not
                enough dimensions.

        Example usage:

        ```pycon

        >>> from startorch.tensor import Uniform
        >>> Uniform().generate((4, 12))
        tensor([[...]])

        ```
        """
        return self._generate(validate_size(size, min_ndim=self._min_ndim), rng=rng)

    @abstractmethod
    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        r"""Generate a tensor of a checked size.

        Args:
            size: The shape of the tensor to generate.
            rng: An optional random number generator.

        Returns:
            A tensor of shape ``size`` that belongs to the caller.
        """

    @classmethod
    def resolve(cls, value: object) -> Self:
        r"""Get a tensor generator from a generator, a configuration or a
        number.

        Args:
            value: A tensor generator, a configuration with the key
                ``_target_``, or a number to build a constant
                generator (a Python or NumPy real number).

        Returns:
            The tensor generator.

        Raises:
            TypeError: if the value is a ``bool`` or does not give an
                instance of this class.

        Example usage:

        ```pycon

        >>> from startorch.tensor import TensorGenerator
        >>> TensorGenerator.resolve(2.0)
        Full(value=2.0, dtype=None)

        ```
        """
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            value = Full(value)
        return super().resolve(value)

    @classmethod
    def resolve_optional(cls, value: object) -> Self | None:
        r"""Get a tensor generator from an optional value.

        Args:
            value: ``None``, or a value accepted by ``resolve``.

        Returns:
            The tensor generator, or ``None`` if ``value`` is ``None``.

        Raises:
            TypeError: if the value is not ``None`` and is not accepted
                by ``resolve``.

        Example usage:

        ```pycon

        >>> from startorch.tensor import TensorGenerator
        >>> TensorGenerator.resolve_optional(None)

        ```
        """
        return None if value is None else cls.resolve(value)


class Full(TensorGenerator):
    r"""Implement a tensor generator that fills a tensor with a value.

    It draws no random number.

    Args:
        value: The value: a number or a ``bool``.
        dtype: The data type or its name. ``None`` means the data type
            inferred by torch from the value.

    Raises:
        TypeError: if ``value`` is not a number or ``dtype`` is not a
            data type.
        ValueError: if ``value`` cannot be represented by ``dtype``:
            an integer or ``bool`` data type has to keep the value, and
            a floating data type has to keep a finite value finite.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Full
    >>> generator = Full(42)
    >>> generator
    Full(value=42, dtype=None)
    >>> generator.generate((2, 6))
    tensor([[42, 42, 42, 42, 42, 42],
            [42, 42, 42, 42, 42, 42]])

    ```
    """

    def __init__(
        self, value: bool | float | numbers.Real, *, dtype: torch.dtype | str | None = None
    ) -> None:
        super().__init__()
        validate_isinstance(value, numbers.Real, name="value")
        if not isinstance(value, bool):
            value = int(value) if isinstance(value, numbers.Integral) else float(value)
        self._value = value
        self._dtype = None if dtype is None else resolve_dtype(dtype)
        if self._dtype is not None:
            _validate_fill_value(value, self._dtype)

    def _get_repr_args(self) -> dict[str, Any]:
        return {"value": self._value, "dtype": self._dtype}

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        return torch.full(size, self._value, dtype=self._dtype, device=get_device(rng))


def _validate_fill_value(value: bool | float, dtype: torch.dtype) -> None:
    r"""Check that a data type can represent a value.

    A floating or complex data type can round a value, but a finite
    value has to stay finite. The other data types have to keep the
    value.

    Args:
        value: The value.
        dtype: The data type.

    Raises:
        ValueError: if the value is wrapped, truncated or overflows.
    """
    msg = f"The `value` {value} cannot be represented by the data type {dtype}"
    try:
        converted = torch.full((), value, dtype=dtype, device="cpu")
    except (OverflowError, RuntimeError) as exc:
        raise ValueError(msg) from exc
    if dtype.is_floating_point or dtype.is_complex:
        valid = bool(torch.isfinite(converted)) or not math.isfinite(value)
    else:
        valid = converted.item() == value
    if not valid:
        raise ValueError(msg)


class BoundedGenerator(TensorGenerator):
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
        parameters: Mapping[str, TensorGenerator],
        *,
        min_value: TensorGenerator | dict | float | None,
        max_value: TensorGenerator | dict | float | None,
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


def resolve_parameter(value: object, name: str, *, positive: bool = False) -> TensorGenerator:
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
    generator = TensorGenerator.resolve(value)
    if isinstance(generator, Full):
        tensor = torch.as_tensor(generator._value, device="cpu")
        if positive:
            validate_positive(tensor, name)
        validate_all_finite(tensor, name)
    return generator


def resolve_probability(value: object, name: str, *, positive: bool = False) -> TensorGenerator:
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
) -> tuple[TensorGenerator | None, TensorGenerator | None]:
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
    low = TensorGenerator.resolve_optional(min_value)
    high = TensorGenerator.resolve_optional(max_value)
    validate_ordered(
        torch.as_tensor(low._value if isinstance(low, Full) else -math.inf, device="cpu"),
        torch.as_tensor(high._value if isinstance(high, Full) else math.inf, device="cpu"),
        min_name,
        max_name,
    )
    return low, high


def resolve_data(
    value: torch.Tensor | Sequence | TensorGenerator | dict | float,
) -> torch.Tensor | TensorGenerator:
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
    return TensorGenerator.resolve(value)


def resolve_int(value: object, name: str, *, low: int) -> TensorGenerator:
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
    generator = TensorGenerator.resolve(value)
    if isinstance(generator, Full):
        validate_integer(torch.as_tensor(generator._value, device="cpu"), name, low=low)
    return generator


@overload
def sample_float(
    generator: TensorGenerator, size: Size, rng: torch.Generator | None
) -> torch.Tensor: ...


@overload
def sample_float(
    generator: TensorGenerator | None, size: Size, rng: torch.Generator | None
) -> torch.Tensor | None: ...


def sample_float(
    generator: TensorGenerator | None,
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
    return generator.generate(size, rng=rng).to(torch.get_default_dtype())


def sample_int(
    generator: TensorGenerator,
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
    value = generator.generate((1,), rng=rng)
    validate_integer(value, name, low=low)
    return int(value.item())


@overload
def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: TensorGenerator
) -> tuple[Sequence[torch.Tensor], torch.Generator]: ...


@overload
def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: TensorGenerator | None
) -> tuple[Sequence[torch.Tensor | None], torch.Generator]: ...


def sample_parameters(
    size: Size, rng: torch.Generator | None, **parameters: TensorGenerator | None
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
