r"""Contain the base class of the generators and the constant
generator."""

from __future__ import annotations

__all__ = ["Full", "Generator", "generate_batch", "generate_tensor"]

import math
import numbers
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Self

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.field import Field, check_value, kind_of
from startorch.core.stream import Stream, resolve_device
from startorch.utils.validation import resolve_dtype, validate_size

if TYPE_CHECKING:
    from startorch.core.field import Spec
    from startorch.utils.typing import Data, Size


class Generator(Component, ABC):
    r"""Define the base class of the generators: they make data from a
    size.

    A generator makes a tensor or a batch, a dictionary of tensors. A
    child class implements ``_generate``, which gets its randomness
    from a ``Stream`` and creates its values on ``device``. A child class
    that makes batches describes them in ``spec``, a ``Field`` for each
    key, so a composition with a missing or a duplicated key raises at
    construction.

    ``generate`` checks the size first, so a child receives a tuple of
    non-negative integers with at least ``min_ndim`` and at most
    ``max_ndim`` dimensions. It checks the output too: a tensor if
    ``spec`` is a ``Field``, otherwise a dictionary with its keys, and
    the known data types and shapes of ``spec``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Uniform
    >>> generator = Uniform()
    >>> generator
    Uniform(low=0.0, high=1.0)
    >>> generator.generate((4, 12))
    tensor([[...]])
    >>> generator.keys

    >>> from startorch.example.tabular import SwissRoll
    >>> SwissRoll().keys
    ('target', 'feature')

    ```
    """

    spec: Spec = Field()
    r"""The description of the generated data: a ``Field`` for a tensor,
    or a dictionary with the ``Field`` of each key for a batch."""

    min_ndim: int = 0
    r"""The minimum number of dimensions of ``size``."""

    max_ndim: int | None = None
    r"""The maximum number of dimensions of ``size``, or ``None``."""

    @property
    def keys(self) -> tuple[str, ...] | None:
        r"""The keys of the generated batches, or ``None`` for a
        generator of tensors."""
        return tuple(self.spec) if isinstance(self.spec, dict) else None

    def _get_repr_args(self) -> dict[str, Any]:
        return {
            key: value._value if type(value) is Full and value._dtype is None else value
            for key, value in super()._get_repr_args().items()
        }

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | Stream | int | None = None,
        device: torch.device | str | None = None,
    ) -> Data:
        r"""Generate data.

        Args:
            size: The shape of the tensor to generate, or the leading
                dimensions of every value of a batch.
            rng: The source of randomness: ``None``, a seed, a
                ``torch.Generator`` or a ``Stream`` (see
                ``Stream.from_rng``).
            device: The device of the values. ``None`` means the device
                of ``rng`` if it is a ``torch.Generator``, otherwise the
                default device of ``torch``.

        Returns:
            A tensor of shape ``size``, or a batch whose values start
                with ``size``. It belongs to the caller.

        Raises:
            TypeError: if ``size`` is not a tuple or a list of
                integers, ``rng`` is not a source of randomness, or the
                output is not of the declared kind.
            ValueError: if a dimension is negative, ``size`` has not a
                supported number of dimensions or the output has not
                the declared shape.
            KeyError: if the keys of the output are not ``keys``.

        Example usage:

        ```pycon

        >>> from startorch.tensor import Uniform
        >>> Uniform().generate((4, 12))
        tensor([[...]])

        ```
        """
        size = validate_size(size, min_ndim=self.min_ndim, max_ndim=self.max_ndim)
        data = self._generate(size, stream=Stream.from_rng(rng), device=resolve_device(rng, device))
        _validate_data(data, self.spec)
        return data

    @abstractmethod
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        r"""Generate data of a checked size.

        Args:
            size: The shape of the tensor, or the leading dimensions of
                every value of the batch.
            stream: The random stream of the generator.
            device: The device of the values.

        Returns:
            The data, which belongs to the caller.
        """

    @classmethod
    def resolve(cls, value: object) -> Self:
        r"""Get a generator from a generator, a configuration or a
        number.

        Args:
            value: A generator, a configuration with the key
                ``_target_``, or a number to build a constant
                generator (a Python or NumPy real number).

        Returns:
            The generator.

        Raises:
            TypeError: if the value is a ``bool`` or does not give an
                instance of this class.

        Example usage:

        ```pycon

        >>> from startorch.core import Generator
        >>> Generator.resolve(2.0)
        Full(value=2.0, dtype=None)

        ```
        """
        if isinstance(value, numbers.Real) and not isinstance(value, bool):
            value = Full(value)
        return super().resolve(value)

    @classmethod
    def resolve_tensor(cls, value: object) -> Self:
        r"""Get a generator of tensors.

        Args:
            value: A value accepted by ``resolve``.

        Returns:
            The generator.

        Raises:
            TypeError: if the value does not give a generator of
                tensors.

        Example usage:

        ```pycon

        >>> from startorch.core import Generator
        >>> Generator.resolve_tensor(2.0)
        Full(value=2.0, dtype=None)

        ```
        """
        generator = cls.resolve(value)
        if generator.keys is not None:
            msg = (
                f"Expected a generator of tensors but {type(generator).__name__} generates "
                f"batches with the keys {list(generator.keys)}"
            )
            raise TypeError(msg)
        return generator

    @classmethod
    def resolve_batch(cls, value: object) -> Self:
        r"""Get a generator of batches.

        Args:
            value: A generator or a configuration with the key
                ``_target_``.

        Returns:
            The generator.

        Raises:
            TypeError: if the value does not give a generator of
                batches.

        Example usage:

        ```pycon

        >>> from startorch.core import Generator
        >>> Generator.resolve_batch({"_target_": "startorch.example.tabular.SwissRoll"})
        SwissRoll(noise_std=0.0, spin=None, hole=False)

        ```
        """
        generator = cls.resolve(value)
        if generator.keys is None:
            msg = (
                f"Expected a generator of batches but {type(generator).__name__} generates tensors"
            )
            raise TypeError(msg)
        return generator

    @classmethod
    def resolve_optional(cls, value: object) -> Self | None:
        r"""Get a generator of tensors from an optional value.

        Args:
            value: ``None``, or a value accepted by ``resolve_tensor``.

        Returns:
            The generator, or ``None`` if ``value`` is ``None``.

        Raises:
            TypeError: if the value is not ``None`` and is not accepted
                by ``resolve_tensor``.

        Example usage:

        ```pycon

        >>> from startorch.core import Generator
        >>> Generator.resolve_optional(None)

        ```
        """
        return None if value is None else cls.resolve_tensor(value)


class Full(Generator):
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

    >>> from startorch.core import Full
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
        if self._dtype is not None:
            kind = kind_of(self._dtype)
        elif isinstance(value, bool):
            kind = "bool"
        else:
            kind = "int" if isinstance(value, int) else "float"
        self.spec = Field(kind, ())

    def _get_repr_args(self) -> dict[str, Any]:
        return {"value": self._value, "dtype": self._dtype}

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        return torch.full(size, self._value, dtype=self._dtype, device=device)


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


def generate_tensor(
    generator: Generator,
    size: Size,
    *,
    rng: torch.Generator | Stream | int | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    r"""Generate a tensor with a generator of tensors.

    ``Generator.generate`` is typed as a tensor or a batch: this
    function gives a tensor.

    Args:
        generator: The generator.
        size: The shape of the tensor.
        rng: The source of randomness, see ``Generator.generate``.
        device: The device of the values, see ``Generator.generate``.

    Returns:
        The tensor.

    Raises:
        TypeError: if the generator does not make tensors.

    Example usage:

    ```pycon

    >>> from startorch.core import Full, generate_tensor
    >>> generate_tensor(Full(1), (3,))
    tensor([1, 1, 1])

    ```
    """
    data = generator.generate(size, rng=rng, device=device)
    if not isinstance(data, torch.Tensor):
        msg = f"Expected a tensor from {type(generator).__name__} (received {type(data).__name__})"
        raise TypeError(msg)
    return data


def generate_batch(
    generator: Generator,
    size: Size,
    *,
    rng: torch.Generator | Stream | int | None = None,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a batch with a generator of batches.

    ``Generator.generate`` is typed as a tensor or a batch: this
    function gives a batch.

    Args:
        generator: The generator.
        size: The leading dimensions of every value.
        rng: The source of randomness, see ``Generator.generate``.
        device: The device of the values, see ``Generator.generate``.

    Returns:
        The batch.

    Raises:
        TypeError: if the generator does not make batches.

    Example usage:

    ```pycon

    >>> from startorch.core import generate_batch
    >>> from startorch.example.tabular import SwissRoll
    >>> list(generate_batch(SwissRoll(), (3,)))
    ['target', 'feature']

    ```
    """
    data = generator.generate(size, rng=rng, device=device)
    if not isinstance(data, dict):
        msg = f"Expected a batch from {type(generator).__name__} (received {type(data).__name__})"
        raise TypeError(msg)
    return data


def _validate_data(data: object, spec: Spec) -> None:
    r"""Check that the output of a generator matches its description.

    Args:
        data: The output.
        spec: The description.

    Raises:
        TypeError: if the output is not a tensor while ``spec`` is a
            ``Field``, not a dictionary otherwise, or a data type is not
            of the declared kind.
        KeyError: if the keys of the output are not the ones of
            ``spec``.
        ValueError: if a shape is not the declared one.
    """
    if isinstance(spec, Field):
        if not isinstance(data, torch.Tensor):
            msg = (
                f"A generator without `keys` has to generate a tensor "
                f"(received {type(data).__name__})"
            )
            raise TypeError(msg)
        check_value(data, spec, "The generated tensor")
        return
    if not isinstance(data, dict):
        msg = f"A generator with `keys` has to generate a dict (received {type(data).__name__})"
        raise TypeError(msg)
    if data.keys() != set(spec):
        msg = f"The generated keys {list(data)} are not the declared keys {list(spec)}"
        raise KeyError(msg)
    for key, field in spec.items():
        check_value(data[key], field, f"The value of {key!r}")
