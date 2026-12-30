r"""Contain the transformers that corrupt the value of a key, to make
datasets harder.

A corruption draws its random numbers on the device of ``rng`` (the
device of the input if ``rng`` is ``None``) and returns values on the
device of the input.
"""

from __future__ import annotations

__all__ = [
    "MissingValues",
]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance, validate_number, validate_range

from startorch.transformer.example.base import ExampleTransformer
from startorch.utils.keys import add_item, validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Corruption(ExampleTransformer, ABC):
    r"""Define the base class of the transformers that replace the value
    of a key with a corrupted value, and can add a key that describes
    the corruption.

    A child class implements ``_corrupt``.

    Args:
        key: The key of the value to corrupt.
        extra_key: The key to add, or ``None`` to add no key.
        exist_ok: If ``False``, an exception is raised if ``extra_key``
            already exists.

    Raises:
        TypeError: if ``exist_ok`` is not a ``bool``.
        ValueError: if ``extra_key`` is ``key``.
    """

    def __init__(self, key: str, *, extra_key: str | None, exist_ok: bool) -> None:
        super().__init__()
        validate_isinstance(exist_ok, bool, name="exist_ok")
        if extra_key == key:
            msg = f"The added key has to differ from the corrupted key {key!r}"
            raise ValueError(msg)
        self._key = key
        self._extra_key = extra_key
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._key])
        value, extra = self._corrupt(data[self._key], rng=rng)
        data = data.copy()
        data[self._key] = value
        if self._extra_key is not None:
            add_item(data=data, key=self._extra_key, value=extra, exist_ok=self._exist_ok)
        return data

    @abstractmethod
    def _corrupt(
        self, value: torch.Tensor, *, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""Corrupt a value.

        Args:
            value: The value, which must not be modified.
            rng: An optional random number generator.

        Returns:
            A new corrupted value, and the value of the added key or
                ``None``.
        """


def _validate_rate(rate: float) -> float:
    r"""Check a proportion of corrupted values and convert it to a float.

    Args:
        rate: The proportion.

    Returns:
        The proportion.

    Raises:
        TypeError: if ``rate`` is not a number.
        ValueError: if ``rate`` is not in ``[0, 1]``.
    """
    validate_number(rate, name="rate")
    validate_range(rate, 0.0, 1.0, name="rate")
    return float(rate)


def _validate_floating(value: torch.Tensor, key: str) -> None:
    r"""Check that a value has a floating data type.

    Args:
        value: The value.
        key: The key of the value.

    Raises:
        TypeError: if the data type is not floating.
    """
    if not value.is_floating_point():
        msg = f"The value of {key!r} has to have a floating data type (received {value.dtype})"
        raise TypeError(msg)


def _sample_uniform(
    shape: Sequence[int], like: torch.Tensor, rng: torch.Generator | None
) -> torch.Tensor:
    r"""Sample uniform values in ``[0, 1)`` for the corruption of a
    value.

    Args:
        shape: The shape of the samples.
        like: The value to corrupt.
        rng: An optional random number generator. ``None`` means the
            global generator of the device of ``like``.

    Returns:
        The samples, on the device of ``like``.
    """
    device = like.device if rng is None else rng.device
    return torch.rand(tuple(shape), generator=rng, device=device).to(like.device)


class MissingValues(_Corruption):
    r"""Implement a transformer that sets random values to ``nan``.

    Each element is missing with the probability ``rate``,
    independently of the others. A mask, which is ``True`` for the
    missing values, is added to the data.

    Args:
        key: The key of the value to corrupt, a floating tensor.
        rate: The probability that an element is missing, in
            ``[0, 1]``.
        mask_key: The key of the mask. ``None`` means
            ``"<key>_missing"``.
        exist_ok: If ``False``, an exception is raised if the mask key
            already exists.

    Raises:
        TypeError: if ``rate`` is not a number or ``exist_ok`` is not a
            ``bool``.
        ValueError: if ``rate`` is not in ``[0, 1]`` or ``mask_key`` is
            ``key``.
        KeyError: at transformation, if ``key`` is missing, or if the
            mask key exists and ``exist_ok`` is ``False``.
        TypeError: at transformation, if the value is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import MissingValues
    >>> transformer = MissingValues("x", rate=1.0)
    >>> transformer.transform({"x": torch.tensor([1.0, 2.0])})
    {'x': tensor([nan, nan]), 'x_missing': tensor([True, True])}

    ```
    """

    def __init__(
        self, key: str, rate: float, *, mask_key: str | None = None, exist_ok: bool = False
    ) -> None:
        mask_key = f"{key}_missing" if mask_key is None else mask_key
        super().__init__(key, extra_key=mask_key, exist_ok=exist_ok)
        self._rate = _validate_rate(rate)
        self._mask_key = mask_key

    def _corrupt(
        self, value: torch.Tensor, *, rng: torch.Generator | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_floating(value, self._key)
        mask = _sample_uniform(value.shape, value, rng) < self._rate
        return value.masked_fill(mask, float("nan")), mask
