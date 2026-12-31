r"""Contain the transformers that corrupt the value of a key, to make
datasets harder.

A corruption draws its random numbers and returns values on the device
of the input.

If the data has a padding mask (the key ``mask``), of shape
``(batch_size, seq_len)``, the corruptions leave the padded steps of the
values unchanged and never flag them. A value with 2 dimensions or more
has to start with the shape of the mask, otherwise the corruption raises
``ValueError``. A value with less than 2 dimensions has no time axis.
"""

from __future__ import annotations

__all__ = [
    "BlockMissing",
    "LabelNoise",
    "MissingValues",
    "Outliers",
    "Quantize",
]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_isinstance,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.stream import Stream
from startorch.core.transformer import Transformer
from startorch.utils.keys import add_item, add_key, validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence


class _Corruption(Transformer, ABC):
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
        ValueError: if ``extra_key`` is ``key``, or is the key of the
            padding mask.
    """

    def __init__(self, key: str, *, extra_key: str | None, exist_ok: bool) -> None:
        super().__init__()
        validate_isinstance(exist_ok, bool, name="exist_ok")
        if extra_key == key:
            msg = f"The added key has to differ from the corrupted key {key!r}"
            raise ValueError(msg)
        if extra_key == ct.MASK:
            msg = f"The key {ct.MASK!r} is reserved for the padding mask"
            raise ValueError(msg)
        self._key = key
        self._extra_key = extra_key
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | Stream | int | None = None,
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._key])
        original = data[self._key]
        real = _find_real_steps(data, self._key)
        value, extra = self._corrupt(original, real=real, stream=Stream.from_rng(rng))
        if real is not None:
            value = torch.where(real, value, original)
            # a flag marks a corrupted value, and padding is never corrupted
            if extra is not None and extra.dtype == torch.bool:
                extra = extra & real
        data = data.copy()
        data[self._key] = value
        if self._extra_key is not None:
            add_item(data=data, key=self._extra_key, value=extra, exist_ok=self._exist_ok)
        return data

    def out_keys(self, keys: tuple[str, ...]) -> tuple[str, ...]:
        r"""Get the keys of the output for the keys of the input.

        Args:
            keys: The keys of the input batch.

        Returns:
            The keys of the output batch.

        Raises:
            KeyError: if ``keys`` are not valid for the transformer.
        """
        validate_keys(data=dict.fromkeys(keys), keys=[self._key])
        if self._extra_key is None:
            return keys
        return add_key(keys, self._extra_key, exist_ok=self._exist_ok)

    @abstractmethod
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r"""Corrupt a value.

        Args:
            value: The value, which must not be modified.
            real: The real steps, a boolean tensor that broadcasts to
                ``value``, or ``None`` if the value has no padding. The
                changes of the other steps are discarded.
            stream: The random stream of the corruption.

        Returns:
            A new corrupted value, and the value of the added key or
                ``None``.
        """


def _find_real_steps(data: dict[str, torch.Tensor], key: str) -> torch.Tensor | None:
    r"""Find the real steps of a value in padded sequences.

    A value with less than 2 dimensions has no time axis, so it has no
    padding.

    Args:
        data: The batch of examples.
        key: The key of the value.

    Returns:
        A boolean tensor of shape ``(batch_size, seq_len, 1, ...)`` with
            the number of dimensions of the value, or ``None`` if there
            is no padding mask or the value has no time axis.

    Raises:
        TypeError: if the padding mask is not boolean.
        ValueError: if the padding mask does not have the shape
            ``(batch_size, seq_len)`` of the value.
    """
    mask = data.get(ct.MASK)
    if mask is None or key == ct.MASK:
        return None
    if mask.dtype != torch.bool:
        msg = f"The padding mask {ct.MASK!r} has to be boolean (received {mask.dtype})"
        raise TypeError(msg)
    value = data[key]
    if mask.ndim == 2 and value.ndim < 2:
        return None
    if mask.ndim != 2 or value.shape[:2] != mask.shape:
        msg = (
            f"The padding mask {ct.MASK!r} has to have the shape (batch_size, seq_len) of the "
            f"value of {key!r} (received {tuple(mask.shape)} for a value of shape "
            f"{tuple(value.shape)})"
        )
        raise ValueError(msg)
    return mask.to(value.device).view(*mask.shape, *[1] * (value.ndim - 2))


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
    >>> from startorch.transformer import MissingValues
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

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_floating(value, self._key)
        mask = _sample_uniform(value.shape, value, stream.torch(value.device)) < self._rate
        return value.masked_fill(mask, float("nan")), mask


class BlockMissing(_Corruption):
    r"""Implement a transformer that removes intervals of time series.

    For each sequence, ``num_blocks`` intervals of ``length`` time
    steps are removed: all the features of these steps are set to
    ``nan``. The start of each interval is uniform over the positions
    where it fits, so intervals can overlap. With a padding mask, the
    intervals are placed in the real steps, and a sequence shorter than
    ``length`` loses all of them. A mask, which has the shape
    of the value and is ``True`` for the missing values, is added to the
    data.

    Args:
        key: The key of the value to corrupt, a floating tensor of
            shape ``(batch, seq, *feature)``.
        num_blocks: The number of intervals of each sequence.
        length: The number of time steps of an interval, at least 1.
        mask_key: The key of the mask. ``None`` means
            ``"<key>_missing"``.
        exist_ok: If ``False``, an exception is raised if the mask key
            already exists.

    Raises:
        TypeError: if ``num_blocks`` or ``length`` is not an integer or
            ``exist_ok`` is not a ``bool``.
        ValueError: if ``num_blocks`` is negative, ``length`` is lower
            than 1 or ``mask_key`` is ``key``.
        KeyError: at transformation, if ``key`` is missing, or if the
            mask key exists and ``exist_ok`` is ``False``.
        TypeError: at transformation, if the value is not floating.
        ValueError: at transformation, if the value has less than 2
            dimensions, or if an interval does not fit in a non-empty
            sequence.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import BlockMissing
    >>> transformer = BlockMissing("x", num_blocks=1, length=3)
    >>> transformer.transform({"x": torch.ones(2, 3)})
    {'x': tensor([[nan, nan, nan],
            [nan, nan, nan]]), 'x_missing': tensor([[True, True, True],
            [True, True, True]])}

    ```
    """

    def __init__(
        self,
        key: str,
        num_blocks: int,
        length: int,
        *,
        mask_key: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        mask_key = f"{key}_missing" if mask_key is None else mask_key
        super().__init__(key, extra_key=mask_key, exist_ok=exist_ok)
        validate_int(num_blocks, name="num_blocks")
        validate_ge(num_blocks, 0, name="num_blocks")
        validate_int(length, name="length")
        validate_ge(length, 1, name="length")
        self._num_blocks = int(num_blocks)
        self._length = int(length)
        self._mask_key = mask_key

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_floating(value, self._key)
        if value.ndim < 2:
            msg = (
                f"The value of {self._key!r} has to have the shape (batch, seq, *feature) "
                f"(received {tuple(value.shape)})"
            )
            raise ValueError(msg)
        batch_size, seq_len = value.shape[:2]
        if 0 < seq_len < self._length:
            msg = f"`length`={self._length} does not fit in sequences of length {seq_len}"
            raise ValueError(msg)
        if real is None:
            lengths = torch.full((batch_size,), seq_len, device=value.device)
        else:
            lengths = real.reshape(batch_size, seq_len).sum(dim=1)
        uniform = _sample_uniform((batch_size, self._num_blocks), value, stream.torch(value.device))
        # a sequence shorter than an interval loses all its real steps
        positions = (lengths - self._length).clamp(min=0) + 1
        starts = (uniform * positions.unsqueeze(-1)).long().unsqueeze(-1)
        steps = torch.arange(seq_len, device=value.device)
        removed = ((steps >= starts) & (steps < starts + self._length)).any(dim=1)
        mask = removed.view(batch_size, seq_len, *[1] * (value.ndim - 2)).expand_as(value).clone()
        return value.masked_fill(mask, float("nan")), mask


class Outliers(_Corruption):
    r"""Implement a transformer that adds large errors to random values.

    Each element is an outlier with the probability ``rate``. The error
    added to an outlier has a random sign and a magnitude uniform in
    ``[scale, 2 * scale)``. A mask, which is ``True`` for the outliers,
    is added to the data.

    Args:
        key: The key of the value to corrupt, a floating tensor.
        rate: The probability that an element is an outlier, in
            ``[0, 1]``.
        scale: The minimum magnitude of an error, in the units of the
            value.
        mask_key: The key of the mask. ``None`` means
            ``"<key>_outlier"``.
        exist_ok: If ``False``, an exception is raised if the mask key
            already exists.

    Raises:
        TypeError: if ``rate`` or ``scale`` is not a number or
            ``exist_ok`` is not a ``bool``.
        ValueError: if ``rate`` is not in ``[0, 1]``, ``scale`` is
            negative or not finite, or ``mask_key`` is ``key``.
        KeyError: at transformation, if ``key`` is missing, or if the
            mask key exists and ``exist_ok`` is ``False``.
        TypeError: at transformation, if the value is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Outliers
    >>> transformer = Outliers("x", rate=0.5, scale=10.0)
    >>> transformer.transform({"x": torch.zeros(4)})
    {'x': tensor([...]), 'x_outlier': tensor([...])}

    ```
    """

    def __init__(
        self,
        key: str,
        rate: float,
        scale: float,
        *,
        mask_key: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        mask_key = f"{key}_outlier" if mask_key is None else mask_key
        super().__init__(key, extra_key=mask_key, exist_ok=exist_ok)
        self._rate = _validate_rate(rate)
        validate_finite(scale, name="scale")
        validate_ge(scale, 0, name="scale")
        self._scale = float(scale)
        self._mask_key = mask_key

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_floating(value, self._key)
        mask = (
            _sample_uniform(value.shape, value, stream.child("mask").torch(value.device))
            < self._rate
        )
        magnitude = self._scale * (
            1.0 + _sample_uniform(value.shape, value, stream.child("magnitude").torch(value.device))
        )
        negative = (
            _sample_uniform(value.shape, value, stream.child("sign").torch(value.device)) < 0.5
        )
        error = torch.where(negative, -magnitude, magnitude).to(value.dtype)
        return torch.where(mask, value + error, value), mask


class LabelNoise(_Corruption):
    r"""Implement a transformer that changes some labels.

    Each label is changed with the probability ``rate``. A changed
    label is uniform over the other classes, so it always differs from
    the clean one. The clean labels are added to the data.

    Args:
        key: The key of the labels, an integer tensor of values in
            ``[0, num_classes)``.
        num_classes: The number of classes, at least 2.
        rate: The probability that a label is changed, in ``[0, 1]``.
        clean_key: The key of the clean labels. ``None`` means
            ``"<key>_clean"``.
        exist_ok: If ``False``, an exception is raised if the key of
            the clean labels already exists.

    Raises:
        TypeError: if ``num_classes`` is not an integer, ``rate`` is not
            a number or ``exist_ok`` is not a ``bool``.
        ValueError: if ``num_classes`` is lower than 2, ``rate`` is not
            in ``[0, 1]`` or ``clean_key`` is ``key``.
        KeyError: at transformation, if ``key`` is missing, or if the
            clean key exists and ``exist_ok`` is ``False``.
        TypeError: at transformation, if the labels are not integers.
        ValueError: at transformation, if a label is not in
            ``[0, num_classes)`` or the data type of the labels cannot
            hold ``num_classes`` classes.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import LabelNoise
    >>> transformer = LabelNoise("target", num_classes=2, rate=1.0)
    >>> transformer.transform({"target": torch.tensor([0, 1, 1])})
    {'target': tensor([1, 0, 0]), 'target_clean': tensor([0, 1, 1])}

    ```
    """

    def __init__(
        self,
        key: str,
        num_classes: int,
        rate: float,
        *,
        clean_key: str | None = None,
        exist_ok: bool = False,
    ) -> None:
        clean_key = f"{key}_clean" if clean_key is None else clean_key
        super().__init__(key, extra_key=clean_key, exist_ok=exist_ok)
        validate_int(num_classes, name="num_classes")
        validate_ge(num_classes, 2, name="num_classes")
        self._num_classes = int(num_classes)
        self._rate = _validate_rate(rate)
        self._clean_key = clean_key

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value.is_floating_point() or value.is_complex() or value.dtype == torch.bool:
            msg = f"The value of {self._key!r} has to be integers (received {value.dtype})"
            raise TypeError(msg)
        if self._num_classes - 1 > torch.iinfo(value.dtype).max:
            msg = f"The data type {value.dtype} cannot hold {self._num_classes} classes"
            raise ValueError(msg)
        labels = value.long()
        # the labels of the padded steps can be any value
        checked = labels if real is None else labels[real.expand_as(labels)]
        if torch.any((checked < 0) | (checked >= self._num_classes)):
            msg = f"The values of {self._key!r} have to be in [0, {self._num_classes})"
            raise ValueError(msg)
        mask = (
            _sample_uniform(value.shape, value, stream.child("mask").torch(value.device))
            < self._rate
        )
        uniform = _sample_uniform(value.shape, value, stream.child("shift").torch(value.device))
        # a shift in [1, num_classes) never gives back the clean label
        shift = (uniform * (self._num_classes - 1)).long() + 1
        noisy = torch.where(mask, (labels + shift) % self._num_classes, labels)
        return noisy.to(value.dtype), value.clone()


class Quantize(_Corruption):
    r"""Implement a transformer that rounds values to a grid, like a
    sensor of finite resolution.

    A value is replaced by the closest multiple of ``step``. Halves are
    rounded to the even multiple, as ``torch.round`` does.

    Args:
        key: The key of the value to corrupt, a floating tensor.
        step: The resolution of the grid, greater than 0.

    Raises:
        TypeError: if ``step`` is not a number.
        ValueError: if ``step`` is not finite or not greater than 0.
        KeyError: at transformation, if ``key`` is missing.
        TypeError: at transformation, if the value is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Quantize
    >>> transformer = Quantize("x", step=0.5)
    >>> transformer.transform({"x": torch.tensor([0.1, 0.4, 1.3])})
    {'x': tensor([0.0000, 0.5000, 1.5000])}

    ```
    """

    def __init__(self, key: str, step: float) -> None:
        super().__init__(key, extra_key=None, exist_ok=False)
        validate_finite(step, name="step")
        validate_gt(step, 0, name="step")
        self._step = float(step)

    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, None]:
        _validate_floating(value, self._key)
        return value.div(self._step).round().mul(self._step), None
