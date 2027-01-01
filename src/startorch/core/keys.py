r"""Contain the keyed noise: random values that are a pure function of
their address.

The address of a value is the key of a random stream, the index of its
example, its position in the values of the example and the number of the
draw. The values are computed with the counter-based generator Threefry
(Salmon et al., 2011), which only needs additions, shifts and exclusive
ors of integers, so they do not depend on the device nor on the number
of examples.
"""

from __future__ import annotations

__all__ = ["Keys", "Site", "sampling_dtype", "threefry"]

import hashlib
import math

import torch

# the constant of the key schedule and the rotations of Threefry-2x64,
# as signed integers of 64 bits
_PARITY = 0x1BD11BDAA9FC1A22
_ROTATIONS = (16, 42, 12, 31, 16, 32, 24, 21)
_ROUNDS = 13
# a counter is (example, draw << _DRAW_SHIFT | block)
_DRAW_SHIFT = 40
# the draws of the values: the following ones are the attempts of the sites
_UNIFORM, _NORMAL, _SITE = 0, 1, 2
# the number of blocks computed at once in a loop
_BUFFER = 64


def threefry(
    counter0: torch.Tensor, counter1: torch.Tensor, key: tuple[int, int], *, rounds: int = _ROUNDS
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute blocks of Threefry-2x64.

    Args:
        counter0: The first word of each counter, ``int64``.
        counter1: The second word of each counter, ``int64``, of the
            same shape.
        key: The two words of the key, as signed integers of 64 bits.
        rounds: The number of rounds. 13 rounds pass the statistical
            tests of TestU01.

    Returns:
        The two words of each block, ``int64``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import threefry
    >>> first, second = threefry(torch.tensor([0]), torch.tensor([0]), (0, 0))
    >>> hex(first.item() % 2**64), hex(second.item() % 2**64)
    ('0xf167b032c3b480bd', '0xe91f9fee4b7a6fb5')

    ```
    """
    schedule = (key[0], key[1], _signed(_PARITY ^ key[0] ^ key[1]))
    x0, x1 = counter0 + schedule[0], counter1 + schedule[1]
    buffer = torch.empty_like(x0)
    for i in range(rounds):
        rotation = _ROTATIONS[i % 8]
        # the operations are in place, which is much faster
        x0.add_(x1)
        torch.bitwise_right_shift(x1, 64 - rotation, out=buffer)
        buffer.bitwise_and_((1 << rotation) - 1)
        x1.bitwise_left_shift_(rotation).bitwise_or_(buffer).bitwise_xor_(x0)
        if i % 4 == 3:
            injection = i // 4 + 1
            x0.add_(schedule[injection % 3])
            x1.add_(_signed(schedule[(injection + 1) % 3] + injection))
    return x0, x1


def sampling_dtype(device: torch.device) -> torch.dtype:
    r"""Get the data type of the computations of the samplers.

    Args:
        device: The device of the values.

    Returns:
        ``float64``, or ``float32`` on MPS, which does not support
            ``float64``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import sampling_dtype
    >>> sampling_dtype(torch.device("cpu"))
    torch.float64

    ```
    """
    return torch.float32 if device.type == "mps" else torch.float64


class Keys:
    r"""Define the noise of a random stream for some examples.

    The values of an example are numbered along its dimensions, in
    row-major order. So the values of an example do not depend on the
    other examples, and a longer first dimension, such as time, extends
    the values without changing its start.

    In a loop, each call continues the numbering of the previous one, so
    the steps of a loop draw the values of a single call.

    Args:
        key: The two words of the key of the stream, see
            ``Stream.key``.
        indices: The index of each example, ``int64``. The noise is on
            its device.
        loop: ``True`` if the calls are the steps of a loop.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> from startorch.core.keys import Keys
    >>> key = Stream(1).key()
    >>> both = Keys(key, torch.arange(2)).uniform((2, 3))
    >>> torch.equal(Keys(key, torch.tensor([1])).uniform((1, 3)), both[1:])
    True

    ```
    """

    def __init__(self, key: tuple[int, int], indices: torch.Tensor, *, loop: bool = False) -> None:
        self._key = key
        self._indices = indices
        self._loop = loop
        self._positions: dict[int, int] = {}
        self._forks: dict[str, Keys] = {}
        self._buffers: dict[tuple[int, torch.dtype], tuple[int, torch.Tensor]] = {}

    @property
    def device(self) -> torch.device:
        r"""The device of the noise."""
        return self._indices.device

    def fork(self, name: str) -> Keys:
        r"""Get the noise of a part of a law that draws several times.

        Args:
            name: The name of the part.

        Returns:
            The noise, independent of the one of ``self`` and of the
                other names.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> keys = Keys((1, 2), torch.arange(4))
        >>> torch.equal(keys.fork("a").uniform((4,)), keys.uniform((4,)))
        False

        ```
        """
        fork = self._forks.get(name)
        if fork is None:
            digest = hashlib.sha256(f"{self._key[0]},{self._key[1]},{name}".encode()).digest()
            key = (
                int.from_bytes(digest[:8], "big", signed=True),
                int.from_bytes(digest[8:16], "big", signed=True),
            )
            fork = self._forks[name] = Keys(key, self._indices, loop=self._loop)
        return fork

    def uniform(self, shape: tuple[int, ...], *, dtype: torch.dtype | None = None) -> torch.Tensor:
        r"""Draw uniform values in ``[0, 1)``.

        Args:
            shape: The shape of the values. The number of values has to
                be a multiple of the number of examples: the values are
                split between them, in order.
            dtype: The floating data type. ``None`` means the default one.

        Returns:
            The values.

        Raises:
            ValueError: if the values cannot be split between the
                examples.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> Keys((1, 2), torch.arange(4)).uniform((4, 2)).shape
        torch.Size([4, 2])

        ```
        """
        return self._draw(_UNIFORM, shape, dtype or torch.get_default_dtype())

    def normal(self, shape: tuple[int, ...], *, dtype: torch.dtype | None = None) -> torch.Tensor:
        r"""Draw values of the standard normal law, with the transform of
        Box and Muller.

        Args:
            shape: The shape of the values, see ``uniform``.
            dtype: The floating data type. ``None`` means the default one.

        Returns:
            The values.

        Raises:
            ValueError: if the values cannot be split between the
                examples.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> Keys((1, 2), torch.arange(4)).normal((4, 3)).shape
        torch.Size([4, 3])

        ```
        """
        return self._draw(_NORMAL, shape, dtype or torch.get_default_dtype())

    def site(self, shape: tuple[int, ...]) -> Site:
        r"""Reserve the values of a sampler that draws each element
        several times, such as a sampler by rejection.

        Args:
            shape: The shape of the values, see ``uniform``.

        Returns:
            The site, whose draws are independent of the ones of
                ``uniform`` and ``normal``.

        Raises:
            ValueError: if the values cannot be split between the
                examples.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> site = Keys((1, 2), torch.arange(4)).site((4, 3))
        >>> site.uniforms(torch.arange(12), attempt=0, num=3).shape
        torch.Size([3, 12])

        ```
        """
        per_example = self._per_example(shape)
        start = self._reserve(_SITE, per_example)
        return Site(self._key, self._indices, start=start, per_example=per_example)

    def _per_example(self, shape: tuple[int, ...]) -> int:
        r"""Find the number of values of each example.

        Args:
            shape: The shape of the values.

        Returns:
            The number of values.

        Raises:
            ValueError: if the values cannot be split between the
                examples.
        """
        total, num_examples = math.prod(shape), len(self._indices)
        if num_examples == 0:
            if total == 0:
                return 0
        elif total % num_examples == 0:
            return total // num_examples
        msg = f"The shape {shape} cannot be split between {num_examples} example(s)"
        raise ValueError(msg)

    def _reserve(self, kind: int, per_example: int) -> int:
        r"""Reserve the positions of a call.

        Args:
            kind: The kind of the values.
            per_example: The number of values of each example.

        Returns:
            The first position, 0 outside a loop.
        """
        if not self._loop:
            return 0
        start = self._positions.get(kind, 0)
        self._positions[kind] = start + per_example
        return start

    def _draw(self, kind: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        r"""Draw values of a kind.

        Args:
            kind: The draw of the counters, ``_UNIFORM`` or ``_NORMAL``.
            shape: The shape of the values.
            dtype: The data type.

        Returns:
            The values.
        """
        count = self._per_example(shape)
        start = self._reserve(kind, count)
        if not self._loop:
            return self._fill(kind, start, count, dtype).reshape(shape)
        first, values = self._buffers.get((kind, dtype), (0, None))
        if values is None or start < first or start + count > first + values.shape[1]:
            # the following steps of the loop are computed at once
            first, values = start, self._fill(kind, start, count * _BUFFER, dtype)
            self._buffers[kind, dtype] = (first, values)
        return values[:, start - first : start - first + count].reshape(shape).clone()

    def _fill(self, kind: int, start: int, count: int, dtype: torch.dtype) -> torch.Tensor:
        r"""Compute the values of some positions of each example.

        Args:
            kind: The draw of the counters.
            start: The first position.
            count: The number of positions.
            dtype: The data type.

        Returns:
            A tensor of shape ``(num_examples, count)``.
        """
        bits = _num_bits(dtype)
        # a word gives two values of at most 32 bits
        size = 4 if bits <= 32 else 2
        first, last = start // size, -(-(start + count) // size)
        shape = (len(self._indices), last - first)
        blocks = torch.arange(first, last, device=self.device) + (kind << _DRAW_SHIFT)
        words = threefry(self._indices.unsqueeze(1).expand(shape), blocks.expand(shape), self._key)
        values = _to_uniform(words, bits, dtype)
        if kind == _NORMAL:
            values = _box_muller(values)
        offset = start - first * size
        return values[:, offset : offset + count]


class Site:
    r"""Define the values reserved for a sampler that draws each element
    several times.

    The draws of an element only depend on its address, so they do not
    depend on the number of attempts of the other elements.

    Args:
        key: The two words of the key of the stream.
        indices: The index of each example.
        start: The position of the first value of each example.
        per_example: The number of values of each example.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import Keys
    >>> site = Keys((1, 2), torch.arange(2)).site((2, 2))
    >>> first = site.uniforms(torch.arange(4), attempt=0, num=1)
    >>> torch.equal(site.uniforms(torch.tensor([3]), attempt=0, num=1), first[:, 3:])
    True

    ```
    """

    def __init__(
        self, key: tuple[int, int], indices: torch.Tensor, *, start: int, per_example: int
    ) -> None:
        self._key = key
        self._indices = indices
        self._start = start
        self._per_example = per_example

    def uniforms(self, elements: torch.Tensor, *, attempt: int, num: int) -> torch.Tensor:
        r"""Draw the uniform values of an attempt of some elements.

        Args:
            elements: The flat indices of the elements, among the values
                of all the examples.
            attempt: The number of the attempt.
            num: The number of values of each element.

        Returns:
            A tensor of shape ``(num, len(elements))``, in ``[0, 1)``,
                of the data type ``sampling_dtype`` of the device.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys
        >>> site = Keys((1, 2), torch.arange(2)).site((2,))
        >>> site.uniforms(torch.arange(2), attempt=1, num=2).dtype
        torch.float64

        ```
        """
        per_example = max(self._per_example, 1)
        counter0 = self._indices[elements // per_example]
        position = self._start + elements % per_example
        # a block gives two values of 53 bits, and an attempt has its own blocks
        num_blocks = (num + 1) // 2
        values = []
        for i in range(num_blocks):
            draw = _SITE + attempt * num_blocks + i
            words = threefry(counter0, position + (draw << _DRAW_SHIFT), self._key)
            # the top bits of each word: all the devices give the same values up to rounding
            dtype = sampling_dtype(counter0.device)
            bits = _num_bits(dtype)
            values.extend(
                word.bitwise_right_shift(64 - bits)
                .bitwise_and_((1 << bits) - 1)
                .to(dtype)
                .mul_(2.0**-bits)
                for word in words
            )
        return torch.stack(values[:num])


def _signed(value: int) -> int:
    r"""Convert an integer to the signed integer of 64 bits with the same
    low bits.

    Args:
        value: The integer.

    Returns:
        The signed integer.
    """
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >> 63 else value


def _num_bits(dtype: torch.dtype) -> int:
    r"""Find the number of random bits of a uniform value of a data type.

    Args:
        dtype: The floating data type.

    Returns:
        The number of bits of the significand.
    """
    return 1 - round(math.log2(torch.finfo(dtype).eps))


def _to_uniform(
    words: tuple[torch.Tensor, torch.Tensor], bits: int, dtype: torch.dtype
) -> torch.Tensor:
    r"""Convert blocks to uniform values in ``[0, 1)``.

    Args:
        words: The two words of the blocks, of shape
            ``(num_examples, num_blocks)``.
        bits: The number of bits of each value.
        dtype: The data type.

    Returns:
        A tensor of shape ``(num_examples, num_blocks * size)``, where
            ``size`` is 4 if ``bits`` is at most 32, otherwise 2.
    """
    num_examples, num_blocks = words[0].shape
    stacked = torch.stack(words, dim=-1)
    if bits > 32:
        integers = stacked.bitwise_right_shift(64 - bits).bitwise_and_((1 << bits) - 1)
        size = 2
    else:
        # the two halves of each word
        integers = stacked.view(torch.int32)
        integers = integers.bitwise_right_shift(32 - bits).bitwise_and_((1 << bits) - 1)
        size = 4
    return integers.to(dtype).mul_(2.0**-bits).reshape(num_examples, num_blocks * size)


def _box_muller(uniform: torch.Tensor) -> torch.Tensor:
    r"""Convert pairs of uniform values to pairs of standard normal
    values.

    Args:
        uniform: The values in ``[0, 1)``, with an even last dimension.

    Returns:
        The values, of the same shape.
    """
    first, second = uniform[..., 0::2], uniform[..., 1::2]
    # the logarithm does not support half precision on all devices
    radius = torch.log1p(-first.float() if first.dtype != torch.float64 else -first)
    radius = radius.mul_(-2.0).sqrt_()
    angle = second.to(radius.dtype) * (2.0 * math.pi)
    pairs = torch.stack((radius * angle.cos(), radius * angle.sin()), dim=-1)
    return pairs.reshape(uniform.shape).to(uniform.dtype)
