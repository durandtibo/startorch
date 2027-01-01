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

__all__ = ["Keys", "NoiseRequest", "Site", "fill_noise", "sampling_dtype", "threefry"]

import hashlib
import math
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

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
    counter0: torch.Tensor,
    counter1: torch.Tensor,
    key: tuple[int, int] | torch.Tensor,
    *,
    rounds: int = _ROUNDS,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute blocks of Threefry-2x64.

    Args:
        counter0: The first word of each counter, ``int64``.
        counter1: The second word of each counter, ``int64``, of the
            same shape.
        key: The two words of the key, as signed integers of 64 bits,
            or a tensor of shape ``(2, *counter0.shape)`` with a key
            for each counter.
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
    if isinstance(key, torch.Tensor):
        schedule = (key[0], key[1], key[0] ^ key[1] ^ _PARITY)
    else:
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
            word = schedule[(injection + 1) % 3]
            # the sum of tensors wraps, the one of integers does not
            x1.add_(
                word + injection if isinstance(word, torch.Tensor) else _signed(word + injection)
            )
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


class NoiseRequest(NamedTuple):
    r"""Describe the noise of the first call of a stream, to compute it
    with the one of other streams, see ``fill_noise``.

    Args:
        key: The two words of the key of the stream.
        indices: The index of each example.
        kind: ``'uniform'`` or ``'normal'``.
        count: The number of values of each example.
        dtype: The floating data type.
        tasks: The task of each example, see ``Keys``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import NoiseRequest
    >>> NoiseRequest((1, 2), torch.arange(4), "normal", 3, torch.float32).count
    3

    ```
    """

    key: tuple[int, int]
    indices: torch.Tensor
    kind: str
    count: int
    dtype: torch.dtype
    tasks: torch.Tensor | None = None


def fill_noise(requests: Sequence[NoiseRequest]) -> list[torch.Tensor]:
    r"""Compute the noise of several streams, with one call of Threefry
    for each data type and device.

    The values are the ones of one call per stream.

    Args:
        requests: The noise to compute.

    Returns:
        The values of each request, of shape
            ``(num_examples, count)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core.keys import Keys, NoiseRequest, fill_noise
    >>> request = NoiseRequest((1, 2), torch.arange(4), "normal", 3, torch.float32)
    >>> values = fill_noise([request])[0]
    >>> torch.equal(values, Keys((1, 2), torch.arange(4)).normal((4, 3)))
    True

    ```
    """
    groups: dict[tuple[torch.dtype, torch.device], list[int]] = {}
    for i, request in enumerate(requests):
        groups.setdefault((request.dtype, request.indices.device), []).append(i)
    output: list = [None] * len(requests)
    for (dtype, device), group in groups.items():
        # the normal values are contiguous, so they are transformed at once
        ordered = sorted(group, key=lambda i: requests[i].kind == "normal")
        for i, values in zip(
            ordered, _fill_group([requests[i] for i in ordered], dtype, device), strict=True
        ):
            output[i] = values
    return output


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
        tasks: The task of each example, ``int64``, or ``None`` if they
            are all of the task 0. Examples of the same index in two
            tasks have independent values.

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

    def __init__(
        self,
        key: tuple[int, int],
        indices: torch.Tensor,
        *,
        loop: bool = False,
        tasks: torch.Tensor | None = None,
    ) -> None:
        self._key = key
        self._indices = indices
        self._tasks = tasks
        self._loop = loop
        self._positions: dict[int, int] = {}
        self._forks: dict[str, Keys] = {}
        self._buffers: dict[tuple[int, torch.dtype], tuple[int, torch.Tensor]] = {}
        self._prefetched: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}

    def prefetch(self, request: NoiseRequest, values: torch.Tensor) -> None:
        r"""Keep values computed in advance, which the call that asks for
        them gets.

        It is not used in a loop, and a call that asks for other values
        computes them.

        Args:
            request: The description of the values.
            values: The values, see ``fill_noise``.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.core.keys import Keys, NoiseRequest
        >>> keys = Keys((1, 2), torch.arange(2))
        >>> request = NoiseRequest((1, 2), torch.arange(2), "uniform", 1, torch.float32)
        >>> keys.prefetch(request, torch.zeros(2, 1))
        >>> keys.uniform((2,))
        tensor([0., 0.])

        ```
        """
        kind = _NORMAL if request.kind == "normal" else _UNIFORM
        self._prefetched[kind, request.count, request.dtype] = values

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
            fork = self._forks[name] = Keys(key, self._indices, loop=self._loop, tasks=self._tasks)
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
        return Site(
            self._key, self._indices, start=start, per_example=per_example, tasks=self._tasks
        )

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
            values = self._prefetched.pop((kind, count, dtype), None)
            if values is None:
                return self._fill(kind, start, count, dtype).reshape(shape)
            # a copy, so the values do not share the memory of other streams
            return values.reshape(shape).clone()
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
        key: tuple[int, int] | torch.Tensor = self._key
        if self._tasks is not None:
            key = _task_keys(self._key, self._tasks.unsqueeze(1).expand(shape))
        words = threefry(self._indices.unsqueeze(1).expand(shape), blocks.expand(shape), key)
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
        tasks: The task of each example, see ``Keys``.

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
        self,
        key: tuple[int, int],
        indices: torch.Tensor,
        *,
        start: int,
        per_example: int,
        tasks: torch.Tensor | None = None,
    ) -> None:
        self._tasks = tasks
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
        key: tuple[int, int] | torch.Tensor = self._key
        if self._tasks is not None:
            key = _task_keys(self._key, self._tasks[elements // per_example])
        # a block gives two values of 53 bits, and an attempt has its own blocks
        num_blocks = (num + 1) // 2
        values = []
        for i in range(num_blocks):
            draw = _SITE + attempt * num_blocks + i
            words = threefry(counter0, position + (draw << _DRAW_SHIFT), key)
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


def _fill_group(
    requests: Sequence[NoiseRequest], dtype: torch.dtype, device: torch.device
) -> list[torch.Tensor]:
    r"""Compute the noise of requests of the same data type and device.

    Args:
        requests: The requests, the uniform ones first.
        dtype: Their data type.
        device: Their device.

    Returns:
        The values of each request.
    """
    bits = _num_bits(dtype)
    size = 4 if bits <= 32 else 2
    counters: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    firsts, seconds, shapes = [], [], []
    num_uniform = 0
    for request in requests:
        kind = _NORMAL if request.kind == "normal" else _UNIFORM
        num_examples, num_blocks = len(request.indices), -(-request.count // size)
        found = counters.get((id(request.indices), num_blocks, kind))
        if found is None:
            blocks = torch.arange(num_blocks, device=device) + (kind << _DRAW_SHIFT)
            found = counters[id(request.indices), num_blocks, kind] = (
                request.indices.repeat_interleave(num_blocks),
                blocks.repeat(num_examples),
            )
        firsts.append(found[0])
        seconds.append(found[1])
        shapes.append((num_examples, num_blocks))
        if kind == _UNIFORM:
            num_uniform += num_examples * num_blocks
    lengths = [num_examples * num_blocks for num_examples, num_blocks in shapes]
    keys = torch.tensor([request.key for request in requests], device=device).T
    repeats = torch.tensor(lengths, device=device)
    keys = keys.repeat_interleave(repeats, dim=1, output_size=sum(lengths))
    if any(request.tasks is not None for request in requests):
        keys[1] += torch.cat(
            [
                torch.zeros(num_examples * num_blocks, dtype=torch.long, device=device)
                if request.tasks is None
                else request.tasks.repeat_interleave(num_blocks)
                for request, (num_examples, num_blocks) in zip(requests, shapes, strict=True)
            ]
        )
    words = threefry(torch.cat(firsts), torch.cat(seconds), keys)
    values = _to_uniform((words[0].unsqueeze(0), words[1].unsqueeze(0)), bits, dtype)[0]
    normal = num_uniform * size
    if normal < len(values):
        values[normal:] = _box_muller(values[normal:])
    parts = values.split([length * size for length in lengths])
    return [
        part.reshape(num_examples, num_blocks * size)[:, : request.count]
        for part, request, (num_examples, num_blocks) in zip(parts, requests, shapes, strict=True)
    ]


def _task_keys(key: tuple[int, int], tasks: torch.Tensor) -> torch.Tensor:
    r"""Make the keys of elements of some tasks.

    The task is added to the second word, so the task 0 has the key of
    the stream.

    Args:
        key: The two words of the key of the stream.
        tasks: The task of each element.

    Returns:
        The keys, of shape ``(2, *tasks.shape)``.
    """
    first = torch.full_like(tasks, key[0])
    return torch.stack((first, tasks + key[1]))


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
