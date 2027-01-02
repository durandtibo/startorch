r"""Contain the random streams that give each child of a composite its
own random values."""

from __future__ import annotations

__all__ = ["Stream", "resolve_device"]

import hashlib
import json

import torch
from coola.validation import validate_int, validate_isinstance

from startorch.core.keys import Keys

# the method ``Stream.torch`` hides the module ``torch`` in the class
_Device = torch.device
_Generator = torch.Generator
# the number of seeds: a seed is in [0, 2**63)
_NUM_SEEDS = 2**63


class Stream:
    r"""Define a random stream, named by a seed and a path of names.

    A composite gives each of its children the stream of a name, with
    ``child``, and only a leaf makes a ``torch.Generator``, with
    ``torch``. So the values of a child depend only on the seed and on
    its path from the root: adding, removing or reordering the other
    children does not change them. Making the stream of a child draws no
    random number and does not use any device.

    Args:
        seed: The seed.
        path: The names from the root to this stream.

    Raises:
        TypeError: if ``seed`` is not an integer or a name of ``path``
            is not a string.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Stream
    >>> stream = Stream(1).child("mean")
    >>> stream
    Stream(seed=1, path=('mean',))
    >>> first = torch.rand(3, generator=stream.torch(torch.device("cpu")))
    >>> second = torch.rand(3, generator=Stream(1, ("mean",)).torch(torch.device("cpu")))
    >>> torch.equal(first, second)
    True

    ```
    """

    def __init__(self, seed: int, path: tuple[str, ...] = ()) -> None:
        validate_int(seed, name="seed")
        for name in path:
            validate_isinstance(name, str, name="path")
        self._source = _Seed(int(seed))
        self._names = tuple(path)
        self._parent: Stream | None = None
        self._children: dict[str, Stream] = {}
        self._hash: int | None = None

    def __repr__(self) -> str:
        return f"{type(self).__qualname__}(seed={self.seed}, path={self.path})"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Stream):
            return NotImplemented
        return (self.seed, self.path) == (other.seed, other.path)

    def __hash__(self) -> int:
        if self._hash is None:
            # made once: the generators of a recurrence are found by their stream
            self._hash = hash((self.seed, self.path))
        return self._hash

    @property
    def seed(self) -> int:
        r"""The seed.

        The seed of a stream made from a ``torch.Generator`` is drawn
        from it when it is first needed, once for the stream and all its
        children.
        """
        return self._source.value

    @property
    def path(self) -> tuple[str, ...]:
        r"""The names from the root to this stream."""
        # made on demand: storing it in each stream of a deep expression would
        # take a memory that is quadratic in its depth
        names = []
        stream = self
        while stream._parent is not None:
            names.append(stream._names[0])
            stream = stream._parent
        return (*stream._names, *reversed(names))

    @classmethod
    def from_rng(cls, rng: _Generator | Stream | int | None) -> Stream:
        r"""Get the stream of a source of randomness.

        Args:
            rng: A stream, which is returned as it is; a seed, which
                draws nothing; a ``torch.Generator``, or ``None`` for the
                global CPU generator of ``torch``, from which one integer
                is drawn when the seed is first needed.

        Returns:
            The stream.

        Raises:
            TypeError: if ``rng`` has not one of these types.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> Stream.from_rng(42)
        Stream(seed=42, path=())

        ```
        """
        if isinstance(rng, Stream):
            return rng
        if rng is None or isinstance(rng, torch.Generator):
            return _make_stream(_Seed(rng))
        validate_int(rng, name="rng")
        return cls(rng)

    def child(self, name: str) -> Stream:
        r"""Get the stream of a child.

        Args:
            name: The name of the child.

        Returns:
            The stream of the path followed by ``name``.

        Raises:
            TypeError: if ``name`` is not a string.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> Stream(1).child("a").child("b")
        Stream(seed=1, path=('a', 'b'))

        ```
        """
        child = self._children.get(name)
        if child is None:
            # made once: a recurrence asks for the same child at each step
            validate_isinstance(name, str, name="name")
            child = _make_stream(self._source, parent=self, name=name)
            self._children[name] = child
        return child

    def key(self) -> tuple[int, int]:
        r"""Get the key of the keyed noise of the stream, see
        ``startorch.core.keys.Keys``.

        Returns:
            Two signed integers of 64 bits, computed from the seed and
                the path.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> len(Stream(1).child("mean").key())
        2

        ```
        """
        digest = self._digest()
        return (
            int.from_bytes(digest[:8], "big", signed=True),
            int.from_bytes(digest[8:16], "big", signed=True),
        )

    def keys(self) -> Keys:
        r"""Get the keyed noise of the stream for one example, on the CPU,
        to draw values one call after the other.

        Each call continues the numbering of the previous one, so the
        values do not depend on the ``torch`` version.

        Returns:
            The noise.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> keys = Stream(1).keys()
        >>> first = keys.uniform((1,))
        >>> bool((first != keys.uniform((1,))).all())
        True

        ```
        """
        return Keys(self.key(), torch.arange(1, device="cpu"), loop=True)

    def torch(self, device: _Device | str) -> _Generator:
        r"""Make the random number generator of the stream.

        Two calls give two generators in the same state, so a leaf makes
        one generator and draws all its values from it.

        Args:
            device: The device of the generator.

        Returns:
            A new generator, seeded from the seed and the path.

        Example usage:

        ```pycon

        >>> from startorch.core import Stream
        >>> Stream(1).torch("cpu").initial_seed()
        289725068058742651

        ```
        """
        return torch.Generator(device).manual_seed(int.from_bytes(self._digest()[:8], "big") >> 1)

    def _digest(self) -> bytes:
        r"""Hash the seed and the path.

        Returns:
            The SHA-256 digest.
        """
        # the path is hashed as a list, so ("a", "b") and ("a/b",) differ
        return hashlib.sha256(json.dumps([self.seed, *self.path]).encode()).digest()


class _Seed:
    r"""Define the seed shared by a stream and its children, which is
    drawn at most once.

    Args:
        source: The seed, or the generator to draw it from. ``None``
            means the global CPU generator of ``torch``.
    """

    def __init__(self, source: int | torch.Generator | None) -> None:
        if isinstance(source, int):
            self._value: int | None = source
            self._generator = None
        else:
            self._value = None
            self._generator = source

    @property
    def value(self) -> int:
        r"""The seed."""
        if self._value is None:
            generator = self._generator
            device = torch.device("cpu") if generator is None else generator.device
            draw = torch.randint(_NUM_SEEDS - 1, (), generator=generator, device=device)
            self._value = int(draw.item())
        return self._value


def _make_stream(source: _Seed, *, parent: Stream | None = None, name: str = "") -> Stream:
    r"""Make a stream that shares a seed.

    Args:
        source: The seed.
        parent: The stream that this stream is a child of, or ``None``
            for a root.
        name: The name of the child, if there is a parent.

    Returns:
        The stream.
    """
    stream = Stream.__new__(Stream)
    stream._source = source
    stream._names = () if parent is None else (name,)
    stream._parent = parent
    stream._children = {}
    stream._hash = None
    return stream


def resolve_device(
    rng: torch.Generator | Stream | int | None, device: torch.device | str | None
) -> torch.device:
    r"""Get the device where the values of a generator are created.

    Args:
        rng: The source of randomness.
        device: The requested device, or ``None``.

    Returns:
        ``device`` if it is given, otherwise the device of ``rng`` if it
            is a ``torch.Generator``, otherwise the default device of
            ``torch``.

    Example usage:

    ```pycon

    >>> from startorch.core.stream import resolve_device
    >>> resolve_device(42, "cpu")
    device(type='cpu')

    ```
    """
    if device is not None:
        return torch.device(device)
    if isinstance(rng, torch.Generator):
        return rng.device
    return torch.get_default_device()
