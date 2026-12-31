r"""Contain the functions that give each child of a composite its own
random stream."""

from __future__ import annotations

__all__ = ["derive_seed", "split"]

import hashlib
from typing import TYPE_CHECKING

import torch

from startorch.utils.device import get_device

if TYPE_CHECKING:
    from collections.abc import Sequence


def derive_seed(seed: int, name: str | int) -> int:
    r"""Derive the seed of a named stream from a seed.

    Args:
        seed: The seed.
        name: The name of the stream.

    Returns:
        A seed in ``[0, 2**63)``, which is the same on all the
            platforms.

    Example usage:

    ```pycon

    >>> from startorch.core import derive_seed
    >>> derive_seed(1, "mean")
    452146380352156134

    ```
    """
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def split(rng: torch.Generator | None, names: Sequence[str]) -> dict[str, torch.Generator]:
    r"""Make one random number generator per name.

    One integer is drawn from ``rng``, whatever the number of names, and
    the generator of a name is seeded from this integer and the name.
    So the values drawn from a stream depend only on the state of
    ``rng`` and on its name: adding, removing or reordering the other
    names does not change them.

    Args:
        rng: An optional random number generator. ``None`` means the
            global generator of ``torch``.
        names: The names of the streams, which have to be different.

    Returns:
        The generator of each name, on the device of ``rng``, or on the
            default device of ``torch`` if ``rng`` is ``None``.

    Raises:
        ValueError: if a name is repeated.

    Example usage:

    ```pycon

    >>> import torch
    >>> from coola.random import make_torch_generator
    >>> from startorch.core import split
    >>> first = split(make_torch_generator(1), ["a"])["a"]
    >>> second = split(make_torch_generator(1), ["b", "a"])["a"]
    >>> torch.equal(torch.rand(3, generator=first), torch.rand(3, generator=second))
    True

    ```
    """
    if len(set(names)) != len(names):
        msg = f"The names of the streams have to be different (received {list(names)})"
        raise ValueError(msg)
    device = get_device(rng)
    seed = int(torch.randint(2**63 - 1, (), generator=rng, device=device).item())
    return {name: torch.Generator(device).manual_seed(derive_seed(seed, name)) for name in names}
