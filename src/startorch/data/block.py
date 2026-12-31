r"""Contain a dataset whose examples are generated in fixed blocks."""

from __future__ import annotations

__all__ = ["BlockDataset"]

import hashlib
import operator
from typing import TYPE_CHECKING, Any

from coola.random import make_torch_generator
from coola.validation import validate_ge, validate_int
from torch.utils.data import Dataset

from startorch import constants as ct
from startorch.base import Configurable
from startorch.example.base import ExampleGenerator
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class BlockDataset(Configurable, Dataset):
    r"""Implement a map-style dataset whose examples are generated on
    demand, in blocks of fixed size.

    The block ``i`` is generated with a CPU random number generator
    whose seed is derived from ``(seed, i)``, so an example only depends
    on the generator, ``example_size``, ``block_size``, ``seed`` and its
    index: not on the batch size of the loader, the number of workers,
    the order of the accesses or ``num_examples``. The values that a
    generator shares between the examples of a batch are shared by a
    block.

    The last generated block is kept in memory, so reading the examples
    in order generates each block once. It is not pickled.

    Args:
        generator: The example generator or its configuration.
        num_examples: The number of examples.
        example_size: The dimensions of an example that follow the batch
            dimension, such as ``(seq_len,)`` for time series.
        block_size: The number of examples of a block, at least 1.
        seed: The seed of the dataset.

    Raises:
        TypeError: if ``num_examples``, ``block_size`` or ``seed`` is
            not an integer, or ``generator`` is not an example
            generator.
        ValueError: if ``num_examples`` is negative, ``block_size`` is
            lower than 1 or ``example_size`` is invalid.
        IndexError: when an example is read, if the index is not in
            ``[-num_examples, num_examples)``.

    Example usage:

    ```pycon

    >>> from startorch.data import BlockDataset
    >>> from startorch.example import Friedman1Regression
    >>> dataset = BlockDataset(Friedman1Regression(), num_examples=10_000_000, seed=42)
    >>> len(dataset)
    10000000
    >>> dataset[5_000_000]
    {'target': tensor(...), 'feature': tensor([...])}

    ```
    """

    def __init__(
        self,
        generator: ExampleGenerator | dict,
        num_examples: int,
        *,
        example_size: Sequence[int] = (),
        block_size: int = 1024,
        seed: int = ct.DEFAULT_SEED,
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(block_size, name="block_size")
        validate_ge(block_size, 1, name="block_size")
        validate_int(seed, name="seed")
        self._generator = ExampleGenerator.resolve(generator)
        self._num_examples = int(num_examples)
        self._example_size = validate_size(example_size, name="example_size")
        self._block_size = int(block_size)
        self._seed = int(seed)
        self._cache: tuple[int, dict[str, torch.Tensor]] | None = None

    @property
    def block_size(self) -> int:
        r"""The number of examples of a block."""
        return self._block_size

    def __len__(self) -> int:
        return self._num_examples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        position = operator.index(index)
        if position < 0:
            position += self._num_examples
        if not 0 <= position < self._num_examples:
            msg = f"Index {index} is out of range for a dataset of {self._num_examples} examples"
            raise IndexError(msg)
        block_index, offset = divmod(position, self._block_size)
        cache = self._cache
        if cache is None or cache[0] != block_index:
            cache = (block_index, self.generate_block(block_index))
            self._cache = cache
        # a copy, so the caller cannot change the cached block
        return {key: value[offset].clone() for key, value in cache[1].items()}

    def __getstate__(self) -> dict[str, Any]:
        return self.__dict__ | {"_cache": None}

    def generate_block(self, block_index: int) -> dict[str, torch.Tensor]:
        r"""Generate a block of examples.

        A block always has ``block_size`` examples, even the last one of
        the dataset.

        Args:
            block_index: The index of the block, at least 0.

        Returns:
            The examples of the block.

        Raises:
            TypeError: if ``block_index`` is not an integer.
            ValueError: if ``block_index`` is negative.

        Example usage:

        ```pycon

        >>> from startorch.data import BlockDataset
        >>> from startorch.example import SwissRoll
        >>> dataset = BlockDataset(SwissRoll(), num_examples=100, block_size=4)
        >>> dataset.generate_block(2)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        validate_int(block_index, name="block_index")
        validate_ge(block_index, 0, name="block_index")
        rng = make_torch_generator(_derive_seed(self._seed, int(block_index)))
        return self._generator.generate((self._block_size, *self._example_size), rng=rng)


def _derive_seed(seed: int, block_index: int) -> int:
    r"""Derive the seed of a block from the seed of a dataset.

    Args:
        seed: The seed of the dataset.
        block_index: The index of the block.

    Returns:
        A seed in ``[0, 2**63)``, which is the same on all the
            platforms.
    """
    digest = hashlib.sha256(f"{seed}:{block_index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1
