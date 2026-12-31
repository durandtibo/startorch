r"""Contain a dataset whose examples are generated in fixed blocks."""

from __future__ import annotations

__all__ = ["BlockDataset"]

import operator
from typing import TYPE_CHECKING, Any

from coola.random import make_torch_generator
from coola.validation import validate_ge, validate_int
from torch.utils.data import Dataset

from startorch.core.component import Component
from startorch.core.generator import Generator, generate_batch
from startorch.core.rng import derive_seed
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class BlockDataset(Component, Dataset):
    r"""Implement a map-style dataset whose examples are generated on
    demand, in blocks of fixed size.

    The block ``i`` is generated with a CPU random number generator
    whose seed is derived from ``(seed, i)``, so an example only depends
    on the generator, ``example_size``, ``block_size``, ``seed`` and its
    index: not on the batch size of the loader, the number of workers,
    the order of the accesses or ``num_examples``. The values that a
    generator shares between the examples of a batch are shared by a
    block.

    The last used block is kept in memory, so reading the examples in
    order generates each block once. It is not pickled. A batch of
    indices (``__getitems__``, which ``DataLoader`` uses) generates each
    of its blocks once. To shuffle a dataset and still generate each
    block once per epoch, use ``BlockSampler``.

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
    >>> from startorch.example.tabular import Friedman1Regression
    >>> dataset = BlockDataset(Friedman1Regression(), num_examples=10_000_000, seed=42)
    >>> len(dataset)
    10000000
    >>> dataset[5_000_000]
    {'target': tensor(...), 'feature': tensor([...])}

    ```
    """

    def __init__(
        self,
        generator: Generator | dict,
        num_examples: int,
        *,
        example_size: Sequence[int] = (),
        block_size: int = 1024,
        seed: int,
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(block_size, name="block_size")
        validate_ge(block_size, 1, name="block_size")
        validate_int(seed, name="seed")
        self._generator = Generator.resolve_batch(generator)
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
        block_index, offset = divmod(self._find_position(index), self._block_size)
        return _get_example(self._load_block(block_index), offset)

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, torch.Tensor]]:
        positions = [divmod(self._find_position(index), self._block_size) for index in indices]
        offsets: dict[int, list[tuple[int, int]]] = {}
        for i, (block_index, offset) in enumerate(positions):
            offsets.setdefault(block_index, []).append((i, offset))
        # the cached block is read first, so it is not generated again
        cached = None if self._cache is None else self._cache[0]
        examples: list[dict[str, torch.Tensor]] = [{}] * len(positions)
        for block_index in sorted(offsets, key=lambda index: index != cached):
            block = self._load_block(block_index)
            for i, offset in offsets[block_index]:
                examples[i] = _get_example(block, offset)
        return examples

    def _find_position(self, index: int) -> int:
        r"""Get the position of an example from its index.

        Args:
            index: The index, which can be negative to count from the end.

        Returns:
            The position in ``[0, num_examples)``.

        Raises:
            TypeError: if ``index`` is not an integer.
            IndexError: if ``index`` is out of range.
        """
        position = operator.index(index)
        if position < 0:
            position += self._num_examples
        if not 0 <= position < self._num_examples:
            msg = f"Index {index} is out of range for a dataset of {self._num_examples} examples"
            raise IndexError(msg)
        return position

    def _load_block(self, block_index: int) -> dict[str, torch.Tensor]:
        r"""Get a block from the cache, or generate and cache it.

        Args:
            block_index: The index of the block.

        Returns:
            The cached block, which must not be modified.
        """
        cache = self._cache
        if cache is None or cache[0] != block_index:
            cache = (block_index, self.generate_block(block_index))
            self._cache = cache
        return cache[1]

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
        >>> from startorch.example.tabular import SwissRoll
        >>> dataset = BlockDataset(SwissRoll(), num_examples=100, block_size=4, seed=1)
        >>> dataset.generate_block(2)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        validate_int(block_index, name="block_index")
        validate_ge(block_index, 0, name="block_index")
        rng = make_torch_generator(derive_seed(self._seed, int(block_index)))
        return generate_batch(self._generator, (self._block_size, *self._example_size), rng=rng)


def _get_example(block: dict[str, torch.Tensor], offset: int) -> dict[str, torch.Tensor]:
    r"""Get one example of a block.

    Args:
        block: The examples of the block.
        offset: The position of the example in the block.

    Returns:
        A copy of the example, so the block cannot be changed through it.
    """
    return {key: value[offset].clone() for key, value in block.items()}
