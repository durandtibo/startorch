r"""Contain a dataset whose examples are sampled in fixed blocks."""

from __future__ import annotations

__all__ = ["Dataset"]

import operator
from typing import TYPE_CHECKING, Any

from coola.validation import validate_ge, validate_int
from torch.utils import data

from startorch.core.component import Component
from startorch.core.expr import check_length
from startorch.core.model import Model
from startorch.core.stream import Stream

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Dataset(Component, data.Dataset):
    r"""Implement a map-style dataset whose examples are sampled from a
    model on demand, in blocks of fixed size.

    The block ``i`` is sampled on the CPU with the random stream
    ``Stream(seed).child(str(i))``, so an example only depends on the
    model, ``length``, ``min_length``, ``block_size``, ``seed`` and its
    index: not on the batch size of the loader, the number of workers,
    the order of the accesses or ``num_examples``.

    The last used block is kept in memory, so reading the examples in
    order samples each block once. It is not pickled. A batch of indices
    (``__getitems__``, which ``DataLoader`` uses) samples each of its
    blocks once. To shuffle a dataset and still sample each block once
    per epoch, use ``BlockSampler``.

    Args:
        model: The model or its configuration.
        num_examples: The number of examples.
        length: The number of time steps, required if, and only if, the
            model has a time axis.
        min_length: See ``Model.sample``.
        block_size: The number of examples of a block, at least 1.
        seed: The seed of the dataset.

    Raises:
        TypeError: if ``num_examples``, ``length``, ``block_size`` or
            ``seed`` is not an integer, or ``model`` is not a model.
        ValueError: if ``num_examples`` or ``length`` is negative,
            ``length`` does not match the time axis or ``block_size`` is
            lower than 1.
        IndexError: when an example is read, if the index is not in
            ``[-num_examples, num_examples)``.

    Example usage:

    ```pycon

    >>> from startorch.data import Dataset
    >>> from startorch.datasets.tabular import Friedman1Regression
    >>> dataset = Dataset(Friedman1Regression(), num_examples=10_000_000, seed=42)
    >>> len(dataset)
    10000000
    >>> dataset[5_000_000]
    {'target': tensor(...), 'feature': tensor([...])}

    ```
    """

    def __init__(
        self,
        model: Model | dict,
        num_examples: int,
        *,
        length: int | None = None,
        min_length: int | None = None,
        block_size: int = 1024,
        seed: int,
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(block_size, name="block_size")
        validate_ge(block_size, 1, name="block_size")
        validate_int(seed, name="seed")
        self._model = Model.resolve(model)
        if length is not None:
            validate_int(length, name="length")
            validate_ge(length, 0, name="length")
            length = int(length)
        check_length(length, self._model.has_time)
        if min_length is not None:
            validate_int(min_length, name="min_length")
            min_length = int(min_length)
        self._num_examples = int(num_examples)
        self._length = length
        self._min_length = min_length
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

        >>> from startorch.data import Dataset
        >>> from startorch.datasets.tabular import SwissRoll
        >>> dataset = Dataset(SwissRoll(), num_examples=100, block_size=4, seed=1)
        >>> dataset.generate_block(2)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        validate_int(block_index, name="block_index")
        validate_ge(block_index, 0, name="block_index")
        return self._model.sample(
            self._block_size,
            length=self._length,
            min_length=self._min_length,
            rng=Stream(self._seed).child(str(int(block_index))),
            device="cpu",
        )


def _get_example(block: dict[str, torch.Tensor], offset: int) -> dict[str, torch.Tensor]:
    r"""Get one example of a block.

    Args:
        block: The examples of the block.
        offset: The position of the example in the block.

    Returns:
        A copy of the example, so the block cannot be changed through it.
    """
    return {key: value[offset].clone() for key, value in block.items()}
