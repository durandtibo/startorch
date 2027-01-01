r"""Contain the datasets whose examples are sampled from a model."""

from __future__ import annotations

__all__ = ["Dataset", "IterableDataset"]

import itertools
import operator
import os
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance
from torch.utils import data
from typing_extensions import override

from startorch.core.component import Component
from startorch.core.expr import check_length
from startorch.core.model import Model, check_min_length
from startorch.core.stream import Stream

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


class Dataset(Component, data.Dataset):
    r"""Implement a map-style dataset whose examples are sampled from a
    model on demand, in blocks of fixed size.

    The block ``i`` is sampled on the CPU with the random stream
    ``Stream(seed).child(split).child(str(i))``, so an example only
    depends on the model, ``length``, ``min_length``, ``block_size``,
    ``seed``, ``split`` and its index: not on the batch size of the loader, the number of workers,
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
        split: The name of the split. Datasets that only differ by their
            split have independent examples.

    Raises:
        TypeError: if ``num_examples``, ``length``, ``block_size`` or
            ``seed`` is not an integer, ``split`` is not a string or
            ``model`` is not a model.
        ValueError: if ``num_examples`` or ``length`` is negative,
            ``length`` does not match the time axis, ``block_size`` is
            lower than 1 or ``min_length`` is not valid, see
            ``Model.sample``.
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
        split: str = "train",
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(block_size, name="block_size")
        validate_ge(block_size, 1, name="block_size")
        validate_int(seed, name="seed")
        validate_isinstance(split, str, name="split")
        self._model = Model.resolve(model)
        self._length, self._min_length = _validate_lengths(self._model, length, min_length)
        self._num_examples = int(num_examples)
        self._block_size = int(block_size)
        self._seed = int(seed)
        self._split = split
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
            rng=Stream(self._seed).child(self._split).child(str(int(block_index))),
            device="cpu",
        )


class IterableDataset(Component, data.IterableDataset):
    r"""Implement an endless stream of batches sampled from a model.

    The batch ``i`` of the worker ``w`` of the process of rank ``r`` is
    sampled with the random stream of the path ``(split, 'batches', r,
    w, i)``, so the processes and the workers of a ``DataLoader`` never
    give the same batches, and no batch is one of a ``Dataset``. The
    rank is the one of ``torch.distributed`` if it is initialized,
    otherwise the environment variable ``RANK``, otherwise 0.

    The dataset has no state: each iteration starts at ``start``, so two
    iterations give the same batches. To resume, make the dataset with
    the number of batches that each worker already gave as ``start``.

    The dataset gives batches, so a ``DataLoader`` needs
    ``batch_size=None``. To sample on an accelerator, use
    ``num_workers=0``.

    Args:
        model: The model or its configuration.
        batch_size: The number of examples of a batch, at least 1.
        seed: The seed of the dataset.
        split: The name of the split.
        length: The number of time steps, required if, and only if, the
            model has a time axis.
        min_length: See ``Model.sample``.
        start: The index of the first batch, at least 0.
        device: The device of the batches. The values depend on it.

    Raises:
        TypeError: if ``batch_size``, ``seed``, ``length`` or ``start``
            is not an integer, ``split`` is not a string or ``model`` is
            not a model.
        ValueError: if ``batch_size`` is lower than 1, ``start`` or
            ``length`` is negative, ``length`` does not match the time
            axis or ``min_length`` is not valid, see ``Model.sample``.

    Example usage:

    ```pycon

    >>> import itertools
    >>> from torch.utils.data import DataLoader
    >>> from startorch.data import IterableDataset
    >>> from startorch.datasets.tabular import SwissRoll
    >>> dataset = IterableDataset(SwissRoll(), batch_size=4, seed=1)
    >>> loader = DataLoader(dataset, batch_size=None)
    >>> [batch["feature"].shape for batch in itertools.islice(loader, 2)]
    [torch.Size([4, 3]), torch.Size([4, 3])]

    ```
    """

    def __init__(
        self,
        model: Model | dict,
        batch_size: int,
        *,
        seed: int,
        split: str = "train",
        length: int | None = None,
        min_length: int | None = None,
        start: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        validate_int(batch_size, name="batch_size")
        validate_ge(batch_size, 1, name="batch_size")
        validate_int(seed, name="seed")
        validate_isinstance(split, str, name="split")
        validate_int(start, name="start")
        validate_ge(start, 0, name="start")
        self._model = Model.resolve(model)
        self._length, self._min_length = _validate_lengths(self._model, length, min_length)
        self._batch_size = int(batch_size)
        self._seed = int(seed)
        self._split = split
        self._start = int(start)
        self._device = str(torch.device(device))

    @override
    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        info = data.get_worker_info()
        worker = 0 if info is None else info.id
        rank = _get_rank()
        for index in itertools.count(self._start):
            yield self.generate_batch(index, rank=rank, worker=worker)

    def generate_batch(
        self, index: int, *, rank: int = 0, worker: int = 0
    ) -> dict[str, torch.Tensor]:
        r"""Generate one batch of the stream.

        Args:
            index: The index of the batch, at least 0.
            rank: The rank of the process.
            worker: The index of the worker.

        Returns:
            The batch.

        Raises:
            TypeError: if an argument is not an integer.
            ValueError: if an argument is negative.

        Example usage:

        ```pycon

        >>> from startorch.data import IterableDataset
        >>> from startorch.datasets.tabular import SwissRoll
        >>> dataset = IterableDataset(SwissRoll(), batch_size=4, seed=1)
        >>> dataset.generate_batch(1000)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        stream = Stream(self._seed).child(self._split).child("batches")
        for name, value in (("rank", rank), ("worker", worker), ("index", index)):
            validate_int(value, name=name)
            validate_ge(value, 0, name=name)
            stream = stream.child(str(int(value)))
        return self._model.sample(
            self._batch_size,
            length=self._length,
            min_length=self._min_length,
            rng=stream,
            device=self._device,
        )


def _validate_lengths(
    model: Model, length: int | None, min_length: int | None
) -> tuple[int | None, int | None]:
    r"""Check the lengths given to a dataset.

    Args:
        model: The model.
        length: The number of time steps.
        min_length: The minimum number of time steps.

    Returns:
        The lengths as Python integers.

    Raises:
        TypeError: if a length is not an integer.
        ValueError: if ``length`` is negative or does not match the time
            axis of the model.
    """
    if length is not None:
        validate_int(length, name="length")
        validate_ge(length, 0, name="length")
        length = int(length)
    check_length(length, model.has_time)
    if min_length is not None:
        check_min_length(min_length, length, model.variable_names)
        min_length = int(min_length)
    return length, min_length


def _get_rank() -> int:
    r"""Get the rank of the process.

    Returns:
        The rank of ``torch.distributed`` if it is initialized, otherwise
            the environment variable ``RANK``, which the workers of a
            ``DataLoader`` inherit, otherwise 0.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return int(os.environ.get("RANK", "0"))


def _get_example(block: dict[str, torch.Tensor], offset: int) -> dict[str, torch.Tensor]:
    r"""Get one example of a block.

    Args:
        block: The examples of the block.
        offset: The position of the example in the block.

    Returns:
        A copy of the example, so the block cannot be changed through it.
    """
    return {key: value[offset].clone() for key, value in block.items()}
