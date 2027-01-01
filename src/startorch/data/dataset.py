r"""Contain the datasets whose examples are sampled from a model."""

from __future__ import annotations

__all__ = ["Dataset", "IterableDataset"]

import itertools
import operator
import os
from typing import TYPE_CHECKING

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
    model on demand.

    The example ``i`` is ``model.sample(index=[i])``, on the CPU, with
    the random stream ``Stream(seed).child(split)``. So it only depends
    on the model, ``length``, ``min_length``, ``seed``, ``split`` and
    ``i``: not on the batch size of the loader, the number of workers,
    the order of the accesses or ``num_examples``. A batch of indices
    (``__getitems__``, which ``DataLoader`` uses) is sampled in one call.

    Args:
        model: The model or its configuration.
        num_examples: The number of examples.
        length: The number of time steps, required if, and only if, the
            model has a time axis.
        min_length: See ``Model.sample``.
        seed: The seed of the dataset.
        split: The name of the split. Datasets that only differ by their
            split have independent examples.

    Raises:
        TypeError: if ``num_examples``, ``length`` or ``seed`` is not an
            integer, ``split`` is not a string or ``model`` is not a
            model.
        ValueError: if ``num_examples`` or ``length`` is negative,
            ``length`` does not match the time axis or ``min_length`` is
            not valid, see ``Model.sample``.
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
        seed: int,
        split: str = "train",
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(seed, name="seed")
        validate_isinstance(split, str, name="split")
        self._model = Model.resolve(model)
        self._length, self._min_length = _validate_lengths(self._model, length, min_length)
        self._num_examples = int(num_examples)
        self._seed = int(seed)
        self._split = split

    def __len__(self) -> int:
        return self._num_examples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, torch.Tensor]]:
        batch = self.generate([self._find_position(index) for index in indices])
        return [_get_example(batch, i) for i in range(len(indices))]

    def generate(self, index: Sequence[int] | torch.Tensor) -> dict[str, torch.Tensor]:
        r"""Generate a batch of examples.

        Args:
            index: The index of each example, at least 0. It can be
                greater than the number of examples.

        Returns:
            The batch.

        Raises:
            TypeError: if ``index`` is not a sequence of integers.
            ValueError: if an index is negative.

        Example usage:

        ```pycon

        >>> from startorch.data import Dataset
        >>> from startorch.datasets.tabular import SwissRoll
        >>> dataset = Dataset(SwissRoll(), num_examples=100, seed=1)
        >>> dataset.generate(range(8, 12))["feature"].shape
        torch.Size([4, 3])

        ```
        """
        return self._model.sample(
            index=index,
            length=self._length,
            min_length=self._min_length,
            rng=Stream(self._seed).child(self._split),
            device="cpu",
        )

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


class IterableDataset(Component, data.IterableDataset):
    r"""Implement an endless stream of batches sampled from a model.

    The stream is the examples of a ``Dataset`` of the same model,
    ``seed`` and ``split``, without end: the batch ``n`` has the
    examples ``start + n * batch_size`` to
    ``start + (n + 1) * batch_size - 1``. The batches are split between
    the processes and the workers of a ``DataLoader``: the consumer
    ``c`` of ``k`` gives the batches ``c``, ``c + k``, ``c + 2k``, etc.
    So ``k`` consumers give the same examples as one, in an order that
    depends on ``k``. The rank and the number of processes are the ones
    of ``torch.distributed`` if it is initialized, otherwise the
    environment variables ``RANK`` and ``WORLD_SIZE``, otherwise 0 and 1.

    The dataset has no state: each iteration starts at ``start``, so two
    iterations give the same batches. To resume, make the dataset with
    the index of the next example as ``start``, which is ``batch_size``
    times the number of batches that all the consumers gave, if they
    gave the same number.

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
        start: The index of the first example, at least 0.
        device: The device of the batches.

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
        worker, num_workers = (0, 1) if info is None else (info.id, info.num_workers)
        rank, world_size = _get_rank()
        for index in itertools.count(rank * num_workers + worker, world_size * num_workers):
            yield self.generate_batch(index)

    def generate_batch(self, index: int) -> dict[str, torch.Tensor]:
        r"""Generate one batch of the stream.

        Args:
            index: The index of the batch, at least 0.

        Returns:
            The batch.

        Raises:
            TypeError: if ``index`` is not an integer.
            ValueError: if ``index`` is negative.

        Example usage:

        ```pycon

        >>> from startorch.data import IterableDataset
        >>> from startorch.datasets.tabular import SwissRoll
        >>> dataset = IterableDataset(SwissRoll(), batch_size=4, seed=1)
        >>> dataset.generate_batch(1000)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        validate_int(index, name="index")
        validate_ge(index, 0, name="index")
        first = self._start + int(index) * self._batch_size
        return self._model.sample(
            index=range(first, first + self._batch_size),
            length=self._length,
            min_length=self._min_length,
            rng=Stream(self._seed).child(self._split),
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


def _get_rank() -> tuple[int, int]:
    r"""Get the rank of the process and the number of processes.

    Returns:
        The ones of ``torch.distributed`` if it is initialized, otherwise
            the environment variables ``RANK`` and ``WORLD_SIZE``, which
            the workers of a ``DataLoader`` inherit, otherwise 0 and 1.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def _get_example(block: dict[str, torch.Tensor], offset: int) -> dict[str, torch.Tensor]:
    r"""Get one example of a block.

    Args:
        block: The examples of the block.
        offset: The position of the example in the block.

    Returns:
        A copy of the example, so the block cannot be changed through it.
    """
    return {key: value[offset].clone() for key, value in block.items()}
