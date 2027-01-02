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
from startorch.core.expr import split_sizes
from startorch.core.model import Model
from startorch.core.stream import Stream

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence


class Dataset(Component, data.Dataset):
    r"""Implement a map-style dataset whose examples are sampled from a
    model on demand.

    The example ``i`` is ``model.sample(index=[i])``, on the CPU, with
    the random stream ``Stream(seed).child(split)``. So it only depends
    on the model, ``sizes``, ``seed``, ``split`` and
    ``i``: not on the batch size of the loader, the number of workers,
    the order of the accesses or ``num_examples``. A batch of indices
    (``__getitems__``, which ``DataLoader`` uses) is sampled in one call.

    The shared variables of the model are the ones of the task 0 of
    ``seed``, so the splits share them. Each example has the whole value
    of a shared output.

    Args:
        model: The model or its configuration.
        num_examples: The number of examples.
        sizes: The size of each axis of the model, see
            ``Model.sample``.
        seed: The seed of the dataset.
        split: The name of the split. Datasets that only differ by their
            split have independent examples.

    Raises:
        TypeError: if ``num_examples``, ``seed`` or a size is not an
            integer, ``split`` is not a string or ``model`` is not a
            model.
        ValueError: if ``num_examples`` is negative or ``sizes`` are not
            valid, see ``Model.sample``.
        IndexError: when an example is read, if the index is not in
            ``[-num_examples, num_examples)``.

    Example usage:

    ```pycon

    >>> from startorch.data import Dataset
    >>> from startorch.datasets.tabular import friedman1_regression
    >>> dataset = Dataset(friedman1_regression(), num_examples=10_000_000, seed=42)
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
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
        seed: int,
        split: str = "train",
    ) -> None:
        validate_int(num_examples, name="num_examples")
        validate_ge(num_examples, 0, name="num_examples")
        validate_int(seed, name="seed")
        validate_isinstance(split, str, name="split")
        self._model = Model.resolve(model)
        self._sizes = _validate_sizes(self._model, sizes)
        self._num_examples = int(num_examples)
        self._seed = int(seed)
        self._split = split

    def __len__(self) -> int:
        return self._num_examples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: Sequence[int]) -> list[dict[str, torch.Tensor]]:
        batch = self.generate([self._find_position(index) for index in indices])
        shared = _shared_keys(self._model)
        return [_get_example(batch, i, shared=shared) for i in range(len(indices))]

    @property
    def shared_keys(self) -> frozenset[str]:
        r"""The keys of the values shared by the examples, which have
        no dimension of examples in the batches.

        Example usage:

        ```pycon

        >>> from startorch.data import Dataset
        >>> from startorch.datasets.tabular import swiss_roll
        >>> Dataset(swiss_roll(), num_examples=2, seed=1).shared_keys
        frozenset()

        ```
        """
        return _shared_keys(self._model)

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
        >>> from startorch.datasets.tabular import swiss_roll
        >>> dataset = Dataset(swiss_roll(), num_examples=100, seed=1)
        >>> dataset.generate(range(8, 12))["feature"].shape
        torch.Size([4, 3])

        ```
        """
        return self._model.sample(
            index=index,
            sizes=self._sizes,
            rng=Stream(self._seed),
            split=self._split,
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
        sizes: The size of each axis of the model, see
            ``Model.sample``.
        start: The index of the first example, at least 0, or of the
            first task with ``num_tasks``.
        num_tasks: If given, a batch has ``num_tasks`` new tasks of
            ``batch_size`` examples: the values have the shape
            ``(num_tasks, batch_size, ...)``, and the shared ones
            ``(num_tasks, ...)``. The batch ``n`` has the tasks
            ``start + n * num_tasks`` to ``start + (n + 1) * num_tasks - 1``.
            ``None`` means the examples of the task 0.
        device: The device of the batches.

    Raises:
        TypeError: if ``batch_size``, ``seed``, ``start`` or a size is
            not an integer, ``split`` is not a string or ``model`` is not
            a model.
        ValueError: if ``batch_size`` is lower than 1, ``start`` is
            negative or ``sizes`` are not valid, see ``Model.sample``.

    Example usage:

    ```pycon

    >>> import itertools
    >>> from torch.utils.data import DataLoader
    >>> from startorch.data import IterableDataset
    >>> from startorch.datasets.tabular import swiss_roll
    >>> dataset = IterableDataset(swiss_roll(), batch_size=4, seed=1)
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
        sizes: Mapping[str, int | tuple[int, int]] | None = None,
        start: int = 0,
        device: torch.device | str = "cpu",
        num_tasks: int | None = None,
    ) -> None:
        validate_int(batch_size, name="batch_size")
        validate_ge(batch_size, 1, name="batch_size")
        validate_int(seed, name="seed")
        validate_isinstance(split, str, name="split")
        validate_int(start, name="start")
        validate_ge(start, 0, name="start")
        if num_tasks is not None:
            validate_int(num_tasks, name="num_tasks")
            validate_ge(num_tasks, 1, name="num_tasks")
        self._num_tasks = None if num_tasks is None else int(num_tasks)
        self._model = Model.resolve(model)
        self._sizes = _validate_sizes(self._model, sizes)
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
        >>> from startorch.datasets.tabular import swiss_roll
        >>> dataset = IterableDataset(swiss_roll(), batch_size=4, seed=1)
        >>> dataset.generate_batch(1000)["feature"].shape
        torch.Size([4, 3])

        ```
        """
        validate_int(index, name="index")
        validate_ge(index, 0, name="index")
        tasks = None
        first = self._start + int(index) * self._batch_size
        if self._num_tasks is not None:
            start = self._start + int(index) * self._num_tasks
            tasks, first = range(start, start + self._num_tasks), 0
        return self._model.sample(
            index=range(first, first + self._batch_size),
            sizes=self._sizes,
            rng=Stream(self._seed),
            split=self._split,
            tasks=tasks,
            device=self._device,
        )


def _validate_sizes(
    model: Model, sizes: Mapping[str, int | tuple[int, int]] | None
) -> dict[str, int | tuple[int, int]]:
    r"""Check the sizes given to a dataset.

    Args:
        model: The model.
        sizes: The size of each axis, see ``Model.sample``.

    Returns:
        The sizes as Python integers.

    Raises:
        TypeError: if a size is not an integer.
        ValueError: if the sizes are not the ones of the axes of the
            model or are not valid.
    """
    maxima, minima = split_sizes(sizes, model.axes, model.variable_names)
    return {axis: (minima[axis], size) if axis in minima else size for axis, size in maxima.items()}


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


def _shared_keys(model: Model) -> frozenset[str]:
    r"""Get the outputs of a model that are shared by the examples.

    Args:
        model: The model.

    Returns:
        Their names.
    """
    return frozenset(name for name, var in model.schema.items() if var.shared)


def _get_example(
    block: dict[str, torch.Tensor], offset: int, *, shared: frozenset[str] = frozenset()
) -> dict[str, torch.Tensor]:
    r"""Get one example of a block.

    Args:
        block: The examples of the block.
        offset: The position of the example in the block.
        shared: The keys whose value is the one of all the examples.

    Returns:
        A copy of the example, so the block cannot be changed through it.
    """
    return {
        key: value.clone() if key in shared else value[offset].clone()
        for key, value in block.items()
    }
