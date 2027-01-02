r"""Contain the function that saves a dataset in several files."""

from __future__ import annotations

__all__ = ["write_shards"]

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance
from torch.utils import data
from torch.utils.data import DataLoader

from startorch import __version__
from startorch.data.dataset import Dataset
from startorch.data.formats import (
    SUFFIXES,
    check_format,
    write_arrow,
    write_parquet,
    write_webdataset,
)

if TYPE_CHECKING:
    import os

_CONFIG_FILE = "dataset.json"
# the version of the layout of ``dataset.json``
_FORMAT = 2


def write_shards(
    dataset: Dataset,
    path: str | os.PathLike[str],
    *,
    shard_size: int = 10_000,
    num_workers: int = 0,
    file_format: str = "pt",
) -> list[Path]:
    r"""Save a dataset in files of consecutive examples, without holding
    it in memory.

    The directory contains ``shard-00000.pt``, ``shard-00001.pt``, etc.,
    each one a dictionary of tensors saved with ``torch.save``, and
    ``dataset.json``. The last shard can have fewer examples.

    ``file_format`` changes the files of the shards:

    - ``'pt'``: a dictionary of tensors saved with ``torch.save``.
    - ``'webdataset'``: tar files ``.tar`` of the WebDataset format, see
      ``formats.write_webdataset``.
    - ``'parquet'`` and ``'arrow'``: ``.parquet`` or ``.arrow`` files
      with one row per example, see ``formats.write_parquet``. They need
      the optional dependencies of ``startorch[arrow]``.

    For the other formats than ``'pt'``, the values shared by the
    examples are written in each example, and ``dataset.json`` has the
    key ``file_format``.

    ``dataset.json`` has the keys ``format`` (the version of its
    layout, 2), ``startorch`` and ``torch`` (the versions that generated
    the values) and ``dataset`` (the configuration of the dataset).

    Args:
        dataset: The dataset.
        path: The directory, which is created if needed.
        shard_size: The number of examples of a shard, at least 1.
        num_workers: The number of processes that write the shards, at
            least 0. 0 means the current process. The shards do not
            depend on it.
        file_format: The format of the shards.

    Returns:
        The paths of the shards, in the order of the examples.

    Raises:
        TypeError: if ``dataset`` is not a ``Dataset`` or ``shard_size``
            or ``num_workers`` is not an integer.
        ValueError: if ``shard_size`` is lower than 1 or ``num_workers``
            is negative or ``file_format`` is unknown.
        RuntimeError: if a package of the format is not installed.
        FileExistsError: if the directory already has shards or a
            ``dataset.json``. Nothing is written.

    Example usage:

    ```pycon

    >>> import tempfile
    >>> from startorch.data import Dataset, write_shards
    >>> from startorch.datasets.tabular import swiss_roll
    >>> dataset = Dataset(swiss_roll(), num_examples=10, seed=1)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     [path.name for path in write_shards(dataset, tmp, shard_size=4)]
    ...
    ['shard-00000.pt', 'shard-00001.pt', 'shard-00002.pt']

    ```
    """
    validate_isinstance(dataset, Dataset, name="dataset")
    validate_int(shard_size, name="shard_size")
    validate_ge(shard_size, 1, name="shard_size")
    validate_int(num_workers, name="num_workers")
    validate_ge(num_workers, 0, name="num_workers")
    check_format(file_format)
    path = Path(path)
    if (path / _CONFIG_FILE).exists() or any(path.glob("shard-*")):
        msg = f"The directory {path} already contains a dataset"
        raise FileExistsError(msg)
    metadata = {
        "format": _FORMAT,
        "startorch": __version__,
        "torch": str(torch.__version__),
        "dataset": dataset.to_config(),
    }
    if file_format != "pt":
        metadata["file_format"] = file_format
    content = json.dumps(metadata, allow_nan=False)
    path.mkdir(parents=True, exist_ok=True)
    writer = _ShardWriter(dataset, path, int(shard_size), file_format)
    shards = [Path(file) for file in DataLoader(writer, batch_size=None, num_workers=num_workers)]
    (path / _CONFIG_FILE).write_text(content)
    return shards


class _ShardWriter(data.Dataset):
    r"""Define the dataset whose item ``i`` writes the shard ``i`` of a
    dataset and gives its path, so a ``DataLoader`` writes the shards in
    parallel.

    Args:
        dataset: The dataset.
        path: The directory of the shards.
        shard_size: The number of examples of a shard.
        file_format: The format of the shards.
    """

    def __init__(
        self, dataset: Dataset, path: Path, shard_size: int, file_format: str = "pt"
    ) -> None:
        self._dataset = dataset
        self._path = path
        self._shard_size = shard_size
        self._file_format = file_format

    def __len__(self) -> int:
        return math.ceil(len(self._dataset) / self._shard_size)

    def __getitem__(self, index: int) -> str:
        if not 0 <= index < len(self):
            msg = f"Index {index} is out of range for {len(self)} shards"
            raise IndexError(msg)
        start = index * self._shard_size
        stop = min(start + self._shard_size, len(self._dataset))
        file = self._path / f"shard-{index:05d}{SUFFIXES[self._file_format]}"
        batch = self._dataset.generate(range(start, stop))
        _write_shard(batch, file, self._file_format, start=start, dataset=self._dataset)
        return str(file)


def _write_shard(
    batch: dict[str, torch.Tensor],
    file: Path,
    file_format: str,
    *,
    start: int,
    dataset: Dataset,
) -> None:
    r"""Write a batch of a dataset in a file of a format.

    Args:
        batch: The batch.
        file: The path of the file.
        file_format: The format, see ``write_shards``.
        start: The index of the first example of the batch.
        dataset: The dataset.
    """
    if file_format == "pt":
        torch.save(batch, file)
    elif file_format == "webdataset":
        write_webdataset(batch, file, start=start, shared=dataset.shared_keys)
    elif file_format == "parquet":
        write_parquet(batch, file, shared=dataset.shared_keys)
    else:
        write_arrow(batch, file, shared=dataset.shared_keys)
