r"""Contain the writers of a shard in the file formats of
``write_shards``."""

from __future__ import annotations

__all__ = ["SUFFIXES", "check_format", "write_arrow", "write_parquet", "write_webdataset"]

import io
import tarfile
from importlib import import_module
from typing import TYPE_CHECKING, Any

import torch
from coola.utils.imports import check_package

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet
    from pathlib import Path

# the suffix of the shards of each format
SUFFIXES = {"pt": ".pt", "webdataset": ".tar", "parquet": ".parquet", "arrow": ".arrow"}


def check_format(file_format: str) -> None:
    r"""Check a file format and that the packages that write it are
    installed.

    Args:
        file_format: The format, a key of ``SUFFIXES``.

    Raises:
        ValueError: if the format is unknown.
        RuntimeError: if a package of the format is not installed.

    Example usage:

    ```pycon

    >>> from startorch.data.formats import check_format
    >>> check_format("webdataset")

    ```
    """
    if file_format not in SUFFIXES:
        msg = f"`file_format` has to be one of {tuple(SUFFIXES)} (received {file_format!r})"
        raise ValueError(msg)
    if file_format in ("parquet", "arrow"):
        check_package("pyarrow")
        check_package("numpy")


def write_webdataset(
    batch: dict[str, torch.Tensor], file: Path, *, start: int, shared: AbstractSet[str]
) -> None:
    r"""Write a batch in a tar file of the WebDataset format.

    The example ``i`` has one member ``{start + i:08d}.{key}.pth`` for
    each key, saved with ``torch.save``.

    Args:
        batch: The batch, of tensors whose first dimension is the
            examples, except the shared ones.
        file: The path of the file.
        start: The index of the first example of the batch.
        shared: The keys of the values shared by the examples, which are
            written in each example.

    Example usage:

    ```pycon

    >>> import tempfile, tarfile, torch
    >>> from pathlib import Path
    >>> from startorch.data.formats import write_webdataset
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     file = Path(tmp) / "data.tar"
    ...     write_webdataset({"x": torch.arange(2)}, file, start=5, shared=set())
    ...     with tarfile.open(file) as tar:
    ...         tar.getnames()
    ...
    ['00000005.x.pth', '00000006.x.pth']

    ```
    """
    num_examples = _count_examples(batch, shared)
    with tarfile.open(file, "w") as tar:
        for i in range(num_examples):
            for key, value in batch.items():
                buffer = io.BytesIO()
                # a clone, so that only the values of the example are saved
                torch.save((value if key in shared else value[i]).clone(), buffer)
                info = tarfile.TarInfo(f"{start + i:08d}.{key}.pth")
                info.size = buffer.tell()
                buffer.seek(0)
                tar.addfile(info, buffer)


def write_parquet(batch: dict[str, torch.Tensor], file: Path, *, shared: AbstractSet[str]) -> None:
    r"""Write a batch in a Parquet file, with one row per example.

    A value that is not a scalar is a column of nested lists of fixed
    sizes. This function needs ``pyarrow`` and ``numpy``.

    Args:
        batch: The batch, see ``write_webdataset``.
        file: The path of the file.
        shared: The keys of the shared values.

    Raises:
        RuntimeError: if a package is not installed.

    Example usage:

    ```pycon

    >>> import tempfile, torch
    >>> from pathlib import Path
    >>> import pyarrow.parquet
    >>> from startorch.data.formats import write_parquet
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     file = Path(tmp) / "data.parquet"
    ...     write_parquet({"x": torch.arange(2)}, file, shared=set())
    ...     pyarrow.parquet.read_table(file).to_pydict()
    ...
    {'x': [0, 1]}

    ```
    """
    check_format("parquet")
    import_module("pyarrow.parquet").write_table(_make_table(batch, shared), file)


def write_arrow(batch: dict[str, torch.Tensor], file: Path, *, shared: AbstractSet[str]) -> None:
    r"""Write a batch in an Arrow IPC file, with one row per example.

    See ``write_parquet`` for the columns. This function needs
    ``pyarrow`` and ``numpy``.

    Args:
        batch: The batch, see ``write_webdataset``.
        file: The path of the file.
        shared: The keys of the shared values.

    Raises:
        RuntimeError: if a package is not installed.

    Example usage:

    ```pycon

    >>> import tempfile, torch
    >>> from pathlib import Path
    >>> import pyarrow.ipc
    >>> from startorch.data.formats import write_arrow
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     file = Path(tmp) / "data.arrow"
    ...     write_arrow({"x": torch.arange(2)}, file, shared=set())
    ...     pyarrow.ipc.open_file(file).read_all().to_pydict()
    ...
    {'x': [0, 1]}

    ```
    """
    check_format("arrow")
    pyarrow = import_module("pyarrow")
    table = _make_table(batch, shared)
    with (
        pyarrow.OSFile(str(file), "wb") as sink,
        pyarrow.ipc.new_file(sink, table.schema) as writer,
    ):
        writer.write_table(table)


def _count_examples(batch: dict[str, torch.Tensor], shared: AbstractSet[str]) -> int:
    r"""Get the number of examples of a batch.

    Args:
        batch: The batch.
        shared: The keys of the shared values.

    Returns:
        The number of examples.

    Raises:
        ValueError: if all the values are shared.
    """
    for key, value in batch.items():
        if key not in shared:
            return len(value)
    msg = "The dataset has only shared values, so it has no rows to write"
    raise ValueError(msg)


def _make_table(batch: dict[str, torch.Tensor], shared: AbstractSet[str]) -> Any:
    r"""Make the Arrow table of a batch.

    Args:
        batch: The batch.
        shared: The keys of the shared values, which are repeated in each
            row.

    Returns:
        The ``pyarrow.Table``.
    """
    num_examples = _count_examples(batch, shared)
    columns = {
        key: _make_column(value.expand(num_examples, *value.shape) if key in shared else value)
        for key, value in batch.items()
    }
    return import_module("pyarrow").table(columns)


def _make_column(value: torch.Tensor) -> Any:
    r"""Make the Arrow array of the values of the examples.

    Args:
        value: The values, whose first dimension is the examples.

    Returns:
        The ``pyarrow.Array``, of nested lists of fixed sizes, except
            the empty ones.
    """
    pyarrow = import_module("pyarrow")
    array = pyarrow.array(value.flatten().numpy(force=True))
    for dim in range(value.ndim - 1, 0, -1):
        size = value.shape[dim]
        if size:
            array = pyarrow.FixedSizeListArray.from_arrays(array, size)
        else:
            # a list of a fixed size cannot be empty
            offsets = pyarrow.array([0] * (value.shape[:dim].numel() + 1), type=pyarrow.int32())
            array = pyarrow.ListArray.from_arrays(offsets, array)
    return array
