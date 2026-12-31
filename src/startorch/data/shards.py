r"""Contain the function that saves a dataset in several files."""

from __future__ import annotations

__all__ = ["write_shards"]

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int, validate_isinstance

from startorch import __version__
from startorch.data.block import BlockDataset

if TYPE_CHECKING:
    import os

_CONFIG_FILE = "dataset.json"
# the version of the layout of ``dataset.json``
_FORMAT = 1


def write_shards(
    dataset: BlockDataset, path: str | os.PathLike[str], *, blocks_per_shard: int = 1
) -> list[Path]:
    r"""Save a dataset in files of consecutive examples, without holding
    it in memory.

    The directory contains ``shard-00000.pt``, ``shard-00001.pt``, etc.,
    each one a dictionary of tensors saved with ``torch.save``, and
    ``dataset.json``. The last shard can have fewer examples.

    ``dataset.json`` has the keys ``format`` (the version of its
    layout, 1), ``startorch`` and ``torch`` (the versions that generated
    the values, which are only stable for a given pair of versions) and
    ``dataset`` (the configuration of the dataset).

    Args:
        dataset: The dataset.
        path: The directory, which is created if needed.
        blocks_per_shard: The number of blocks of a shard, at least 1.

    Returns:
        The paths of the shards, in the order of the examples.

    Raises:
        TypeError: if ``dataset`` is not a ``BlockDataset`` or
            ``blocks_per_shard`` is not an integer.
        ValueError: if ``blocks_per_shard`` is lower than 1.
        FileExistsError: if the directory already has shards or a
            ``dataset.json``. Nothing is written.

    Example usage:

    ```pycon

    >>> import tempfile
    >>> from startorch.data import BlockDataset, write_shards
    >>> from startorch.example.tabular import SwissRoll
    >>> dataset = BlockDataset(SwissRoll(), num_examples=10, block_size=4, seed=1)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     [path.name for path in write_shards(dataset, tmp)]
    ...
    ['shard-00000.pt', 'shard-00001.pt', 'shard-00002.pt']

    ```
    """
    validate_isinstance(dataset, BlockDataset, name="dataset")
    validate_int(blocks_per_shard, name="blocks_per_shard")
    validate_ge(blocks_per_shard, 1, name="blocks_per_shard")
    path = Path(path)
    if (path / _CONFIG_FILE).exists() or any(path.glob("shard-*.pt")):
        msg = f"The directory {path} already contains a dataset"
        raise FileExistsError(msg)
    metadata = {
        "format": _FORMAT,
        "startorch": __version__,
        "torch": str(torch.__version__),
        "dataset": dataset.to_config(),
    }
    content = json.dumps(metadata, allow_nan=False)
    path.mkdir(parents=True, exist_ok=True)
    num_examples = len(dataset)
    block_size = dataset.block_size
    num_blocks = -(-num_examples // block_size)
    shards = []
    for start in range(0, num_blocks, blocks_per_shard):
        blocks = [
            dataset.generate_block(i)
            for i in range(start, min(start + blocks_per_shard, num_blocks))
        ]
        stop = num_examples - start * block_size
        shard = {key: torch.cat([block[key] for block in blocks])[:stop] for key in blocks[0]}
        # clone, so a truncated shard does not save the whole block
        shard = {key: value.clone() for key, value in shard.items()}
        file = path / f"shard-{len(shards):05d}.pt"
        torch.save(shard, file)
        shards.append(file)
    (path / _CONFIG_FILE).write_text(content)
    return shards
