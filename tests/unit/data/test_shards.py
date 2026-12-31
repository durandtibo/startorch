from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import __version__
from startorch.core import Component, Full
from startorch.data import BlockDataset, write_shards
from startorch.example import Graph
from startorch.tensor import Normal

if TYPE_CHECKING:
    from pathlib import Path

##################################
#     Tests for write_shards     #
##################################


def make_dataset(num_examples: int = 10) -> BlockDataset:
    return BlockDataset(Graph({"x": Normal()}), num_examples=num_examples, block_size=4, seed=1)


def load(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True)


@pytest.mark.parametrize(("blocks_per_shard", "sizes"), [(1, [4, 4, 2]), (2, [8, 2]), (5, [10])])
def test_write_shards_sizes(tmp_path: Path, blocks_per_shard: int, sizes: list[int]) -> None:
    shards = write_shards(make_dataset(), tmp_path, blocks_per_shard=blocks_per_shard)
    assert [load(shard)["x"].shape[0] for shard in shards] == sizes


def test_write_shards_values(tmp_path: Path) -> None:
    dataset = make_dataset()
    shards = write_shards(dataset, tmp_path, blocks_per_shard=2)
    values = torch.cat([load(shard)["x"] for shard in shards])
    assert objects_are_equal(values, torch.stack([item["x"] for item in dataset]))


def test_write_shards_configuration(tmp_path: Path) -> None:
    dataset = make_dataset()
    write_shards(dataset, tmp_path)
    metadata = json.loads((tmp_path / "dataset.json").read_text())
    assert repr(Component.resolve(metadata["dataset"])) == repr(dataset)


def test_write_shards_metadata(tmp_path: Path) -> None:
    dataset = make_dataset()
    write_shards(dataset, tmp_path)
    assert json.loads((tmp_path / "dataset.json").read_text()) == {
        "format": 1,
        "startorch": __version__,
        "torch": str(torch.__version__),
        "dataset": dataset.to_config(),
    }


def test_write_shards_creates_directory(tmp_path: Path) -> None:
    write_shards(make_dataset(), tmp_path / "a" / "b")
    assert (tmp_path / "a" / "b" / "shard-00000.pt").is_file()


def test_write_shards_empty_dataset(tmp_path: Path) -> None:
    assert write_shards(make_dataset(0), tmp_path) == []


@pytest.mark.parametrize("name", ["dataset.json", "shard-00007.pt"])
def test_write_shards_existing_dataset(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_text("old")
    with pytest.raises(FileExistsError, match=r"already contains a dataset"):
        write_shards(make_dataset(), tmp_path)
    assert [(file.name, file.read_text()) for file in tmp_path.iterdir()] == [(name, "old")]


def test_write_shards_incorrect_blocks_per_shard(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"blocks_per_shard"):
        write_shards(make_dataset(), tmp_path, blocks_per_shard=0)


def test_write_shards_incorrect_dataset(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match=r"dataset"):
        write_shards([1, 2], tmp_path)


def test_write_shards_configuration_non_finite(tmp_path: Path) -> None:
    dataset = BlockDataset(Graph({"x": Full(math.nan)}), num_examples=1, seed=1)
    write_shards(dataset, tmp_path)
    assert "NaN" not in (tmp_path / "dataset.json").read_text()
