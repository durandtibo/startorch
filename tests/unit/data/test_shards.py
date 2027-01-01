from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import __version__
from startorch.core import Component, Constant, Model
from startorch.data import Dataset, write_shards
from startorch.data.shards import _ShardWriter
from startorch.laws import Normal

##################################
#     Tests for write_shards     #
##################################


def make_dataset(num_examples: int = 10) -> Dataset:
    return Dataset(Model({"x": Normal()}), num_examples=num_examples, seed=1)


def load(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True)


@pytest.mark.parametrize(("shard_size", "sizes"), [(4, [4, 4, 2]), (8, [8, 2]), (20, [10])])
def test_write_shards_sizes(tmp_path: Path, shard_size: int, sizes: list[int]) -> None:
    shards = write_shards(make_dataset(), tmp_path, shard_size=shard_size)
    assert [load(shard)["x"].shape[0] for shard in shards] == sizes


def test_write_shards_values(tmp_path: Path) -> None:
    dataset = make_dataset()
    shards = write_shards(dataset, tmp_path, shard_size=8)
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
        "format": 2,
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


@pytest.mark.parametrize(("name", "value"), [("shard_size", 0), ("num_workers", -1)])
def test_write_shards_incorrect_value(tmp_path: Path, name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        write_shards(make_dataset(), tmp_path, **{name: value})


@pytest.mark.parametrize("name", ["shard_size", "num_workers"])
def test_write_shards_incorrect_type(tmp_path: Path, name: str) -> None:
    with pytest.raises(TypeError, match=name):
        write_shards(make_dataset(), tmp_path, **{name: 1.5})


def test_write_shards_incorrect_dataset(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match=r"dataset"):
        write_shards([1, 2], tmp_path)


def test_write_shards_configuration_non_finite(tmp_path: Path) -> None:
    dataset = Dataset(Model({"x": Constant(math.nan)}), num_examples=1, seed=1)
    write_shards(dataset, tmp_path)
    assert "NaN" not in (tmp_path / "dataset.json").read_text()


##################################
#     Tests for _ShardWriter     #
##################################


@pytest.mark.parametrize(("num_examples", "length"), [(0, 0), (8, 2), (10, 3)])
def test_shard_writer_len(tmp_path: Path, num_examples: int, length: int) -> None:
    assert len(_ShardWriter(make_dataset(num_examples), tmp_path, shard_size=4)) == length


def test_shard_writer_getitem(tmp_path: Path) -> None:
    dataset = make_dataset()
    file = _ShardWriter(dataset, tmp_path, shard_size=4)[2]
    assert objects_are_equal(load(Path(file)), dataset.generate([8, 9]))


@pytest.mark.parametrize("index", [-1, 3])
def test_shard_writer_getitem_out_of_range(tmp_path: Path, index: int) -> None:
    with pytest.raises(IndexError, match=r"out of range for 3 shards"):
        _ShardWriter(make_dataset(), tmp_path, shard_size=4)[index]
