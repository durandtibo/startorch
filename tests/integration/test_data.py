from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from torch.utils.data import DataLoader

from startorch.data import Dataset, IterableDataset, write_shards
from startorch.datasets.tabular import linear_regression

if TYPE_CHECKING:
    from pathlib import Path

######################################
#     Integration tests of data      #
######################################


# These tests do not use friedman1_regression: with it, the workers started with spawn do not
# exit, and the loader waits 5 seconds for each of them before it stops them.
def load(batch_size: int, num_workers: int) -> list:
    dataset = Dataset(linear_regression(weights=[1.0, 2.0]), num_examples=20, seed=1)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    return [value for batch in loader for value in batch["feature"]]


@pytest.mark.parametrize(("batch_size", "num_workers"), [(3, 0), (20, 0), (4, 2)])
def test_data_loader_does_not_depend_on_batches_or_workers(
    batch_size: int, num_workers: int
) -> None:
    assert objects_are_equal(load(batch_size, num_workers), load(1, 0))


def test_data_loader_shuffled_keeps_the_values() -> None:
    dataset = Dataset(linear_regression(weights=[1.0, 2.0]), num_examples=20, seed=1)
    loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        num_workers=2,
        generator=torch.Generator().manual_seed(1),
    )
    values = torch.cat([batch["feature"] for batch in loader])
    expected = dataset.generate(range(20))["feature"]
    assert objects_are_equal(values.sum(dim=1).sort().values, expected.sum(dim=1).sort().values)


def stream(num_workers: int, num_batches: int) -> list:
    dataset = IterableDataset(linear_regression(weights=[1.0, 2.0]), batch_size=4, seed=1)
    loader = DataLoader(dataset, batch_size=None, num_workers=num_workers)
    return list(itertools.islice(loader, num_batches))


def test_data_loader_iterable_workers_do_not_repeat() -> None:
    values = torch.cat([batch["feature"] for batch in stream(2, 4)])
    assert values.unique(dim=0).shape[0] == 16


def test_data_loader_iterable_gives_the_examples_of_one_process() -> None:
    assert objects_are_equal(stream(2, 4), stream(0, 4))


def test_write_shards_in_parallel(tmp_path: Path) -> None:
    dataset = Dataset(linear_regression(weights=[1.0, 2.0]), num_examples=20, seed=1)
    shards = write_shards(dataset, tmp_path, shard_size=6, num_workers=2)
    values = torch.cat([torch.load(shard, weights_only=True)["feature"] for shard in shards])
    assert objects_are_equal(values, dataset.generate(range(20))["feature"])
