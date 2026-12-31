from __future__ import annotations

import itertools
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from torch.utils.data import DataLoader

from startorch.data import BlockSampler, Dataset, IterableDataset
from startorch.datasets.tabular import Friedman1Regression

######################################
#     Integration tests of data      #
######################################


def load(batch_size: int, num_workers: int) -> list:
    dataset = Dataset(Friedman1Regression(), num_examples=20, block_size=8, seed=1)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    return [value for batch in loader for value in batch["feature"]]


@pytest.mark.parametrize(("batch_size", "num_workers"), [(3, 0), (20, 0), (4, 2)])
def test_data_loader_does_not_depend_on_batches_or_workers(
    batch_size: int, num_workers: int
) -> None:
    assert objects_are_equal(load(batch_size, num_workers), load(1, 0))


def test_data_loader_shuffled_generates_each_block_once() -> None:
    dataset = Dataset(Friedman1Regression(), num_examples=1000, block_size=64, seed=1)
    loader = DataLoader(
        dataset, batch_size=10, sampler=BlockSampler(dataset, rng=make_torch_generator(1))
    )
    with patch.object(dataset, "generate_block", wraps=dataset.generate_block) as mock:
        list(loader)
    assert sorted(args.args[0] for args in mock.call_args_list) == list(range(16))


def test_data_loader_shuffled_keeps_the_values() -> None:
    dataset = Dataset(Friedman1Regression(), num_examples=20, block_size=8, seed=1)
    sampler = BlockSampler(dataset, rng=make_torch_generator(1))
    loader = DataLoader(dataset, batch_size=3, sampler=sampler, num_workers=2)
    values = torch.cat([batch["feature"] for batch in loader])
    order = list(BlockSampler(dataset, rng=make_torch_generator(1)))
    assert objects_are_equal(values, torch.stack([dataset[i]["feature"] for i in order]))


def stream(num_workers: int, num_batches: int) -> list:
    dataset = IterableDataset(Friedman1Regression(), batch_size=4, seed=1)
    loader = DataLoader(dataset, batch_size=None, num_workers=num_workers)
    return list(itertools.islice(loader, num_batches))


def test_data_loader_iterable_workers_do_not_repeat() -> None:
    values = torch.cat([batch["feature"] for batch in stream(2, 4)])
    assert values.unique(dim=0).shape[0] == 16


def test_data_loader_iterable_gives_the_batches_of_each_worker() -> None:
    dataset = IterableDataset(Friedman1Regression(), batch_size=4, seed=1)
    expected = [dataset.generate_batch(i, worker=w) for i in range(2) for w in range(2)]
    assert objects_are_equal(stream(2, 4), expected)
