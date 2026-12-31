from __future__ import annotations

import pytest
from coola.equality import objects_are_equal
from torch.utils.data import DataLoader

from startorch.data import BlockDataset
from startorch.example.tabular import Friedman1Regression

######################################
#     Integration tests of data      #
######################################


def load(batch_size: int, num_workers: int) -> list:
    dataset = BlockDataset(Friedman1Regression(), num_examples=20, block_size=8, seed=1)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    return [value for batch in loader for value in batch["feature"]]


@pytest.mark.parametrize(("batch_size", "num_workers"), [(3, 0), (20, 0), (4, 2)])
def test_data_loader_does_not_depend_on_batches_or_workers(
    batch_size: int, num_workers: int
) -> None:
    assert objects_are_equal(load(batch_size, num_workers), load(1, 0))
