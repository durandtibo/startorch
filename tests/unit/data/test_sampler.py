from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.compose import Graph
from startorch.data import BlockDataset, BlockSampler
from startorch.tensor import Normal

##################################
#     Tests for BlockSampler     #
##################################


def make_dataset(num_examples: int = 10, block_size: int = 4) -> BlockDataset:
    return BlockDataset(
        Graph({"x": Normal()}), num_examples=num_examples, block_size=block_size, seed=1
    )


def test_block_sampler_len() -> None:
    assert len(BlockSampler(make_dataset())) == 10


@pytest.mark.parametrize(("num_examples", "block_size"), [(10, 4), (8, 4), (3, 4), (5, 1)])
def test_block_sampler_iter_is_a_permutation(num_examples: int, block_size: int) -> None:
    sampler = BlockSampler(make_dataset(num_examples, block_size), rng=make_torch_generator(1))
    assert sorted(sampler) == list(range(num_examples))


def test_block_sampler_iter_empty() -> None:
    assert list(BlockSampler(make_dataset(0))) == []


def test_block_sampler_iter_keeps_the_blocks_together() -> None:
    sampler = BlockSampler(make_dataset(12), rng=make_torch_generator(1))
    blocks = torch.tensor(list(sampler)) // 4
    assert torch.unique_consecutive(blocks).numel() == 3


def test_block_sampler_iter_shuffles() -> None:
    sampler = BlockSampler(make_dataset(100), rng=make_torch_generator(1))
    assert list(sampler) != list(range(100))


def test_block_sampler_iter_same_seed() -> None:
    dataset = make_dataset()
    first = list(BlockSampler(dataset, rng=make_torch_generator(1)))
    assert list(BlockSampler(dataset, rng=make_torch_generator(1))) == first


def test_block_sampler_iter_new_order_each_time() -> None:
    sampler = BlockSampler(make_dataset(100), rng=make_torch_generator(1))
    assert list(sampler) != list(sampler)


def test_block_sampler_iter_global_rng() -> None:
    sampler = BlockSampler(make_dataset(100))
    torch.manual_seed(1)
    first = list(sampler)
    torch.manual_seed(1)
    assert list(sampler) == first


@pytest.mark.parametrize(("name", "kwargs"), [("dataset", {}), ("rng", {"rng": 1})])
def test_block_sampler_incorrect_type(name: str, kwargs: dict) -> None:
    dataset = [1] if name == "dataset" else make_dataset()
    with pytest.raises(TypeError, match=name):
        BlockSampler(dataset, **kwargs)
