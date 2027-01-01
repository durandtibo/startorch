from __future__ import annotations

import itertools
import pickle
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock, call, patch

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Component, Model
from startorch.data import Dataset, IterableDataset
from startorch.data.dataset import _get_example, _get_rank, _validate_lengths
from startorch.datasets.tabular import SwissRoll
from startorch.laws import Normal

if TYPE_CHECKING:
    from collections.abc import Callable

##################################
#     Tests for Dataset     #
##################################


def make_dataset(num_examples: int = 10, block_size: int = 4, seed: int = 1) -> Dataset:
    return Dataset(
        Model({"x": Normal()}), num_examples=num_examples, block_size=block_size, seed=seed
    )


def test_dataset_repr() -> None:
    assert str(make_dataset()).startswith("Dataset(")


@pytest.mark.parametrize("num_examples", [0, 10])
def test_dataset_len(num_examples: int) -> None:
    assert len(make_dataset(num_examples)) == num_examples


def test_dataset_getitem() -> None:
    dataset = make_dataset()
    assert objects_are_equal(dataset[6], {"x": dataset.generate_block(1)["x"][2]})


def test_dataset_getitem_negative() -> None:
    dataset = make_dataset()
    assert objects_are_equal(dataset[-1], dataset[9])


def test_dataset_getitem_does_not_depend_on_order() -> None:
    dataset = make_dataset()
    first = dataset[0]
    dataset[9]
    assert objects_are_equal(dataset[0], first)


def test_dataset_getitem_does_not_depend_on_num_examples() -> None:
    assert objects_are_equal(make_dataset(10)[9], make_dataset(1000)[9])


def test_dataset_getitem_different_seeds() -> None:
    assert not make_dataset(seed=1)[0]["x"].equal(make_dataset(seed=2)[0]["x"])


def test_dataset_getitem_returns_a_copy() -> None:
    dataset = make_dataset()
    expected = dataset[0]
    dataset[0]["x"].add_(1)
    assert objects_are_equal(dataset[0], expected)


def test_dataset_iteration() -> None:
    assert len(list(make_dataset())) == 10


@pytest.mark.parametrize("index", [10, -11])
def test_dataset_getitem_out_of_range(index: int) -> None:
    with pytest.raises(IndexError, match=r"out of range for a dataset of 10 examples"):
        make_dataset()[index]


def test_dataset_getitem_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"integer"):
        make_dataset()[1.5]


def test_dataset_pickle_without_cache() -> None:
    dataset = make_dataset()
    size = len(pickle.dumps(dataset))
    dataset[0]
    assert len(pickle.dumps(dataset)) == size


def test_dataset_pickle_keeps_data() -> None:
    dataset = make_dataset()
    assert objects_are_equal(pickle.loads(pickle.dumps(dataset))[3], dataset[3])  # noqa: S301


def test_dataset_to_config() -> None:
    dataset = Dataset(SwissRoll(), num_examples=5, block_size=2, seed=1)
    assert objects_are_equal(Component.resolve(dataset.to_config())[4], dataset[4])


def test_dataset_generate_block_size() -> None:
    assert make_dataset().generate_block(2)["x"].shape == (4,)


def test_dataset_generate_block_does_not_use_global_rng() -> None:
    dataset = make_dataset()
    torch.manual_seed(1)
    first = dataset.generate_block(0)
    torch.manual_seed(2)
    assert objects_are_equal(dataset.generate_block(0), first)


def test_dataset_generate_block_negative() -> None:
    with pytest.raises(ValueError, match=r"block_index"):
        make_dataset().generate_block(-1)


@pytest.mark.parametrize(("name", "value"), [("num_examples", -1), ("block_size", 0)])
def test_dataset_incorrect_value(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        Dataset(SwissRoll(), **{"seed": 1, "num_examples": 1, name: value})


@pytest.mark.parametrize("name", ["num_examples", "block_size", "seed"])
def test_dataset_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Dataset(SwissRoll(), **{"seed": 1, "num_examples": 1, name: 1.5})


def test_dataset_block_size() -> None:
    assert make_dataset(block_size=3).block_size == 3


def test_dataset_getitems() -> None:
    dataset = make_dataset()
    assert objects_are_equal(dataset.__getitems__([9, 0, -5]), [dataset[9], dataset[0], dataset[5]])


def test_dataset_getitems_empty() -> None:
    assert make_dataset().__getitems__([]) == []


def test_dataset_getitems_duplicate_indices_are_copies() -> None:
    first, second = make_dataset().__getitems__([1, 1])
    first["x"].add_(1)
    assert not first["x"].equal(second["x"])


def test_dataset_getitems_generates_each_block_once() -> None:
    dataset = make_dataset()
    with patch.object(dataset, "generate_block", wraps=dataset.generate_block) as mock:
        dataset.__getitems__([0, 4, 1, 5, 2])
    assert mock.call_args_list == [call(0), call(1)]


def test_dataset_getitems_reads_the_cached_block_first() -> None:
    dataset = make_dataset()
    dataset[4]
    with patch.object(dataset, "generate_block", wraps=dataset.generate_block) as mock:
        dataset.__getitems__([0, 4])
    assert mock.call_args_list == [call(0)]


def test_dataset_getitems_out_of_range() -> None:
    with pytest.raises(IndexError, match=r"out of range for a dataset of 10 examples"):
        make_dataset().__getitems__([0, 10])


@pytest.mark.parametrize(("index", "expected"), [(0, 0), (9, 9), (-1, 9), (-10, 0)])
def test_dataset_find_position(index: int, expected: int) -> None:
    assert make_dataset()._find_position(index) == expected


def test_dataset_find_position_out_of_range() -> None:
    with pytest.raises(IndexError, match=r"Index 10 is out of range"):
        make_dataset()._find_position(10)


def test_dataset_load_block_cached() -> None:
    dataset = make_dataset()
    assert dataset._load_block(1) is dataset._load_block(1)


def make_series(**kwargs: int) -> Dataset:
    return Dataset(Model({"x": Normal(time=True)}), num_examples=3, seed=1, **kwargs)


def test_dataset_length() -> None:
    assert make_series(length=5)[0]["x"].shape == (5,)


def test_dataset_min_length() -> None:
    assert "mask" in make_series(length=5, min_length=2)[0]


def test_dataset_missing_length() -> None:
    with pytest.raises(ValueError, match=r"length"):
        make_series()


def test_dataset_length_without_time_axis() -> None:
    with pytest.raises(ValueError, match=r"length"):
        Dataset(SwissRoll(), num_examples=1, length=5, seed=1)


@pytest.mark.parametrize("name", ["length", "min_length"])
def test_dataset_incorrect_length_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        make_series(**{"length": 5, name: 1.5})


def test_dataset_negative_length() -> None:
    with pytest.raises(ValueError, match=r"length"):
        make_series(length=-1)


def test_dataset_incorrect_model() -> None:
    with pytest.raises(TypeError, match=r"Model"):
        Dataset(Normal(), num_examples=1, seed=1)


##################################
#     Tests for _get_example     #
##################################


def test_get_example() -> None:
    block = {"x": torch.tensor([1, 2]), "y": torch.tensor([[3], [4]])}
    assert objects_are_equal(_get_example(block, 1), {"x": torch.tensor(2), "y": torch.tensor([4])})


def test_get_example_is_a_copy() -> None:
    block = {"x": torch.tensor([1, 2])}
    _get_example(block, 0)["x"].add_(1)
    assert objects_are_equal(block, {"x": torch.tensor([1, 2])})


def test_dataset_splits_are_independent() -> None:
    test = Dataset(Model({"x": Normal()}), num_examples=10, block_size=4, seed=1, split="test")
    assert not make_dataset().generate_block(0)["x"].equal(test.generate_block(0)["x"])


def test_dataset_incorrect_split() -> None:
    with pytest.raises(TypeError, match=r"split"):
        Dataset(SwissRoll(), num_examples=1, seed=1, split=1)


#####################################
#     Tests for IterableDataset     #
#####################################


def make_iterable(**kwargs: object) -> IterableDataset:
    return IterableDataset(Model({"x": Normal()}), batch_size=3, seed=1, **kwargs)


def take(dataset: IterableDataset, num_batches: int) -> list:
    return list(itertools.islice(dataset, num_batches))


def test_iterable_dataset_repr() -> None:
    assert str(make_iterable()).startswith("IterableDataset(")


def test_iterable_dataset_batch_shape() -> None:
    assert take(make_iterable(), 1)[0]["x"].shape == (3,)


def test_iterable_dataset_batches_differ() -> None:
    first, second = take(make_iterable(), 2)
    assert not first["x"].equal(second["x"])


def test_iterable_dataset_iterations_are_equal() -> None:
    dataset = make_iterable()
    assert objects_are_equal(take(dataset, 3), take(dataset, 3))


def test_iterable_dataset_start() -> None:
    assert objects_are_equal(take(make_iterable(start=2), 2), take(make_iterable(), 4)[2:])


@pytest.mark.parametrize("kwargs", [{"seed": 2}, {"split": "test"}])
def test_iterable_dataset_other_stream(kwargs: dict) -> None:
    dataset = IterableDataset(Model({"x": Normal()}), batch_size=3, **{"seed": 1, **kwargs})
    assert not dataset.generate_batch(0)["x"].equal(make_iterable().generate_batch(0)["x"])


@pytest.mark.parametrize("name", ["rank", "worker"])
def test_iterable_dataset_rank_and_worker(name: str) -> None:
    dataset = make_iterable()
    other = dataset.generate_batch(0, **{name: 1})
    assert not other["x"].equal(dataset.generate_batch(0)["x"])


def test_iterable_dataset_uses_the_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "2")
    dataset = make_iterable()
    assert objects_are_equal(take(dataset, 1)[0], dataset.generate_batch(0, rank=2))


def test_iterable_dataset_uses_the_worker() -> None:
    dataset = make_iterable()
    with patch("torch.utils.data.get_worker_info", return_value=Mock(id=3)):
        batch = take(dataset, 1)[0]
    assert objects_are_equal(batch, dataset.generate_batch(0, worker=3))


def test_iterable_dataset_length() -> None:
    dataset = IterableDataset(Model({"x": Normal(time=True)}), batch_size=2, seed=1, length=4)
    assert dataset.generate_batch(0)["x"].shape == (2, 4)


def test_iterable_dataset_min_length() -> None:
    dataset = IterableDataset(
        Model({"x": Normal(time=True)}), batch_size=2, seed=1, length=4, min_length=1
    )
    assert "mask" in dataset.generate_batch(0)


def test_iterable_dataset_device() -> None:
    assert make_iterable(device=torch.device("cpu")).to_config()["device"] == "cpu"


def test_iterable_dataset_to_config() -> None:
    dataset = make_iterable(split="test", start=1)
    resolved = Component.resolve(dataset.to_config())
    assert objects_are_equal(take(resolved, 2), take(dataset, 2))


def test_iterable_dataset_pickle() -> None:
    dataset = make_iterable()
    loaded = pickle.loads(pickle.dumps(dataset))  # noqa: S301
    assert objects_are_equal(take(loaded, 2), take(dataset, 2))


@pytest.mark.parametrize(("name", "value"), [("batch_size", 0), ("start", -1)])
def test_iterable_dataset_incorrect_value(name: str, value: int) -> None:
    with pytest.raises(ValueError, match=name):
        IterableDataset(SwissRoll(), **{"seed": 1, "batch_size": 1, name: value})


@pytest.mark.parametrize("name", ["batch_size", "seed", "start", "split"])
def test_iterable_dataset_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        IterableDataset(SwissRoll(), **{"seed": 1, "batch_size": 1, name: 1.5})


@pytest.mark.parametrize("name", ["index", "rank", "worker"])
def test_iterable_dataset_generate_batch_negative(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        make_iterable().generate_batch(**{"index": 0, name: -1})


#######################################
#     Tests for _validate_lengths     #
#######################################


def test_validate_lengths() -> None:
    assert _validate_lengths(Model({"x": Normal(time=True)}), 4, 1) == (4, 1)


def test_validate_lengths_missing() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        _validate_lengths(Model({"x": Normal(time=True)}), None, None)


###############################
#     Tests for _get_rank     #
###############################


def test_get_rank_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    assert _get_rank() == 0


def test_get_rank_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "3")
    assert _get_rank() == 3


def test_get_rank_distributed() -> None:
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=5),
    ):
        assert _get_rank() == 5


@pytest.mark.parametrize(
    "factory",
    [
        partial(Dataset, num_examples=4, seed=1),
        partial(IterableDataset, batch_size=4, seed=1),
    ],
)
def test_min_length_too_large(factory: Callable) -> None:
    with pytest.raises(ValueError, match=r"min_length"):
        factory(Model({"x": Normal(time=True)}), length=3, min_length=4)


@pytest.mark.parametrize(
    "factory",
    [
        partial(Dataset, num_examples=4, seed=1),
        partial(IterableDataset, batch_size=4, seed=1),
    ],
)
def test_min_length_without_time_axis(factory: Callable) -> None:
    with pytest.raises(ValueError, match=r"no variable has a time axis"):
        factory(Model({"x": Normal()}), min_length=1)
