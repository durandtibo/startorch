from __future__ import annotations

import itertools
import pickle
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import shared
from startorch.core import Component, Model
from startorch.data import Dataset, IterableDataset
from startorch.data.dataset import _get_example, _get_rank, _shared_keys, _validate_sizes
from startorch.datasets.tabular import swiss_roll
from startorch.laws import Normal

if TYPE_CHECKING:
    from collections.abc import Callable


##################################
#     Tests for Dataset     #
##################################


def make_dataset(num_examples: int = 10, seed: int = 1) -> Dataset:
    return Dataset(Model({"x": Normal()}), num_examples=num_examples, seed=seed)


def test_dataset_repr() -> None:
    assert str(make_dataset()).startswith("Dataset(")


@pytest.mark.parametrize("num_examples", [0, 10])
def test_dataset_len(num_examples: int) -> None:
    assert len(make_dataset(num_examples)) == num_examples


def test_dataset_getitem() -> None:
    dataset = make_dataset()
    assert objects_are_equal(dataset[6], {"x": dataset.generate([6])["x"][0]})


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


def test_dataset_pickle_keeps_data() -> None:
    dataset = make_dataset()
    assert objects_are_equal(pickle.loads(pickle.dumps(dataset))[3], dataset[3])  # noqa: S301


def test_dataset_to_config() -> None:
    dataset = Dataset(swiss_roll(), num_examples=5, seed=1)
    assert objects_are_equal(Component.resolve(dataset.to_config())[4], dataset[4])


def test_dataset_generate() -> None:
    dataset = make_dataset()
    assert objects_are_equal(
        dataset.generate(range(2, 5))["x"], dataset.generate(range(5))["x"][2:]
    )


def test_dataset_generate_after_the_end() -> None:
    assert make_dataset().generate([100])["x"].shape == (1,)


def test_dataset_generate_does_not_use_global_rng() -> None:
    dataset = make_dataset()
    torch.manual_seed(1)
    first = dataset.generate(range(4))
    torch.manual_seed(2)
    assert objects_are_equal(dataset.generate(range(4)), first)


def test_dataset_generate_negative() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        make_dataset().generate([-1])


def test_dataset_incorrect_value() -> None:
    with pytest.raises(ValueError, match=r"num_examples"):
        Dataset(swiss_roll(), num_examples=-1, seed=1)


@pytest.mark.parametrize("name", ["num_examples", "seed"])
def test_dataset_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Dataset(swiss_roll(), **{"seed": 1, "num_examples": 1, name: 1.5})


def test_dataset_getitems() -> None:
    dataset = make_dataset()
    assert objects_are_equal(dataset.__getitems__([9, 0, -5]), [dataset[9], dataset[0], dataset[5]])


def test_dataset_getitems_empty() -> None:
    assert make_dataset().__getitems__([]) == []


def test_dataset_getitems_duplicate_indices_are_copies() -> None:
    first, second = make_dataset().__getitems__([1, 1])
    first["x"].add_(1)
    assert not first["x"].equal(second["x"])


def test_dataset_getitems_samples_once() -> None:
    dataset = make_dataset()
    with patch.object(dataset, "generate", wraps=dataset.generate) as mock:
        dataset.__getitems__([0, 4, -1])
    mock.assert_called_once_with([0, 4, 9])


def test_dataset_getitems_out_of_range() -> None:
    with pytest.raises(IndexError, match=r"out of range for a dataset of 10 examples"):
        make_dataset().__getitems__([0, 10])


@pytest.mark.parametrize(("index", "expected"), [(0, 0), (9, 9), (-1, 9), (-10, 0)])
def test_dataset_find_position(index: int, expected: int) -> None:
    assert make_dataset()._find_position(index) == expected


def test_dataset_find_position_out_of_range() -> None:
    with pytest.raises(IndexError, match=r"Index 10 is out of range"):
        make_dataset()._find_position(10)


def make_series(**kwargs: object) -> Dataset:
    return Dataset(Model({"x": Normal(axes="time")}), num_examples=3, seed=1, **kwargs)


def test_dataset_sizes() -> None:
    assert make_series(sizes={"time": 5})[0]["x"].shape == (5,)


def test_dataset_variable_size() -> None:
    assert "time_mask" in make_series(sizes={"time": (2, 5)})[0]


def test_dataset_missing_sizes() -> None:
    with pytest.raises(ValueError, match=r"size of the axes \['time'\] is required"):
        make_series()


def test_dataset_sizes_without_axis() -> None:
    with pytest.raises(ValueError, match=r"no value has such an axis"):
        Dataset(swiss_roll(), num_examples=1, sizes={"time": 5}, seed=1)


@pytest.mark.parametrize("size", [1.5, (1.5, 5)])
def test_dataset_incorrect_size_type(size: object) -> None:
    with pytest.raises(TypeError, match=r"sizes\['time'\]"):
        make_series(sizes={"time": size})


def test_dataset_negative_size() -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        make_series(sizes={"time": -1})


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
    test = Dataset(Model({"x": Normal()}), num_examples=10, seed=1, split="test")
    assert not make_dataset().generate(range(4))["x"].equal(test.generate(range(4))["x"])


def test_dataset_incorrect_split() -> None:
    with pytest.raises(TypeError, match=r"split"):
        Dataset(swiss_roll(), num_examples=1, seed=1, split=1)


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
    assert objects_are_equal(take(make_iterable(start=6), 2), take(make_iterable(), 4)[2:])


@pytest.mark.parametrize("kwargs", [{"seed": 2}, {"split": "test"}])
def test_iterable_dataset_other_stream(kwargs: dict) -> None:
    dataset = IterableDataset(Model({"x": Normal()}), batch_size=3, **{"seed": 1, **kwargs})
    assert not dataset.generate_batch(0)["x"].equal(make_iterable().generate_batch(0)["x"])


def test_iterable_dataset_is_the_dataset_without_end() -> None:
    batches = take(make_iterable(), 3)
    values = torch.cat([batch["x"] for batch in batches])
    assert objects_are_equal(values, make_dataset().generate(range(9))["x"])


def test_iterable_dataset_uses_the_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "3")
    dataset = make_iterable()
    assert objects_are_equal(
        take(dataset, 2), [dataset.generate_batch(2), dataset.generate_batch(5)]
    )


def test_iterable_dataset_uses_the_worker() -> None:
    dataset = make_iterable()
    with patch("torch.utils.data.get_worker_info", return_value=Mock(id=3, num_workers=4)):
        batches = take(dataset, 2)
    assert objects_are_equal(batches, [dataset.generate_batch(3), dataset.generate_batch(7)])


def test_iterable_dataset_length() -> None:
    dataset = IterableDataset(
        Model({"x": Normal(axes="time")}), batch_size=2, seed=1, sizes={"time": 4}
    )
    assert dataset.generate_batch(0)["x"].shape == (2, 4)


def test_iterable_dataset_min_length() -> None:
    dataset = IterableDataset(
        Model({"x": Normal(axes="time")}), batch_size=2, seed=1, sizes={"time": (1, 4)}
    )
    assert "time_mask" in dataset.generate_batch(0)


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
        IterableDataset(swiss_roll(), **{"seed": 1, "batch_size": 1, name: value})


@pytest.mark.parametrize("name", ["batch_size", "seed", "start", "split"])
def test_iterable_dataset_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        IterableDataset(swiss_roll(), **{"seed": 1, "batch_size": 1, name: 1.5})


def test_iterable_dataset_generate_batch_negative() -> None:
    with pytest.raises(ValueError, match=r"index"):
        make_iterable().generate_batch(-1)


def test_iterable_dataset_generate_batch_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"index"):
        make_iterable().generate_batch(1.5)


#####################################
#     Tests for _validate_sizes     #
#####################################


def test_validate_sizes() -> None:
    sizes = _validate_sizes(Model({"x": Normal(axes="time")}), {"time": [1, 4]})
    assert sizes == {"time": (1, 4)}


def test_validate_sizes_missing() -> None:
    with pytest.raises(ValueError, match=r"size of the axes"):
        _validate_sizes(Model({"x": Normal(axes="time")}), None)


###############################
#     Tests for _get_rank     #
###############################


def test_get_rank_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert _get_rank() == (0, 1)


def test_get_rank_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert _get_rank() == (3, 4)


def test_get_rank_distributed() -> None:
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_rank", return_value=5),
        patch("torch.distributed.get_world_size", return_value=8),
    ):
        assert _get_rank() == (5, 8)


@pytest.mark.parametrize(
    "factory",
    [
        partial(Dataset, num_examples=4, seed=1),
        partial(IterableDataset, batch_size=4, seed=1),
    ],
)
def test_minimum_size_too_large(factory: Callable) -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        factory(Model({"x": Normal(axes="time")}), sizes={"time": (4, 3)})


@pytest.mark.parametrize(
    "factory",
    [
        partial(Dataset, num_examples=4, seed=1),
        partial(IterableDataset, batch_size=4, seed=1),
    ],
)
def test_sizes_without_axis(factory: Callable) -> None:
    with pytest.raises(ValueError, match=r"no value has such an axis"):
        factory(Model({"x": Normal()}), sizes={"time": 1})


################################################
#     Tests for the batches of an iterator     #
################################################


def test_iterable_dataset_gives_the_batches_of_the_consumer() -> None:
    dataset = IterableDataset(Model({"x": Normal()}), batch_size=2, seed=1)
    with (
        patch("startorch.data.dataset._get_rank", return_value=(1, 2)),
        patch("startorch.data.dataset.itertools.count", return_value=range(1, 5, 2)) as count,
    ):
        batches = list(dataset)
    assert (count.call_args.args, objects_are_equal(batches[1], dataset.generate_batch(3))) == (
        (1, 2),
        True,
    )


###################################
#     Tests for shared values     #
###################################


def shared_model() -> Model:
    return Model({"w": shared(Normal(shape=(2,))), "y": Normal(mean="w")})


def test_dataset_example_has_the_shared_value() -> None:
    dataset = Dataset(shared_model(), num_examples=5, seed=1)
    assert dataset[3]["w"].shape == (2,)


def test_dataset_splits_share_the_shared_values() -> None:
    first = Dataset(shared_model(), num_examples=5, seed=1, split="train")
    second = Dataset(shared_model(), num_examples=5, seed=1, split="test")
    assert objects_are_equal(first[0]["w"], second[0]["w"])


def test_iterable_dataset_tasks_shapes() -> None:
    dataset = IterableDataset(shared_model(), batch_size=4, seed=1, num_tasks=3)
    batch = dataset.generate_batch(0)
    assert {key: value.shape for key, value in batch.items()} == {"w": (3, 2), "y": (3, 4, 2)}


def test_iterable_dataset_next_batch_has_new_tasks() -> None:
    dataset = IterableDataset(shared_model(), batch_size=4, seed=1, num_tasks=3)
    expected = shared_model().sample(4, tasks=range(3, 6), rng=1, split="train")
    assert objects_are_equal(dataset.generate_batch(1), expected)


def test_iterable_dataset_num_tasks_zero() -> None:
    with pytest.raises(ValueError, match=r"num_tasks"):
        IterableDataset(shared_model(), batch_size=4, seed=1, num_tasks=0)


def test_shared_keys() -> None:
    assert _shared_keys(shared_model()) == frozenset({"w"})


def test_get_example_shared() -> None:
    block = {"w": torch.tensor([1.0, 2.0]), "y": torch.tensor([3.0, 4.0])}
    assert objects_are_equal(
        _get_example(block, 1, shared=frozenset({"w"})),
        {"w": torch.tensor([1.0, 2.0]), "y": torch.tensor(4.0)},
    )


#################################
#     Tests for shared_keys     #
#################################


def test_dataset_shared_keys() -> None:
    model = Model({"s": shared(Normal()), "x": Normal()})
    assert Dataset(model, num_examples=2, seed=1).shared_keys == frozenset({"s"})
