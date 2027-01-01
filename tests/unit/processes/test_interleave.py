from __future__ import annotations

import pytest
import torch

from startorch import Model
from startorch.laws import Normal
from startorch.processes import Arange, Interleave, PoissonProcess


def make_model() -> Model:
    return Model({"time": PoissonProcess(), "value": Normal(shape=(2,), axes="time")})


################################
#     Tests for Interleave     #
################################


def test_interleave_values() -> None:
    batch = Interleave([Model({"time": Arange()})] * 2).sample(1, sizes={"time": 4})
    assert {name: value.tolist() for name, value in batch.items()} == {"time": [[0, 0, 1, 1]]}


def test_interleave_shapes() -> None:
    batch = Interleave([make_model(), make_model()]).sample(3, sizes={"time": 5}, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {
        "time": (3, 5),
        "value": (3, 5, 2),
    }


def test_interleave_sorted_by_time() -> None:
    batch = Interleave([make_model(), make_model()]).sample(3, sizes={"time": 5}, rng=1)
    assert bool((batch["time"].diff(dim=1) >= 0).all())


def test_interleave_by_with_one_feature() -> None:
    model = Model({"t": Arange(shape=(1,))})
    batch = Interleave([model, model], by="t").sample(1, sizes={"time": 2})
    assert batch["t"].tolist() == [[[0], [0]]]


def test_interleave_padded_steps_are_last() -> None:
    interleave = Interleave([make_model(), make_model()])
    mask = interleave.sample(50, sizes={"time": (1, 6)}, rng=1)["time_mask"]
    assert bool((mask.int().diff(dim=1) <= 0).all())


def test_interleave_real_steps_sorted_by_time() -> None:
    interleave = Interleave([make_model(), make_model()])
    batch = interleave.sample(50, sizes={"time": (1, 6)}, rng=1)
    time = batch["time"].masked_fill(~batch["time_mask"], torch.inf)
    assert bool((time[:, 1:] >= time[:, :-1]).all())


def test_interleave_same_seed() -> None:
    interleave = Interleave([make_model(), make_model()])
    first = interleave.sample(3, sizes={"time": 5}, rng=1)["value"]
    assert torch.equal(first, interleave.sample(3, sizes={"time": 5}, rng=1)["value"])


def test_interleave_config_round_trip() -> None:
    interleave = Interleave([make_model(), make_model()])
    resolved = Interleave.resolve(interleave.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1)["value"],
        interleave.sample(3, sizes={"time": 5}, rng=1)["value"],
    )


def test_interleave_schema() -> None:
    assert Interleave([make_model()]).schema == make_model().schema


def test_interleave_repr_args() -> None:
    model = make_model()
    assert Interleave([model])._get_repr_args() == {"models": [model], "by": "time"}


def test_interleave_incorrect_models() -> None:
    with pytest.raises(TypeError, match=r"models"):
        Interleave(make_model())


def test_interleave_without_models() -> None:
    with pytest.raises(ValueError, match=r"models"):
        Interleave([])


def test_interleave_incorrect_by_type() -> None:
    with pytest.raises(TypeError, match=r"by"):
        Interleave([make_model()], by=1)


def test_interleave_different_variables() -> None:
    with pytest.raises(ValueError, match=r"same variables"):
        Interleave([make_model(), Model({"time": Arange()})])


def test_interleave_variable_without_time() -> None:
    with pytest.raises(ValueError, match=r"need the axes"):
        Interleave([Model({"time": Arange(), "a": Normal()})])


def test_interleave_missing_by() -> None:
    with pytest.raises(ValueError, match=r"one value for each step"):
        Interleave([make_model()], by="t")


def test_interleave_vector_by() -> None:
    with pytest.raises(ValueError, match=r"one value for each step"):
        Interleave([make_model()], by="value")


def test_interleave_axes() -> None:
    assert Interleave([make_model()]).axes == ("time",)
