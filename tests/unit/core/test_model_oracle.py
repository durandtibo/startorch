from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.core import Ref
from startorch.laws import Normal

MODEL = Model({"x": Normal(), "y": Normal(mean="x", std=0.5), "double": Ref("y") * 2.0})

####################################
#     Tests for log_prob names     #
####################################


def test_log_prob_names() -> None:
    batch = MODEL.sample(3, rng=1, keep="all")
    expected = torch.distributions.Normal(batch["x"], 0.5).log_prob(batch["y"])
    assert objects_are_allclose(MODEL.log_prob(batch, names=["y"]), expected)


def test_log_prob_names_add_up() -> None:
    batch = MODEL.sample(3, rng=1, keep="all")
    parts = MODEL.log_prob(batch, names=["x"]) + MODEL.log_prob(batch, names=["y"])
    assert objects_are_allclose(parts, MODEL.log_prob(batch))


def test_log_prob_names_missing_value() -> None:
    with pytest.raises(ValueError, match=r"The value of 'y' is missing"):
        MODEL.log_prob({"x": torch.zeros(2)}, names=["y"])


def test_log_prob_names_unknown() -> None:
    with pytest.raises(ValueError, match=r"z"):
        MODEL.log_prob({"x": torch.zeros(2)}, names=["z"])


def test_log_prob_names_not_a_sequence() -> None:
    with pytest.raises(TypeError, match=r"names"):
        MODEL.log_prob({"x": torch.zeros(2)}, names="x")


##############################
#     Tests for resample     #
##############################


def test_resample_shape() -> None:
    batch = MODEL.sample(3, rng=1, keep="all")
    assert MODEL.resample("y", batch, num_samples=5, rng=2).shape == (5, 3)


def test_resample_reads_the_parents() -> None:
    samples = MODEL.resample("y", {"x": torch.tensor([10.0, -10.0])}, num_samples=2000, rng=2)
    assert objects_are_allclose(samples.mean(dim=0), torch.tensor([10.0, -10.0]), atol=0.1)


def test_resample_same_rng() -> None:
    values = {"x": torch.zeros(2)}
    first = MODEL.resample("y", values, num_samples=3, rng=1)
    assert objects_are_equal(first, MODEL.resample("y", values, num_samples=3, rng=1))


def test_resample_draws_differ() -> None:
    samples = MODEL.resample("y", {"x": torch.zeros(2)}, num_samples=2, rng=1)
    assert not torch.equal(samples[0], samples[1])


def test_resample_time_axis() -> None:
    model = Model({"x": Normal(axes="time"), "y": Normal(mean="x")})
    batch = model.sample(2, sizes={"time": 4}, rng=1, keep="all")
    assert model.resample("y", batch, num_samples=3, rng=1).shape == (3, 2, 4)


def test_resample_missing_parent() -> None:
    with pytest.raises(ValueError, match=r"give its value"):
        MODEL.resample("y", {"y": torch.zeros(2)}, num_samples=1)


def test_resample_not_a_law() -> None:
    with pytest.raises(NotImplementedError, match=r"it is not a law"):
        MODEL.resample("double", {"y": torch.zeros(2)}, num_samples=1)


def test_resample_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"z"):
        MODEL.resample("z", {"x": torch.zeros(2)}, num_samples=1)


@pytest.mark.parametrize(("num_samples", "error"), [(0, ValueError), (1.5, TypeError)])
def test_resample_incorrect_num_samples(num_samples: int, error: type[Exception]) -> None:
    with pytest.raises(error, match=r"num_samples"):
        MODEL.resample("y", {"x": torch.zeros(2)}, num_samples=num_samples)
