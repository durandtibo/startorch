from __future__ import annotations

import pytest
import torch

from startorch.core import Var
from startorch.core.expr import make_context
from startorch.laws import Normal, Uniform
from startorch.processes import Arange, ColoredNoise, Constant
from startorch.processes.signals import _make_gain

############################
#     Tests for Arange     #
############################


def test_arange_values() -> None:
    assert Arange().sample(2, sizes={"time": 3}).tolist() == [[0, 1, 2], [0, 1, 2]]


def test_arange_shape_of_a_step() -> None:
    assert Arange(shape=(2,)).sample(1, sizes={"time": 2}).tolist() == [[[0, 0], [1, 1]]]


def test_arange_config_round_trip() -> None:
    expr = Arange()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


##################################
#     Tests for ColoredNoise     #
##################################


def test_colored_noise_std() -> None:
    values = ColoredNoise().sample(2000, sizes={"time": 64}, rng=1)
    assert values.std().item() == pytest.approx(1.0, abs=0.05)


@pytest.mark.parametrize("length", [0, 1])
def test_colored_noise_short(length: int) -> None:
    assert ColoredNoise().sample(2, sizes={"time": length}, rng=1).abs().sum().item() == 0.0


def test_colored_noise_shape_of_a_step() -> None:
    assert ColoredNoise(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_colored_noise_shape() -> None:
    assert ColoredNoise().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_colored_noise_same_seed() -> None:
    expr = ColoredNoise()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_colored_noise_different_seeds() -> None:
    expr = ColoredNoise()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_colored_noise_config_round_trip() -> None:
    expr = ColoredNoise()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_colored_noise_incorrect_exponent() -> None:
    with pytest.raises(ValueError, match=r"exponent"):
        ColoredNoise(exponent=float("inf"))


##############################
#     Tests for Constant     #
##############################


def test_constant_values() -> None:
    values = Constant(Normal()).sample(4, sizes={"time": 3}, rng=1)
    assert torch.equal(values, values[:, :1].expand(4, 3))


def test_constant_infer() -> None:
    assert Constant(1.0).infer({"value": Var("float", (2,))}) == Var("float", (2,), axes="time")


def test_constant_value_with_time_axis() -> None:
    with pytest.raises(ValueError, match=r"cannot have a time axis"):
        Constant(Arange()).sample(2, sizes={"time": 3})


def test_constant_without_length() -> None:
    with pytest.raises(ValueError, match=r"is required"):
        Constant(1.0).sample(2)


def test_constant_compute_without_length() -> None:
    context = make_context(2, sizes=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"is required"):
        Constant(1.0).compute({}, {}, context=context, stream=context.stream)


def test_constant_shape() -> None:
    assert Constant(Uniform(shape=(2,))).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 2)


def test_constant_same_seed() -> None:
    expr = Constant(Uniform(shape=(2,)))
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_constant_different_seeds() -> None:
    expr = Constant(Uniform(shape=(2,)))
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_constant_config_round_trip() -> None:
    expr = Constant(Uniform(shape=(2,)))
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


################################
#     Tests for _make_gain     #
################################


def test_make_gain_white_noise() -> None:
    assert torch.allclose(_make_gain(4, 0.0), torch.tensor([0.0, 1.0, 1.0, 1.0]) * (4 / 3) ** 0.5)


def test_make_gain_one_step() -> None:
    assert _make_gain(1, 2.0).tolist() == [0.0]


def test_make_gain_variance() -> None:
    assert _make_gain(16, 3.0).square().mean().item() == pytest.approx(1.0)


def test_make_gain_large_exponent() -> None:
    assert bool(torch.isfinite(_make_gain(16, 1000.0)).all())


def test_arange_draws() -> None:
    assert not Arange().draws


def test_colored_noise_draws() -> None:
    assert ColoredNoise().draws
