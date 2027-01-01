from __future__ import annotations

import pytest
import torch

from startorch.processes import OrnsteinUhlenbeck, Wiener

#######################################
#     Tests for OrnsteinUhlenbeck     #
#######################################


def test_ornstein_uhlenbeck_without_noise() -> None:
    assert OrnsteinUhlenbeck(mean=2.0, sigma=0.0).sample(1, sizes={"time": 3}).tolist() == [
        [2.0, 2.0, 2.0]
    ]


def test_ornstein_uhlenbeck_stationary_std() -> None:
    # sigma / sqrt(2 * theta)
    values = OrnsteinUhlenbeck(theta=2.0, sigma=2.0).sample(20000, sizes={"time": 5}, rng=1)
    assert values.std().item() == pytest.approx(1.0, abs=0.02)


def test_ornstein_uhlenbeck_shape_of_a_step() -> None:
    assert OrnsteinUhlenbeck(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_ornstein_uhlenbeck_shape() -> None:
    assert OrnsteinUhlenbeck().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_ornstein_uhlenbeck_same_seed() -> None:
    expr = OrnsteinUhlenbeck()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_ornstein_uhlenbeck_different_seeds() -> None:
    expr = OrnsteinUhlenbeck()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_ornstein_uhlenbeck_config_round_trip() -> None:
    expr = OrnsteinUhlenbeck()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_ornstein_uhlenbeck_shorter_is_a_prefix() -> None:
    expr = OrnsteinUhlenbeck()
    assert torch.equal(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_ornstein_uhlenbeck_incorrect_mean() -> None:
    with pytest.raises(ValueError, match=r"mean"):
        OrnsteinUhlenbeck(mean=float("nan"))


def test_ornstein_uhlenbeck_incorrect_theta() -> None:
    with pytest.raises(ValueError, match=r"theta"):
        OrnsteinUhlenbeck(theta=0.0)


def test_ornstein_uhlenbeck_incorrect_sigma() -> None:
    with pytest.raises(ValueError, match=r"sigma"):
        OrnsteinUhlenbeck(sigma=-1.0)


def test_ornstein_uhlenbeck_incorrect_dt() -> None:
    with pytest.raises(ValueError, match=r"dt"):
        OrnsteinUhlenbeck(dt=0.0)


############################
#     Tests for Wiener     #
############################


def test_wiener_starts_at_zero() -> None:
    assert Wiener().sample(3, sizes={"time": 4}, rng=1)[:, 0].tolist() == [0.0, 0.0, 0.0]


def test_wiener_increments_std() -> None:
    values = Wiener(std=2.0).sample(10000, sizes={"time": 5}, rng=1)
    assert values.diff(dim=1).std().item() == pytest.approx(2.0, abs=0.05)


def test_wiener_shape_of_a_step() -> None:
    assert Wiener(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_wiener_length_zero() -> None:
    assert Wiener().sample(2, sizes={"time": 0}).shape == (2, 0)


def test_wiener_shape() -> None:
    assert Wiener().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_wiener_same_seed() -> None:
    expr = Wiener()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_wiener_different_seeds() -> None:
    expr = Wiener()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_wiener_config_round_trip() -> None:
    expr = Wiener()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_wiener_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"std"):
        Wiener(std=-1.0)
