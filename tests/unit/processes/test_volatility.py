from __future__ import annotations

import pytest
import torch

from startorch.processes import Garch

###########################
#     Tests for Garch     #
###########################


def test_garch_variance() -> None:
    # the stationary variance is omega / (1 - alpha - beta)
    values = Garch().sample(20000, sizes={"time": 5}, rng=1)
    assert values.var().item() == pytest.approx(1.0, abs=0.05)


def test_garch_shape_of_a_step() -> None:
    assert Garch(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_garch_shape() -> None:
    assert Garch().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_garch_same_seed() -> None:
    expr = Garch()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_garch_different_seeds() -> None:
    expr = Garch()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_garch_config_round_trip() -> None:
    expr = Garch()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_garch_shorter_is_a_prefix() -> None:
    expr = Garch()
    assert torch.equal(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_garch_incorrect_omega() -> None:
    with pytest.raises(ValueError, match=r"omega"):
        Garch(omega=0.0)


def test_garch_incorrect_alpha() -> None:
    with pytest.raises(ValueError, match=r"alpha"):
        Garch(alpha=-0.1)


def test_garch_incorrect_beta() -> None:
    with pytest.raises(ValueError, match=r"beta"):
        Garch(beta=-0.1)


def test_garch_not_stationary() -> None:
    with pytest.raises(ValueError, match=r"has to be lower than 1"):
        Garch(alpha=0.5, beta=0.5)
