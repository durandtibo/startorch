from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch import Model
from startorch.core.expr import make_context
from startorch.processes import OrnsteinUhlenbeck, Wiener
from startorch.processes.diffusion import _sum_steps
from startorch.queries.inputs import NodeInputs

if TYPE_CHECKING:
    from startorch.core import Expr
from startorch.processes import CoxIngersollRoss, FractionalBrownianMotion, MertonJumpDiffusion
from startorch.processes.diffusion import _increment_factor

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


def test_wiener_log_density() -> None:
    density = Model({"x": Wiener()}).log_prob({"x": torch.zeros(1, 3)})
    # two increments of 0: 2 log N(0; 0, 1)
    assert objects_are_allclose(density, torch.tensor([-1.837877]))


def test_ornstein_uhlenbeck_log_density() -> None:
    model = Model({"x": OrnsteinUhlenbeck(theta=0.5)})
    # the stationary law is N(0, 1)
    assert objects_are_allclose(
        model.log_prob({"x": torch.zeros(1, 1)}), torch.tensor([-0.9189385])
    )


@pytest.mark.parametrize("process", [Wiener(0.0), OrnsteinUhlenbeck(sigma=0.0)])
def test_diffusion_log_density_without_noise(process: Expr) -> None:
    with pytest.raises(NotImplementedError, match=r"it has no noise"):
        Model({"x": process}).log_prob({"x": torch.zeros(1, 3)})


def test_sum_steps() -> None:
    graph = Model({"x": Wiener()}).graph
    context = make_context(1, sizes={"time": 3}, rng=0, device="cpu")
    context = replace(context, masks={"time": torch.tensor([[True, True, False]])})
    inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
    assert _sum_steps(torch.ones(1, 3, 2), inputs).tolist() == [4.0]


##############################################
#     Tests for FractionalBrownianMotion     #
##############################################


@pytest.mark.parametrize("hurst", [0.2, 0.5, 0.8])
def test_fractional_brownian_motion_variance(hurst: float) -> None:
    values = FractionalBrownianMotion(hurst).sample(20000, sizes={"time": 9}, rng=1)
    assert values[:, -1].double().var().item() == pytest.approx(8 ** (2 * hurst), rel=0.05)


def test_fractional_brownian_motion_first_value() -> None:
    values = FractionalBrownianMotion(0.7).sample(3, sizes={"time": 4}, rng=1)
    assert values[:, 0].tolist() == [0.0, 0.0, 0.0]


@pytest.mark.parametrize("length", [0, 1])
def test_fractional_brownian_motion_short(length: int) -> None:
    values = FractionalBrownianMotion(0.7).sample(2, sizes={"time": length}, rng=1)
    assert values.shape == (2, length)


def test_fractional_brownian_motion_log_prob_as_wiener() -> None:
    value = torch.tensor([[0.0, 1.0, -1.0]])
    assert objects_are_allclose(
        Model({"x": FractionalBrownianMotion(0.5, std=2.0)}).log_prob({"x": value}),
        Model({"x": Wiener(2.0)}).log_prob({"x": value}),
    )


@pytest.mark.parametrize("hurst", [0.0, 1.0])
def test_fractional_brownian_motion_incorrect_hurst(hurst: float) -> None:
    with pytest.raises(ValueError, match=r"hurst"):
        FractionalBrownianMotion(hurst)


######################################
#     Tests for CoxIngersollRoss     #
######################################


def test_cox_ingersoll_ross_non_negative() -> None:
    values = CoxIngersollRoss(mean=0.1, sigma=2.0).sample(100, sizes={"time": 50}, rng=1)
    assert torch.all(values >= 0)


def test_cox_ingersoll_ross_mean() -> None:
    values = CoxIngersollRoss(mean=2.0, sigma=0.3).sample(2000, sizes={"time": 100}, rng=1)
    assert values[:, -1].mean().item() == pytest.approx(2.0, abs=0.05)


def test_cox_ingersoll_ross_without_noise() -> None:
    values = CoxIngersollRoss(mean=2.0, sigma=0.0).sample(1, sizes={"time": 3}, rng=1)
    assert values.tolist() == [[2.0, 2.0, 2.0]]


def test_cox_ingersoll_ross_incorrect_mean() -> None:
    with pytest.raises(ValueError, match=r"mean"):
        CoxIngersollRoss(mean=0.0)


#########################################
#     Tests for MertonJumpDiffusion     #
#########################################


def test_merton_jump_diffusion_mean() -> None:
    process = MertonJumpDiffusion(drift=0.5, jump_rate=3.0, jump_mean=-0.1, jump_std=0.2, dt=0.1)
    values = process.sample(100000, sizes={"time": 10}, rng=1)
    # exp(drift * 1)
    assert values[:, -1].double().mean().item() == pytest.approx(1.6487212707001282, rel=0.02)


def test_merton_jump_diffusion_incorrect_jump_rate() -> None:
    with pytest.raises(ValueError, match=r"jump_rate"):
        MertonJumpDiffusion(jump_rate=0.0)


#######################################
#     Tests for _increment_factor     #
#######################################


def test_increment_factor_brownian() -> None:
    assert objects_are_allclose(_increment_factor(3, 0.5), torch.eye(3, dtype=torch.float64))
