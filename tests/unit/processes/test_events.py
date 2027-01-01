from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.processes import HawkesProcess, PoissonProcess

####################################
#     Tests for PoissonProcess     #
####################################


def test_poisson_process_increasing() -> None:
    values = PoissonProcess().sample(10, sizes={"time": 20}, rng=1)
    assert bool((values.diff(dim=1) >= 0).all())


def test_poisson_process_mean_gap() -> None:
    values = PoissonProcess(rate=4.0).sample(20000, sizes={"time": 3}, rng=1)
    assert values.diff(dim=1).mean().item() == pytest.approx(0.25, abs=0.01)


def test_poisson_process_shape() -> None:
    assert PoissonProcess().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_poisson_process_same_seed() -> None:
    expr = PoissonProcess()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_poisson_process_different_seeds() -> None:
    expr = PoissonProcess()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_poisson_process_config_round_trip() -> None:
    expr = PoissonProcess()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_poisson_process_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        PoissonProcess(rate=0.0)


###################################
#     Tests for HawkesProcess     #
###################################


def test_hawkes_process_increasing() -> None:
    values = HawkesProcess().sample(10, sizes={"time": 20}, rng=1)
    assert bool((values.diff(dim=1) >= 0).all())


def test_hawkes_process_without_branching_is_poisson() -> None:
    values = HawkesProcess(baseline=4.0, branching=0.0).sample(20000, sizes={"time": 3}, rng=1)
    assert values.diff(dim=1).mean().item() == pytest.approx(0.25, abs=0.01)


def test_hawkes_process_branching_raises_the_rate() -> None:
    # the long term rate is baseline / (1 - branching) = 2
    values = HawkesProcess(baseline=1.0, branching=0.5, decay=5.0).sample(
        500, sizes={"time": 400}, rng=1
    )
    assert (400 / values[:, -1]).mean().item() == pytest.approx(2.0, abs=0.1)


def test_hawkes_process_shape_of_a_step() -> None:
    assert HawkesProcess(shape=(3,)).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 3)


def test_hawkes_process_shape() -> None:
    assert HawkesProcess().sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_hawkes_process_same_seed() -> None:
    expr = HawkesProcess()
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_hawkes_process_different_seeds() -> None:
    expr = HawkesProcess()
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_hawkes_process_config_round_trip() -> None:
    expr = HawkesProcess()
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_hawkes_process_shorter_is_a_prefix() -> None:
    expr = HawkesProcess()
    assert torch.equal(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_hawkes_process_incorrect_baseline() -> None:
    with pytest.raises(ValueError, match=r"baseline"):
        HawkesProcess(baseline=0.0)


def test_hawkes_process_incorrect_decay() -> None:
    with pytest.raises(ValueError, match=r"decay"):
        HawkesProcess(decay=0.0)


def test_hawkes_process_negative_branching() -> None:
    with pytest.raises(ValueError, match=r"branching"):
        HawkesProcess(branching=-0.1)


def test_hawkes_process_critical_branching() -> None:
    with pytest.raises(ValueError, match=r"has to be lower than 1"):
        HawkesProcess(branching=1.0)


def test_hawkes_process_built_on_meta_device() -> None:
    with torch.device("meta"):
        process = HawkesProcess(shape=(3,))
    assert objects_are_equal(
        process.sample(2, sizes={"time": 4}, rng=1, device="cpu"),
        HawkesProcess(shape=(3,)).sample(2, sizes={"time": 4}, rng=1, device="cpu"),
    )


def test_poisson_process_log_density() -> None:
    density = Model({"x": PoissonProcess()}).log_prob({"x": torch.tensor([[1.0, 3.0]])})
    # the gaps 1 and 2 of the rate 1: -1 - 2
    assert objects_are_allclose(density, torch.tensor([-3.0]))


def test_poisson_process_log_density_decreasing_times() -> None:
    density = Model({"x": PoissonProcess()}).log_prob({"x": torch.tensor([[2.0, 1.0]])})
    assert density.item() == -torch.inf
