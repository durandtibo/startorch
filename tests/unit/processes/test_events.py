from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.ops import Clamp, Sigmoid
from startorch.processes import (
    HawkesProcess,
    InhomogeneousPoissonProcess,
    PoissonProcess,
    QueueNetwork,
)
from startorch.processes.events import _queue_events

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


#################################################
#     Tests for InhomogeneousPoissonProcess     #
#################################################


def test_inhomogeneous_poisson_process_increasing() -> None:
    process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0)
    values = process.sample(50, sizes={"time": 100}, rng=1)
    assert torch.all(values.diff(dim=1) > 0)


def test_inhomogeneous_poisson_process_rate() -> None:
    # the rate is almost 1 after the first times
    process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0)
    values = process.sample(5000, sizes={"time": 200}, rng=1)
    assert (values[:, -1] - values[:, 99]).mean().item() == pytest.approx(100.0, abs=1.0)


def test_inhomogeneous_poisson_process_prefix() -> None:
    process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0)
    long = process.sample(3, sizes={"time": 100}, rng=1)
    assert objects_are_equal(process.sample(3, sizes={"time": 40}, rng=1), long[:, :40])


def test_inhomogeneous_poisson_process_shape() -> None:
    process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0, shape=(2,))
    assert process.sample(3, sizes={"time": 4}, rng=1).shape == (3, 4, 2)


def test_inhomogeneous_poisson_process_rate_too_high() -> None:
    process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=0.1)
    with pytest.raises(ValueError, match=r"have to be in"):
        process.sample(1, sizes={"time": 4}, rng=1)


def test_inhomogeneous_poisson_process_rate_too_low() -> None:
    process = InhomogeneousPoissonProcess(Clamp(max_value=0.0), max_rate=1.0)
    with (
        patch.object(InhomogeneousPoissonProcess, "_MAX_CHUNKS", 2),
        pytest.raises(ValueError, match=r"too low"),
    ):
        process.sample(1, sizes={"time": 4}, rng=1)


def test_inhomogeneous_poisson_process_incorrect_intensity() -> None:
    with pytest.raises(TypeError, match=r"intensity"):
        InhomogeneousPoissonProcess(1.0, max_rate=1.0)


##################################
#     Tests for QueueNetwork     #
##################################


def test_queue_network_mean_of_a_queue() -> None:
    values = QueueNetwork([1.0], [2.0], dt=20.0).sample(10000, sizes={"time": 2}, rng=1)
    # the stationary mean is rho / (1 - rho) with rho = 1 / 2
    assert values[:, -1].double().mean().item() == pytest.approx(1.0, abs=0.05)


def test_queue_network_tandem() -> None:
    network = QueueNetwork([1.0, 0.0], [2.0, 4.0], [[0.0, 1.0], [0.0, 0.0]], dt=20.0)
    values = network.sample(10000, sizes={"time": 2}, rng=1)
    # the second queue has rho = 1 / 4
    assert values[:, -1, 1].double().mean().item() == pytest.approx(0.3333, abs=0.03)


def test_queue_network_without_arrivals() -> None:
    values = QueueNetwork([0.0], [1.0]).sample(2, sizes={"time": 3}, rng=1)
    assert values.tolist() == [[[0], [0], [0]], [[0], [0], [0]]]


def test_queue_network_prefix() -> None:
    network = QueueNetwork([5.0], [6.0])
    long = network.sample(3, sizes={"time": 50}, rng=1)
    assert objects_are_equal(network.sample(3, sizes={"time": 20}, rng=1), long[:, :20])


@pytest.mark.parametrize(
    ("arrivals", "services", "routing", "match"),
    [
        ([1.0], [1.0, 1.0], None, r"same number of queues"),
        ([-1.0], [1.0], None, r"`arrival_rates`"),
        ([1.0], [0.0], None, r"`service_rates`"),
        ([1.0], [1.0], [[-0.5]], r"`routing` values"),
        ([1.0], [1.0], [[1.5]], r"sum of at most 1"),
    ],
)
def test_queue_network_incorrect(
    arrivals: list, services: list, routing: list | None, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        QueueNetwork(arrivals, services, routing)


###################################
#     Tests for _queue_events     #
###################################


def test_queue_events() -> None:
    events, rates = _queue_events(torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([[0.25]]))
    assert (events.tolist(), rates.tolist()) == ([[-1, 0], [0, 0], [0, -1]], [1.0, 0.5, 1.5])
