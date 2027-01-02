from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.core import Var
from startorch.datasets.events import marked_hawkes
from startorch.datasets.events.hawkes import HawkesGaps

################################
#     Tests for HawkesGaps     #
################################


def test_hawkes_gaps_without_excitation() -> None:
    op = HawkesGaps(baseline=torch.tensor([1.0, 2.0]), decay=1.0)
    gaps = op.apply(torch.zeros(2), torch.full((2, 2), 0.5))
    assert objects_are_allclose(gaps, torch.tensor([math.log(2.0), math.log(2.0) / 2.0]))


def test_hawkes_gaps_with_excitation() -> None:
    op = HawkesGaps(baseline=torch.tensor([1e-6]), decay=1.0)
    gaps = op.apply(torch.tensor([10.0]), torch.full((2, 1), 0.5))
    # -log(1 - log(2) / 10)
    assert objects_are_allclose(gaps, torch.tensor([0.0718]), atol=1e-4)


def test_hawkes_gaps_infer() -> None:
    op = HawkesGaps(baseline=torch.ones(2), decay=1.0)
    assert op.infer(Var("float", (2,)), Var("float", (2, 2))) == Var("float", (2,))


##################################
#     Tests for marked_hawkes     #
##################################


def test_marked_hawkes_schema() -> None:
    assert marked_hawkes([1.0, 1.0], [[0.0, 0.0], [0.0, 0.0]]).schema["mark"] == Var(
        "int", (), axes="time", categories=2
    )


def test_marked_hawkes_times_increase() -> None:
    batch = marked_hawkes([1.0, 0.5], [[0.2, 0.4], [0.1, 0.3]]).sample(4, sizes={"time": 20}, rng=1)
    assert bool((batch["time"][:, 1:] >= batch["time"][:, :-1]).all())


def test_marked_hawkes_marks_of_poisson_processes() -> None:
    batch = marked_hawkes([3.0, 1.0], [[0.0, 0.0], [0.0, 0.0]]).sample(
        1000, sizes={"time": 20}, rng=1
    )
    assert (batch["mark"] == 0).float().mean().item() == pytest.approx(0.75, abs=0.01)


def test_marked_hawkes_rate() -> None:
    batch = marked_hawkes([1.0, 1.0], [[0.0, 0.5], [0.5, 0.0]], decay=5.0).sample(
        200, sizes={"time": 400}, rng=1
    )
    # each type has the stationary rate 1 / (1 - 0.5)
    rate = 400 / batch["time"][:, -1]
    assert rate.mean().item() == pytest.approx(4.0, abs=0.2)


def test_marked_hawkes_excitation_of_one_type() -> None:
    # the events of the type 0 cause events of the type 1 only
    batch = marked_hawkes([0.5, 1e-6], [[0.0, 0.0], [0.8, 0.0]]).sample(
        500, sizes={"time": 50}, rng=1
    )
    assert (batch["mark"] == 1).float().mean().item() == pytest.approx(0.444, abs=0.02)


@pytest.mark.parametrize(
    ("baseline", "branching", "message"),
    [
        ([], [], r"`baseline` has to have at least one value"),
        ([0.0], [[0.5]], r"all greater than 0"),
        ([1.0], [[0.5, 0.1]], r"`branching` has to have the shape \(1, 1\)"),
        ([1.0], [[-0.5]], r"`branching` values have to be non-negative"),
        ([1.0], [[1.0]], r"branching"),
    ],
)
def test_marked_hawkes_incorrect_argument(baseline: list, branching: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        marked_hawkes(baseline, branching)


def test_marked_hawkes_incorrect_decay() -> None:
    with pytest.raises(ValueError, match=r"decay"):
        marked_hawkes([1.0], [[0.5]], decay=0.0)
