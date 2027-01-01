from __future__ import annotations

import pytest

from startorch.priors import DecisionProcessPrior

##########################################
#     Tests for DecisionProcessPrior     #
##########################################


def test_decision_process_prior_repr() -> None:
    assert str(DecisionProcessPrior()).startswith("DecisionProcessPrior(")


def test_decision_process_prior_sizes() -> None:
    task = DecisionProcessPrior(num_states=(4, 4), num_actions=(3, 3)).sample(seed=1)
    assert task.sample(2, sizes={"time": 5}, rng=1)["transition"].shape == (2, 4, 3, 4)


def test_decision_process_prior_seeds_differ() -> None:
    prior = DecisionProcessPrior()
    assert str(prior.sample(seed=1)) != str(prior.sample(seed=2))


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_states", (1, 2)),
        ("num_actions", (1, 2)),
        ("discount", (0.5, 1.5)),
        ("epsilon", (-0.5, 0.5)),
    ],
)
def test_decision_process_prior_incorrect_value(name: str, value: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match=name):
        DecisionProcessPrior(**{name: value})


@pytest.mark.parametrize("name", ["num_states", "num_actions"])
def test_decision_process_prior_bound_not_an_integer(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        DecisionProcessPrior(**{name: (2.5, 3)})
