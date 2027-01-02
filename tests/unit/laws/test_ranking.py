from __future__ import annotations

import itertools
import math

import pytest
import torch

from startorch.core import Var
from startorch.laws import Mallows, PlackettLuce
from startorch.laws.ranking import _is_ranking, _ranking_var

RANKINGS = torch.tensor(list(itertools.permutations(range(4))))
WEIGHTS = torch.tensor([1.0, 2.0, 3.0, 4.0])
CENTER = torch.tensor([2, 0, 3, 1])


def frequencies(values: torch.Tensor) -> torch.Tensor:
    return (values.unsqueeze(1) == RANKINGS).all(dim=-1).double().mean(dim=0)


###################################
#     Tests for PlackettLuce      #
###################################


def test_plackett_luce_schema() -> None:
    assert PlackettLuce(WEIGHTS).sample(3, rng=1).shape == (3, 4)


def test_plackett_luce_log_prob() -> None:
    value = PlackettLuce(WEIGHTS).log_prob(torch.tensor([1, 0]), torch.tensor([1.0, 3.0]))
    assert value.item() == pytest.approx(math.log(0.75))


def test_plackett_luce_probabilities_sum_to_one() -> None:
    density = PlackettLuce(WEIGHTS).log_prob(RANKINGS, WEIGHTS.expand(24, 4))
    assert density.exp().sum().item() == pytest.approx(1.0)


def test_plackett_luce_has_the_law() -> None:
    values = PlackettLuce(WEIGHTS).sample(50000, rng=1)
    expected = PlackettLuce(WEIGHTS).log_prob(RANKINGS, WEIGHTS.expand(24, 4)).exp()
    assert (frequencies(values) - expected).abs().max() < 0.005


def test_plackett_luce_log_prob_not_a_ranking() -> None:
    value = PlackettLuce(WEIGHTS).log_prob(torch.tensor([1, 1]), torch.tensor([1.0, 3.0]))
    assert value.item() == -math.inf


def test_plackett_luce_incorrect_weights() -> None:
    with pytest.raises(ValueError, match=r"`weights`"):
        PlackettLuce([1.0, 0.0])


#############################
#     Tests for Mallows     #
#############################


def test_mallows_log_prob_center() -> None:
    value = Mallows([0, 1]).log_prob(
        torch.tensor([0, 1]), torch.tensor([0, 1]), torch.tensor(math.log(3.0))
    )
    # 1 / (1 + 1 / 3)
    assert value.item() == pytest.approx(math.log(0.75))


def test_mallows_probabilities_sum_to_one() -> None:
    density = Mallows(CENTER).log_prob(RANKINGS, CENTER.expand(24, 4), torch.full((24,), 0.7))
    assert density.exp().sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize("dispersion", [0.0, 0.7])
def test_mallows_has_the_law(dispersion: float) -> None:
    law = Mallows(CENTER, dispersion)
    values = law.sample(50000, rng=1)
    expected = law.log_prob(RANKINGS, CENTER.expand(24, 4), torch.full((24,), dispersion)).exp()
    assert (frequencies(values) - expected).abs().max() < 0.005


def test_mallows_log_prob_not_a_ranking() -> None:
    value = Mallows([0, 1]).log_prob(torch.tensor([0, 2]), torch.tensor([0, 1]), torch.tensor(1.0))
    assert value.item() == -math.inf


def test_mallows_incorrect_center() -> None:
    with pytest.raises(ValueError, match=r"`center` has to be a ranking"):
        Mallows([0, 0])


def test_mallows_incorrect_dispersion() -> None:
    with pytest.raises(ValueError, match=r"`dispersion`"):
        Mallows([0, 1], dispersion=-1.0)


#################################
#     Tests for _is_ranking     #
#################################


def test_is_ranking() -> None:
    assert _is_ranking(torch.tensor([[1, 0], [1, 1]])).tolist() == [True, False]


##################################
#     Tests for _ranking_var     #
##################################


def test_ranking_var() -> None:
    assert _ranking_var(Var("int", (3,)), "weights") == Var("int", (3,), categories=3)


def test_ranking_var_no_item() -> None:
    with pytest.raises(ValueError, match=r"`weights` has to have at least 1 item"):
        _ranking_var(Var("int", (0,)), "weights")
