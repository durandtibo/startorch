from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.laws import Bernoulli, Normal
from startorch.queries import effect
from startorch.queries.effects import _draw_seed


def make_model() -> Model:
    return Model({"t": Bernoulli(0.5), "y": Normal(mean="t", std=1.0)})


############################
#     Tests for effect     #
############################


def test_effect() -> None:
    result = effect(make_model(), "y", do={"t": 1}, versus={"t": 0}, num_examples=4, rng=1)
    assert objects_are_allclose(result, torch.ones(4), atol=1e-6)


@pytest.mark.parametrize("rng", [None, torch.Generator().manual_seed(1)])
def test_effect_paired_without_seed(rng: torch.Generator | None) -> None:
    result = effect(make_model(), "y", do={"t": 1}, versus={"t": 0}, num_examples=4, rng=rng)
    assert objects_are_allclose(result, torch.ones(4), atol=1e-6)


def test_effect_of_bool() -> None:
    model = Model({"t": Bernoulli(0.5), "y": Normal(mean="t")})
    result = effect(model, "t", do={"t": 0}, versus={"t": 1}, num_examples=2, rng=1)
    assert objects_are_equal(result, torch.tensor([-1, -1]))


def test_effect_index() -> None:
    result = effect(make_model(), "y", do={"t": 1}, versus={"t": 0}, index=[5, 6], rng=1)
    assert result.shape == (2,)


def test_effect_does_not_change_the_model() -> None:
    model = make_model()
    before = repr(model)
    effect(model, "y", do={"t": 1}, versus={"t": 0}, num_examples=1, rng=1)
    assert repr(model) == before


def test_effect_unknown_name() -> None:
    with pytest.raises(ValueError, match=r"z"):
        effect(make_model(), "z", do={"t": 1}, versus={"t": 0}, num_examples=1)


@pytest.mark.parametrize(("do", "versus"), [({}, {"t": 0}), ({"t": 1}, {})])
def test_effect_empty_intervention(do: dict, versus: dict) -> None:
    with pytest.raises(ValueError, match=r"do|versus"):
        effect(make_model(), "y", do=do, versus=versus, num_examples=1)


def test_effect_incorrect_intervention() -> None:
    with pytest.raises(TypeError, match=r"do"):
        effect(make_model(), "y", do=1, versus={"t": 0}, num_examples=1)


################################
#     Tests for _draw_seed     #
################################


def test_draw_seed_same_generator_state() -> None:
    assert _draw_seed(torch.Generator().manual_seed(1)) == _draw_seed(
        torch.Generator().manual_seed(1)
    )


def test_draw_seed_without_generator() -> None:
    torch.manual_seed(0)
    first = _draw_seed(None)
    torch.manual_seed(0)
    assert _draw_seed(None) == first
