from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import Markov
from startorch.sequence.markov import (
    _make_markov_chain,
    _prepare_weights,
    _validate_transition,
)
from startorch.tensor import Eye, Full, Permutation, Shaped

############################
#     Tests for Markov     #
############################


def test_markov_generate_states() -> None:
    values = Markov(torch.ones(3, 3)).generate((100, 10), rng=make_torch_generator(1))
    assert torch.equal(values.unique(), torch.tensor([0, 1, 2]))


def test_markov_generate_identity_keeps_the_state() -> None:
    values = Markov(Eye(), num_states=5).generate((4, 6), rng=make_torch_generator(1))
    assert torch.equal(values, values[:, :1].expand(4, 6))


def test_markov_generate_init() -> None:
    values = Markov(Eye(), init=torch.tensor([0.0, 0.0, 1.0]), num_states=3).generate((2, 3))
    assert torch.equal(values, torch.full((2, 3), 2))


def test_markov_generate_batch_init_and_features() -> None:
    init = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    values = Markov(Eye(), init=init, num_states=2).generate((2, 3, 2))
    assert torch.equal(values, torch.tensor([0, 1]).view(2, 1, 1).expand(2, 3, 2))


def test_markov_generate_init_generator() -> None:
    values = Markov(Permutation(), init=Full(1.0), num_states=3).generate((2, 4))
    assert values.shape == (2, 4)


def test_markov_missing_num_states() -> None:
    with pytest.raises(ValueError, match=r"num_states is required"):
        Markov(Eye())


def test_markov_incorrect_num_states() -> None:
    with pytest.raises(ValueError, match=r"num_states must be greater than or equal to 1"):
        Markov(Eye(), num_states=0)


########################################
#     Tests for _make_markov_chain     #
########################################


def test_make_markov_chain_shape() -> None:
    assert _make_markov_chain(4, 6, torch.ones(3, 3)).shape == (4, 6)


def test_make_markov_chain_1d_init() -> None:
    values = _make_markov_chain(3, 2, torch.eye(3), init=torch.tensor([0.0, 1.0, 0.0]))
    assert torch.equal(values, torch.ones(3, 2, dtype=torch.long))


@pytest.mark.parametrize("transition", [torch.ones(3), torch.ones(2, 3)])
def test_make_markov_chain_incorrect_transition(transition: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"transition has to be a square matrix"):
        _make_markov_chain(2, 2, transition)


def test_make_markov_chain_incorrect_init() -> None:
    with pytest.raises(ValueError, match=r"init has to have shape"):
        _make_markov_chain(2, 2, torch.ones(3, 3), init=torch.ones(2))


def test_markov_incorrect_num_states_type() -> None:
    with pytest.raises(TypeError, match=r"num_states must be an int"):
        Markov(transition=torch.ones(3, 3), num_states=3.0)


def test_markov_transition_does_not_share_data() -> None:
    data = torch.eye(2)
    generator = Markov(data)
    expected = generator.generate((2, 8), rng=make_torch_generator(1))
    data.fill_(1.0)
    assert objects_are_equal(generator.generate((2, 8), rng=make_torch_generator(1)), expected)


def test_markov_init_does_not_share_data() -> None:
    data = torch.tensor([1.0, 0.0])
    generator = Markov(torch.eye(2), init=data)
    expected = generator.generate((2, 8), rng=make_torch_generator(1))
    data.fill_(1.0)
    assert objects_are_equal(generator.generate((2, 8), rng=make_torch_generator(1)), expected)


def test_markov_nested_lists() -> None:
    generator = Markov([[0, 1], [1, 0]], init=[1, 0])
    assert objects_are_equal(generator.generate((1, 4)), torch.tensor([[0, 1, 0, 1]]))


def test_prepare_weights_integer_data() -> None:
    assert objects_are_equal(_prepare_weights([1, 2]), torch.tensor([1.0, 2.0]))


def test_prepare_weights_generator() -> None:
    generator = Full(1.0)
    assert _prepare_weights(generator) is generator


@pytest.mark.parametrize("num_states", [2, 5])
def test_markov_num_states_contradicts_transition(num_states: int) -> None:
    with pytest.raises(ValueError, match=r"transition has to have shape"):
        Markov(torch.ones(3, 3), num_states=num_states)


@pytest.mark.parametrize("transition", [torch.ones(3), torch.ones(1, 3, 3)])
def test_markov_transition_not_2d(transition: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"`transition` has to be a 2D tensor"):
        Markov(transition)


def test_markov_transition_not_square() -> None:
    with pytest.raises(ValueError, match=r"transition has to have shape \(2, 2\)"):
        Markov(torch.ones(2, 3))


@pytest.mark.parametrize(
    "transition", [[[-1.0, 2.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]], [[float("nan")]]]
)
def test_markov_transition_incorrect_values(transition: list) -> None:
    with pytest.raises(ValueError, match=r"The transition weights have to be finite"):
        Markov(transition)


@pytest.mark.parametrize("init", [torch.ones(2), torch.ones(1, 1, 3), torch.tensor(1.0)])
def test_markov_init_incorrect_shape(init: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"init has to have shape"):
        Markov(torch.ones(3, 3), init=init)


def test_markov_init_incorrect_values() -> None:
    with pytest.raises(ValueError, match=r"The init have to be finite"):
        Markov(torch.ones(3, 3), init=[0.0, 0.0, 0.0])


def test_markov_generated_transition_incorrect_shape() -> None:
    generator = Markov(Shaped(1.0, feature_size=1), num_states=2)
    with pytest.raises(ValueError, match=r"transition has to have shape \(2, 2\)"):
        generator.generate((2, 4))


def test_markov_generated_transition_incorrect_values() -> None:
    generator = Markov(Full(-1.0), num_states=2)
    with pytest.raises(ValueError, match=r"The transition weights have to be finite"):
        generator.generate((2, 4))


def test_markov_generated_init_incorrect_values() -> None:
    generator = Markov(torch.ones(2, 2), init=Full(-1.0))
    with pytest.raises(ValueError, match=r"The init have to be finite"):
        generator.generate((2, 4))


##########################################
#     Tests for _validate_transition     #
##########################################


def test_validate_transition_valid() -> None:
    _validate_transition(torch.ones(2, 2), 2)


def test_validate_transition_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"transition has to have shape"):
        _validate_transition(torch.ones(2, 2), 3)


def test_validate_transition_incorrect_values() -> None:
    with pytest.raises(ValueError, match=r"The transition weights have to be finite"):
        _validate_transition(torch.zeros(2, 2), 2)
