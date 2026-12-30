from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory import OBJECT_TARGET

from startorch.sequence import MarkovChain
from startorch.sequence.markov import make_markov_chain
from startorch.utils.seed import get_torch_generator

SIZES = (1, 2, 4)

#################################
#     Tests for MarkovChain     #
#################################


def test_markov_chain_str() -> None:
    assert str(MarkovChain(transition=torch.rand(6, 6))).startswith("MarkovChainSequenceGenerator(")


@pytest.mark.parametrize("batch_size", SIZES)
@pytest.mark.parametrize("seq_len", SIZES)
def test_markov_chain_generate_no_init(batch_size: int, seq_len: int) -> None:
    out = MarkovChain(transition=torch.rand(6, 6)).generate(batch_size=batch_size, seq_len=seq_len)
    assert out.dtype == torch.long
    assert out.shape == (batch_size, seq_len)


def test_markov_chain_generate_init_1d() -> None:
    transition = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    out = MarkovChain(transition=transition, init=torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])).generate(
        batch_size=2, seq_len=5
    )
    assert objects_are_equal(out, torch.tensor([[0, 1, 3, 4, 2], [0, 1, 3, 4, 2]]))


def test_markov_chain_generate_init_2d() -> None:
    transition = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    out = MarkovChain(
        transition=transition,
        init=torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]]),
    ).generate(batch_size=2, seq_len=5)
    assert objects_are_equal(out, torch.tensor([[0, 1, 3, 4, 2], [4, 2, 0, 1, 3]]))


def test_markov_chain_generate_same_random_seed() -> None:
    generator = MarkovChain(transition=torch.rand(6, 6))
    assert objects_are_equal(
        generator.generate(batch_size=10, seq_len=16, rng=get_torch_generator(1)),
        generator.generate(batch_size=10, seq_len=16, rng=get_torch_generator(1)),
    )


def test_markov_chain_generate_different_random_seeds() -> None:
    generator = MarkovChain(transition=torch.rand(6, 6))
    assert not objects_are_equal(
        generator.generate(batch_size=10, seq_len=16, rng=get_torch_generator(1)),
        generator.generate(batch_size=10, seq_len=16, rng=get_torch_generator(2)),
    )


def test_markov_chain_create_from_generators_no_init() -> None:
    out = MarkovChain.create_from_generators(
        n=6, transition={OBJECT_TARGET: "startorch.transition.Diagonal"}
    ).generate(batch_size=2, seq_len=5)
    assert out.dtype == torch.long
    assert out.shape == (2, 5)


def test_markov_chain_create_from_generators_init() -> None:
    generator = MarkovChain.create_from_generators(
        n=6,
        transition={OBJECT_TARGET: "startorch.transition.Diagonal"},
        init={"_target_": "startorch.tensor.RandUniform"},
    )
    assert generator._transition.shape == (6, 6)
    assert generator._init.shape == (6,)
    out = generator.generate(batch_size=2, seq_len=5)
    assert out.dtype == torch.long
    assert out.shape == (2, 5)


#######################################
#     Tests for make_markov_chain     #
#######################################


def test_make_markov_chain_no_init() -> None:
    transition = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    out = make_markov_chain(batch_size=2, seq_len=5, transition=transition)
    assert out.dtype == torch.long
    assert out.shape == (2, 5)


def test_make_markov_chain_init_1d() -> None:
    transition = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    out = make_markov_chain(
        batch_size=2, seq_len=5, transition=transition, init=torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    )
    assert objects_are_equal(out, torch.tensor([[0, 1, 3, 4, 2], [0, 1, 3, 4, 2]]))


def test_make_markov_chain_init_1d_first_states_are_independent() -> None:
    # Regression test: a 1-D init gave the same first state to every example.
    out = make_markov_chain(
        batch_size=64,
        seq_len=1,
        transition=torch.ones(3, 3),
        init=torch.ones(3),
        rng=get_torch_generator(1),
    )
    assert out.unique().numel() > 1


def test_make_markov_chain_init_1d_does_not_change_init() -> None:
    init = torch.tensor([1.0, 0.0, 0.0])
    make_markov_chain(batch_size=4, seq_len=3, transition=torch.ones(3, 3), init=init)
    assert objects_are_equal(init, torch.tensor([1.0, 0.0, 0.0]))


@pytest.mark.parametrize("shape", [(2, 3), (3, 4), (2,), (3, 2, 1)])
def test_make_markov_chain_transition_not_square(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"transition has to be a square matrix"):
        make_markov_chain(batch_size=2, seq_len=3, transition=torch.ones(*shape))


@pytest.mark.parametrize("shape", [(2,), (4,), (3, 3), (2, 2), (2, 3, 1)])
def test_make_markov_chain_incorrect_init_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"init has to have shape \(3,\) or \(2, 3\)"):
        make_markov_chain(
            batch_size=2, seq_len=3, transition=torch.ones(3, 3), init=torch.ones(*shape)
        )


def test_make_markov_chain_init_2d() -> None:
    transition = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    out = make_markov_chain(
        batch_size=2,
        seq_len=5,
        transition=transition,
        init=torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0]]),
    )
    assert objects_are_equal(out, torch.tensor([[0, 1, 3, 4, 2], [4, 2, 0, 1, 3]]))


def test_make_markov_chain_same_random_seed() -> None:
    transition = torch.rand(6, 6)
    assert objects_are_equal(
        make_markov_chain(
            batch_size=10, seq_len=16, transition=transition, rng=get_torch_generator(1)
        ),
        make_markov_chain(
            batch_size=10, seq_len=16, transition=transition, rng=get_torch_generator(1)
        ),
    )


def test_make_markov_chain_different_random_seeds() -> None:
    transition = torch.rand(6, 6)
    assert not objects_are_equal(
        make_markov_chain(
            batch_size=10, seq_len=16, transition=transition, rng=get_torch_generator(1)
        ),
        make_markov_chain(
            batch_size=10, seq_len=16, transition=transition, rng=get_torch_generator(2)
        ),
    )
