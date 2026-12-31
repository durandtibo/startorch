from __future__ import annotations

import pytest
import torch

from startorch.core.expr import Constant, make_context
from startorch.core.var import Var
from startorch.laws import Uniform
from startorch.temporal import Markov
from startorch.temporal.markov import _make_cdf, _validate_weights

CYCLE = [[0.0, 1.0], [1.0, 0.0]]


############################
#     Tests for Markov     #
############################


def test_markov_cycle() -> None:
    assert Markov(CYCLE, init=[0.0, 1.0]).sample(2, length=4).tolist() == [[1, 0, 1, 0]] * 2


def test_markov_infer() -> None:
    variables = {"transition": Var("float", (2, 2))}
    assert Markov(CYCLE, shape=(3,)).infer(variables) == Var("int", (3,), time=True, categories=2)


def test_markov_stationary_frequency() -> None:
    values = Markov([[0.9, 0.1], [0.5, 0.5]]).sample(5000, length=50, rng=1)
    assert values[:, -1].float().mean().item() == pytest.approx(1 / 6, abs=0.02)


def test_markov_expression_transition() -> None:
    expr = Markov(Uniform(0.1, 1.0, shape=(3, 3)), num_states=3, shape=(2,))
    assert expr.sample(4, length=6, rng=1).shape == (4, 6, 2)


def test_markov_length_zero() -> None:
    assert Markov(CYCLE).sample(2, length=0).shape == (2, 0)


def test_markov_without_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        Markov(CYCLE).sample(2)


def test_markov_compute_over_time_without_length() -> None:
    context = make_context(2, length=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"`length` is required"):
        Markov(CYCLE).compute_over_time({}, {}, context=context, stream=context.stream)


def test_markov_compute() -> None:
    context = make_context(2, length=3, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"computed with compute_over_time"):
        Markov(CYCLE).compute({}, {}, context=context, stream=context.stream)


def test_markov_invalid_drawn_weights() -> None:
    expr = Markov(Uniform(-2.0, -1.0, shape=(2, 2)), num_states=2)
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        expr.sample(2, length=3, rng=1)


def test_markov_expression_with_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"has to have the event shape"):
        Markov(Uniform(shape=(2, 3)), num_states=2).sample(2, length=3)


def test_markov_default_shape() -> None:
    assert Markov([[0.9, 0.1], [0.5, 0.5]]).sample(4, length=6, rng=1).shape == (4, 6)


def test_markov_default_same_seed() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=1))


def test_markov_default_different_seeds() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert not torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=2))


def test_markov_default_config_round_trip() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(resolved.sample(3, length=5, rng=1), expr.sample(3, length=5, rng=1))


def test_markov_shorter_is_a_prefix() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert torch.equal(expr.sample(4, length=4, rng=1), expr.sample(4, length=9, rng=1)[:, :4])


def test_markov_missing_num_states() -> None:
    with pytest.raises(ValueError, match=r"`num_states` is required"):
        Markov(Uniform(shape=(2, 2)))


def test_markov_vector_transition() -> None:
    with pytest.raises(ValueError, match=r"`num_states` is required"):
        Markov([0.5, 0.5])


def test_markov_incorrect_num_states() -> None:
    with pytest.raises(ValueError, match=r"num_states"):
        Markov(CYCLE, num_states=0)


def test_markov_incorrect_transition_shape() -> None:
    with pytest.raises(ValueError, match=r"`transition` has to have the shape"):
        Markov(CYCLE, num_states=3)


def test_markov_incorrect_init_shape() -> None:
    with pytest.raises(ValueError, match=r"`init` has to have the shape"):
        Markov(CYCLE, init=[1.0])


#######################################
#     Tests for _validate_weights     #
#######################################


def test_validate_weights_valid() -> None:
    assert _validate_weights(Constant(torch.ones(2)), (2,), "init") is None


def test_validate_weights_expression_is_not_checked() -> None:
    assert _validate_weights(Uniform(shape=(5,)), (2,), "init") is None


def test_validate_weights_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"`init` has to have the shape"):
        _validate_weights(Constant(torch.ones(3)), (2,), "init")


def test_validate_weights_incorrect_values() -> None:
    with pytest.raises(ValueError, match=r"init"):
        _validate_weights(Constant(torch.zeros(2)), (2,), "init")


###############################
#     Tests for _make_cdf     #
###############################


def test_make_cdf() -> None:
    assert _make_cdf(torch.tensor([[1.0, 3.0], [1, 0]]), "w").tolist() == [[0.25, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize("value", [-1.0, float("inf"), float("nan")])
def test_make_cdf_incorrect_value(value: float) -> None:
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        _make_cdf(torch.tensor([1.0, value]), "w")


def test_make_cdf_zero_row() -> None:
    with pytest.raises(ValueError, match=r"positive weight"):
        _make_cdf(torch.tensor([[1.0, 0.0], [0.0, 0.0]]), "w")
