from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.core import Var
from startorch.core.expr import Constant, make_context
from startorch.laws import Uniform
from startorch.processes import BirthDeathProcess, ContinuousTimeMarkov, Markov
from startorch.processes.markov import (
    _make_cdf,
    _make_probabilities,
    _transition_matrix,
    _validate_weights,
)

CYCLE = [[0.0, 1.0], [1.0, 0.0]]


############################
#     Tests for Markov     #
############################


def test_markov_cycle() -> None:
    assert (
        Markov(CYCLE, init=[0.0, 1.0]).sample(2, sizes={"time": 4}).tolist() == [[1, 0, 1, 0]] * 2
    )


def test_markov_infer() -> None:
    variables = {"transition": Var("float", (2, 2))}
    assert Markov(CYCLE, shape=(3,)).infer(variables) == Var("int", (3,), axes="time", categories=2)


def test_markov_stationary_frequency() -> None:
    values = Markov([[0.9, 0.1], [0.5, 0.5]]).sample(5000, sizes={"time": 50}, rng=1)
    assert values[:, -1].float().mean().item() == pytest.approx(1 / 6, abs=0.02)


def test_markov_expression_transition() -> None:
    expr = Markov(Uniform(0.1, 1.0, shape=(3, 3)), num_states=3, shape=(2,))
    assert expr.sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 2)


def test_markov_length_zero() -> None:
    assert Markov(CYCLE).sample(2, sizes={"time": 0}).shape == (2, 0)


def test_markov_without_length() -> None:
    with pytest.raises(ValueError, match=r"is required"):
        Markov(CYCLE).sample(2)


def test_markov_compute_without_length() -> None:
    context = make_context(2, sizes=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"is required"):
        Markov(CYCLE).compute({}, {}, context=context, stream=context.stream)


def test_markov_invalid_drawn_weights() -> None:
    expr = Markov(Uniform(-2.0, -1.0, shape=(2, 2)), num_states=2)
    with pytest.raises(ValueError, match=r"finite and non-negative"):
        expr.sample(2, sizes={"time": 3}, rng=1)


def test_markov_expression_with_wrong_shape() -> None:
    with pytest.raises(ValueError, match=r"has to have the event shape"):
        Markov(Uniform(shape=(2, 3)), num_states=2).sample(2, sizes={"time": 3})


def test_markov_default_shape() -> None:
    assert Markov([[0.9, 0.1], [0.5, 0.5]]).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_markov_default_same_seed() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_markov_default_different_seeds() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_markov_default_config_round_trip() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_markov_shorter_is_a_prefix() -> None:
    expr = Markov([[0.9, 0.1], [0.5, 0.5]])
    assert torch.equal(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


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


def test_markov_draws() -> None:
    assert Markov(torch.ones(2, 2)).draws


def test_markov_log_density() -> None:
    model = Model({"x": Markov([[0.9, 0.1], [0.2, 0.8]])})
    density = model.log_prob({"x": torch.tensor([[0, 0, 1]])})
    # log(0.5 * 0.9 * 0.1)
    assert objects_are_allclose(density, torch.tensor([-3.1010928]))


def test_markov_log_density_state_out_of_range() -> None:
    model = Model({"x": Markov([[0.9, 0.1], [0.2, 0.8]])})
    with pytest.raises(ValueError, match=r"categories in \[0, 2\)"):
        model.log_prob({"x": torch.tensor([[0, 2]])})


def test_markov_log_density_random_transition() -> None:
    model = Model({"x": Markov(Uniform(shape=(2, 2)), num_states=2)})
    with pytest.raises(NotImplementedError, match=r"its parameter 'transition' is random"):
        model.log_prob({"x": torch.zeros(1, 3, dtype=torch.long)})


def test_make_probabilities() -> None:
    assert objects_are_equal(
        _make_probabilities(torch.tensor([[1.0, 3.0]]), "w"), torch.tensor([[0.25, 0.75]])
    )


def test_markov_log_density_no_step() -> None:
    model = Model({"x": Markov([[0.9, 0.1], [0.2, 0.8]])})
    assert model.log_prob({"x": torch.zeros(2, 0, dtype=torch.long)}).tolist() == [0.0, 0.0]


def test_markov_is_chain() -> None:
    assert Markov([[1.0]]).is_chain


##########################################
#     Tests for ContinuousTimeMarkov     #
##########################################


def test_continuous_time_markov_transitions() -> None:
    chain = ContinuousTimeMarkov([[0.0, 1.0], [1.0, 0.0]], dt=0.5)
    values = chain.sample(20000, sizes={"time": 2}, rng=1)
    # the probability to change of state is (1 - exp(-1)) / 2
    assert (values[:, 0] != values[:, 1]).double().mean().item() == pytest.approx(0.316, abs=0.01)


def test_continuous_time_markov_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"square"):
        ContinuousTimeMarkov([[1.0, 2.0]])


def test_continuous_time_markov_incorrect_dt() -> None:
    with pytest.raises(ValueError, match=r"dt"):
        ContinuousTimeMarkov([[0.0]], dt=0.0)


#######################################
#     Tests for BirthDeathProcess     #
#######################################


def test_birth_death_process_steps() -> None:
    process = BirthDeathProcess([1.0], [0.0], init=[1.0, 0.0], dt=100.0)
    assert process.sample(2, sizes={"time": 2}, rng=1).tolist() == [[0, 1], [0, 1]]


def test_birth_death_process_stationary_law() -> None:
    process = BirthDeathProcess([1.0, 1.0], [2.0, 2.0], dt=20.0)
    values = process.sample(20000, sizes={"time": 2}, rng=1)[:, -1]
    # the probabilities are proportional to 1, 1 / 2 and 1 / 4
    assert (values == 0).double().mean().item() == pytest.approx(0.5714, abs=0.01)


def test_birth_death_process_incorrect_lengths() -> None:
    with pytest.raises(ValueError, match=r"same length"):
        BirthDeathProcess([1.0], [1.0, 1.0])


########################################
#     Tests for _transition_matrix     #
########################################


def test_transition_matrix() -> None:
    matrix = _transition_matrix(torch.tensor([[7.0, 0.0], [0.0, 7.0]]), 1.0)
    assert objects_are_equal(matrix, torch.eye(2))


@pytest.mark.parametrize("rate", [-1.0, float("inf")])
def test_transition_matrix_incorrect_rate(rate: float) -> None:
    with pytest.raises(ValueError, match=r"`rates`"):
        _transition_matrix(torch.tensor([[0.0, rate], [1.0, 0.0]]), 1.0)
