from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.graphs import network_diffusion, network_scm, network_sir
from startorch.datasets.graphs.dynamics import (
    _check_num_nodes,
    _check_probabilities,
    _random_graph,
)

######################################
#     Tests for _check_num_nodes     #
######################################


def test_check_num_nodes() -> None:
    assert _check_num_nodes(1) is None


def test_check_num_nodes_zero() -> None:
    with pytest.raises(ValueError, match=r"num_nodes"):
        _check_num_nodes(0)


def test_check_num_nodes_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"num_nodes"):
        _check_num_nodes(1.5)


##########################################
#     Tests for _check_probabilities     #
##########################################


def test_check_probabilities() -> None:
    assert _check_probabilities(first=0, second=1.0) is None


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_check_probabilities_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"second"):
        _check_probabilities(first=0.0, second=value)


def test_check_probabilities_not_a_number() -> None:
    with pytest.raises(TypeError, match=r"first"):
        _check_probabilities(first="1")


###################################
#     Tests for _random_graph     #
###################################


def test_random_graph_variables() -> None:
    assert list(_random_graph(3, 0.5)) == ["edges", "adjacency"]


################################
#     Tests for network_sir     #
################################


def test_network_sir_everything_spreads() -> None:
    # the initial infections recover in the first step
    dataset = network_sir(
        num_nodes=3, edge_prob=1.0, infection_prob=1.0, recovery_prob=1.0, initial_prob=1.0
    )
    batch = dataset.sample(1, sizes={"time": 3}, rng=1)
    assert objects_are_equal(batch["state"], torch.full((1, 3, 3), 2))


def test_network_sir_no_edge_no_infection() -> None:
    dataset = network_sir(edge_prob=0.0, infection_prob=1.0, recovery_prob=0.0, initial_prob=0.5)
    state = dataset.sample(2, sizes={"time": 4}, rng=1)["state"]
    assert objects_are_equal(state, state[:, :1].expand(-1, 4, -1))


def test_network_sir_infects_the_neighbors() -> None:
    dataset = network_sir(num_nodes=6, infection_prob=1.0, recovery_prob=0.0, initial_prob=0.2)
    batch = dataset.sample(8, sizes={"time": 2}, rng=1)
    first, second = batch["state"][:, 0], batch["state"][:, 1]
    exposed = (batch["adjacency"] & (first == 1).unsqueeze(1)).any(dim=2)
    assert objects_are_equal(second, (first.bool() | exposed).long())


def test_network_sir_states_never_go_back() -> None:
    state = network_sir().sample(4, sizes={"time": 20}, rng=1)["state"]
    assert (state.diff(dim=1) >= 0).all()


def test_network_sir_adjacency_is_undirected() -> None:
    adjacency = network_sir(edge_prob=0.5).sample(3, sizes={"time": 1}, rng=1)["adjacency"]
    assert objects_are_equal(adjacency, adjacency.transpose(1, 2))


@pytest.mark.parametrize("name", ["edge_prob", "infection_prob", "recovery_prob", "initial_prob"])
def test_network_sir_incorrect_probability(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        network_sir(**{name: 2.0})


def test_network_sir_incorrect_num_nodes() -> None:
    with pytest.raises(ValueError, match=r"num_nodes"):
        network_sir(num_nodes=0)


######################################
#     Tests for network_diffusion     #
######################################


def test_network_diffusion_mean_of_the_neighbors() -> None:
    dataset = network_diffusion(num_nodes=3, edge_prob=1.0, rate=1.0)
    value = dataset.sample(2, sizes={"time": 2}, rng=1)["value"]
    first = value[:, 0]
    assert objects_are_allclose(value[:, 1], (first.sum(dim=1, keepdim=True) - first) / 2)


@pytest.mark.parametrize("kwargs", [{"rate": 0.0}, {"edge_prob": 0.0}])
def test_network_diffusion_constant(kwargs: dict[str, float]) -> None:
    value = network_diffusion(**kwargs).sample(2, sizes={"time": 3}, rng=1)["value"]
    assert objects_are_equal(value, value[:, :1].expand(-1, 3, -1))


def test_network_diffusion_noise() -> None:
    value = network_diffusion(edge_prob=0.0, noise_std=1.0).sample(2, sizes={"time": 3}, rng=1)[
        "value"
    ]
    assert not torch.equal(value[:, 0], value[:, 1])


@pytest.mark.parametrize("name", ["edge_prob", "rate", "noise_std"])
def test_network_diffusion_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        network_diffusion(**{name: -1.0})


def test_network_diffusion_incorrect_num_nodes() -> None:
    with pytest.raises(ValueError, match=r"num_nodes"):
        network_diffusion(num_nodes=0)


################################
#     Tests for network_scm     #
################################


def test_network_scm_adjacency_is_acyclic() -> None:
    adjacency = network_scm(edge_prob=1.0).sample(2, rng=1)["adjacency"]
    assert objects_are_equal(adjacency, torch.ones(2, 10, 10, dtype=torch.bool).triu(diagonal=1))


def test_network_scm_mechanisms() -> None:
    batch = network_scm(num_nodes=4, edge_prob=1.0, noise_std=0.0).sample(3, rng=1, keep="all")
    values, weight = batch["value"], batch["weight"] * batch["adjacency"]
    parents = (weight * values.unsqueeze(2)).sum(dim=1).tanh()
    assert objects_are_allclose(values[:, 1:], parents[:, 1:])


def test_network_scm_do() -> None:
    model = network_scm(num_nodes=3).do(
        intervened=torch.ones(3, dtype=torch.long), setting=torch.arange(3.0)
    )
    assert objects_are_equal(model.sample(1, rng=1)["value"], torch.tensor([[0.0, 1.0, 2.0]]))


def test_network_scm_intervention_prob() -> None:
    batch = network_scm(intervention_prob=1.0).sample(2, rng=1, keep="all")
    assert objects_are_equal(batch["value"], batch["setting"])


@pytest.mark.parametrize("name", ["edge_prob", "noise_std", "intervention_prob"])
def test_network_scm_incorrect_value(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        network_scm(**{name: -1.0})


def test_network_scm_incorrect_num_nodes() -> None:
    with pytest.raises(ValueError, match=r"num_nodes"):
        network_scm(num_nodes=0)
