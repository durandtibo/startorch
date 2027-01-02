from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from typing_extensions import override

from startorch import Model
from startorch.core.expr import make_context
from startorch.datasets.timeseries import regime_switching
from startorch.laws import Normal
from startorch.ops import Cumsum, Lut
from startorch.processes import Markov
from startorch.queries import filter_states
from startorch.queries.chain import (
    _backward,
    _find_descendants,
    _find_emissions,
    _find_known,
    _forward,
    _step_densities,
    chain_probabilities,
)

if TYPE_CHECKING:
    from startorch.core.density import DensityInputs

TRANSITION = [[0.9, 0.1], [0.3, 0.7]]
INIT = [0.6, 0.4]
X = torch.tensor([[0.2, 1.4, -0.3, 0.9]])


class Summed(Normal):
    r"""A law whose density is given for each example, not for each
    step."""

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        return super().log_density(value, inputs).sum(dim=1)


def make_model() -> Model:
    return Model(
        {"s": Markov(TRANSITION, init=INIT), "x": Normal(mean=Lut(torch.tensor([0.0, 1.0]))("s"))}
    )


def enumerate_posterior(model: Model, x: torch.Tensor, length: int, step: int) -> torch.Tensor:
    r"""Compute the probabilities of the state of a step from the
    densities of all the sequences of the first ``length`` states."""
    paths = torch.tensor(list(itertools.product(range(2), repeat=length)))
    values = {"s": paths, "x": x[:, :length].expand(len(paths), length)}
    weights = torch.softmax(model.log_prob(values), dim=0)
    return torch.stack([weights[paths[:, step] == k].sum() for k in range(2)])


#########################################
#     Tests for chain_probabilities     #
#########################################


def test_chain_probabilities_smooth_as_enumeration() -> None:
    model = make_model()
    result = chain_probabilities(model, "s", {"x": X}, smooth=True)
    expected = torch.stack([enumerate_posterior(model, X, 4, t) for t in range(4)])
    assert objects_are_allclose(result[0], expected, atol=1e-5)


def test_chain_probabilities_filter_as_enumeration() -> None:
    model = make_model()
    result = chain_probabilities(model, "s", {"x": X}, smooth=False)
    expected = torch.stack([enumerate_posterior(model, X, t + 1, t) for t in range(4)])
    assert objects_are_allclose(result[0], expected, atol=1e-5)


def test_chain_probabilities_ignores_the_target_value() -> None:
    model = make_model()
    assert objects_are_equal(
        chain_probabilities(model, "s", {"x": X, "s": torch.zeros(1, 4).long()}, smooth=True),
        chain_probabilities(model, "s", {"x": X}, smooth=True),
    )


def test_chain_probabilities_padded_steps() -> None:
    model = make_model()
    mask = torch.tensor([[True, True, False, False]])
    result = chain_probabilities(model, "s", {"x": X, "time_mask": mask}, smooth=True)
    expected = chain_probabilities(model, "s", {"x": X[:, :2]}, smooth=True)
    assert objects_are_allclose(
        result, torch.cat([expected, torch.zeros(1, 2, 2)], dim=1), atol=1e-6
    )


def test_chain_probabilities_autoregressive_emissions() -> None:
    model = regime_switching(
        TRANSITION, means=[-1.0, 1.0], stds=[0.5, 0.5], coefficients=[0.5, 0.2]
    )
    value = model.sample(2, sizes={"time": 5}, rng=1)["value"]
    result = chain_probabilities(model, "state", {"value": value}, smooth=True)
    paths = torch.tensor(list(itertools.product(range(2), repeat=5)))
    log_prob = model.log_prob({"state": paths, "value": value[:1].expand(len(paths), 5)})
    weights = torch.softmax(log_prob, dim=0)
    expected = torch.stack(
        [torch.stack([weights[paths[:, t] == k].sum() for k in range(2)]) for t in range(5)]
    )
    assert objects_are_allclose(result[0], expected, atol=1e-5)


def test_chain_probabilities_deterministic_emission() -> None:
    model = Model({"s": Markov(TRANSITION), "x": Lut(torch.tensor([0.0, 1.0]))("s")})
    result = chain_probabilities(model, "s", {"x": torch.tensor([[1.0, 0.0]])}, smooth=True)
    assert objects_are_equal(result, torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]))


def test_chain_probabilities_without_steps() -> None:
    result = chain_probabilities(make_model(), "s", {"x": torch.zeros(2, 0)}, smooth=True)
    assert result.shape == (2, 0, 2)


def test_chain_probabilities_impossible() -> None:
    model = Model({"s": Markov([[1.0, 0.0], [0.0, 1.0]]), "x": "s"})
    with pytest.raises(ValueError, match=r"impossible"):
        chain_probabilities(model, "s", {"x": torch.tensor([[0, 1]])}, smooth=True)


def test_chain_probabilities_not_a_chain() -> None:
    with pytest.raises(NotImplementedError, match=r"not the state of a Markov chain"):
        chain_probabilities(make_model(), "x", {"s": torch.zeros(1, 2).long()}, smooth=True)


def test_chain_probabilities_vector_states() -> None:
    model = Model({"s": Markov(TRANSITION, shape=(2,)), "x": "s"})
    with pytest.raises(NotImplementedError, match=r"scalars"):
        chain_probabilities(model, "s", {"x": torch.zeros(1, 2, 2).long()}, smooth=True)


def test_chain_probabilities_emission_of_the_past_states() -> None:
    model = Model({"s": Markov(TRANSITION), "x": Normal(mean=Cumsum()("s"))})
    with pytest.raises(NotImplementedError, match=r"state of its step"):
        chain_probabilities(model, "s", {"x": torch.zeros(1, 4)}, smooth=True)


def test_chain_probabilities_incorrect_values() -> None:
    with pytest.raises(TypeError, match=r"values"):
        chain_probabilities(make_model(), "s", 1, smooth=True)


###################################
#     Tests for filter_states     #
###################################


def test_filter_states() -> None:
    model = make_model()
    assert objects_are_equal(
        filter_states(model, "s", {"x": X}),
        chain_probabilities(model, "s", {"x": X}, smooth=False),
    )


##################################
#     Tests for _find_known      #
##################################


def test_find_known() -> None:
    graph = make_model().graph
    context = make_context(1, sizes={"time": 4}, rng=0, device="cpu")
    assert list(_find_known(graph, {"x": X}, context)) == [graph.current["x"]]


def test_find_known_incorrect_kind() -> None:
    context = make_context(1, sizes={"time": 4}, rng=0, device="cpu")
    with pytest.raises(TypeError, match=r"float"):
        _find_known(make_model().graph, {"x": X.long()}, context)


########################################
#     Tests for _find_descendants      #
########################################


def test_find_descendants() -> None:
    graph = make_model().graph
    assert graph.current["x"] in _find_descendants(graph, graph.current["s"])


def test_find_descendants_of_the_last_node() -> None:
    graph = make_model().graph
    index = graph.current["x"]
    assert _find_descendants(graph, index) == {index}


########################################
#     Tests for _find_emissions        #
########################################


def test_find_emissions_shape() -> None:
    graph = make_model().graph
    context = make_context(1, sizes={"time": 4}, rng=0, device="cpu")
    known = _find_known(graph, {"x": X}, context)
    emissions = _find_emissions(graph, "s", {"x": X}, known, context, num_states=2)
    assert emissions.shape == (1, 4, 2)


########################################
#     Tests for _step_densities        #
########################################


def test_step_densities() -> None:
    graph = make_model().graph
    context = make_context(1, sizes={"time": 2}, rng=0, device="cpu")
    given = {"x": torch.tensor([[0.0, 1.0]])}
    after = _find_descendants(graph, graph.current["s"])
    result = _step_densities(
        graph,
        "s",
        torch.tensor([[0, 1]]),
        given=given,
        known=_find_known(graph, given, context),
        context=context,
        after=after,
    )
    assert objects_are_allclose(result, torch.tensor([[-0.9189385, -0.9189385]]))


def test_step_densities_without_time_axis() -> None:
    model = Model({"s": Markov(TRANSITION), "x": Normal(mean=Cumsum()("s")), "y": Normal()})
    context = make_context(1, sizes={"time": 2}, rng=0, device="cpu")
    graph = model.graph
    with pytest.raises(NotImplementedError, match=r"time axis"):
        _step_densities(
            graph,
            "s",
            torch.zeros(1, 2).long(),
            given={"y": torch.zeros(1)},
            known={},
            context=context,
            after=frozenset({graph.current["y"]}),
        )


##############################
#     Tests for _forward     #
##############################


def test_forward() -> None:
    result = _forward(
        torch.tensor([INIT]).log(), torch.tensor([TRANSITION]).log(), torch.zeros(1, 2, 2)
    )
    # the probabilities of the states: init, then init @ transition
    assert objects_are_allclose(result.exp(), torch.tensor([[[0.6, 0.4], [0.66, 0.34]]]))


###############################
#     Tests for _backward     #
###############################


def test_backward_without_values() -> None:
    result = _backward(torch.tensor([TRANSITION]).log(), torch.zeros(1, 3, 2))
    assert objects_are_allclose(result, torch.zeros(1, 3, 2), atol=1e-6)


def test_chain_probabilities_alias_of_the_states() -> None:
    model = Model({"s": Markov(TRANSITION), "x": "s"})
    result = chain_probabilities(model, "s", {"x": torch.tensor([[1, 0]])}, smooth=True)
    assert objects_are_equal(result, torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]))


def test_step_densities_latent_descendant_is_skipped() -> None:
    model = Model({"s": Markov(TRANSITION), "y": Normal(mean="s")})
    result = chain_probabilities(
        Model({"s": Markov(TRANSITION), "x": Normal(mean="s"), "y": Normal(mean="s")}),
        "s",
        {"x": X},
        smooth=True,
    )
    assert objects_are_allclose(
        result, chain_probabilities(model, "s", {"y": X}, smooth=True), atol=1e-6
    )


def test_chain_probabilities_emission_without_density_of_each_step() -> None:
    model = Model({"s": Markov(TRANSITION), "x": Summed(mean="s")})
    with pytest.raises(NotImplementedError, match=r"no density for each step"):
        chain_probabilities(model, "s", {"x": X}, smooth=True)
