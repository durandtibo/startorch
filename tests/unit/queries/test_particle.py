from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import Model
from startorch.core import Var
from startorch.core.expr import make_context
from startorch.laws import Normal
from startorch.ops import Cumsum
from startorch.processes import Markov, Scan, prev
from startorch.queries import particle_filter
from startorch.queries.particle import _check_local, _draw_node, _filter_steps, _resample


def make_model() -> Model:
    walk = Scan(init={"x": Normal()}, step={"x": 0.8 * prev("x") + 0.5 * Normal()}, output="x")
    return Model({"s": walk, "y": Normal(mean="s", std=0.5)})


Y = torch.tensor([[0.5, -0.2, 1.0]])


#####################################
#     Tests for particle_filter     #
#####################################


def test_particle_filter_shapes() -> None:
    result = particle_filter(make_model(), "s", {"y": Y}, num_particles=8, rng=1)
    assert [value.shape for value in result] == [(1, 3)] * 3


def test_particle_filter_same_rng() -> None:
    assert objects_are_equal(
        particle_filter(make_model(), "s", {"y": Y}, num_particles=8, rng=1),
        particle_filter(make_model(), "s", {"y": Y}, num_particles=8, rng=1),
    )


def test_particle_filter_padded_steps() -> None:
    mask = torch.tensor([[True, True, False]])
    result = particle_filter(make_model(), "s", {"y": Y, "time_mask": mask}, num_particles=8, rng=1)
    assert result.mean[0, 2].item() == 0.0


def test_particle_filter_without_steps() -> None:
    result = particle_filter(make_model(), "s", {"y": torch.zeros(2, 0)}, rng=1)
    assert result.mean.shape == (2, 0)


def test_particle_filter_impossible() -> None:
    walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    model = Model({"s": walk, "y": "s"})
    with pytest.raises(ValueError, match=r"impossible for all the particles"):
        particle_filter(model, "s", {"y": torch.zeros(1, 2)}, num_particles=4, rng=1)


def test_particle_filter_not_a_recurrence() -> None:
    model = Model({"s": Markov([[1.0]]), "y": "s"})
    with pytest.raises(NotImplementedError, match=r"not a recurrence of floats"):
        particle_filter(model, "s", {"y": torch.zeros(1, 2).long()})


def test_particle_filter_emission_of_the_past_states() -> None:
    walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    model = Model({"s": walk, "y": Normal(mean=Cumsum()("s"))})
    with pytest.raises(NotImplementedError, match=r"state of its step"):
        particle_filter(model, "s", {"y": Y}, num_particles=8, rng=1)


def test_particle_filter_incorrect_num_particles() -> None:
    with pytest.raises(ValueError, match=r"num_particles"):
        particle_filter(make_model(), "s", {"y": Y}, num_particles=0)


def test_particle_filter_incorrect_values() -> None:
    with pytest.raises(TypeError, match=r"values"):
        particle_filter(make_model(), "s", 1)


################################
#     Tests for _draw_node     #
################################


def test_draw_node() -> None:
    graph = Model({"x": Normal(std=1e-6, mean=2.0)}).graph
    context = make_context(3, rng=0, device="cpu")
    value = _draw_node(graph, graph.current["x"], {}, context, stream=context.stream)
    assert objects_are_allclose(value, torch.full((3,), 2.0), atol=1e-4)


##################################
#     Tests for _resample        #
##################################


def test_resample() -> None:
    weights = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert _resample(weights, torch.tensor([0.5, 0.5])).tolist() == [1, 1, 2, 2]


def test_resample_uniform_weights() -> None:
    weights = torch.full((1, 4), 0.25)
    assert _resample(weights, torch.tensor([0.5])).tolist() == [0, 1, 2, 3]


##################################
#     Tests for _check_local     #
##################################


def test_check_local() -> None:
    assert _check_local(lambda states: states * 2, torch.arange(3.0).view(1, 3), "s") is None


def test_check_local_past_states() -> None:
    with pytest.raises(NotImplementedError, match=r"state of its step"):
        _check_local(lambda states: states.cumsum(dim=1), torch.arange(3.0).view(1, 3), "s")


#####################################
#     Tests for _filter_steps       #
#####################################


def test_filter_steps() -> None:
    walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    context = make_context(6, sizes={"time": 2}, rng=0, device="cpu")
    _, _, size = _filter_steps(
        walk,
        {"init.x": torch.zeros(6)},
        {"init.x": Var("float")},
        lambda states: states.new_zeros(6, 2),
        context=context,
        mask=torch.ones(2, 2, dtype=torch.bool),
        num_particles=3,
        stream=context.stream,
        target="s",
    )
    # equal weights: as many effective particles as particles
    assert objects_are_allclose(size, torch.full((2, 2), 3.0))
