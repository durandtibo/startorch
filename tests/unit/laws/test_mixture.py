from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Model, Var
from startorch.core.expr import make_context
from startorch.laws import Categorical, Mixture, Normal
from startorch.queries.inputs import NodeInputs

#############################
#     Tests for Mixture     #
#############################


def test_mixture_sample_weights() -> None:
    assert objects_are_equal(Mixture([0.0, 1.0], weights=[0.0, 1.0]).sample(3), torch.ones(3))


def test_mixture_sample_equal_weights() -> None:
    values = Mixture([0.0, 1.0]).sample(10000, rng=1)
    assert values.mean().item() == pytest.approx(0.5, abs=0.02)


def test_mixture_sample_event_shape() -> None:
    assert Mixture([Normal(shape=(3,)), Normal(shape=(3,))]).sample(4).shape == (4, 3)


def test_mixture_sample_index_variable() -> None:
    model = Model({"z": Categorical([1.0, 1.0]), "x": Mixture([0, 10], index="z")})
    batch = model.sample(100, rng=1)
    assert objects_are_equal(batch["x"], batch["z"] * 10)


def test_mixture_sample_index_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"index has to be in \[0, 2\)"):
        Mixture([0.0, 1.0], index=2).sample(1)


def test_mixture_repr() -> None:
    assert repr(Mixture([0.0, 1.0])) == "Mixture(components=[0.0, 1.0], weights=None, index=None)"


def test_mixture_inputs() -> None:
    assert list(Mixture([0.0, 1.0]).inputs) == ["index", "0", "1"]


def test_mixture_infer_categories() -> None:
    model = Model({"x": Mixture([Categorical([1.0, 1.0]), Categorical([1.0, 1.0])])})
    assert model.schema["x"] == Var("int", categories=2)


def test_mixture_infer_different_categories() -> None:
    model = Model({"x": Mixture([Categorical([1.0]), Categorical([1.0, 1.0])])})
    assert model.schema["x"] == Var("int")


def test_mixture_float_index() -> None:
    mixture = Mixture([0.0], index=0.0)
    with pytest.raises(TypeError, match=r"index has to be an integer"):
        Model({"x": mixture})


def test_mixture_index_with_event_dimension() -> None:
    mixture = Mixture([0.0], index=torch.tensor([0]))
    with pytest.raises(ValueError, match=r"cannot have event dimensions"):
        Model({"x": mixture})


def test_mixture_incorrect_number_of_weights() -> None:
    mixture = Mixture([0.0, 1.0], weights=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match=r"3 categories but there are 2 components"):
        Model({"x": mixture})


def test_mixture_different_kinds() -> None:
    mixture = Mixture([0.0, 1])
    with pytest.raises(TypeError, match=r"same kind"):
        Model({"x": mixture})


def test_mixture_different_shapes() -> None:
    mixture = Mixture([0.0, [1.0, 2.0]])
    with pytest.raises(ValueError, match=r"same event shape"):
        Model({"x": mixture})


def test_mixture_no_component() -> None:
    with pytest.raises(ValueError, match=r"components"):
        Mixture([])


def test_mixture_incorrect_components() -> None:
    with pytest.raises(TypeError, match=r"components"):
        Mixture(1.0)


def test_mixture_weights_and_index() -> None:
    with pytest.raises(ValueError, match=r"cannot both be given"):
        Mixture([0.0], weights=[1.0], index=0)


def test_mixture_configuration() -> None:
    law = Mixture([Normal(), 1.0], weights=[1.0, 3.0])
    resolved = Mixture.resolve(law.to_config())
    assert objects_are_equal(resolved.sample(5, rng=1), law.sample(5, rng=1))


def test_mixture_summed_log_density() -> None:
    graph = Model({"x": Mixture([Normal(0.0), Normal(2.0)], weights=[1.0, 3.0])}).graph
    context = make_context(2, rng=0, device="cpu")
    inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
    law = graph.plan.nodes[graph.current["x"]].expr
    # the two components have the same densities, so the weights sum to 1
    out = law._summed_log_density(torch.tensor([[1.0, 2.0], [1.0, 2.0]]).log(), inputs)
    assert objects_are_allclose(out, torch.tensor([0.0, 0.6931472]), atol=1e-6)


def test_mixture_has_density() -> None:
    assert Mixture([0.0, 1.0]).has_density
