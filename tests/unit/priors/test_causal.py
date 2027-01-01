from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model
from startorch.core import Component
from startorch.priors import CausalGraphPrior

######################################
#     Tests for CausalGraphPrior     #
######################################


def make_task(seed: int = 1, **kwargs: object) -> Model:
    return CausalGraphPrior(**{"num_features": (3, 3), **kwargs}).sample(seed=seed)


def test_causal_graph_prior_repr() -> None:
    assert repr(CausalGraphPrior()).startswith("CausalGraphPrior(")


def test_causal_graph_prior_shapes() -> None:
    batch = make_task().sample(5, rng=1)
    assert {name: value.shape for name, value in batch.items()} == {
        "feature": (5, 3),
        "target": (5,),
    }


def test_causal_graph_prior_same_seed() -> None:
    assert repr(make_task()) == repr(make_task())


def test_causal_graph_prior_different_seeds() -> None:
    assert repr(make_task(1)) != repr(make_task(2))


def test_causal_graph_prior_latent_nodes() -> None:
    batch = make_task().sample(2, rng=1, keep="all")
    assert {"feature", "node0", "node1", "node2", "node3", "target"} <= set(batch)


def test_causal_graph_prior_log_prob() -> None:
    task = make_task()
    assert torch.isfinite(task.log_prob(task.sample(5, rng=1, keep="all"))).all()


def test_causal_graph_prior_no_parents() -> None:
    batch = make_task(max_parents=0).sample(2000, rng=1)
    assert torch.cov(batch["feature"].T).allclose(torch.eye(3), atol=0.15)


def test_causal_graph_prior_number_of_features() -> None:
    prior = CausalGraphPrior(num_features=(2, 4))
    sizes = {prior.sample(seed=seed).schema["feature"].shape[0] for seed in range(30)}
    assert sizes == {2, 3, 4}


def test_causal_graph_prior_task_configuration() -> None:
    task = make_task()
    resolved = Model.resolve(task.to_config())
    assert objects_are_equal(resolved.sample(3, rng=1), task.sample(3, rng=1))


def test_causal_graph_prior_configuration() -> None:
    prior = CausalGraphPrior(num_features=(2, 4), max_parents=1)
    assert repr(Component.resolve(prior.to_config()).sample(seed=1)) == repr(prior.sample(seed=1))


def test_causal_graph_prior_does_not_use_the_global_rng() -> None:
    torch.manual_seed(1)
    first = make_task()
    torch.manual_seed(2)
    assert repr(make_task()) == repr(first)


@pytest.mark.parametrize(
    "kwargs",
    [{"num_features": (0, 2)}, {"max_parents": -1}, {"hidden_size": 0}, {"noise_std": (0.0, 1.0)}],
)
def test_causal_graph_prior_incorrect_value(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        CausalGraphPrior(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"num_features": (1.5, 2)}, {"max_parents": 1.5}, {"hidden_size": 1.5}]
)
def test_causal_graph_prior_incorrect_type(kwargs: dict) -> None:
    with pytest.raises(TypeError, match=next(iter(kwargs))):
        CausalGraphPrior(**kwargs)


def test_causal_graph_prior_incorrect_seed() -> None:
    with pytest.raises(TypeError, match=r"seed"):
        CausalGraphPrior().sample(seed=1.5)


################################
#     Tests for _make_node     #
################################


def test_make_node_first_node_is_a_root() -> None:
    weights, _ = CausalGraphPrior()._make_node(0, torch.Generator().manual_seed(1))
    assert weights == {}


def test_causal_graph_prior_weights_are_shared() -> None:
    schema = make_task().graph.schema
    assert all(var.shared for name, var in schema.items() if name.endswith(("_weights", "_bias")))
