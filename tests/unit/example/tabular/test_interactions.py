from __future__ import annotations

import pytest
from coola.random import make_torch_generator

from startorch.example.tabular import Interactions

##################################
#     Tests for Interactions     #
##################################


def test_interactions_repr() -> None:
    assert str(Interactions(seed=1)).startswith("Interactions(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_interactions_generate_shape(size: tuple[int, ...]) -> None:
    batch = Interactions(seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "user": size,
        "item": size,
        "target": size,
    }


def test_interactions_generate_ids() -> None:
    batch = Interactions(num_users=3, num_items=2, seed=1).generate(
        (100,), rng=make_torch_generator(1)
    )
    assert (batch["user"].unique().tolist(), batch["item"].unique().tolist()) == ([0, 1, 2], [0, 1])


def test_interactions_generate_same_pair_same_rating() -> None:
    batch = Interactions(num_users=1, num_items=1, noise_std=0.0, seed=1).generate((10,))
    assert batch["target"].unique().numel() == 1


def test_interactions_generate_variance() -> None:
    batch = Interactions(noise_std=0.0, seed=1).generate((10000,), rng=make_torch_generator(1))
    assert 0.9 < batch["target"].var().item() < 1.1


@pytest.mark.parametrize(
    ("name", "value"),
    [("num_users", 0), ("num_items", 0), ("num_factors", 0), ("noise_std", -1.0)],
)
def test_interactions_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Interactions(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["num_users", "seed"])
def test_interactions_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Interactions(**{"seed": 1, name: 1.5})
