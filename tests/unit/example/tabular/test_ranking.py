from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.tabular import Ranking

#############################
#     Tests for Ranking     #
#############################


def test_ranking_repr() -> None:
    assert str(Ranking(seed=1)).startswith("Ranking(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_ranking_generate_shape(size: tuple[int, ...]) -> None:
    batch = Ranking(num_items=4, feature_size=3, seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": (*size, 4),
        "feature": (*size, 4, 3),
    }


def test_ranking_generate_levels_are_balanced() -> None:
    target = Ranking(num_levels=4, seed=1).generate((1000,), rng=make_torch_generator(1))["target"]
    assert (torch.bincount(target.flatten()) / 10000.0 - 0.25).abs().max().item() < 0.02


def test_ranking_generate_relevance_follows_the_weights() -> None:
    batch = Ranking(feature_size=1, num_levels=2, noise_std=0.0, seed=1).generate(
        (100,), rng=make_torch_generator(1)
    )
    sign = torch.randn(1, generator=make_torch_generator(1)).sign()
    assert objects_are_equal(batch["target"], (sign * batch["feature"][..., 0] >= 0).long())


@pytest.mark.parametrize(
    ("name", "value"),
    [("num_items", 0), ("feature_size", 0), ("num_levels", 1), ("noise_std", -1.0)],
)
def test_ranking_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Ranking(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["num_items", "seed"])
def test_ranking_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        Ranking(**{"seed": 1, name: 1.5})
