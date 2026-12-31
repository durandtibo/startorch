from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.example.tabular import MultiLabel

################################
#     Tests for MultiLabel     #
################################


def test_multi_label_repr() -> None:
    assert str(MultiLabel(seed=1)).startswith("MultiLabel(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_multi_label_generate_shape(size: tuple[int, ...]) -> None:
    batch = MultiLabel(num_labels=4, feature_size=3, seed=1).generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": (*size, 4),
        "feature": (*size, 3),
    }


def test_multi_label_generate_values() -> None:
    batch = MultiLabel(seed=1).generate((100,), rng=make_torch_generator(1))
    assert batch["target"].unique().tolist() == [0, 1]


def test_multi_label_generate_labels_follow_the_weights() -> None:
    generator = MultiLabel(num_labels=1, feature_size=1, scale=1000.0, seed=1)
    batch = generator.generate((100,), rng=make_torch_generator(1))
    correlation = torch.corrcoef(torch.cat([batch["feature"], batch["target"]], dim=1).T)
    assert correlation[0, 1].abs().item() > 0.7


def test_multi_label_generate_different_seeds() -> None:
    first = MultiLabel(seed=1).generate((50,), rng=make_torch_generator(2))
    second = MultiLabel(seed=2).generate((50,), rng=make_torch_generator(2))
    assert not first["target"].equal(second["target"])


@pytest.mark.parametrize(
    ("name", "value"), [("num_labels", 0), ("feature_size", 0), ("scale", -1.0)]
)
def test_multi_label_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        MultiLabel(**{"seed": 1, name: value})


@pytest.mark.parametrize("name", ["num_labels", "seed"])
def test_multi_label_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        MultiLabel(**{"seed": 1, name: 1.5})
