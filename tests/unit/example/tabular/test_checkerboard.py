from __future__ import annotations

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.example.tabular import CheckerboardClassification

################################################
#     Tests for CheckerboardClassification     #
################################################


def test_checkerboard_classification_repr() -> None:
    assert str(CheckerboardClassification()).startswith("CheckerboardClassification(")


@pytest.mark.parametrize("size", [(8,), (2, 3), (0,)])
def test_checkerboard_classification_generate_shape(size: tuple[int, ...]) -> None:
    batch = CheckerboardClassification().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "target": size,
        "feature": (*size, 2),
    }


def test_checkerboard_classification_generate_classes() -> None:
    batch = CheckerboardClassification(num_squares=3).generate((100,), rng=make_torch_generator(1))
    squares = batch["feature"].floor().long()
    assert objects_are_equal(batch["target"], (squares[:, 0] + squares[:, 1]) % 2)


def test_checkerboard_classification_generate_range() -> None:
    features = CheckerboardClassification(num_squares=3).generate(
        (1000,), rng=make_torch_generator(1)
    )["feature"]
    assert features.floor().unique().tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize(("name", "value"), [("num_squares", 1), ("noise_std", -1.0)])
def test_checkerboard_classification_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        CheckerboardClassification(**{name: value})
